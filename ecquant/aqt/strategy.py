"""AQT 实盘/回测策略：冻结的打分模型 + 每日自适应分位数阈值 + 状态过滤。

每根 1 分钟 K 线收盘后：
1. 算这根的特征和评分 p（之前各根的评分缓存起来，不重复算）；
2. 当天阈值 = 前 ℓ 天全部评分的 q / 1-q 分位数（每天算一次）；
3. p >= τ_hi 做多、p <= τ_lo 做空，再过缺口/波动状态/冲击度过滤。

同时持有上限（论文 C=5）用 [risk] max_open_orders 实现，日内速率上限用 daily_max_orders，
连亏、回撤、SPRT 优势检验等账户级风控见 risk.py。
模型文件由 `python -m ecquant train-aqt` 生成；仓库自带的四个模型在 model_data/aqt/。
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..models import MINUTE_MS, Candle, Direction, Signal
from ..strategies import Strategy, register
from . import features as F
from .model import ScoreModel
from .policy import DAY_MS, Policy, daily_thresholds, emit, filter_mask, thresholds_from_window
from .train import load

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "model_data", "aqt")


def default_model_path(symbol: str, duration_min: int) -> str:
    return os.path.join(MODEL_DIR, f"{symbol.lower()}_{duration_min}m.json.gz")


@register
class Aqt(Strategy):
    """AQT：LightGBM 评分 + 自适应分位数阈值的选择性预测（论文 Algorithms 19(8):704）。"""
    name = "aqt"

    def __init__(self, symbol, duration_min, model: str = "", filters: bool = True):
        super().__init__(symbol, duration_min)
        path = model or default_model_path(symbol, duration_min)
        if not os.path.exists(path):
            raise ValueError(f"找不到 AQT 模型文件 {path}，先用 train-aqt 训练")
        spec = load(path)
        if spec.get("strategy") != "aqt":
            raise ValueError(f"{path} 不是 AQT 模型文件")
        if spec["symbol"] != symbol.upper() or int(spec["horizon"]) != int(duration_min):
            raise ValueError(f"模型是 {spec['symbol']} {spec['horizon']} 分钟的，"
                             f"与配置的 {symbol} {duration_min} 分钟不符")
        if spec["model"]["features"] != F.feature_names():
            raise ValueError("模型的特征列表与当前代码不一致，需要重新训练")
        self.spec = spec
        self.model = ScoreModel(spec["model"])
        self.policy = Policy.from_dict(spec["policy"])
        if not filters:
            self.policy.filters = {}
        self.scores: Dict[int, float] = {}               # K 线开盘时间 -> 评分
        self._th: Dict[int, Tuple[float, float]] = {}    # UTC 日 -> (τ_lo, τ_hi)
        self._last_filters: Optional[dict] = None

    @property
    def lookback(self) -> int:
        return (self.policy.lookback_days + 1) * 1440 + F.LIVE_WINDOW

    # ---- 批量（回测）----
    def _frame_scores(self, candles: Sequence[Candle]):
        df = F.fill_gaps(F.candles_to_frame(candles))
        feats = F.build_features(df)
        ready = feats["ready"].to_numpy()
        scores = np.full(len(df), np.nan)
        idx = np.nonzero(ready)[0]
        X = feats[self.model.features].to_numpy(np.float64)
        for k in range(0, len(idx), 100_000):
            part = idx[k:k + 100_000]
            scores[part] = self.model.score(X[part])
        return df, feats, ready, scores

    def batch_signals(self, candles: Sequence[Candle]) -> List[Optional[Signal]]:
        """整段 K 线一次算完，与 candles 等长；backtest.run_backtest 会自动使用。"""
        out: List[Optional[Signal]] = [None] * len(candles)
        if len(candles) <= F.WARMUP:
            return out
        df, feats, ready, scores = self._frame_scores(candles)
        ts = df["ts"].to_numpy()
        p = self.policy
        th = daily_thresholds(ts, scores, ready, p.lookback_days, [p.q], p.min_days, p.n_min)[p.q]
        sig = emit(ts, scores, ready, th)
        filt = {c: feats[c].to_numpy(np.float64) for c in p.filters}
        sig[~filter_mask(filt, feats["f_gap"].to_numpy(), p.filters)] = 0
        pos = {int(t): i for i, t in enumerate(ts)}
        for i, c in enumerate(candles):
            j = pos.get(c.ts)
            if j is None or not sig[j]:
                continue
            lo, hi = th[int(ts[j] // DAY_MS)]
            out[i] = self._make(c, int(sig[j]), float(scores[j]), lo, hi)
        return out

    # ---- 逐根（实盘）----
    def _make(self, candle: Candle, side: int, score: float, lo: float, hi: float) -> Signal:
        p = self.policy
        if side > 0:
            reason = f"AQT 评分 {score:.4f} >= 上阈值 {hi:.4f}"
        else:
            reason = f"AQT 评分 {score:.4f} <= 下阈值 {lo:.4f}"
        reason += f"（ℓ={p.lookback_days}天, 1-q={1 - p.q:.4f}）"
        return self._signal((candle,), Direction.LONG if side > 0 else Direction.SHORT, reason)

    def _update_scores(self, candles: Sequence[Candle]) -> Optional[dict]:
        """补算缓存里没有的评分，返回最后一根的过滤列；最后一根未就绪返回 None。"""
        last_ts = candles[-1].ts
        missing = sum(1 for c in candles[-F.LIVE_WINDOW // 2:] if c.ts not in self.scores)
        window = candles if (not self.scores or missing > F.LIVE_WINDOW // 4) \
            else candles[-F.LIVE_WINDOW:]
        df, feats, ready, scores = self._frame_scores(window) if len(window) > F.WARMUP \
            else (None, None, None, None)
        if df is None:
            return None
        for t, ok, s in zip(df["ts"].to_numpy(), ready, scores):
            if ok:
                self.scores.setdefault(int(t), float(s))
        keep_from = last_ts - (self.policy.lookback_days + 2) * DAY_MS
        if len(self.scores) > (self.policy.lookback_days + 3) * 1440:
            self.scores = {t: s for t, s in self.scores.items() if t >= keep_from}
        row = feats.iloc[-1]
        if int(df["ts"].iat[-1]) != last_ts or not bool(row["ready"]):
            return None
        return {"f_gap": int(row["f_gap"]), **{c: float(row[c]) for c in self.policy.filters}}

    def thresholds(self, day: int) -> Tuple[float, float]:
        if day not in self._th:
            p = self.policy
            have = [(t, s) for t, s in self.scores.items() if day - p.lookback_days <= t // DAY_MS < day]
            days = {t // DAY_MS for t, _ in have}
            if len(days) < p.min_days:
                return -math.inf, math.inf          # 历史不足：不缓存，等数据补齐
            self._th[day] = thresholds_from_window(np.array([s for _, s in have]), p.q, p.n_min)
            for d in [d for d in self._th if d < day - 2]:
                del self._th[d]
        return self._th[day]

    def status(self, candles: Sequence[Candle]) -> dict:
        """当前评分、当天阈值、评分在回看窗口里的分位、过滤状态，以及是否出信号（用于展示）。"""
        sig = self.on_bar(candles)
        c = candles[-1]
        score = self.scores.get(c.ts)
        day = c.ts // DAY_MS
        lo, hi = self.thresholds(day)
        p = self.policy
        window = np.array([s for t, s in self.scores.items()
                           if day - p.lookback_days <= t // DAY_MS < day])
        rank = float((window < score).mean()) if score is not None and len(window) else None
        today = [t for t in self.scores if t // DAY_MS == day]
        out = {"ts": c.ts, "close": c.close, "score": score, "lo": lo, "hi": hi, "rank": rank,
               "q": p.q, "lookback_days": p.lookback_days, "window": len(window),
               "signal": sig.direction.value if sig else None,
               "reason": sig.reason if sig else "", "scored_today": len(today), "filters": {}}
        row = self._last_filters
        for col, spec in p.filters.items():
            v = row.get(col, float("nan")) if row else float("nan")
            b = 1 if v != v else int(v > spec["edges"][0]) + int(v > spec["edges"][1])
            out["filters"][col] = {"value": v, "tier": b, "allowed": bool(spec["allowed"][b])}
        return out

    def on_bar(self, candles: Sequence[Candle]) -> Optional[Signal]:
        if len(candles) <= F.WARMUP:
            return None
        row = self._update_scores(candles)
        self._last_filters = row
        if row is None:
            return None
        c = candles[-1]
        score = self.scores.get(c.ts)
        if score is None:
            return None
        lo, hi = self.thresholds(c.ts // DAY_MS)
        side = 1 if score >= hi else (-1 if score <= lo else 0)
        if not side:
            return None
        filt = {k: np.array([v]) for k, v in row.items() if k != "f_gap"}
        if not filter_mask(filt, np.array([row["f_gap"]]), self.policy.filters)[0]:
            return None
        return self._make(c, side, score, lo, hi)
