"""AQT 训练与评估流水线（论文协议的简化版）。

时间切分（按 UTC 日期，切点之间做标签清洗：标签在切点之后才结算的训练样本删掉）：
  训练集  [开始, val_start)      拟合打分模型
  验证集  [val_start, test_start) 选 ℓ/q（Algorithm 2）、标定过滤器；只用验证期内的样本外评分
  测试集  [test_start, 结束]      只评估一次；默认先在训练+验证上重训（论文的 freeze）

与论文的区别：论文在训练集上用样本内评分选 ℓ/q，这里改用验证集的样本外评分；
特征只用 K 线能算的部分（无深度、持仓量、逐笔、跨品种）。
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..models import MINUTE_MS
from . import features as F
from .model import ScoreModel, train_lgbm, train_logreg
from .policy import (DAY_MS, FILTER_COLUMNS, Policy, SimResult, binom_sf, daily_thresholds,
                     emit, filter_mask, select, simulate, wilson)

MODEL_VERSION = 1


def _ts(text: str) -> int:
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return int(t.timestamp() * 1000)


def _fmt(ts: int) -> str:
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


@dataclass
class Panel:
    symbol: str
    ts: np.ndarray
    X: np.ndarray
    ready: np.ndarray
    gap: np.ndarray
    filt: Dict[str, np.ndarray]
    lab: pd.DataFrame


def build_panel(candles, symbol: str, horizon: int) -> Panel:
    df = F.fill_gaps(F.candles_to_frame(candles))
    feats = F.build_features(df)
    names = F.feature_names()
    lab = F.labels(df, horizon)
    return Panel(symbol, df["ts"].to_numpy(), feats[names].to_numpy(np.float32),
                 feats["ready"].to_numpy(), feats["f_gap"].to_numpy(),
                 {c: feats[c].to_numpy(np.float64) for c in FILTER_COLUMNS}, lab)


def _train_rows(p: Panel, end_ms: int, horizon: int, start_ms: int = 0) -> np.ndarray:
    """训练样本：特征就绪、标签有效，且标签在 end_ms 之前结算（清洗）。"""
    settle_ts = p.ts + (1 + horizon) * MINUTE_MS
    return p.ready & p.lab["valid"].to_numpy() & (p.ts >= start_ms) & (settle_ts < end_ms)


def fit(panels: Sequence[Panel], end_ms: int, horizon: int, kind: str, threads: int = 0,
        log=print) -> ScoreModel:
    Xs, ys = [], []
    for p in panels:
        m = _train_rows(p, end_ms, horizon)
        Xs.append(p.X[m])
        ys.append(p.lab["up"].to_numpy()[m])
        log(f"  训练样本 {p.symbol}: {m.sum():,} 行（截至 {_fmt(end_ms)}）")
    X, y = np.vstack(Xs), np.concatenate(ys)
    t0 = time.time()
    model = train_lgbm(X, y, F.feature_names(), threads=threads) if kind == "lgbm" \
        else train_logreg(X, y, F.feature_names())
    log(f"  模型 {kind} 训练完成，用时 {time.time() - t0:.0f}s，上涨占比 {y.mean():.4f}")
    return model


def score_panel(model: ScoreModel, p: Panel, chunk: int = 200_000) -> np.ndarray:
    s = np.full(len(p.ts), np.nan)
    idx = np.nonzero(p.ready)[0]
    for k in range(0, len(idx), chunk):
        part = idx[k:k + chunk]
        s[part] = model.score(p.X[part])
    return s


def metrics(r: SimResult, p: Panel, payout: float) -> dict:
    be = 1 / (1 + payout)
    lo, hi = wilson(r.wins, r.n)
    pnl = np.where(r.win, payout, -1.0)
    cum = np.cumsum(pnl) if r.n else np.zeros(1)
    dd = float(np.max(np.maximum.accumulate(np.append(0, cum)) - np.append(0, cum)))
    streak = best = 0
    for w in r.win:
        streak = 0 if w else streak + 1
        best = max(best, streak)
    months: Dict[str, List[int]] = {}
    for i, w in zip(r.idx, r.win):
        key = datetime.fromtimestamp(p.ts[i] / 1000, tz=timezone.utc).strftime("%Y-%m")
        months.setdefault(key, [0, 0])
        months[key][0] += int(w)
        months[key][1] += 1
    side = r.side
    return {
        "trades": r.n, "days": round(r.days, 2), "per_day": round(r.per_day, 2),
        "win_rate": round(r.win_rate, 4), "wilson_lo": round(lo, 4), "wilson_hi": round(hi, 4),
        "p_value": binom_sf(r.wins, r.n, be) if r.n else 1.0,
        "ev_per_unit": round(r.win_rate * (1 + payout) - 1, 4) if r.n else 0.0,
        "breakeven_payout": round(1 / r.win_rate - 1, 4) if r.wins else None,
        "pnl_units": round(float(cum[-1]) if r.n else 0.0, 2), "max_dd_units": round(dd, 2),
        "max_losing_streak": best,
        "long": [int(r.win[side > 0].sum()), int((side > 0).sum())],
        "short": [int(r.win[side < 0].sum()), int((side < 0).sum())],
        "months": {k: [w, n] for k, (w, n) in sorted(months.items())},
    }


def calibrate_filters(p: Panel, r: SimResult, lo: int, hi: int, payout: float,
                      min_trades: int = 40, margin: float = 0.0) -> Dict[str, dict]:
    """每个状态列按验证期全部就绪 K 线的三分位切三档，交易胜率低于盈亏平衡 + margin 的档禁用。"""
    be = 1 / (1 + payout)
    out = {}
    span = slice(lo, hi)
    for col in FILTER_COLUMNS:
        vals = p.filt[col][span][p.ready[span]]
        vals = vals[~np.isnan(vals)]
        if len(vals) < 1000:
            continue
        edges = [float(x) for x in np.quantile(vals, [1 / 3, 2 / 3])]
        tv = p.filt[col][r.idx]
        b = (tv > edges[0]).astype(int) + (tv > edges[1]).astype(int)
        b = np.where(np.isnan(tv), 1, b)
        allowed, stats = [], []
        for k in range(3):
            n = int((b == k).sum())
            w = int(r.win[b == k].sum())
            stats.append([w, n])
            allowed.append(n < min_trades or w / n >= be + margin)
        if not any(allowed):
            allowed = [True, True, True]
        out[col] = {"edges": edges, "allowed": allowed, "val_stats": stats}
    return out


def run(candles, symbol: str, horizon: int, val_start: str, test_start: str,
        payout: float = 0.8, capacity: int = 5, band: Tuple[float, float] = (10.0, 12.0),
        kind: str = "lgbm", pool: Optional[Sequence] = None, refit: bool = True,
        threads: int = 0, filter_margin: float = 0.0, log=print) -> dict:
    """完整流程，返回可写成 JSON 的模型文件内容（含评估结果）。"""
    vs, ts_ = _ts(val_start), _ts(test_start)
    log(f"[{symbol} {horizon}m] 构建特征 ...")
    main = build_panel(candles, symbol, horizon)
    others = [build_panel(c, s, horizon) for s, c in (pool or [])]
    if main.ts[0] >= vs or main.ts[-1] < ts_:
        raise ValueError("数据没有覆盖到训练/验证/测试三个区间")
    up = main.lab["up"].to_numpy()
    down = main.lab["down"].to_numpy()
    label_ok = main.lab["valid"].to_numpy()
    i_val = int(np.searchsorted(main.ts, vs))
    i_test = int(np.searchsorted(main.ts, ts_))
    # 验证期的标签不能跨进测试期
    i_val_end = int(np.searchsorted(main.ts, ts_ - (1 + horizon) * MINUTE_MS))

    log("阶段 1：训练集拟合 -> 验证集选阈值、标定过滤器")
    m1 = fit([main] + others, vs, horizon, kind, threads, log)
    s1 = score_panel(m1, main)
    oos = main.ready & (main.ts >= vs)            # 阈值窗口只用样本外评分
    lookbacks = (14, 28)
    eval_lo = int(np.searchsorted(main.ts, vs + max(lookbacks) * DAY_MS))
    base_allow = main.gap == 0
    policy, grid = select(main.ts, s1, oos, up, down, label_ok, horizon, capacity, band,
                          eval_lo, i_val_end, lookbacks, allow=base_allow)
    if policy is None:
        best = max(grid, key=lambda r: r["win_rate"])
        raise RuntimeError(f"没有满足日均 {band[0]}~{band[1]} 单的阈值组合，不部署"
                           f"（最接近: {best}）")
    log(f"  选中 ℓ={policy.lookback_days} 天, 1-q={1 - policy.q:.5f}")

    def evaluate(scores, valid_mask, lo, hi, filters):
        th = daily_thresholds(main.ts, scores, valid_mask, policy.lookback_days, [policy.q],
                              policy.min_days, policy.n_min)[policy.q]
        sig = emit(main.ts, scores, valid_mask, th)
        allow = filter_mask(main.filt, main.gap, filters)
        sig[~allow] = 0
        return simulate(sig, up, down, label_ok, horizon, capacity, lo, hi)

    r_val_raw = evaluate(s1, oos, eval_lo, i_val_end, {})
    policy.filters = calibrate_filters(main, r_val_raw, eval_lo, i_val_end, payout,
                                       margin=filter_margin)
    r_val = evaluate(s1, oos, eval_lo, i_val_end, policy.filters)
    val_raw, val_f = metrics(r_val_raw, main, payout), metrics(r_val, main, payout)
    log(f"  验证集  无过滤: {val_raw['trades']} 单 {val_raw['per_day']}/天 胜率 {val_raw['win_rate']:.2%}"
        f" | 过滤后: {val_f['trades']} 单 {val_f['per_day']}/天 胜率 {val_f['win_rate']:.2%}")

    if refit:
        log("阶段 2：训练+验证重训（freeze）-> 测试集评估一次")
        final = fit([main] + others, ts_, horizon, kind, threads, log)
        s2 = score_panel(final, main)
        valid2 = main.ready
    else:
        log("阶段 2：不重训，直接用阶段 1 模型评估测试集")
        final, s2, valid2 = m1, s1, oos
    i_end = len(main.ts)
    r_test_raw = evaluate(s2, valid2, i_test, i_end, {})
    r_test = evaluate(s2, valid2, i_test, i_end, policy.filters)
    test_raw, test_f = metrics(r_test_raw, main, payout), metrics(r_test, main, payout)
    log(f"  测试集  无过滤: {test_raw['trades']} 单 {test_raw['per_day']}/天 胜率 {test_raw['win_rate']:.2%}"
        f" | 过滤后: {test_f['trades']} 单 {test_f['per_day']}/天 胜率 {test_f['win_rate']:.2%}")

    spec = dict(final.spec)
    return {
        "version": MODEL_VERSION, "strategy": "aqt", "symbol": symbol, "horizon": horizon,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data": {"first": _fmt(int(main.ts[0])), "last": _fmt(int(main.ts[-1])),
                 "val_start": val_start, "test_start": test_start,
                 "pooled": [s for s, _ in (pool or [])], "refit": refit},
        "payout": payout, "capacity": capacity, "band": list(band),
        "policy": policy.to_dict(),
        "expected_win_rate": val_f["win_rate"],
        "eval": {"val_raw": val_raw, "val": val_f, "test_raw": test_raw, "test": test_f,
                 "grid": grid},
        "model": spec,
    }


def report(m: dict) -> str:
    """模型文件 -> 中文 Markdown 报告。"""
    payout = m["payout"]
    be = 1 / (1 + payout)
    pol = m["policy"]
    lines = [f"## {m['symbol']} {m['horizon']} 分钟", "",
             f"- 数据 {m['data']['first']} ~ {m['data']['last']}，验证起 {m['data']['val_start']}，"
             f"测试起 {m['data']['test_start']}；重训 {'是' if m['data']['refit'] else '否'}；"
             f"合并训练 {', '.join(m['data']['pooled']) or '无'}",
             f"- 阈值：回看 ℓ={pol['lookback_days']} 天，单尾分位 1-q={1 - pol['q']:.5f}；"
             f"并发上限 {m['capacity']}；目标 {m['band'][0]:g}~{m['band'][1]:g} 单/天",
             f"- 赔率 {payout:g}，盈亏平衡胜率 {be:.2%}"]
    names = {"f_regime": "波动状态(60m/7d)", "f_shock": "冲击度(5m/60m)"}
    for col, spec in pol["filters"].items():
        tiers = []
        for k, (ok, (w, n)) in enumerate(zip(spec["allowed"], spec["val_stats"])):
            wr = f"{w / n:.1%}" if n else "-"
            tiers.append(f"{'低中高'[k]}档 {wr}/{n}单{'' if ok else '【禁用】'}")
        lines.append(f"- 过滤 {names.get(col, col)}：切点 {spec['edges'][0]:.3f}/{spec['edges'][1]:.3f}；"
                     + "，".join(tiers))
    lines += ["", "| 区间 | 单数 | 单/天 | 胜率 | Wilson 95% | 单侧 p | 每单位 EV | 盈亏平衡赔率 | 累计(单位) | 最大回撤 | 最长连亏 | 多 | 空 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    labels = {"val_raw": "验证·无过滤", "val": "验证·过滤", "test_raw": "测试·无过滤", "test": "测试·过滤"}
    for key, name in labels.items():
        e = m["eval"][key]
        lw, ln = e["long"]
        sw, sn = e["short"]
        lines.append(
            f"| {name} | {e['trades']} | {e['per_day']} | {e['win_rate']:.2%} | "
            f"[{e['wilson_lo']:.1%}, {e['wilson_hi']:.1%}] | {e['p_value']:.3g} | {e['ev_per_unit']:+.3f} | "
            f"{e['breakeven_payout'] if e['breakeven_payout'] is not None else '-'} | {e['pnl_units']:+.1f} | "
            f"{e['max_dd_units']:.1f} | {e['max_losing_streak']} | "
            f"{lw / ln if ln else 0:.1%}/{ln} | {sw / sn if sn else 0:.1%}/{sn} |")
    t = m["eval"]["test"]
    months = [f"{k[2:]} {w / n:.0%}({n})" for k, (w, n) in t["months"].items() if n]
    above = sum(1 for w, n in t["months"].values() if n and w / n > be)
    lines += ["", f"测试集逐月胜率（过滤后，{above}/{len(months)} 个月高于盈亏平衡）：" + "，".join(months)]
    if t["trades"] and t["wilson_lo"] > be:
        verdict = "测试集胜率 95% 置信下界高于盈亏平衡，样本外优势显著。"
    elif t["trades"] and t["win_rate"] > be:
        verdict = "测试集胜率高于盈亏平衡但置信下界没有越过，证据不足，只适合继续模拟盘观察。"
    else:
        verdict = "测试集胜率不高于盈亏平衡，不应部署。"
    lines += ["", f"结论：{verdict}"]
    return "\n".join(lines)


def save(m: dict, path: str) -> None:
    """写模型文件；路径以 .gz 结尾时 gzip 压缩。"""
    import gzip
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data = json.dumps(m, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if path.endswith(".gz"):
        data = gzip.compress(data, mtime=0)
    with open(path, "wb") as f:
        f.write(data)


def load(path: str) -> dict:
    import gzip
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return json.loads(data)
