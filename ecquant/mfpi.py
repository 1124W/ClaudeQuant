"""MFPI 策略：53 个行情特征的冻结评分模型 + 阈值上穿信号。

移植自 1124W/eventdesk-strategy-research 的 mfpi/（l2.py、features.py、accounting.py），
权重文件 model_data/mfpi_frozen_model.json 原样取自该仓库并校验 SHA-256。

规则：每根 1 分钟 K 线收盘后，对当前到期时长（10 或 30 分钟）分别算看涨、看跌两个评分；
某一侧评分从「上一分钟 <= 阈值」变为「本分钟 > 阈值」即上穿，只有一侧上穿才出信号。
四档阈值 l1/l2/l3/l4 = 0.55 / 0.60 / 0.70 / 0.80。guard=true 时再加两条过滤：
波动冲击（5 分钟波动 / 60 分钟波动 > 2）不做；60 分钟效率比绝对值 >= 0.35 时不做逆势方向。

原仓库注明：权重的训练标的和训练时段未知，历史回放成绩不能当作样本外表现。

这里用流式（逐根递推）实现，回测 O(n)，与原仓库的整段向量化结果在浮点误差内一致。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import deque
from functools import lru_cache
from typing import List, Optional, Sequence

from .models import MINUTE_MS, Candle, Direction, Signal
from .strategies import Strategy, register

MODEL_SHA256 = "5c1f2727a53fc1408be8111f637981c3d3864936be47fec6a959b8b05604e081"
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "model_data", "mfpi_frozen_model.json")
RANGE_WINDOWS = (15, 30, 60, 90, 120, 240, 480, 1440)
MA_WINDOWS = (10, 20, 30, 45, 60, 120)
RSI_WINDOWS = (10, 14, 20)
WARMUP = 1440            # 第 1441 根连续 K 线起才有评分
LEVELS = {"l1": 0.55, "l2": 0.60, "l3": 0.70, "l4": 0.80}
SHOCK_RATIO = 2.0
TREND_ER = 0.35


@lru_cache(maxsize=1)
def load_model() -> dict:
    with open(_MODEL_PATH, "rb") as f:
        payload = f.read()
    if hashlib.sha256(payload).hexdigest() != MODEL_SHA256:
        raise ValueError("MFPI 权重文件校验和与原研究仓库不一致")
    return json.loads(payload)


class MfpiState:
    """逐根喂入连续的 1 分钟 K 线，递推维护全部指标。遇到缺口自动重置并重新预热。"""

    def __init__(self):
        m = load_model()
        self.names: List[str] = m["feature_names"]
        self.means, self.scales = m["means"], m["scales"]
        self.heads = {h: (m["weights"][i], m["bias"][i]) for i, h in enumerate(m["heads"])}
        self.reset()

    def reset(self) -> None:
        self.last_ts: Optional[int] = None
        self.o: List[float] = []
        self.h: List[float] = []
        self.l: List[float] = []
        self.c: List[float] = []
        self.v: List[float] = []
        self.maxq = {n: deque() for n in RANGE_WINDOWS}   # 单调队列: (下标, 值)
        self.minq = {n: deque() for n in RANGE_WINDOWS}
        self.ema = {n: 0.0 for n in MA_WINDOWS}
        self.csum = {n: 0.0 for n in MA_WINDOWS}
        self.gain = {n: 0.0 for n in RSI_WINDOWS}         # 预热期存累加和，之后存 RMA
        self.loss = {n: 0.0 for n in RSI_WINDOWS}
        self.atr = 0.0
        self.vsum = 0.0

    def update(self, k: Candle, want: bool = True) -> Optional[dict]:
        """喂入一根 K 线。want=False 只推进状态不算特征。未就绪返回 None，否则返回特征字典。"""
        if self.last_ts is not None and k.ts != self.last_ts + MINUTE_MS:
            self.reset()
        self.last_ts = k.ts
        i = len(self.c)
        o, h, l, c, v = k.open, k.high, k.low, k.close, k.volume
        prev = self.c[-1] if i else None
        self.o.append(o); self.h.append(h); self.l.append(l); self.c.append(c); self.v.append(v)

        for n in RANGE_WINDOWS:
            q = self.maxq[n]
            while q and q[-1][1] <= h:
                q.pop()
            q.append((i, h))
            if q[0][0] <= i - n:
                q.popleft()
            q = self.minq[n]
            while q and q[-1][1] >= l:
                q.pop()
            q.append((i, l))
            if q[0][0] <= i - n:
                q.popleft()
        for n in MA_WINDOWS:
            a = 2 / (n + 1)
            self.ema[n] = c if i == 0 else (1 - a) * self.ema[n] + a * c
            self.csum[n] += c - (self.c[i - n] if i >= n else 0.0)
        self.vsum += v - (self.v[i - 10] if i >= 10 else 0.0)

        if i == 0:
            tr = h - l
        else:
            tr = max(h - l, abs(h - prev), abs(l - prev))
            d = c - prev
            g, s = max(d, 0.0), max(-d, 0.0)
            for n in RSI_WINDOWS:            # i 同时是到目前为止的涨跌幅个数
                if i <= n:
                    self.gain[n] += g
                    self.loss[n] += s
                    if i == n:
                        self.gain[n] /= n
                        self.loss[n] /= n
                else:
                    self.gain[n] += (g - self.gain[n]) / n
                    self.loss[n] += (s - self.loss[n]) / n
        if i < 14:                           # ATR：前 14 根 TR 的均值做种子
            self.atr += tr
            if i == 13:
                self.atr /= 14
        else:
            self.atr += (tr - self.atr) / 14

        if not want or i < WARMUP:
            return None
        f = {}
        for n in RANGE_WINDOWS:
            hh, ll = self.maxq[n][0][1], self.minq[n][0][1]
            f[f"rp{n}"] = (c - ll) / (hh - ll + 1e-10)
            f[f"cvrh{n}"] = c / hh - 1
            f[f"cvrl{n}"] = c / ll - 1
        for n in MA_WINDOWS:
            sma = self.csum[n] / n
            f[f"csg{n}"] = (c - sma) / sma
            f[f"ceg{n}"] = (c - self.ema[n]) / self.ema[n]
        for n in RSI_WINDOWS:
            g, s = self.gain[n], self.loss[n]
            if not (g or s):
                return None                  # RSI 无定义（价格完全不动），不硬造数值
            rsi = 100.0 if not s else 100 - 100 / (1 + g / s)
            f[f"r{n}"] = rsi
            f[f"rn{n}"] = (rsi - 50) / 50
        cs = self.c
        for n in (5, 10, 20):
            f[f"mom{n}"] = c / cs[i - n] - 1
        for n in (10, 30):
            rets = [cs[j] / cs[j - 1] - 1 for j in range(i - n + 1, i + 1)]
            mean = math.fsum(rets) / n
            f[f"v{n}"] = math.sqrt(math.fsum((r - mean) ** 2 for r in rets) / n)
        f["vr"] = v / (self.vsum / 10 + 1e-10)
        f["ar"] = self.atr / c
        f["us"] = (h - max(o, c)) / (o + 1e-10)
        f["ls"] = (min(o, c) - l) / (o + 1e-10)
        f["bd"] = c / o - 1
        f["hlr"] = h / l - 1
        return f

    def score(self, features: dict, head: str) -> float:
        weights, bias = self.heads[head]
        logit = bias
        for name, mean, scale, w in zip(self.names, self.means, self.scales, weights):
            logit += (features[name] - mean) / scale * w
        return 1 / (1 + math.exp(-min(max(logit, -700.0), 700.0)))

    def regime(self) -> tuple:
        """(60 分钟有符号效率比, 5 分钟 / 60 分钟波动比)，用于 guard 过滤。"""
        cs, i = self.c, len(self.c) - 1
        one = [math.log(cs[j] / cs[j - 1]) for j in range(i - 59, i + 1)]
        denom = math.fsum(abs(x) for x in one)
        er = math.log(cs[i] / cs[i - 60]) / denom if denom > 0 else 0.0
        vol60 = math.sqrt(math.fsum(x * x for x in one) / 60)
        vol5 = math.sqrt(math.fsum(x * x for x in one[-5:]) / 5)
        return er, (vol5 / vol60 if vol60 > 0 else 1.0)


@register
class Mfpi(Strategy):
    """MFPI：53 特征冻结评分模型，评分上穿阈值时开仓（level: l1~l4，默认 l2=0.60；仅 10/30 分钟）。"""
    name = "mfpi"

    def __init__(self, symbol, duration_min, level: str = "l2", threshold: float = 0.0,
                 guard: bool = False, history: int = 2000):
        super().__init__(symbol, duration_min)
        if duration_min not in (10, 30):
            raise ValueError("MFPI 只有 10 分钟和 30 分钟两种评分模型")
        if not threshold and level not in LEVELS:
            raise ValueError(f"MFPI level 只能是 {sorted(LEVELS)}")
        self.threshold = float(threshold) or LEVELS[level]
        self.guard = bool(guard)
        self.history = max(int(history), WARMUP + 2)
        self.up_head, self.down_head = f"p_{duration_min}m_up", f"p_{duration_min}m_down"
        load_model()   # 启动时就校验权重文件

    @property
    def lookback(self) -> int:
        return self.history

    def batch_signals(self, candles: Sequence[Candle], only_last: bool = False) -> List[Optional[Signal]]:
        """对整段 K 线逐根给出信号（与 candles 等长）。only_last=True 时只算最后一根。"""
        st = MfpiState()
        out: List[Optional[Signal]] = [None] * len(candles)
        prev = None                          # 上一根的 (up, down)；不连续或未就绪时为 None
        first = len(candles) - 2 if only_last else 0
        th = self.threshold
        for i, k in enumerate(candles):
            f = st.update(k, want=i >= first)
            if f is None:
                prev = None
                continue
            up, down = st.score(f, self.up_head), st.score(f, self.down_head)
            if prev is not None:
                buy, sell = prev[0] <= th < up, prev[1] <= th < down
                if buy != sell:              # 两侧同时上穿则放弃
                    side = Direction.LONG if buy else Direction.SHORT
                    reason = f"MFPI {'涨' if buy else '跌'}评分 {up if buy else down:.3f} 上穿 {th:g}"
                    if self.guard:
                        er, ratio = st.regime()
                        if ratio > SHOCK_RATIO:
                            side = None      # 波动冲击
                        elif abs(er) >= TREND_ER and (er > 0) != buy:
                            side = None      # 强趋势中的逆势信号
                        reason += f"，ER60={er:+.2f}"
                    if side is not None:
                        out[i] = self._signal((k,), side, reason)
            prev = (up, down)
        return out

    def on_bar(self, candles):
        if len(candles) < WARMUP + 2:
            return None
        return self.batch_signals(candles, only_last=True)[-1]
