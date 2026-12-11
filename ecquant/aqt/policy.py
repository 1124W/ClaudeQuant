"""选择性预测策略层：论文 Algorithm 1–3 + 过滤器。

Algorithm 1  每个 UTC 日 D，用 [D-ℓ, D-1] 这 ℓ 天的全部评分算分位数阈值：
             τ_hi = Quantile(q)，τ_lo = Quantile(1-q)。历史不足 min_days 天或不足 n_min 个评分，
             或阈值退化（τ_lo >= τ_hi），当天不出信号。p >= τ_hi 做多，p <= τ_lo 做空。
Algorithm 2  在网格 ℓ × q 上模拟，保留「日均成交数落在目标带内」的组合，取胜率最高者；
             平手取日均成交最接近带中点者，再平手取较小的 ℓ。没有可行组合就不部署。
Algorithm 3  最多 C 单同时持有、每根 K 线最多开 1 单，满仓时的信号直接丢弃（不排队）。

过滤器（论文之外的补充，参数全部在验证集上确定，测试集只评估一次）：
- 缺口过滤：最近 60 根里有补齐的缺口 K 线不出信号。
- 状态过滤：按波动状态（60 分钟 / 7 天波动比）与冲击度（5 分钟 / 60 分钟波动比）各分三档，
  验证集上胜率低于盈亏平衡的档位禁用。论文发现 BTC 在中等波动档跌破盈亏平衡，这是对应的防护。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DAY_MS = 86_400_000
FILTER_COLUMNS = ("f_regime", "f_shock")


@dataclass
class Policy:
    lookback_days: int
    q: float                              # 上尾分位，(0.5, 1)
    min_days: int = 10
    n_min: int = 1000
    filters: Dict[str, dict] = field(default_factory=dict)   # 列名 -> {"edges": [a, b], "allowed": [..3 个布尔]}

    def to_dict(self) -> dict:
        return {"lookback_days": self.lookback_days, "q": self.q, "min_days": self.min_days,
                "n_min": self.n_min, "filters": self.filters}

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        return cls(int(d["lookback_days"]), float(d["q"]), int(d.get("min_days", 10)),
                   int(d.get("n_min", 1000)), dict(d.get("filters", {})))


def thresholds_from_window(window: np.ndarray, q: float, n_min: int) -> Tuple[float, float]:
    """(τ_lo, τ_hi)；样本不足或退化时返回 (-inf, +inf)，即当天不出信号。"""
    if len(window) < n_min:
        return -math.inf, math.inf
    lo, hi = np.quantile(window, [1 - q, q])     # numpy 默认线性插值，与论文一致
    if not lo < hi:
        return -math.inf, math.inf
    return float(lo), float(hi)


def daily_windows(days: np.ndarray, scores: np.ndarray, lookback: int, min_days: int):
    """逐日产出 (D, 窗口评分)。days/scores 只含有效评分（不含 NaN），days 为 UTC 日序号且升序。"""
    uniq, starts = np.unique(days, return_index=True)
    ends = np.append(starts[1:], len(days))
    pos = {int(d): (int(s), int(e)) for d, s, e in zip(uniq, starts, ends)}
    if len(uniq) == 0:
        return
    for D in range(int(uniq[0]), int(uniq[-1]) + 2):
        have = [pos[d] for d in range(D - lookback, D) if d in pos]
        if len(have) < min_days:
            yield D, None
            continue
        yield D, np.concatenate([scores[s:e] for s, e in have])


def daily_thresholds(ts: np.ndarray, scores: np.ndarray, valid: np.ndarray, lookback: int,
                     qs: Sequence[float], min_days: int = 10, n_min: int = 1000) -> Dict[float, Dict[int, Tuple[float, float]]]:
    """对多个 q 一次算出每日阈值：{q: {D: (lo, hi)}}。valid=False 的评分不进窗口。"""
    days = (ts[valid] // DAY_MS).astype(np.int64)
    s = scores[valid]
    out: Dict[float, Dict[int, Tuple[float, float]]] = {q: {} for q in qs}
    for D, window in daily_windows(days, s, lookback, min_days):
        if window is None or len(window) < n_min:
            for q in qs:
                out[q][D] = (-math.inf, math.inf)
            continue
        probs = sorted({p for q in qs for p in (1 - q, q)})
        vals = dict(zip(probs, np.quantile(window, probs)))
        for q in qs:
            lo, hi = float(vals[1 - q]), float(vals[q])
            out[q][D] = (lo, hi) if lo < hi else (-math.inf, math.inf)
    return out


def emit(ts: np.ndarray, scores: np.ndarray, valid: np.ndarray,
         thresholds: Dict[int, Tuple[float, float]]) -> np.ndarray:
    """+1 做多 / -1 做空 / 0 不出信号。"""
    days = ts // DAY_MS
    lo = np.array([thresholds.get(int(d), (-math.inf, math.inf))[0] for d in days])
    hi = np.array([thresholds.get(int(d), (-math.inf, math.inf))[1] for d in days])
    long_ = valid & (scores >= hi)
    short = valid & (scores <= lo)
    out = np.zeros(len(ts), np.int8)
    out[long_ & ~short] = 1
    out[short & ~long_] = -1                    # 两侧同时触发（只在退化时）跳过
    return out


def bucket(value: float, edges: Sequence[float]) -> int:
    if value != value:                          # NaN：无法判断状态，放在中间档
        return 1
    return int(value > edges[0]) + int(value > edges[1])


def filter_mask(filt: Dict[str, np.ndarray], gap: np.ndarray, filters: Dict[str, dict]) -> np.ndarray:
    """True = 允许出信号。"""
    ok = gap == 0
    for col, spec in filters.items():
        vals = filt[col]
        edges = spec["edges"]
        b = (vals > edges[0]).astype(int) + (vals > edges[1]).astype(int)
        b = np.where(np.isnan(vals), 1, b)
        allowed = np.asarray(spec["allowed"], bool)
        ok &= allowed[b]
    return ok


@dataclass
class SimResult:
    idx: np.ndarray        # 成交所在的 K 线下标（信号根）
    side: np.ndarray       # +1/-1
    win: np.ndarray        # bool
    days: float            # 评估区间天数

    @property
    def n(self) -> int:
        return len(self.idx)

    @property
    def wins(self) -> int:
        return int(self.win.sum())

    @property
    def win_rate(self) -> float:
        return self.wins / self.n if self.n else 0.0

    @property
    def per_day(self) -> float:
        return self.n / self.days if self.days else 0.0


def simulate(sig: np.ndarray, up: np.ndarray, down: np.ndarray, label_ok: np.ndarray,
             horizon: int, capacity: int, lo: int = 0, hi: Optional[int] = None,
             days: Optional[float] = None) -> SimResult:
    """Algorithm 3。sig 为 emit 的输出；只在 [lo, hi) 区间内开仓。

    第 i 根出信号的单在第 i+horizon 根收盘时结算并释放名额（与 backtest.run_backtest 一致）。
    """
    hi = len(sig) if hi is None else hi
    cand = np.nonzero(sig[lo:hi])[0] + lo
    cand = cand[label_ok[cand]]
    taken: List[int] = []
    release: List[int] = []                     # 未结算单的释放下标（升序）
    for i in cand:
        while release and release[0] <= i:
            release.pop(0)
        if len(release) >= capacity:
            continue
        taken.append(int(i))
        release.append(int(i) + horizon)
    idx = np.asarray(taken, np.int64)
    side = sig[idx].astype(np.int8)
    win = np.where(side > 0, up[idx] > 0, down[idx] > 0)
    if days is None:
        days = (hi - lo) / 1440
    return SimResult(idx, side, win.astype(bool), days)


def wilson(wins: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / denom, (centre + margin) / denom


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k)，X ~ Binomial(n, p)；单侧精确检验的 p 值。"""
    if k <= 0:
        return 1.0
    # 对数空间累加，n 到几千也不会下溢
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log1p(-p) for i in range(k, n + 1)]
    m = max(logs)
    return min(1.0, math.exp(m) * sum(math.exp(x - m) for x in logs))


def q_grid(n: int = 30, lo: float = 0.0005, hi: float = 0.02) -> List[float]:
    """1-q 在 [lo, hi] 上对数等距（论文 [0.0015, 0.0065] 14 档，这里放宽以适配 30 分钟）。"""
    return [1 - float(x) for x in np.geomspace(lo, hi, n)]


def select(ts, scores, valid, up, down, label_ok, horizon: int, capacity: int,
           band: Tuple[float, float], lo: int, hi: int, lookbacks=(14, 28),
           qs: Optional[Sequence[float]] = None, min_days: int = 10, n_min: int = 1000,
           allow: Optional[np.ndarray] = None):
    """Algorithm 2。allow 为过滤器放行掩码。返回 (最佳 Policy 或 None, 全部候选的结果列表)。"""
    qs = list(qs or q_grid())
    mid = (band[0] + band[1]) / 2
    rows = []
    for L in lookbacks:
        th = daily_thresholds(ts, scores, valid, L, qs, min_days, n_min)
        for q in qs:
            sig = emit(ts, scores, valid, th[q])
            if allow is not None:
                sig[~allow] = 0
            r = simulate(sig, up, down, label_ok, horizon, capacity, lo, hi)
            feasible = band[0] <= r.per_day <= band[1]
            rows.append({"lookback": L, "q": q, "n": r.n, "per_day": r.per_day,
                         "win_rate": r.win_rate, "feasible": feasible})
    feas = [r for r in rows if r["feasible"]]
    if not feas:
        return None, rows
    best = max(feas, key=lambda r: (r["win_rate"], -abs(r["per_day"] - mid), -r["lookback"]))
    return Policy(best["lookback"], best["q"], min_days, n_min), rows
