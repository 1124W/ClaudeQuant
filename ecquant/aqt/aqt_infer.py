#!/usr/bin/env python3
"""AQT 事件合约策略：纯 Python 标准库推理（不依赖 numpy / pandas / lightgbm / sklearn）。

本文件可单独拷贝到线上系统使用，只依赖标准库（Python 3.8+）。包含：
  1. 原始行情要求与缺口处理（fill_gaps）
  2. 49 个特征的精确定义与计算（feature_rows / features_last），与训练端 pandas 实现逐项对齐
  3. LightGBM 文本模型（booster.save_model 导出的 model-{seed}.txt）解析与推理
  4. 滚动分位数阈值（每 UTC 日一次）与开单规则
  5. 实盘封装 Runner（逐根打分入库、按日阈值开单、并发上限 5、每根最多 1 单）
  6. 命令行：
       python aqt_infer.py verify   <打包目录>                     一致性校验（特征 / 概率 / 阈值）
       python aqt_infer.py backfill <子模型目录> [--endpoint URL]   拉最新 K 线，把种子 CSV 之后的评分补齐
       python aqt_infer.py signal   <子模型目录> [--endpoint URL]   拉最新 K 线，打印当前评分、当日阈值与信号

依据：Hao, Chen, Qi (2026). Coverage-Constrained Selective Prediction for Short-Horizon
Cryptocurrency Event Contracts via Adaptive Quantile Thresholds. Algorithms 19(8):704.
doi:10.3390/a19080704

------------------------------------------------------------------------------------------
原始数据源（只需要这一个）
------------------------------------------------------------------------------------------
币安 U 本位永续合约 1 分钟 K 线：
  实时  GET https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1m&limit=1500
  历史  https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-YYYY-MM.zip
        （当月用 .../daily/klines/BTCUSDT/1m/BTCUSDT-1m-YYYY-MM-DD.zip）
返回数组的字段下标：
  [0] 开盘时间 ms -> ts        [1] 开 open    [2] 高 high    [3] 低 low    [4] 收 close
  [5] 成交量（币） volume       [8] 成交笔数 trades           [9] 主动买入成交量（币） taker_buy_volume
  （[6] 收盘时间、[7] 成交额、[10] 主动买入成交额、[11] 忽略 —— 均不使用）
只用已收盘的 K 线（开盘时间 + 60s <= 当前时间）。
不使用：多空比、持仓量、资金费率、逐笔成交、盘口深度、现货或其他品种数据。

需要的历史长度：特征最长滚动窗口 1440 根，但 EWM（RSI120、EMA480）从序列起点递推，
为了与训练端（从 2023-06-01 起递推）误差 < 1e-6，每次计算至少传入最近 12000 根连续 K 线。
"""
from __future__ import annotations

import csv
import json
import math
import os
import struct
import sys
import time
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

MINUTE_MS = 60_000
DAY_MS = 86_400_000
WARMUP = 1440                 # 第 1441 根（下标 1440）起才算就绪
GAP_GUARD = 60                # 最近 60 根内有补齐的缺口 K 线 -> 不出信号
REGIME_WINDOW = 10080         # 过滤列 f_regime 的 7 天基准窗口
RECOMMENDED_HISTORY = 12000   # 推荐每次传入的 K 线根数
EPS = 1e-12
NAN = float("nan")

RET_LAGS = (1, 3, 5, 10, 15, 30, 60, 120, 240)
RSI_WINDOWS = (14, 30, 60, 120)
RANGE_WINDOWS = (15, 60, 240, 1440)
EMA_WINDOWS = (10, 30, 120, 480)

# 模型输入顺序（与 LightGBM 模型的 feature_names 完全一致，共 49 个）
FEATURES = (
    [f"rz{k}" for k in RET_LAGS] + [f"rsi{w}" for w in RSI_WINDOWS]
    + [f"rp{w}" for w in RANGE_WINDOWS] + [f"ema{w}" for w in EMA_WINDOWS]
    + ["lsig60", "vr10_60", "vr60_1440", "body", "upw", "low_w", "hl", "bbp20", "bbw20",
       "er30", "er60", "lvol1", "lvol60",
       "imb1", "imb5", "imb15", "imb60", "flow15", "flow60", "ltr", "lsize", "div15",
       "tod_s", "tod_c", "dow_s", "dow_c", "moh_s", "moh_c"]
)

# 每个特征的公式（记号：c/o/h/l = 收开高低，v = 成交量，n = 笔数，tb = 主动买入量，
# lc = ln(c)，r1 = lc 的一阶差分，σw = r1 最近 w 根的样本标准差(ddof=1)，s60 = σ60（=0 视为缺失），
# mean/sum/max/min_w = 最近 w 根（含当前根）的滚动统计，不足 w 根为缺失）
FORMULAS = {
    **{f"rz{k}": f"(lc[t] - lc[t-{k}]) / (s60 * sqrt({k}))" for k in RET_LAGS},
    **{f"rsi{w}": f"(RSI_{w} - 50) / 50 = gain/(gain+loss)*2-1；gain/loss = (c[t]-c[t-1]) 的正/负部分的 "
                  f"EWM(alpha=1/{w}, adjust=False, 从第一个差分起递推, 至少 {w} 个差分)；gain+loss=0 为缺失"
       for w in RSI_WINDOWS},
    **{f"rp{w}": f"(c - min_{w}(l)) / (max_{w}(h) - min_{w}(l))；分母<=0 为缺失" for w in RANGE_WINDOWS},
    **{f"ema{w}": f"(c / EMA_{w}(c) - 1) / s60；EMA 为 EWM(alpha=2/({w}+1), adjust=False, 以首根收盘价为初值)"
       for w in EMA_WINDOWS},
    "lsig60": "ln(s60)",
    "vr10_60": "ln(σ10 / s60)",
    "vr60_1440": "ln(s60 / σ1440)",
    "body": "(c - o) / (h - l)；h<=l 时为 0",
    "upw": "(h - max(o, c)) / (h - l)；h<=l 时为 0",
    "low_w": "(min(o, c) - l) / (h - l)；h<=l 时为 0",
    "hl": "(h - l) / c / s60",
    "bbp20": "(c - mean_20(c)) / (2 * std_20(c))；std(ddof=1)<=0 为缺失",
    "bbw20": "ln(std_20(c) / c / s60)",
    "er30": "(lc[t] - lc[t-30]) / sum_30(|r1|)；分母<=0 为缺失",
    "er60": "(lc[t] - lc[t-60]) / sum_60(|r1|)；分母<=0 为缺失",
    "lvol1": "ln((v + 1e-12) / (mean_60(v) + 1e-12))",
    "lvol60": "ln((mean_60(v) + 1e-12) / (mean_1440(v) + 1e-12))",
    "imb1": "(2*tb - v) / v；v<=0 为缺失",
    "imb5": "sum_5(2*tb - v) / sum_5(v)；分母<=0 为缺失",
    "imb15": "sum_15(2*tb - v) / sum_15(v)；分母<=0 为缺失",
    "imb60": "sum_60(2*tb - v) / sum_60(v)；分母<=0 为缺失",
    "flow15": "sum_15(2*tb - v) / (15 * mean_1440(v) + 1e-12)",
    "flow60": "sum_60(2*tb - v) / (60 * mean_1440(v) + 1e-12)",
    "ltr": "ln((n + 1) / (mean_60(n) + 1))",
    "lsize": "ln(size / mean(size, 最近 1440 根中非缺失值, 至少 720 个))；size = v / n（n<=0 为缺失）",
    "div15": "imb15 - tanh(rz15)",
    "tod_s": "sin(2π * m / 1440)，m = (ts // 60000) % 1440（UTC 当日分钟）",
    "tod_c": "cos(2π * m / 1440)",
    "dow_s": "sin(2π * d / 7)，d = (ts // 86400000 + 4) % 7（0 = 周日，1 = 周一 … 6 = 周六；不是 Python 的 weekday()）",
    "dow_c": "cos(2π * d / 7)",
    "moh_s": "sin(2π * (m % 60) / 60)",
    "moh_c": "cos(2π * (m % 60) / 60)",
}

FILTER_FORMULAS = {
    "f_shock": "σ5 / s60（5 分钟 / 60 分钟波动比）",
    "f_regime": "s60 / std(r1, 最近 10080 根, 至少 1440 个)（60 分钟 / 7 天波动比）",
    "f_gap": "最近 60 根（含当前）是否有补齐的缺口 K 线",
}

MISSING_RULE = ("每个特征算完后：±inf -> 缺失；再转成 float32（与训练端 astype(float32) 一致）；"
                "缺失值用模型 medians（训练集中位数）填补后进入模型。就绪条件：序列下标 >= 1440 且当根成交量 > 0。")


# ---------------------------------------------------------------------------------------
# K 线与缺口处理
# ---------------------------------------------------------------------------------------
class Bar:
    __slots__ = ("ts", "open", "high", "low", "close", "volume", "trades", "taker_buy_volume",
                 "synthetic")

    def __init__(self, ts, open_, high, low, close, volume, trades, taker_buy_volume, synthetic=0):
        self.ts, self.open, self.high, self.low, self.close = int(ts), float(open_), float(high), \
            float(low), float(close)
        self.volume, self.trades = float(volume), float(trades)
        self.taker_buy_volume, self.synthetic = float(taker_buy_volume), int(synthetic)

    @classmethod
    def from_binance(cls, row) -> "Bar":
        """币安 K 线数组 -> Bar（现货归档的微秒时间戳也能处理）。"""
        ts = int(row[0])
        if ts > 10 ** 14:
            ts //= 1000
        return cls(ts, row[1], row[2], row[3], row[4], row[5], row[8], row[9])


def fill_gaps(bars: Sequence[Bar]) -> List[Bar]:
    """按时间排序去重（同一时间戳保留第一根），缺失的分钟补一根：开高低收 = 上一根收盘，
    量/笔数/主动买入量 = 0，synthetic = 1。"""
    seen, out = set(), []
    for b in sorted(bars, key=lambda x: x.ts):
        if b.ts in seen:
            continue
        seen.add(b.ts)
        if out:
            t = out[-1].ts + MINUTE_MS
            while t < b.ts:
                p = out[-1].close
                out.append(Bar(t, p, p, p, p, 0.0, 0.0, 0.0, 1))
                t += MINUTE_MS
        out.append(b)
    return out


# ---------------------------------------------------------------------------------------
# 特征
# ---------------------------------------------------------------------------------------
def _f32(x: float) -> float:
    """inf -> 缺失，再按 IEEE float32 舍入（训练端 astype(np.float32)）。"""
    if x != x or x in (math.inf, -math.inf):
        return NAN
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return NAN


def _log(x: float) -> float:
    if x != x:
        return NAN
    if x > 0:
        return math.log(x)
    return -math.inf if x == 0 else NAN


def _div(a: float, b: float) -> float:
    if a != a or b != b:
        return NAN
    if b == 0:
        if a == 0:
            return NAN
        return math.inf if a > 0 else -math.inf
    return a / b


def _std(vals: Sequence[float]) -> float:
    n = len(vals)
    if n < 2:
        return NAN
    m = sum(vals) / n
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    return math.sqrt(var) if var > 0 else 0.0


def feature_rows(bars: Sequence[Bar], start: Optional[int] = None, with_regime: bool = True):
    """对 fill_gaps 之后的连续序列，逐根产出 (下标, 特征列表[49], 附加信息)，只产出下标 >= start 的根。

    附加信息：ready（是否就绪）、f_gap、f_shock、f_regime、ts。EWM 从序列第 0 根起递推。
    with_regime=False 时不算 f_regime（它要对 10080 根求标准差，较慢；只有启用状态过滤才需要）。
    """
    n_bars = len(bars)
    start = n_bars - 1 if start is None else start
    o = [b.open for b in bars]
    h = [b.high for b in bars]
    l = [b.low for b in bars]
    c = [b.close for b in bars]
    v = [b.volume for b in bars]
    nt = [b.trades for b in bars]
    tb = [b.taker_buy_volume for b in bars]
    syn = [b.synthetic for b in bars]
    lc = [math.log(x) for x in c]
    r1 = [NAN] + [lc[j] - lc[j - 1] for j in range(1, n_bars)]
    absr = [abs(x) for x in r1]
    signed = [2 * tb[j] - v[j] for j in range(n_bars)]
    size = [v[j] / nt[j] if nt[j] > 0 else NAN for j in range(n_bars)]
    gain = {w: NAN for w in RSI_WINDOWS}
    loss = {w: NAN for w in RSI_WINDOWS}
    ema = {w: NAN for w in EMA_WINDOWS}

    def rstd(i: int, w: int) -> float:             # r1 最近 w 根样本标准差（r1[0] 缺失）
        return _std(r1[i - w + 1:i + 1]) if i - w + 1 >= 1 else NAN

    def rmean(x: List[float], i: int, w: int) -> float:
        return sum(x[i - w + 1:i + 1]) / w if i >= w - 1 else NAN

    def rsum(x: List[float], i: int, w: int) -> float:
        return sum(x[i - w + 1:i + 1]) if i >= w - 1 else NAN

    for i in range(n_bars):
        # EWM 状态（与 pandas ewm(adjust=False) 相同：y = (1-a)*y + a*x，首个有效值为初值）
        for w in EMA_WINDOWS:
            a = 2 / (w + 1)
            ema[w] = c[i] if i == 0 else (1 - a) * ema[w] + a * c[i]
        if i >= 1:
            d = c[i] - c[i - 1]
            g, s = max(d, 0.0), max(-d, 0.0)
            for w in RSI_WINDOWS:
                a = 1 / w
                if i == 1:
                    gain[w], loss[w] = g, s
                else:
                    gain[w] = (1 - a) * gain[w] + a * g
                    loss[w] = (1 - a) * loss[w] + a * s
        if i < start:
            continue

        sig = {w: rstd(i, w) for w in (5, 10, 60, 240, 1440)}
        s60 = sig[60] if sig[60] > 0 else NAN
        f: Dict[str, float] = {}
        for k in RET_LAGS:
            f[f"rz{k}"] = (lc[i] - lc[i - k]) / (s60 * math.sqrt(k)) if i >= k else NAN
        for w in RSI_WINDOWS:
            if i >= w:                               # 至少 w 个差分（min_periods=w）
                tot = gain[w] + loss[w]
                f[f"rsi{w}"] = gain[w] / tot * 2 - 1 if tot > 0 else NAN
            else:
                f[f"rsi{w}"] = NAN
        for w in RANGE_WINDOWS:
            if i >= w - 1:
                hh, ll = max(h[i - w + 1:i + 1]), min(l[i - w + 1:i + 1])
                f[f"rp{w}"] = (c[i] - ll) / (hh - ll) if hh > ll else NAN
            else:
                f[f"rp{w}"] = NAN
        for w in EMA_WINDOWS:
            f[f"ema{w}"] = (c[i] / ema[w] - 1) / s60
        f["lsig60"] = _log(s60)
        f["vr10_60"] = _log(_div(sig[10], s60))
        f["vr60_1440"] = _log(_div(s60, sig[1440]))
        rng = h[i] - l[i]
        if rng > 0:
            f["body"] = (c[i] - o[i]) / rng
            f["upw"] = (h[i] - max(o[i], c[i])) / rng
            f["low_w"] = (min(o[i], c[i]) - l[i]) / rng
        else:
            f["body"] = f["upw"] = f["low_w"] = 0.0
        f["hl"] = (h[i] - l[i]) / c[i] / s60
        if i >= 19:
            win = c[i - 19:i + 1]
            sma20, sd20 = sum(win) / 20, _std(win)
            f["bbp20"] = (c[i] - sma20) / (2 * sd20) if sd20 > 0 else NAN
            f["bbw20"] = _log(_div(_div(sd20, c[i]), s60))
        else:
            f["bbp20"] = f["bbw20"] = NAN
        for w in (30, 60):
            den = rsum(absr, i, w) if i - w + 1 >= 1 else NAN
            f[f"er{w}"] = (lc[i] - lc[i - w]) / den if den == den and den > 0 else NAN
        vm60, vm1440 = rmean(v, i, 60), rmean(v, i, 1440)
        f["lvol1"] = _log((v[i] + EPS) / (vm60 + EPS))
        f["lvol60"] = _log((vm60 + EPS) / (vm1440 + EPS))
        f["imb1"] = signed[i] / v[i] if v[i] > 0 else NAN
        for w in (5, 15, 60):
            den = rsum(v, i, w)
            f[f"imb{w}"] = rsum(signed, i, w) / den if den == den and den > 0 else NAN
        f["flow15"] = rsum(signed, i, 15) / (15 * vm1440 + EPS)
        f["flow60"] = rsum(signed, i, 60) / (60 * vm1440 + EPS)
        f["ltr"] = _log((nt[i] + 1) / (rmean(nt, i, 60) + 1))
        win = [x for x in size[max(0, i - 1439):i + 1] if x == x]
        f["lsize"] = _log(size[i] / (sum(win) / len(win))) if len(win) >= 720 else NAN
        f["div15"] = f["imb15"] - math.tanh(f["rz15"])
        ts = bars[i].ts
        minute = (ts // MINUTE_MS) % 1440
        dow = (ts // DAY_MS + 4) % 7
        f["tod_s"], f["tod_c"] = math.sin(2 * math.pi * minute / 1440), math.cos(2 * math.pi * minute / 1440)
        f["dow_s"], f["dow_c"] = math.sin(2 * math.pi * dow / 7), math.cos(2 * math.pi * dow / 7)
        f["moh_s"] = math.sin(2 * math.pi * (minute % 60) / 60)
        f["moh_c"] = math.cos(2 * math.pi * (minute % 60) / 60)

        reg = [x for x in r1[max(0, i - REGIME_WINDOW + 1):i + 1] if x == x] if with_regime else []
        extra = {
            "ts": ts,
            "ready": i >= WARMUP and v[i] > 0,
            "f_gap": int(max(syn[max(0, i - GAP_GUARD + 1):i + 1])),
            "f_shock": _f32(_div(sig[5], s60)),
            "f_regime": _f32(_div(s60, _std(reg))) if with_regime and len(reg) >= WARMUP else NAN,
        }
        yield i, [_f32(f[name]) for name in FEATURES], extra


def features_last(bars: Sequence[Bar], with_regime: bool = True) -> Tuple[List[float], dict]:
    """bars 为 fill_gaps 之后的连续序列（推荐 >= 12000 根），返回最后一根的特征与附加信息。"""
    for _, feats, extra in feature_rows(bars, with_regime=with_regime):
        return feats, extra
    raise ValueError("没有 K 线")


# ---------------------------------------------------------------------------------------
# LightGBM 文本模型
# ---------------------------------------------------------------------------------------
class _Tree:
    __slots__ = ("const", "feat", "thr", "dtype", "left", "right", "leaf")

    def predict(self, x: Sequence[float]) -> float:
        if self.const is not None:
            return self.const
        node = 0
        while node >= 0:
            fval = x[self.feat[node]]
            dt = self.dtype[node]
            missing = (dt >> 2) & 3                   # 0 None / 1 Zero / 2 NaN
            if fval != fval and missing != 2:
                fval = 0.0
            if (missing == 1 and abs(fval) <= 1e-35) or (missing == 2 and fval != fval):
                node = self.left[node] if dt & 2 else self.right[node]
            elif fval <= self.thr[node]:
                node = self.left[node]
            else:
                node = self.right[node]
        return self.leaf[~node]


class LightGBMText:
    """解析 booster.save_model() 的文本文件，predict_raw / predict_proba 与 lightgbm 一致。"""

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        self.feature_names: List[str] = []
        self.sigmoid = 1.0
        self.trees: List[_Tree] = []
        block: Optional[dict] = None
        for line in lines + ["Tree=END"]:
            if line.startswith("Tree=") or line.startswith("end of trees"):
                if block is not None:
                    self.trees.append(self._tree(block))
                block = {} if line.startswith("Tree=") and line != "Tree=END" else None
                if line.startswith("end of trees"):
                    break
                continue
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            if block is not None:
                block[key] = val
            elif key == "feature_names":
                self.feature_names = val.split()
            elif key == "objective":
                for part in val.split():
                    if part.startswith("sigmoid:"):
                        self.sigmoid = float(part.split(":")[1])
                if not val.startswith("binary"):
                    raise ValueError(f"只支持 binary 目标，模型是 {val}")

    @staticmethod
    def _tree(b: dict) -> _Tree:
        t = _Tree()
        if int(b["num_leaves"]) == 1:
            t.const = float(b["leaf_value"])
            return t
        if int(b.get("num_cat", "0")) != 0:
            raise ValueError("不支持类别特征切分")
        t.const = None
        t.feat = [int(x) for x in b["split_feature"].split()]
        t.thr = [float(x) for x in b["threshold"].split()]
        t.dtype = [int(x) for x in b["decision_type"].split()]
        t.left = [int(x) for x in b["left_child"].split()]
        t.right = [int(x) for x in b["right_child"].split()]
        t.leaf = [float(x) for x in b["leaf_value"].split()]
        return t

    def predict_raw(self, x: Sequence[float]) -> float:
        return sum(t.predict(x) for t in self.trees)

    def predict_proba(self, x: Sequence[float]) -> float:
        return 1.0 / (1.0 + math.exp(-self.sigmoid * self.predict_raw(x)))


class AqtModel:
    """一个子模型（币种 + 周期）：5 个种子的 LightGBM 概率平均。

    model_dir 下需要 model-{seed}.txt 与 model_meta.json（特征顺序、中位数、种子、阈值规则）。
    """

    def __init__(self, model_dir: str):
        with open(os.path.join(model_dir, "model_meta.json"), encoding="utf-8") as fh:
            self.meta = json.load(fh)
        if self.meta["features"] != FEATURES:
            raise ValueError("模型特征顺序与本文件 FEATURES 不一致")
        self.medians = [float(x) for x in self.meta["medians"]]
        self.boosters = [LightGBMText(os.path.join(model_dir, f"model-{s}.txt"))
                         for s in self.meta["seeds"]]
        for b in self.boosters:
            if b.feature_names and b.feature_names != FEATURES:
                raise ValueError("model-*.txt 的 feature_names 与 FEATURES 不一致")
        self.symbol, self.horizon = self.meta["symbol"], int(self.meta["horizon_min"])
        rule = self.meta["trigger"]
        self.lookback_days = int(rule["lookback_days"])
        self.alpha = float(rule["alpha_each_tail"])
        self.q_upper = float(rule.get("q_upper", 1 - self.alpha))
        self.min_days, self.n_min = int(rule["min_history_days"]), int(rule["min_window_scores"])
        self.filters = self.meta.get("filters", {}).get("rules", {})

    def new_book(self) -> "ScoreBook":
        return ScoreBook(self.lookback_days, self.alpha, self.min_days, self.n_min, self.q_upper)

    def impute(self, feats: Sequence[float]) -> List[float]:
        return [m if x != x else x for x, m in zip(feats, self.medians)]

    def score(self, feats: Sequence[float]) -> Tuple[float, List[float]]:
        """返回 (平均上涨概率, 各种子原始分 raw)。"""
        x = self.impute(feats)
        raws = [b.predict_raw(x) for b in self.boosters]
        probs = [1.0 / (1.0 + math.exp(-b.sigmoid * r)) for b, r in zip(self.boosters, raws)]
        return sum(probs) / len(probs), raws


# ---------------------------------------------------------------------------------------
# 滚动分位数阈值与开单规则
# ---------------------------------------------------------------------------------------
def quantile_linear(sorted_vals: Sequence[float], p: float) -> float:
    """与 numpy.quantile(method='linear') 相同。"""
    n = len(sorted_vals)
    pos = (n - 1) * p
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


class ScoreBook:
    """保存分钟级历史评分（只存就绪 K 线的评分），按 UTC 日计算当天阈值。"""

    def __init__(self, lookback_days: int, alpha_each_tail: float, min_days: int = 10,
                 n_min: int = 1000, q_upper: Optional[float] = None):
        self.lookback_days, self.alpha = lookback_days, alpha_each_tail
        self.q_upper = 1 - alpha_each_tail if q_upper is None else q_upper
        self.min_days, self.n_min = min_days, n_min
        self.scores: Dict[int, float] = {}
        self._cache: Dict[int, Tuple[float, float]] = {}

    def load_csv(self, path: str) -> None:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                self.scores[int(row["timestamp_ms"])] = float(row["score"])

    def add(self, ts: int, score: float) -> None:
        self.scores.setdefault(int(ts), float(score))

    def last_ts(self) -> Optional[int]:
        return max(self.scores) if self.scores else None

    def save_csv(self, path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_ms", "score"])
            for t in sorted(self.scores):
                w.writerow([t, repr(self.scores[t])])

    def prune(self, keep_days: int = 40) -> None:
        """只保留最近 keep_days 天的评分（窗口最多用 28 天）。"""
        if self.scores:
            cut = (max(self.scores) // DAY_MS - keep_days) * DAY_MS
            self.scores = {t: v for t, v in self.scores.items() if t >= cut}
            self._cache.clear()

    def thresholds(self, day: int) -> Tuple[float, float]:
        """第 day 个 UTC 日（ts // 86400000）的 (下阈值, 上阈值)。历史不足或退化时为 (-inf, +inf)。"""
        if day in self._cache:
            return self._cache[day]
        lo_day = day - self.lookback_days
        win = [s for t, s in self.scores.items() if lo_day <= t // DAY_MS < day]
        days = {t // DAY_MS for t in self.scores if lo_day <= t // DAY_MS < day}
        if len(days) < self.min_days:
            return -math.inf, math.inf               # 历史不足：不缓存，等数据补齐
        if len(win) < self.n_min:
            res = (-math.inf, math.inf)
        else:
            win.sort()
            lo, hi = quantile_linear(win, self.alpha), quantile_linear(win, self.q_upper)
            res = (lo, hi) if lo < hi else (-math.inf, math.inf)
        if day < max(t // DAY_MS for t in self.scores) + 1:
            self._cache[day] = res                   # 只缓存窗口已完整的日子
        return res


def decide(score: float, extra: dict, book: ScoreBook, filters: Optional[dict] = None) -> Optional[str]:
    """返回 'LONG' / 'SHORT' / None。filters 为 summary.json 里的状态过滤规则（推荐不启用）。"""
    if not extra["ready"] or extra["f_gap"]:
        return None
    lo, hi = book.thresholds(extra["ts"] // DAY_MS)
    side = "LONG" if score >= hi else ("SHORT" if score <= lo else None)
    if side is None or not filters:
        return side
    for col, spec in filters.items():
        val = extra.get(col, NAN)
        tier = 1 if val != val else int(val > spec["edges"][0]) + int(val > spec["edges"][1])
        if not spec["allowed"][tier]:
            return None
    return side


# ---------------------------------------------------------------------------------------
# 实盘封装
# ---------------------------------------------------------------------------------------
class Runner:
    """一个子模型（币种 + 周期）的实盘封装。

    用法：每根 1 分钟 K 线收盘后，把最近 >= 12000 根已收盘 K 线（Bar 列表，允许有缺口）传给 on_bars()。
    它会给评分簿里还没有的新 K 线逐根打分入库（只入就绪 K 线），再按当天阈值判断最后一根是否开单。
    并发规则（论文 Algorithm 3）：同时最多 capacity 单；每根 K 线最多 1 单；满仓时信号直接丢弃。
    入场价 = 信号 K 线的下一根开盘价，结算价 = 入场后第 horizon 分钟的开盘价，平价算输。
    """

    def __init__(self, model_dir: str, seed_csv: Optional[str] = None, capacity: int = 5,
                 use_filters: bool = False):
        self.model = AqtModel(model_dir)
        self.book = self.model.new_book()
        seed = seed_csv or os.path.join(model_dir, "score_seed.csv")
        if os.path.exists(seed):
            self.book.load_csv(seed)
        self.capacity = capacity
        self.use_filters = use_filters
        self.open_until: List[int] = []          # 在持订单的结算时间（ms）

    def score_new(self, bars: Sequence[Bar]) -> List[Tuple[int, float, dict]]:
        """给新 K 线打分并入库，返回 [(ts, score, extra)]（只含就绪 K 线）。"""
        bars = fill_gaps(bars)
        last = self.book.last_ts()
        start = 0 if last is None else next((i for i, b in enumerate(bars) if b.ts > last), len(bars))
        out = []
        if start >= len(bars):
            return out
        for _, feats, extra in feature_rows(bars, start=max(start, WARMUP), with_regime=self.use_filters):
            if not extra["ready"]:
                continue
            score, _ = self.model.score(feats)
            self.book.add(extra["ts"], score)
            out.append((extra["ts"], score, extra))
        return out

    def on_bars(self, bars: Sequence[Bar]) -> Optional[dict]:
        rows = self.score_new(bars)
        if not rows:
            return None
        ts, score, extra = rows[-1]
        lo, hi = self.book.thresholds(ts // DAY_MS)
        side = decide(score, extra, self.book, self.model.filters if self.use_filters else None)
        out = {"ts": ts, "score": score, "lo": lo, "hi": hi, "side": side, "f_gap": extra["f_gap"],
               "new_scores": len(rows)}
        if side:
            entry = ts + MINUTE_MS
            self.open_until = [t for t in self.open_until if t > entry]
            if len(self.open_until) >= self.capacity:
                out["side"], out["dropped"] = None, "capacity"
            else:
                out["entry_ts"], out["settle_ts"] = entry, entry + self.model.horizon * MINUTE_MS
                self.open_until.append(out["settle_ts"])
        return out


# ---------------------------------------------------------------------------------------
# 拉取 K 线（urllib，标准库）
# ---------------------------------------------------------------------------------------
FAPI_KLINES = "https://fapi.binance.com/fapi/v1/klines"


def fetch_klines(symbol: str, start_ms: int, endpoint: str = FAPI_KLINES,
                 end_ms: Optional[int] = None) -> List[Bar]:
    """从 start_ms 起拉 1 分钟 K 线到现在，只返回已收盘的。endpoint 默认币安 U 本位永续。"""
    now = int(time.time() * 1000)
    end_ms = now if end_ms is None else min(end_ms, now)
    out: List[Bar] = []
    t = start_ms
    while t < end_ms:
        url = f"{endpoint}?symbol={symbol}&interval=1m&startTime={t}&limit=1500"
        req = urllib.request.Request(url, headers={"User-Agent": "aqt-infer"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            rows = json.loads(resp.read().decode())
        if not rows:
            break
        for r in rows:
            b = Bar.from_binance(r)
            if b.ts + MINUTE_MS <= now and b.ts < end_ms:
                out.append(b)
        nxt = Bar.from_binance(rows[-1]).ts + MINUTE_MS
        if nxt <= t:
            break
        t = nxt                                  # 每页条数上限因接口而异（fapi 1500 / 现货 1000），翻到当前为止
    return out


def backfill(model_dir: str, endpoint: str = FAPI_KLINES, seed_csv: Optional[str] = None
             ) -> Tuple[Runner, List[Tuple[int, float, dict]]]:
    """把评分种子从最后一条补到当前分钟（新评分写回种子 CSV），返回 (准备好的 Runner, 新评分)。"""
    seed = seed_csv or os.path.join(model_dir, "score_seed.csv")
    run = Runner(model_dir, seed)
    last = run.book.last_ts()
    if last is None:
        raise ValueError("种子 CSV 为空：至少需要先有 min_history_days 天的评分")
    bars = fetch_klines(run.model.symbol, last - RECOMMENDED_HISTORY * MINUTE_MS, endpoint)
    rows = run.score_new(bars)
    run.book.prune()
    run.book.save_csv(seed)
    print(f"{run.model.symbol} {run.model.horizon}m: 拉取 {len(bars)} 根 K 线，新增 {len(rows)} 个评分，"
          f"种子现截至 {time.strftime('%Y-%m-%d %H:%M', time.gmtime(run.book.last_ts() / 1000))} UTC")
    return run, rows


# ---------------------------------------------------------------------------------------
# 一致性校验：python aqt_infer.py verify <打包目录>
# ---------------------------------------------------------------------------------------
def load_bars_csv(path: str) -> List[Bar]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [Bar(r["ts"], r["open"], r["high"], r["low"], r["close"], r["volume"], r["trades"],
                    r["taker_buy_volume"]) for r in csv.DictReader(fh)]


def verify(bundle: str, tol: float = 1e-6) -> bool:
    """逐个样本：从原始切片重算特征和概率，与训练端（pandas + lightgbm）输出比较；再校验阈值。"""
    with open(os.path.join(bundle, "verify_sample.json"), encoding="utf-8") as fh:
        sample = json.load(fh)
    ok = True
    bars_cache: Dict[str, List[Bar]] = {}
    models: Dict[str, AqtModel] = {}
    print("== 特征与概率 ==")
    for item in sample["samples"]:
        path = os.path.join(bundle, item["raw_slice"])
        if path not in bars_cache:
            bars_cache[path] = fill_gaps(load_bars_csv(path))
        bars = bars_cache[path]
        if item["model_dir"] not in models:
            models[item["model_dir"]] = AqtModel(os.path.join(bundle, item["model_dir"]))
        model = models[item["model_dir"]]
        idx = next(i for i, b in enumerate(bars) if b.ts == item["timestamp_ms"])
        feats, extra = features_last(bars[:idx + 1], with_regime=False)
        prob, raws = model.score(feats)
        nan_ok = all((a != a) == (b is None) for a, b in zip(feats, item["features"]))
        fd = max((abs(a - b) / max(1.0, abs(b)) for a, b in zip(feats, item["features"])
                  if b is not None and a == a), default=0.0)
        pd_ = abs(prob - item["probability"])
        good = nan_ok and fd <= tol and pd_ <= tol
        ok &= good
        print(f"{item['model_dir']:<12} {item['utc_time']}  特征最大相对差 {fd:.1e}  缺失一致 {nan_ok}  "
              f"概率 {prob:.12f} vs {item['probability']:.12f}  差 {pd_:.1e}  {'OK' if good else 'FAIL'}")
    print("== 每日阈值（score_seed.csv -> 当日上下阈值） ==")
    books: Dict[str, ScoreBook] = {}
    for item in sample.get("thresholds", []):
        d = item["model_dir"]
        if d not in books:
            books[d] = models.get(d) or AqtModel(os.path.join(bundle, d))
            books[d] = books[d].new_book()
            books[d].load_csv(os.path.join(bundle, d, "score_seed.csv"))
        lo, hi = books[d].thresholds(item["utc_day"])
        diff = max(abs(lo - item["lo"]), abs(hi - item["hi"]))
        good = diff <= 1e-12
        ok &= good
        print(f"{d:<12} {item['date']}  下 {lo:.10f}  上 {hi:.10f}  差 {diff:.1e}  {'OK' if good else 'FAIL'}")
    print("全部通过" if ok else "存在超差")
    return ok


def _main(argv: List[str]) -> int:
    if len(argv) >= 2 and argv[0] == "verify":
        return 0 if verify(argv[1]) else 1
    if len(argv) >= 2 and argv[0] in ("backfill", "signal"):
        endpoint = argv[argv.index("--endpoint") + 1] if "--endpoint" in argv else FAPI_KLINES
        run, rows = backfill(argv[1], endpoint)
        if argv[0] == "signal" and rows:
            ts, score, extra = rows[-1]
            lo, hi = run.book.thresholds(ts // DAY_MS)
            side = decide(score, extra, run.book)
            print(f"最后收盘 K 线 {time.strftime('%Y-%m-%d %H:%M', time.gmtime(extra['ts'] / 1000))} UTC  "
                  f"评分 {score:.6f}  当日阈值 [{lo:.6f}, {hi:.6f}]  信号 {side or '无'}")
        return 0
    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
