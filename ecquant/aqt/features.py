"""AQT 特征：只用 1 分钟 K 线（含主动买入量、笔数）就能算的三组特征。

对应论文 Table 2 的 A（价格行为）、B（K 线订单流）、F（时间）三块。论文 TreeSHAP 归因里，
这三块加上跨品种特征占执行交易归因的约 90%；深度、持仓量、逐笔成交几块需要额外数据源，这里不做。

全部因果：第 t 行只用到第 t 根（含）之前已收盘的 K 线。批量回测与实盘逐根调用用同一个函数，
实盘取最近 LIVE_WINDOW 根算最后几行，结果与整段批量计算一致（EWM 的起点影响已衰减到浮点误差以下）。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ..models import MINUTE_MS, Candle

WARMUP = 1440            # 最长滚动窗口：第 1441 根起特征完整
REGIME_WINDOW = 10080    # 波动状态过滤用 7 天基准
LIVE_WINDOW = 12000      # 实盘每次计算用的尾部 K 线数（>= REGIME_WINDOW + 余量）
GAP_GUARD = 60           # 最近这么多根里有补齐的缺口 K 线就不出信号

RET_LAGS = (1, 3, 5, 10, 15, 30, 60, 120, 240)
RSI_WINDOWS = (14, 30, 60, 120)
RANGE_WINDOWS = (15, 60, 240, 1440)
EMA_WINDOWS = (10, 30, 120, 480)


def candles_to_frame(candles: Sequence[Candle]) -> pd.DataFrame:
    df = pd.DataFrame({
        "ts": np.fromiter((c.ts for c in candles), np.int64, len(candles)),
        "open": np.fromiter((c.open for c in candles), float, len(candles)),
        "high": np.fromiter((c.high for c in candles), float, len(candles)),
        "low": np.fromiter((c.low for c in candles), float, len(candles)),
        "close": np.fromiter((c.close for c in candles), float, len(candles)),
        "volume": np.fromiter((c.volume for c in candles), float, len(candles)),
        "trades": np.fromiter((c.trades for c in candles), float, len(candles)),
        "taker_buy_volume": np.fromiter((c.taker_buy_volume for c in candles), float, len(candles)),
    })
    return df


def fill_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """补齐缺失的分钟：价格沿用上一根收盘、成交量为 0，并标记 synthetic=1。"""
    df = df.drop_duplicates("ts").sort_values("ts")
    if df.empty:
        return df.assign(synthetic=np.zeros(0, np.int8))
    grid = np.arange(df["ts"].iat[0], df["ts"].iat[-1] + MINUTE_MS, MINUTE_MS, dtype=np.int64)
    if len(grid) == len(df):
        return df.reset_index(drop=True).assign(synthetic=np.zeros(len(df), np.int8))
    out = df.set_index("ts").reindex(grid)
    synthetic = out["close"].isna().to_numpy()
    out["close"] = out["close"].ffill()
    for col in ("open", "high", "low"):
        out[col] = out[col].fillna(out["close"])
    for col in ("volume", "trades", "taker_buy_volume"):
        out[col] = out[col].fillna(0.0)
    out = out.rename_axis("ts").reset_index()
    out["synthetic"] = synthetic.astype(np.int8)
    return out


def _rsi(diff: pd.Series, n: int) -> pd.Series:
    gain = diff.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-diff).clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    total = gain + loss
    return (gain / total.where(total > 0)) * 2 - 1          # 即 (RSI-50)/50


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: fill_gaps 之后的连续分钟数据。返回同长度的特征表（模型特征 + 过滤用列 + ready）。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        return _build(df)


def _build(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    v, n, tb = df["volume"], df["trades"], df["taker_buy_volume"]
    eps = 1e-12
    lc = np.log(c)
    r1 = lc.diff()
    sig = {w: r1.rolling(w).std() for w in (5, 10, 60, 240, 1440)}
    s60 = sig[60].where(sig[60] > 0)
    f = {}

    # ---- A 价格行为 ----
    for k in RET_LAGS:
        f[f"rz{k}"] = (lc - lc.shift(k)) / (s60 * np.sqrt(k))
    for w in RSI_WINDOWS:
        f[f"rsi{w}"] = _rsi(c.diff(), w)
    for w in RANGE_WINDOWS:
        hh, ll = h.rolling(w).max(), l.rolling(w).min()
        f[f"rp{w}"] = (c - ll) / (hh - ll).where(hh > ll)
    for w in EMA_WINDOWS:
        ema = c.ewm(span=w, adjust=False).mean()
        f[f"ema{w}"] = (c / ema - 1) / s60
    f["lsig60"] = np.log(s60)
    f["vr10_60"] = np.log(sig[10] / s60)
    f["vr60_1440"] = np.log(s60 / sig[1440])
    rng = (h - l).where(h > l)
    f["body"] = ((c - o) / rng).fillna(0.0)
    f["upw"] = ((h - np.maximum(o, c)) / rng).fillna(0.0)
    f["low_w"] = ((np.minimum(o, c) - l) / rng).fillna(0.0)
    f["hl"] = (h - l) / c / s60
    sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bbp20"] = (c - sma20) / (2 * sd20.where(sd20 > 0))
    f["bbw20"] = np.log(sd20 / c / s60)
    absr = r1.abs()
    for w in (30, 60):
        f[f"er{w}"] = (lc - lc.shift(w)) / absr.rolling(w).sum().where(lambda s: s > 0)
    vm60, vm1440 = v.rolling(60).mean(), v.rolling(1440).mean()
    f["lvol1"] = np.log((v + eps) / (vm60 + eps))
    f["lvol60"] = np.log((vm60 + eps) / (vm1440 + eps))

    # ---- B K 线订单流（主动买卖不平衡、笔数、笔均量）----
    signed = 2 * tb - v
    f["imb1"] = signed / v.where(v > 0)
    for w in (5, 15, 60):
        f[f"imb{w}"] = signed.rolling(w).sum() / v.rolling(w).sum().where(lambda s: s > 0)
    f["flow15"] = signed.rolling(15).sum() / (15 * vm1440 + eps)
    f["flow60"] = signed.rolling(60).sum() / (60 * vm1440 + eps)
    f["ltr"] = np.log((n + 1) / (n.rolling(60).mean() + 1))
    size = v / n.where(n > 0)
    f["lsize"] = np.log(size / size.rolling(1440, min_periods=720).mean())
    f["div15"] = f["imb15"] - np.tanh(f["rz15"])

    # ---- F 时间 ----
    minute = (df["ts"] // MINUTE_MS) % 1440
    dow = (df["ts"] // 86_400_000 + 4) % 7          # 1970-01-01 是周四
    f["tod_s"], f["tod_c"] = np.sin(2 * np.pi * minute / 1440), np.cos(2 * np.pi * minute / 1440)
    f["dow_s"], f["dow_c"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    f["moh_s"], f["moh_c"] = np.sin(2 * np.pi * (minute % 60) / 60), np.cos(2 * np.pi * (minute % 60) / 60)

    out = pd.DataFrame(f).replace([np.inf, -np.inf], np.nan).astype(np.float32)

    # ---- 过滤用列（不进模型）----
    out["f_shock"] = (sig[5] / s60).astype(np.float32)                  # 5 分钟 / 60 分钟波动
    out["f_regime"] = (s60 / r1.rolling(REGIME_WINDOW, min_periods=WARMUP).std()).astype(np.float32)
    syn = df["synthetic"] if "synthetic" in df else pd.Series(0, index=df.index)
    out["f_gap"] = syn.rolling(GAP_GUARD, min_periods=1).max().astype(np.int8)
    idx = np.arange(len(df))
    out["ready"] = (idx >= WARMUP) & (v.to_numpy() > 0)
    out.index = df.index
    return out


FEATURE_COLUMNS = None  # 由 feature_names() 计算后缓存


def feature_names() -> list:
    global FEATURE_COLUMNS
    if FEATURE_COLUMNS is None:
        demo = pd.DataFrame({
            "ts": np.arange(30, dtype=np.int64) * MINUTE_MS, "open": 1.0, "high": 1.0, "low": 1.0,
            "close": 1.0, "volume": 1.0, "trades": 1.0, "taker_buy_volume": 0.5, "synthetic": 0,
        })
        cols = build_features(demo).columns
        FEATURE_COLUMNS = [c for c in cols if not c.startswith("f_") and c != "ready"]
    return list(FEATURE_COLUMNS)


def labels(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """与回测撮合一致：第 t 根收盘出信号，下一根开盘价入场，入场后 horizon 分钟那根的开盘价结算。

    up=1 表示严格上涨；平局对多空都算输（down 也为 0）。
    """
    op = df["open"].to_numpy()
    syn = df["synthetic"].to_numpy() if "synthetic" in df else np.zeros(len(df), np.int8)
    n = len(df)
    entry = np.full(n, np.nan)
    exit_ = np.full(n, np.nan)
    entry[: n - 1] = op[1:]
    if n > horizon + 1:
        exit_[: n - 1 - horizon] = op[1 + horizon:]
    valid = ~np.isnan(exit_)
    # 入场或结算那根是补齐出来的，标签不可信
    syn_entry = np.zeros(n, bool)
    syn_entry[: n - 1] = syn[1:] > 0
    syn_exit = np.zeros(n, bool)
    if n > horizon + 1:
        syn_exit[: n - 1 - horizon] = syn[1 + horizon:] > 0
    valid &= ~syn_entry & ~syn_exit
    return pd.DataFrame({
        "entry": entry, "exit": exit_, "valid": valid,
        "up": (exit_ > entry).astype(np.int8), "down": (exit_ < entry).astype(np.int8),
    }, index=df.index)
