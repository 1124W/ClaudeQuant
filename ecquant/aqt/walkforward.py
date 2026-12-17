"""AQT 滚动重训（walk-forward）回测：检验「定期用最新数据重训」能否维持样本外优势。

对每个测试段 [T_k, T_k + step)：
  1. 用截至 T_k - val 的数据训练模型 A，在验证段 [T_k - val, T_k) 上用 A 的样本外评分选 ℓ/q（Algorithm 2）、
     标定状态过滤器；
  2. 用截至 T_k 的全部数据重训模型 B，只在测试段上评估（阈值窗口用 B 的评分，与实盘重训后的行为一致）。
训练窗口从数据开头起不断扩展。切点都落在 step 的整数倍上时，模型 A 就是更早某段的模型 B，
按训练截止日缓存，每个截止日只训练一次。论文的滚动验证是季度重训、每季度全量重新选参，这里默认相同。
"""
from __future__ import annotations

import time
from datetime import date, datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..models import MINUTE_MS
from .policy import (DAY_MS, SimResult, daily_thresholds, emit, filter_mask, select, simulate)
from .train import build_panel, calibrate_filters, fit, metrics, score_panel


def add_months(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    return date(d.year + y, m + 1, 1)


def _ms(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000)


def run(candles, symbol: str, horizon: int, first_test: str, step_months: int = 3,
        val_months: int = 6, payout: float = 0.8, capacity: int = 5,
        band: Tuple[float, float] = (10.0, 12.0), kind: str = "lgbm",
        pool: Optional[Sequence] = None, threads: int = 0, filter_margin: float = 0.0,
        log=print) -> dict:
    log(f"[{symbol} {horizon}m] 滚动重训：构建特征 ...")
    main = build_panel(candles, symbol, horizon)
    others = [build_panel(c, s, horizon) for s, c in (pool or [])]
    up, down = main.lab["up"].to_numpy(), main.lab["down"].to_numpy()
    label_ok = main.lab["valid"].to_numpy()
    data_end = int(main.ts[-1]) + MINUTE_MS
    cache: Dict[int, np.ndarray] = {}

    def scores_through(end_ms: int) -> np.ndarray:
        if end_ms not in cache:
            t0 = time.time()
            log(f"  训练截至 {datetime.fromtimestamp(end_ms / 1000, tz=timezone.utc):%Y-%m-%d} 的模型 ...")
            cache[end_ms] = score_panel(fit([main] + others, end_ms, horizon, kind, threads,
                                            log=lambda *_: None), main)
            log(f"    完成，{time.time() - t0:.0f}s")
        return cache[end_ms]

    def evaluate(scores, valid, policy, lo, hi, filters) -> SimResult:
        th = daily_thresholds(main.ts, scores, valid, policy.lookback_days, [policy.q],
                              policy.min_days, policy.n_min)[policy.q]
        sig = emit(main.ts, scores, valid, th)
        sig[~filter_mask(main.filt, main.gap, filters)] = 0
        return simulate(sig, up, down, label_ok, horizon, capacity, lo, hi)

    folds: List[dict] = []
    raw_parts: List[SimResult] = []
    filt_parts: List[SimResult] = []
    T = date.fromisoformat(first_test)
    while _ms(T) < data_end:
        t_ms, nxt = _ms(T), add_months(T, step_months)
        end_ms = min(_ms(nxt), data_end)
        v_ms = _ms(add_months(T, -val_months))
        s1 = scores_through(v_ms)
        oos = main.ready & (main.ts >= v_ms)
        eval_lo = int(np.searchsorted(main.ts, v_ms + 28 * DAY_MS))
        val_end = int(np.searchsorted(main.ts, t_ms - (1 + horizon) * MINUTE_MS))
        policy, _ = select(main.ts, s1, oos, up, down, label_ok, horizon, capacity, band,
                           eval_lo, val_end, allow=main.gap == 0)
        fold = {"test_start": T.isoformat(), "test_end": datetime.fromtimestamp(
                    end_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d"),
                "train_end": T.isoformat(), "val_start": add_months(T, -val_months).isoformat()}
        if policy is None:
            log(f"  {T}: 验证段没有满足覆盖率的阈值组合，本段不部署")
            fold.update({"deployed": False})
            folds.append(fold)
            T = nxt
            continue
        r_val = evaluate(s1, oos, policy, eval_lo, val_end, {})
        policy.filters = calibrate_filters(main, r_val, eval_lo, val_end, payout,
                                           margin=filter_margin)
        s2 = scores_through(t_ms)
        lo = int(np.searchsorted(main.ts, t_ms))
        hi = int(np.searchsorted(main.ts, end_ms))
        days = (end_ms - t_ms) / DAY_MS
        r_raw = evaluate(s2, main.ready, policy, lo, hi, {})
        r_raw.days = days
        r_f = evaluate(s2, main.ready, policy, lo, hi, policy.filters)
        r_f.days = days
        raw_parts.append(r_raw)
        filt_parts.append(r_f)
        disabled = {c: [i for i, ok in enumerate(spec["allowed"]) if not ok]
                    for c, spec in policy.filters.items()}
        fold.update({"deployed": True, "policy": policy.to_dict(),
                     "disabled": {c: v for c, v in disabled.items() if v},
                     "val": metrics(r_val, main, payout),
                     "raw": metrics(r_raw, main, payout), "test": metrics(r_f, main, payout)})
        t = fold["test"]
        log(f"  测试 {T} ~ {fold['test_end']}: ℓ={policy.lookback_days} 1-q={1 - policy.q:.5f} "
            f"{t['trades']} 单 {t['per_day']}/天 胜率 {t['win_rate']:.2%} 累计 {t['pnl_units']:+.1f}")
        folds.append(fold)
        T = nxt

    def pooled(parts: List[SimResult]) -> Optional[dict]:
        if not parts:
            return None
        r = SimResult(np.concatenate([p.idx for p in parts]), np.concatenate([p.side for p in parts]),
                      np.concatenate([p.win for p in parts]), sum(p.days for p in parts))
        return metrics(r, main, payout)

    return {"symbol": symbol, "horizon": horizon, "first_test": first_test,
            "step_months": step_months, "val_months": val_months, "payout": payout,
            "capacity": capacity, "band": list(band), "pooled_with": [s for s, _ in (pool or [])],
            "folds": folds, "pooled_raw": pooled(raw_parts), "pooled": pooled(filt_parts)}


def beats_breakeven(e: dict, be: float) -> bool:
    """胜率是否严格高于盈亏平衡。用原始胜单数比较：metrics 里的 win_rate 已四舍五入到 4 位，
    正好持平的段（如 425/765 = 5/9）会被误判为「高于」。"""
    if "long" in e and "short" in e and e.get("trades"):
        return (e["long"][0] + e["short"][0]) / e["trades"] > be
    return e["win_rate"] > be


def report(w: dict) -> str:
    be = 1 / (1 + w["payout"])
    names = {"f_regime": "波动", "f_shock": "冲击"}
    lines = [f"## {w['symbol']} {w['horizon']} 分钟",
             "",
             f"每 {w['step_months']} 个月重训一次（扩展窗口），用之前 {w['val_months']} 个月选参与标定过滤器；"
             f"合并训练 {', '.join(w['pooled_with']) or '无'}。",
             "",
             "| 测试段 | ℓ | 1-q | 禁用档位 | 单数 | 单/天 | 胜率 | Wilson 95% | 累计(单位) | 无过滤胜率 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for f in w["folds"]:
        period = f"{f['test_start']} ~ {f['test_end']}"
        if not f["deployed"]:
            lines.append(f"| {period} | - | - | - | 不部署 | | | | | |")
            continue
        p, t, r = f["policy"], f["test"], f["raw"]
        dis = "，".join(f"{names.get(c, c)}{'/'.join('低中高'[i] for i in v)}"
                       for c, v in f["disabled"].items()) or "无"
        lines.append(f"| {period} | {p['lookback_days']} | {1 - p['q']:.4f} | {dis} | {t['trades']} | "
                     f"{t['per_day']} | {t['win_rate']:.2%} | [{t['wilson_lo']:.1%}, {t['wilson_hi']:.1%}] | "
                     f"{t['pnl_units']:+.1f} | {r['win_rate']:.2%} |")
    for key, name in (("pooled", "合计（过滤）"), ("pooled_raw", "合计（无过滤）")):
        t = w[key]
        if t:
            lines.append(f"| **{name}** | | | | {t['trades']} | {t['per_day']} | **{t['win_rate']:.2%}** | "
                         f"[{t['wilson_lo']:.1%}, {t['wilson_hi']:.1%}] | {t['pnl_units']:+.1f} | |")
    t = w["pooled"]
    if t:
        above = sum(1 for f in w["folds"] if f["deployed"] and beats_breakeven(f["test"], be))
        dep = sum(1 for f in w["folds"] if f["deployed"])
        lines += ["", f"{above}/{dep} 个测试段胜率高于盈亏平衡 {be:.2%}；合计单侧 p = {t['p_value']:.3g}，"
                      f"最大回撤 {t['max_dd_units']:.1f} 单位，最长连亏 {t['max_losing_streak']} 单。"]
    return "\n".join(lines)
