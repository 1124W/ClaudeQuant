"""把训练好的 AQT 模型导出成线上「纯标准库推理」用的打包目录与 zip。

目录结构：
  aqt_infer.py                  标准库推理代码（特征、LightGBM 文本模型、阈值、开单规则、校验）
  summary.json                  各子模型的切分、样本外表现、赔率、并发、开单规则
  verify_sample.json            一致性校验样本（原始切片 + 特征 + 概率 + 阈值）
  verify_raw/{SYM}_1m.csv       校验用的原始 1 分钟 K 线切片
  {SYM}_{H}m/model-{seed}.txt   LightGBM booster.save_model() 文本模型（5 个种子）
  {SYM}_{H}m/model_meta.json    特征顺序、缺失填补中位数、种子、阈值规则
  {SYM}_{H}m/score_seed.csv     最近 N 天分钟级评分（timestamp_ms, score）
  README.md

训练端「真值」用 pandas 特征（从 2023-06-01 全量递推）+ lightgbm 读取导出的文本模型计算。
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import zipfile
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..market import load_csv
from . import features as F
from . import train as T
from .model import ScoreModel
from .policy import daily_thresholds
from .strategy import default_model_path

MODELS = (("BTCUSDT", 10), ("ETHUSDT", 10), ("BTCUSDT", 30), ("ETHUSDT", 30))
DAY_MS = 86_400_000
MINUTE_MS = 60_000
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = {
    "title": "Coverage-Constrained Selective Prediction for Short-Horizon Cryptocurrency Event "
             "Contracts via Adaptive Quantile Thresholds",
    "authors": "Zehui Hao, Hang Chen, Rui Qi",
    "journal": "Algorithms 2026, 19(8), 704",
    "doi": "10.3390/a19080704",
    "url": "https://www.mdpi.com/1999-4893/19/8/704",
}


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def _date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def _num(x) -> Optional[float]:
    x = float(x)
    return None if math.isnan(x) else x


class _Truth:
    """训练端：pandas 特征 + lightgbm 文本模型。"""

    def __init__(self, candles):
        df = F.fill_gaps(F.candles_to_frame(candles))
        feats = F.build_features(df)
        self.ts = df["ts"].to_numpy()
        self.X = feats[F.feature_names()].to_numpy(np.float32)
        self.ready = feats["ready"].to_numpy()
        self.gap = feats["f_gap"].to_numpy()


def _load_boosters(model_dir: str, seeds: Sequence[int]):
    import lightgbm as lgb
    return [lgb.Booster(model_file=os.path.join(model_dir, f"model-{s}.txt")) for s in seeds]


def _prepare(X: np.ndarray, medians: Sequence[float]) -> np.ndarray:
    X = X.astype(np.float64, copy=True)
    bad = np.isnan(X)
    X[bad] = np.take(np.asarray(medians, np.float64), np.nonzero(bad)[1])
    return X


def _meta(spec: dict, sym: str, h: int) -> dict:
    pol, m = spec["policy"], spec["model"]
    q = float(pol["q"])
    return {
        "symbol": sym, "horizon_min": h,
        "features": m["features"], "medians": m["medians"], "seeds": m["seeds"],
        "imputation": "特征里的 NaN（含 ±inf 转成的 NaN）按位置替换为 medians[i]，再送入每个 booster",
        "ensemble": "5 个 booster 各自输出 P(上涨) = sigmoid(raw)，取算术平均作为 score",
        "lightgbm_params": m["params"], "num_trees": m["num_trees"],
        "trigger": {
            "type": "rolling_quantile_daily_utc",
            "lookback_days": int(pol["lookback_days"]),
            "alpha_each_tail": 1 - q,
            "q_upper": q,
            "min_history_days": int(pol["min_days"]),
            "min_window_scores": int(pol["n_min"]),
            "quantile_method": "linear（同 numpy.quantile 默认）",
            "rule": "UTC 日 D 的窗口 = D-lookback_days .. D-1 这些日子里所有就绪 K 线的评分；"
                    "lo = Quantile(alpha_each_tail)，hi = Quantile(q_upper)；"
                    "score >= hi 做多，score <= lo 做空。窗口里有评分的日子 < min_history_days、"
                    "评分数 < min_window_scores 或 lo >= hi 时当天不开单。最近 60 根内有补齐的缺口 K 线不开单。",
        },
        "filters": {
            "recommended": False,
            "note": "状态过滤（波动状态 f_regime / 冲击度 f_shock 三档）。滚动重训回测中没有稳定收益，推荐关闭；"
                    "这个模型的验证集上也没有禁用任何档位。",
            "rules": pol.get("filters", {}),
        },
    }


def _wf_summary(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        wf = json.load(fh)
    keys = ("trades", "per_day", "win_rate", "wilson_lo", "wilson_hi", "p_value", "pnl_units",
            "max_dd_units", "max_losing_streak")
    folds = []
    for f in wf["folds"]:
        r = f.get("raw") or {}
        folds.append({"test": [f["test_start"], f["test_end"]], "train_end": f["train_end"],
                      "lookback_days": f["policy"]["lookback_days"] if f.get("policy") else None,
                      "alpha_each_tail": round(1 - f["policy"]["q"], 6) if f.get("policy") else None,
                      **{k: r.get(k) for k in ("trades", "per_day", "win_rate", "pnl_units")}})
    return {"scheme": f"每 {wf['step_months']} 个月扩窗重训，最近 {wf['val_months']} 个月选 ℓ/q，"
                      "只测下一段（过滤器关闭）",
            "pooled": {k: wf["pooled_raw"][k] for k in keys}, "folds": folds}


def _stats(e: dict) -> dict:
    keys = ("trades", "days", "per_day", "win_rate", "wilson_lo", "wilson_hi", "p_value", "ev_per_unit",
            "breakeven_payout", "pnl_units", "max_dd_units", "max_losing_streak")
    out = {k: e[k] for k in keys}
    out["monthly"] = {m: {"win_rate": round(w / n, 4) if n else None, "trades": n}
                      for m, (w, n) in e["months"].items()}
    return out


def refit_boosters(boosters_dir: str, data_dir: str = "data", log=print) -> None:
    """按打包模型的数据、参数和种子重训，保存 booster.save_model() 文本，并核对与打包 JSON 模型一致。"""
    os.makedirs(boosters_dir, exist_ok=True)
    data = {}
    for sym, h in MODELS:
        spec = T.load(default_model_path(sym, h))
        for s in [sym] + list(spec["data"]["pooled"]):
            if s not in data:
                data[s] = load_csv(os.path.join(data_dir, f"{s}-1m.csv"))
        main = T.build_panel(data[sym], sym, h)
        others = [T.build_panel(data[s], s, h) for s in spec["data"]["pooled"]]
        m = T.fit([main] + others, T._ts(spec["data"]["test_start"]), h, "lgbm", log=log)
        idx = np.random.default_rng(0).choice(np.nonzero(main.ready)[0], 20000, replace=False)
        diff = float(np.max(np.abs(m.score(main.X[idx]) - ScoreModel(spec["model"]).score(main.X[idx]))))
        if diff > 1e-9 or m.spec["medians"] != spec["model"]["medians"]:
            raise RuntimeError(f"{sym} {h}m 重训结果与打包模型不一致（最大差 {diff}）")
        for seed, bst in zip(m.spec["seeds"], m.boosters):
            bst.save_model(os.path.join(boosters_dir, f"{sym}_{h}m-model-{seed}.txt"))
        log(f"{sym} {h}m 文本模型已保存，与打包模型最大差 {diff:.1e}")


def build(out_dir: str, boosters_dir: str, data_dir: str = "data", seed_days: int = 30,
          slice_bars: int = 13000, n_samples: int = 5, wf_dir: str = "data/walkforward",
          log=print) -> str:
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(os.path.join(out_dir, "verify_raw"))
    shutil.copy(os.path.join(HERE, "aqt_infer.py"), out_dir)

    truths: Dict[str, _Truth] = {}
    raw: Dict[str, list] = {}
    summary_models, samples, thr_samples = {}, [], []
    rng = np.random.default_rng(20261211)
    for sym, h in MODELS:
        spec = T.load(default_model_path(sym, h))
        name = f"{sym}_{h}m"
        mdir = os.path.join(out_dir, name)
        os.makedirs(mdir)
        seeds = spec["model"]["seeds"]
        for s in seeds:
            shutil.copy(os.path.join(boosters_dir, f"{name}-model-{s}.txt"), os.path.join(mdir, f"model-{s}.txt"))
        meta = _meta(spec, sym, h)
        with open(os.path.join(mdir, "model_meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=1)

        if sym not in truths:
            raw[sym] = load_csv(os.path.join(data_dir, f"{sym}-1m.csv"))
            truths[sym] = _Truth(raw[sym])
        tr = truths[sym]
        boosters = _load_boosters(mdir, seeds)
        for b in boosters:
            assert b.feature_name() == meta["features"], "文本模型特征顺序不一致"

        # 评分种子：最近 seed_days 个完整 UTC 日的全部就绪 K 线
        last_day = int(tr.ts[-1] // DAY_MS)
        if (tr.ts[-1] + MINUTE_MS) % DAY_MS != 0:
            last_day -= 1                                   # 最后一天不完整就不算
        lo_ms, hi_ms = (last_day - seed_days + 1) * DAY_MS, (last_day + 1) * DAY_MS
        sel = np.nonzero(tr.ready & (tr.ts >= lo_ms) & (tr.ts < hi_ms))[0]
        Xs = _prepare(tr.X[sel], meta["medians"])
        scores = np.mean([b.predict(Xs) for b in boosters], axis=0)
        alt = ScoreModel(spec["model"]).score(tr.X[sel])     # 与打包 JSON 模型对拍
        assert float(np.max(np.abs(scores - alt))) < 1e-12, "文本模型与 JSON 模型不一致"
        with open(os.path.join(mdir, "score_seed.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_ms", "score"])
            for t, s in zip(tr.ts[sel], scores):
                w.writerow([int(t), repr(float(s))])
        log(f"{name}: 种子 {len(sel)} 条（{_date(lo_ms)} ~ {_date(hi_ms - 1)}）")

        # 每日阈值（训练端 numpy）：种子覆盖的最后一天和下一天
        q = meta["trigger"]["q_upper"]
        th = daily_thresholds(tr.ts[sel], scores, np.ones(len(sel), bool), meta["trigger"]["lookback_days"],
                              [q], meta["trigger"]["min_history_days"], meta["trigger"]["min_window_scores"])[q]
        for D in (last_day, last_day + 1):
            lo, hi = th[D]
            thr_samples.append({"model_dir": name, "utc_day": D, "date": _date(D * DAY_MS), "lo": lo, "hi": hi})

        # 校验样本：切片末尾 1000 根里，优先取触发信号的点，再随机补足
        cand = np.nonzero(tr.ready & (tr.ts >= tr.ts[-1] - 999 * MINUTE_MS))[0]
        cs = np.mean([b.predict(_prepare(tr.X[cand], meta["medians"])) for b in boosters], axis=0)
        lo_d, hi_d = th[last_day]
        fired = [int(i) for i, s in zip(cand, cs) if (s >= hi_d or s <= lo_d) and tr.gap[i] == 0]
        pick = fired[:2]
        rest = [int(i) for i in cand if int(i) not in pick]
        pick += [int(i) for i in rng.choice(rest, n_samples - len(pick), replace=False)]
        for i in sorted(pick):
            x = _prepare(tr.X[i:i + 1], meta["medians"])
            raws = [float(b.predict(x, raw_score=True)[0]) for b in boosters]
            probs = [float(b.predict(x)[0]) for b in boosters]
            prob = float(np.mean(probs))
            day = int(tr.ts[i] // DAY_MS)
            lo_t, hi_t = th.get(day, (-math.inf, math.inf))
            side = "LONG" if prob >= hi_t else ("SHORT" if prob <= lo_t else None)
            samples.append({
                "model_dir": name, "symbol": sym, "horizon_min": h,
                "timestamp_ms": int(tr.ts[i]), "utc_time": _iso(int(tr.ts[i])),
                "raw_slice": f"verify_raw/{sym}_1m.csv",
                "raw_slice_rows": "切片第一行到 timestamp_ms 这一行（含），先 fill_gaps 再算特征",
                "features": [_num(v) for v in tr.X[i]],
                "raw_score_per_seed": dict(zip(map(str, seeds), raws)),
                "probability_per_seed": dict(zip(map(str, seeds), probs)),
                "probability": prob,
                "thresholds_that_day": [lo_t, hi_t], "decision": side,
            })

        summary_models[name] = {
            "symbol": sym, "horizon_min": h, "dir": name,
            "files": [f"model-{s}.txt" for s in seeds] + ["model_meta.json", "score_seed.csv"],
            "pooled_training_with": spec["data"]["pooled"],
            "split": {
                "data_first": spec["data"]["first"], "data_last": spec["data"]["last"],
                "train": [spec["data"]["first"], "2025-06-30"],
                "validation": [spec["data"]["val_start"], "2026-03-31"],
                "test": [spec["data"]["test_start"], spec["data"]["last"]],
                "final_model": "在 train+validation（2026-04-01 之前、且标签在此前结算的样本）上重训；"
                               "ℓ 与 q 在验证集上选定；测试集只评估一次",
            },
            "trigger": meta["trigger"],
            "target_trades_per_day": spec["band"],
            "out_of_sample_test": _stats(spec["eval"]["test_raw"]),
            "validation": _stats(spec["eval"]["val_raw"]),
            "walk_forward_2025_2026": _wf_summary(os.path.join(wf_dir, f"{sym.lower()}_{h}m.json")),
            "seed_scores": {"rows": int(len(sel)), "from": _date(lo_ms), "to": _date(hi_ms - 1)},
        }

    for sym, candles in raw.items():
        with open(os.path.join(out_dir, "verify_raw", f"{sym}_1m.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["ts", "open", "high", "low", "close", "volume", "trades", "taker_buy_volume"])
            for c in candles[-slice_bars:]:
                w.writerow([c.ts, repr(c.open), repr(c.high), repr(c.low), repr(c.close), repr(c.volume),
                            int(c.trades), repr(c.taker_buy_volume)])

    with open(os.path.join(out_dir, "verify_sample.json"), "w", encoding="utf-8") as fh:
        json.dump({"tolerance": 1e-6, "feature_names": F.feature_names(),
                   "how": "python aqt_infer.py verify <本目录>",
                   "truth": "训练端 = pandas 特征（从 2023-06-01 起全量递推）+ lightgbm 加载 model-{seed}.txt",
                   "samples": samples, "thresholds": thr_samples}, fh, ensure_ascii=False, indent=1)

    summary = {
        "strategy": "AQT 自适应分位数阈值选择性预测（事件合约 涨/跌）",
        "paper": PAPER,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "data_source": "币安 U 本位永续 1 分钟 K 线（fapi /fapi/v1/klines；历史 data.binance.vision futures/um）",
        "contract": {
            "payout_ratio": 0.8, "breakeven_win_rate": round(1 / 1.8, 6),
            "entry": "信号 K 线（ts）收盘后下单，入场价 = 下一根开盘价 open[ts+1m]",
            "settlement": "结算价 = open[ts+1m+horizon]；严格高于入场价算涨，平价对做多做空都算输",
            "ev_per_unit": "1.8 × 胜率 − 1",
        },
        "execution": {
            "max_concurrent_orders": 5, "max_new_orders_per_bar": 1,
            "when_full": "满仓时的信号直接丢弃，不排队",
            "recommended_risk": {"stake": "固定金额，资金的 0.25%（2000 资金 → 5 USDT）", "daily_max_orders": 24,
                                 "daily_loss_limit_units": 12, "max_consecutive_losses": 12, "cooldown_min": 120,
                                 "max_drawdown_units": 80,
                                 "sprt_edge_monitor": {"p1": "0.585（BTC 10m 用 0.57）", "p0": 0.5556,
                                                       "alpha": 0.05, "beta": 0.05, "pause_min": 1440}},
        },
        "models": summary_models,
        "caveats": [
            "模型训练数据截至 2026-03-31；滚动重训回测显示每季度重训能保住优势，建议按季度重训后重新导出。",
            "score_seed.csv 截至数据最后一天；上线前先运行 python aqt_infer.py backfill <子模型目录> 把缺的天补上。",
            "回测按合约 K 线开盘价结算，交易所事件合约按其指数价结算，实际胜率会略低。",
            "实际赔率低于 out_of_sample_test.breakeven_payout 时没有优势。",
        ],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(HERE, "bundle_README.md"), encoding="utf-8") as fh:
        readme = fh.read()
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(readme)

    zpath = out_dir.rstrip("/") + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        base = os.path.basename(out_dir.rstrip("/"))
        for root, _, files in os.walk(out_dir):
            for f in sorted(files):
                full = os.path.join(root, f)
                z.write(full, os.path.join(base, os.path.relpath(full, out_dir)))
    log(f"打包完成：{zpath}")
    return zpath
