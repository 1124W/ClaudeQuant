"""AQT 策略：阈值、模拟器、特征因果性、实盘与批量一致性、风控熔断。"""
import math
import os
import random
import tempfile
import unittest

import numpy as np

from ecquant.backtest import run_backtest
from ecquant.config import RiskConfig
from ecquant.market import load_csv, parse_kline_row, save_csv
from ecquant.models import MINUTE_MS, Candle, OrderStatus
from ecquant.risk import RiskManager, Sprt
from ecquant.sizing import FixedSizer
from ecquant.strategies import REGISTRY, build_strategy
from ecquant.aqt import features as F
from ecquant.aqt import policy as P
from ecquant.aqt import train as T
from ecquant.aqt.model import ScoreModel, train_logreg

DAY = 1440


def walk(n, seed=1, start_ts=0):
    rnd = random.Random(seed)
    out, price = [], 100.0
    for i in range(n):
        o = price
        c = o * math.exp(rnd.gauss(0, 0.001))
        h, l = max(o, c) * (1 + abs(rnd.gauss(0, 3e-4))), min(o, c) * (1 - abs(rnd.gauss(0, 3e-4)))
        v = 10 + rnd.random() * 5
        out.append(Candle(start_ts + i * MINUTE_MS, o, h, l, c, v, v * c, 50 + rnd.randint(0, 20),
                          v * rnd.random()))
        price = c
    return out


class PolicyTest(unittest.TestCase):
    def test_window_thresholds(self):
        w = np.arange(1001, dtype=float)
        lo, hi = P.thresholds_from_window(w, 0.99, 1000)
        self.assertAlmostEqual(lo, 10.0)
        self.assertAlmostEqual(hi, 990.0)
        self.assertEqual(P.thresholds_from_window(w[:10], 0.99, 1000), (-math.inf, math.inf))
        self.assertEqual(P.thresholds_from_window(np.ones(2000), 0.99, 1000), (-math.inf, math.inf))

    def test_daily_needs_history_and_uses_only_past_days(self):
        ts = np.arange(5 * DAY, dtype=np.int64) * MINUTE_MS
        scores = np.repeat(np.arange(5, dtype=float), DAY) + np.tile(np.linspace(0, 0.5, DAY), 5)
        th = P.daily_thresholds(ts, scores, np.ones(len(ts), bool), lookback=2, qs=[0.9],
                                min_days=2, n_min=100)[0.9]
        self.assertEqual(th[0], (-math.inf, math.inf))
        self.assertEqual(th[1], (-math.inf, math.inf))       # 只有 1 天历史
        lo, hi = th[2]                                       # 只看第 0、1 天
        self.assertLess(hi, 1.5)
        self.assertGreaterEqual(lo, 0.0)
        sig = P.emit(ts, scores, np.ones(len(ts), bool), th)
        self.assertFalse(sig[: 2 * DAY].any())
        self.assertTrue((sig[2 * DAY:3 * DAY] == 1).all())   # 第 2 天的分数整体高于前两天

    def test_simulator_capacity_and_release(self):
        sig = np.zeros(20, np.int8)
        sig[[0, 1, 2, 3, 4]] = 1
        up = np.ones(20, np.int8)
        down = np.zeros(20, np.int8)
        ok = np.ones(20, bool)
        r = P.simulate(sig, up, down, ok, horizon=3, capacity=2)
        # 0、1 开仓；2 满仓丢弃；第 3 根时 0 结算释放 -> 3 开仓；4 时 1 释放 -> 4 开仓
        self.assertEqual(r.idx.tolist(), [0, 1, 3, 4])
        self.assertEqual(r.wins, 4)
        sig[:] = 0
        sig[5] = -1
        self.assertEqual(P.simulate(sig, up, down, ok, 3, 2).wins, 0)   # 做空遇上涨

    def test_filter_mask(self):
        filt = {"f_regime": np.array([0.1, 0.5, 0.9, np.nan])}
        spec = {"f_regime": {"edges": [0.3, 0.7], "allowed": [True, False, True]}}
        mask = P.filter_mask(filt, np.array([0, 0, 0, 0]), spec)
        self.assertEqual(mask.tolist(), [True, False, True, False])     # NaN 归中间档
        mask = P.filter_mask(filt, np.array([1, 0, 0, 0]), {})
        self.assertEqual(mask.tolist(), [False, True, True, True])

    def test_select_prefers_feasible_best(self):
        rng = np.random.default_rng(0)
        n = 40 * DAY
        ts = np.arange(n, dtype=np.int64) * MINUTE_MS
        scores = rng.random(n)
        up = (rng.random(n) < scores).astype(np.int8)               # 分数越高越容易涨
        down = 1 - up
        pol, grid = P.select(ts, scores, np.ones(n, bool), up, down, np.ones(n, bool),
                             horizon=10, capacity=5, band=(10, 12), lo=30 * DAY, hi=n,
                             lookbacks=(14, 28))
        self.assertIsNotNone(pol)
        best = [g for g in grid if g["feasible"]]
        self.assertTrue(all(10 <= g["per_day"] <= 12 for g in best))
        self.assertEqual(max(g["win_rate"] for g in best),
                         next(g["win_rate"] for g in grid
                              if g["lookback"] == pol.lookback_days and g["q"] == pol.q))

    def test_stats(self):
        self.assertAlmostEqual(P.binom_sf(0, 10, 0.5), 1.0)
        self.assertAlmostEqual(P.binom_sf(10, 10, 0.5), 0.5 ** 10)
        lo, hi = P.wilson(60, 100)
        self.assertTrue(lo < 0.6 < hi)


class FeatureTest(unittest.TestCase):
    def test_causal_and_window_matches_batch(self):
        candles = walk(F.LIVE_WINDOW + 3000)
        full = F.build_features(F.fill_gaps(F.candles_to_frame(candles)))
        names = F.feature_names() + ["f_shock", "f_regime"]
        # 改动未来的 K 线不影响过去的特征
        changed = candles[:-100] + [Candle(c.ts, c.open * 2, c.high * 2, c.low * 2, c.close * 2, c.volume)
                                    for c in candles[-100:]]
        alt = F.build_features(F.fill_gaps(F.candles_to_frame(changed)))
        np.testing.assert_allclose(full[names].iloc[:-100].to_numpy(), alt[names].iloc[:-100].to_numpy(),
                                   rtol=0, atol=0, equal_nan=True)
        # 实盘只取尾部 LIVE_WINDOW 根，末行与整段计算一致
        tail = F.build_features(F.fill_gaps(F.candles_to_frame(candles[-F.LIVE_WINDOW:])))
        np.testing.assert_allclose(tail[names].iloc[-1].to_numpy(float), full[names].iloc[-1].to_numpy(float),
                                   rtol=1e-4, atol=1e-6)

    def test_gap_fill_and_labels(self):
        candles = walk(100)
        del candles[50]
        df = F.fill_gaps(F.candles_to_frame(candles))
        self.assertEqual(len(df), 100)
        self.assertEqual(df["synthetic"].sum(), 1)
        lab = F.labels(df, 5)
        # 入场 = 下一根开盘，结算 = 入场后 5 分钟那根开盘
        self.assertEqual(lab["entry"].iat[10], df["open"].iat[11])
        self.assertEqual(lab["exit"].iat[10], df["open"].iat[16])
        self.assertFalse(lab["valid"].iat[49])        # 入场那根是补出来的
        self.assertFalse(lab["valid"].iat[44])        # 结算那根是补出来的
        self.assertFalse(lab["valid"].iloc[-6:].any())


class CsvTest(unittest.TestCase):
    def test_parse_and_roundtrip(self):
        row = [1735689600000000, "1", "2", "0.5", "1.5", "10", 0, "15", "7", "4", "6", "0"]
        c = parse_kline_row(row)
        self.assertEqual(c.ts, 1735689600000)          # 微秒转毫秒
        self.assertEqual((c.trades, c.taker_buy_volume, c.quote_volume), (7, 4.0, 15.0))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "k.csv")
            save_csv(path, [c])
            self.assertEqual(load_csv(path), [c])
            with open(path, "w") as f:                 # 旧格式只有 OHLCV
                f.write("ts,open,high,low,close,volume\n1,1,2,0.5,1.5,10\n")
            self.assertEqual(load_csv(path)[0].trades, 0)


def tiny_model(tmp, candles, symbol="BTCUSDT", horizon=10):
    """在合成数据上训练一个逻辑回归 AQT 模型文件（回看 2 天）。"""
    df = F.fill_gaps(F.candles_to_frame(candles))
    feats = F.build_features(df)
    lab = F.labels(df, horizon)
    m = feats["ready"].to_numpy() & lab["valid"].to_numpy()
    model = train_logreg(feats[F.feature_names()].to_numpy()[m], lab["up"].to_numpy()[m],
                         F.feature_names(), l2=10.0)
    pol = P.Policy(2, 0.99, min_days=1, n_min=100)
    spec = {"strategy": "aqt", "symbol": symbol, "horizon": horizon, "policy": pol.to_dict(),
            "model": model.spec}
    path = os.path.join(tmp, "m.json.gz")
    T.save(spec, path)
    return path


class StrategyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.candles = walk(3 * DAY + F.LIVE_WINDOW + 600, seed=3)
        self.path = tiny_model(self.tmp.name, self.candles[:F.LIVE_WINDOW])

    def test_registry_and_mismatch(self):
        self.assertIn("aqt", REGISTRY)
        with self.assertRaises(ValueError):
            build_strategy("aqt", "ETHUSDT", 10, {"model": self.path})
        with self.assertRaises(ValueError):
            build_strategy("aqt", "BTCUSDT", 30, {"model": self.path})

    def test_live_matches_batch(self):
        strat = build_strategy("aqt", "BTCUSDT", 10, {"model": self.path})
        batch = strat.batch_signals(self.candles)
        self.assertGreater(sum(s is not None for s in batch), 0)
        live = build_strategy("aqt", "BTCUSDT", 10, {"model": self.path})
        # 实盘逐根需要完整的 ℓ 天评分历史，取最后一个批量信号前后各 60 根逐根对照
        last = max(i for i, sig in enumerate(batch) if sig is not None)
        self.assertGreater(last, live.lookback)
        hits = 0
        for k in range(last - 60, min(last + 60, len(self.candles))):
            got = live.on_bar(self.candles[:k + 1])
            want = batch[k]
            self.assertEqual(got is None, want is None, k)
            if got is not None:
                hits += 1
                self.assertEqual(got.direction, want.direction)
                self.assertEqual(got.ts, want.ts)
        self.assertGreater(hits, 0)

    def test_backtest_runs(self):
        strat = build_strategy("aqt", "BTCUSDT", 10, {"model": self.path})
        rk = RiskManager(RiskConfig(kill_switch_file="", max_open_orders=5, daily_max_orders=1000,
                                    daily_loss_limit=1e9, max_consecutive_losses=1000), 0.8)
        res = run_backtest(self.candles, strat, FixedSizer(5, 5, 5), rk, 0.8)
        self.assertGreater(len(res.orders), 0)

    def test_score_model_roundtrip(self):
        spec = T.load(self.path)
        m = ScoreModel(spec["model"])
        X = np.random.default_rng(1).normal(size=(5, len(m.features)))
        X[0, 0] = np.nan
        s = m.score(X)
        self.assertTrue(((s > 0) & (s < 1)).all())


@unittest.skipUnless(__import__("importlib").util.find_spec("lightgbm"), "lightgbm 未安装")
class LgbmParityTest(unittest.TestCase):
    def test_numpy_trees_match_lightgbm(self):
        from ecquant.aqt.model import train_lgbm
        rng = np.random.default_rng(0)
        X = rng.normal(size=(4000, 6))
        y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=4000) > 0).astype(int)
        X[rng.random(X.shape) < 0.01] = np.nan
        model = train_lgbm(X, y, [f"x{i}" for i in range(6)], seeds=(1, 2), num_trees=30,
                           params={"min_data_in_leaf": 50})
        fast = model.score(X)
        boosters = model.boosters
        model.boosters = None
        np.testing.assert_allclose(model.score(X), fast, rtol=1e-9, atol=1e-12)
        model.boosters = boosters
        self.assertGreater(np.corrcoef(fast, y)[0, 1], 0.3)


class RiskBreakerTest(unittest.TestCase):
    def cfg(self, **kw):
        kw.setdefault("kill_switch_file", "")
        kw.setdefault("max_open_orders", 100)
        kw.setdefault("daily_max_orders", 1000)
        kw.setdefault("daily_loss_limit", 1e9)
        kw.setdefault("max_consecutive_losses", 1000)
        return RiskConfig(**kw)

    def test_sprt_detects_no_edge(self):
        s = Sprt(5 / 9, 0.60)
        rnd = random.Random(0)
        verdict, n = 0, 0
        while verdict == 0 and n < 10000:
            verdict = s.update(rnd.random() < 0.50)        # 实际胜率 50%：没有优势
            n += 1
        self.assertEqual(verdict, -1)
        with self.assertRaises(ValueError):
            Sprt(0.6, 0.55)

    def test_edge_pause_and_drawdown(self):
        rk = RiskManager(self.cfg(edge_p1=0.62, edge_pause_min=60), payout_ratio=0.8)
        now = 0
        for _ in range(40):
            rk.on_placed(now)
            rk.on_settled(now, OrderStatus.LOST, -5)
            if rk.edge_paused_until:
                break
        self.assertGreater(rk.edge_paused_until, now)
        self.assertIn("SPRT", rk.check(now, 5, 1000))
        self.assertIsNone(rk.check(now + 61 * MINUTE_MS, 5, 1000))
        with self.assertRaises(ValueError):
            RiskManager(self.cfg(edge_p1=0.6))             # 没给赔率

        dd = RiskManager(self.cfg(max_drawdown=20))
        dd.on_settled(0, OrderStatus.WON, 30)
        dd.on_settled(0, OrderStatus.LOST, -15)
        self.assertIsNone(dd.check(0, 5, 1000))
        dd.on_settled(0, OrderStatus.LOST, -5)
        self.assertIn("回撤", dd.check(0, 5, 1000))


class PackagedModelTest(unittest.TestCase):
    def test_example_config_and_packaged_models(self):
        from ecquant import config as config_mod
        from ecquant.aqt.strategy import default_model_path
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cfg = config_mod.load(os.path.join(root, "config.aqt.example.toml"))
        self.assertEqual(cfg.strategy.name, "aqt")
        for sym in ("BTCUSDT", "ETHUSDT"):
            for h in (10, 30):
                path = default_model_path(sym, h)
                if not os.path.exists(path):
                    self.skipTest(f"缺少自带模型 {path}")
                strat = build_strategy("aqt", sym, h, cfg.strategy.params)
                self.assertGreater(strat.lookback, strat.policy.lookback_days * DAY)
                RiskManager(cfg.risk, cfg.exchange.payout_ratio)


class WalkForwardTest(unittest.TestCase):
    def test_add_months_and_report(self):
        from datetime import date
        from ecquant.aqt import walkforward as W
        self.assertEqual(W.add_months(date(2025, 11, 1), 3), date(2026, 2, 1))
        self.assertEqual(W.add_months(date(2025, 3, 1), -6), date(2024, 9, 1))
        m = {"trades": 10, "per_day": 1.0, "win_rate": 0.6, "wilson_lo": 0.3, "wilson_hi": 0.85,
             "pnl_units": 2.8, "p_value": 0.3, "max_dd_units": 2.0, "max_losing_streak": 2}
        w = {"symbol": "BTCUSDT", "horizon": 10, "step_months": 3, "val_months": 6, "payout": 0.8,
             "pooled_with": [], "pooled": m, "pooled_raw": m,
             "folds": [{"test_start": "2025-01-01", "test_end": "2025-04-01", "deployed": True,
                        "policy": {"lookback_days": 14, "q": 0.996}, "disabled": {"f_regime": [1]},
                        "test": m, "raw": m},
                       {"test_start": "2025-04-01", "test_end": "2025-07-01", "deployed": False}]}
        text = W.report(w)
        self.assertIn("波动中", text)
        self.assertIn("不部署", text)
        self.assertIn("1/1 个测试段", text)
        # 正好持平（425/765 = 5/9）不算高于盈亏平衡，即使四舍五入后的 win_rate 0.5556 > 1/1.8
        tie = dict(m, trades=765, win_rate=0.5556, long=[200, 360], short=[225, 405])
        self.assertFalse(W.beats_breakeven(tie, 1 / 1.8))
        self.assertTrue(W.beats_breakeven(dict(tie, long=[201, 360]), 1 / 1.8))
        w["folds"][0]["test"] = tie
        self.assertIn("0/1 个测试段", W.report(w))


class StdlibInferTest(unittest.TestCase):
    """aqt_infer.py（纯标准库）与训练端 pandas / lightgbm / numpy 逐项对齐。"""

    def _bars(self, candles):
        from ecquant.aqt import aqt_infer as I
        return [I.Bar(c.ts, c.open, c.high, c.low, c.close, c.volume, c.trades, c.taker_buy_volume)
                for c in candles]

    def test_features_match_pandas(self):
        from ecquant.aqt import aqt_infer as I
        candles = walk(3200, seed=7)
        del candles[2000:2004]                                # 缺口 -> 补齐 K 线
        candles[2500] = Candle(candles[2500].ts, *[candles[2500].close] * 4, 0.0, 0.0, 0, 0.0)
        self.assertEqual(I.FEATURES, F.feature_names())
        df = F.fill_gaps(F.candles_to_frame(candles))
        ref = F.build_features(df)
        X = ref[F.feature_names()].to_numpy(np.float32)
        bars = I.fill_gaps(self._bars(candles))
        self.assertEqual(len(bars), len(df))
        for i, f, ex in I.feature_rows(bars, start=1400):
            self.assertEqual(ex["ready"], bool(ref["ready"].iloc[i]))
            self.assertEqual(ex["f_gap"], int(ref["f_gap"].iloc[i]))
            for name, a, b in zip(I.FEATURES, f, X[i]):
                if np.isnan(b):
                    self.assertTrue(a != a, (i, name))
                else:
                    self.assertLessEqual(abs(a - float(b)), 1e-6 * max(1.0, abs(float(b))), (i, name))
            for col in ("f_shock", "f_regime"):
                b = ref[col].iloc[i]
                if np.isnan(b):
                    self.assertTrue(ex[col] != ex[col])
                else:
                    self.assertAlmostEqual(ex[col], b, delta=1e-6 * max(1.0, abs(b)))

    def test_lightgbm_text_matches_lightgbm(self):
        import lightgbm as lgb
        from ecquant.aqt import aqt_infer as I
        rng = np.random.default_rng(0)
        X = rng.normal(size=(3000, 5))
        y = (X[:, 0] - X[:, 2] + rng.normal(size=3000) > 0).astype(int)
        params = {"objective": "binary", "num_leaves": 7, "min_data_in_leaf": 40, "verbosity": -1,
                  "use_missing": False, "seed": 3}
        bst = lgb.train(params, lgb.Dataset(X, y, feature_name=[f"x{i}" for i in range(5)]), 25)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "model-3.txt")
            bst.save_model(path)
            mine = I.LightGBMText(path)
        self.assertEqual(mine.feature_names, [f"x{i}" for i in range(5)])
        got = np.array([mine.predict_proba(list(r)) for r in X[:500]])
        np.testing.assert_allclose(got, bst.predict(X[:500]), atol=1e-12)
        raw = np.array([mine.predict_raw(list(r)) for r in X[:500]])
        np.testing.assert_allclose(raw, bst.predict(X[:500], raw_score=True), atol=1e-12)

    def test_scorebook_matches_daily_thresholds(self):
        from ecquant.aqt import aqt_infer as I
        rng = np.random.default_rng(5)
        ts = np.arange(40 * DAY, dtype=np.int64) * MINUTE_MS
        keep = rng.random(len(ts)) > 0.02
        ts, scores = ts[keep], rng.beta(5, 5, keep.sum())
        q = 0.9961729408733538
        ref = P.daily_thresholds(ts, scores, np.ones(len(ts), bool), 28, [q], 10, 1000)[q]
        book = I.ScoreBook(28, 1 - q, 10, 1000, q_upper=q)
        for t, s in zip(ts, scores):
            book.add(int(t), float(s))
        for day in range(0, 41):
            self.assertEqual(book.thresholds(day), ref.get(day, (-math.inf, math.inf)), day)

    def test_runner_capacity(self):
        from ecquant.aqt import aqt_infer as I
        run = I.Runner.__new__(I.Runner)
        run.capacity, run.open_until, run.use_filters = 2, [], False

        class _M:
            horizon = 10
            filters = {}

            @staticmethod
            def score(f):
                return 0.99, []
        run.model = _M()
        run.book = I.ScoreBook(28, 0.01)
        for d in range(12):                                   # 12 天、每天 50 个低分，共 600 < n_min
            for k in range(50):
                run.book.add(d * I.DAY_MS + k * MINUTE_MS, 0.5 + k * 1e-4)
        start = 12 * I.DAY_MS
        sides = []
        for k in range(4):
            extra = {"ts": start + k * MINUTE_MS, "ready": True, "f_gap": 0}
            run.score_new = lambda bars, e=extra: [(e["ts"], 0.99, e)]
            sides.append(run.on_bars([])["side"])
        self.assertEqual(sides, [None] * 4)                    # 窗口评分不足 n_min=1000，不开单
        run.book.n_min = 500
        run.book._cache.clear()
        sides = []
        for k in range(4):
            extra = {"ts": start + 100 * MINUTE_MS + k * MINUTE_MS, "ready": True, "f_gap": 0}
            run.score_new = lambda bars, e=extra: [(e["ts"], 0.99, e)]
            sides.append(run.on_bars([])["side"])
        self.assertEqual(sides, ["LONG", "LONG", None, None])  # 并发上限 2


if __name__ == "__main__":
    unittest.main()
