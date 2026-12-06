"""离线验证策略、账本和行情解析。"""
import json
import os
import random
import tempfile
import unittest
import urllib.parse

from ecquant import config as config_mod
from ecquant.backtest import run_backtest, wilson_lower
from ecquant.config import RiskConfig
from ecquant.engine import Engine
from ecquant.exchanges import EventExchange, HttpClient, NetworkError, PaperExchange
from ecquant.mfpi import WARMUP, Mfpi, MfpiState, load_model
from ecquant.models import MINUTE_MS, Candle, Direction, Order, OrderStatus, settle
from ecquant.risk import RiskManager
from ecquant.sizing import FixedSizer, KellySizer, MartingaleSizer
from ecquant.store import Store
from ecquant.strategies import RsiReversion, Strategy, build_strategy


def rising(n, start=100.0, step=1.0):
    return [Candle(i * MINUTE_MS, start + i * step, start + i * step + 1, start + i * step,
                   start + (i + 1) * step) for i in range(n)]


class Always(Strategy):
    name = "always"

    def __init__(self, direction=Direction.LONG, duration_min=10):
        super().__init__("BTCUSDT", duration_min)
        self.direction = direction

    @property
    def lookback(self):
        return 1

    def on_bar(self, candles):
        return self._signal(candles, self.direction, "test")


def risk(**kw):
    kw.setdefault("kill_switch_file", "")
    return RiskManager(RiskConfig(**kw))


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append({"method": method, "url": url, "headers": headers, "body": body})
        status, payload = self.responses.pop(0)
        return status, json.dumps(payload).encode()


class SettleTest(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(settle(Direction.LONG, 100, 101, 5, 0.8).pnl, 4.0)
        self.assertEqual(settle(Direction.LONG, 100, 99, 5, 0.8).pnl, -5)
        self.assertEqual(settle(Direction.SHORT, 100, 99, 5, 0.8).status, OrderStatus.WON)
        self.assertEqual(settle(Direction.SHORT, 100, 100, 5, 0.8).status, OrderStatus.LOST)
        self.assertEqual(settle(Direction.SHORT, 100, 100, 5, 0.8, tie_is_loss=False).pnl, 0)


class SizingTest(unittest.TestCase):
    def test_martingale(self):
        s = MartingaleSizer([5, 10, 20], 5, 50)
        self.assertEqual(s.next_amount(None), 5)
        s.on_result(OrderStatus.LOST)
        self.assertEqual(s.next_amount(None), 10)
        s.on_result(OrderStatus.LOST)
        self.assertEqual(s.next_amount(None), 20)
        s.on_result(OrderStatus.LOST)   # 打穿后回第一层
        self.assertEqual(s.next_amount(None), 5)
        s.on_result(OrderStatus.LOST)
        s.on_result(OrderStatus.WON)
        self.assertEqual(s.next_amount(None), 5)

    def test_kelly(self):
        s = KellySizer(0.8, 5, 5, 50, fraction=0.5, min_samples=10)
        self.assertEqual(s.next_amount(1000), 5)          # 样本不足
        for _ in range(10):
            s.on_result(OrderStatus.LOST)
        self.assertEqual(s.next_amount(1000), 0.0)        # 无优势 -> 不下单
        s.results.clear()
        for i in range(10):
            s.on_result(OrderStatus.WON if i < 7 else OrderStatus.LOST)
        # p=0.7, f=(0.7*1.8-1)/0.8=0.325, 半凯利 -> 162.5，封顶 50
        self.assertEqual(s.next_amount(1000), 50)
        self.assertAlmostEqual(s.next_amount(100), 16.25)


class RiskTest(unittest.TestCase):
    def test_limits(self):
        r = risk(daily_loss_limit=10, max_consecutive_losses=2, cooldown_min=30, max_open_orders=1)
        now = 10 * 86_400_000
        self.assertIsNone(r.check(now, 5, 100))
        self.assertIn("金额为 0", r.check(now, 0, 100))
        self.assertIn("超过上限", r.check(now, 500, 1000))
        r.on_placed(now)
        self.assertIn("未结算", r.check(now, 5, 100))
        r.on_settled(now, OrderStatus.LOST, -5)
        self.assertIsNone(r.check(now, 5, 100))
        r.on_placed(now)
        r.on_settled(now, OrderStatus.LOST, -5)
        self.assertIn("冷却", r.check(now, 5, 100))
        later = now + 31 * MINUTE_MS
        self.assertIn("当日亏损", r.check(later, 5, 100))
        self.assertIsNone(r.check(now + 86_400_000, 5, 100))   # 新的一天重置

    def test_hours_balance_kill(self):
        r = risk(trading_hours=["22:00-02:00"], min_balance=50)
        day = 10 * 86_400_000
        self.assertIsNone(r.check(day + 23 * 3_600_000, 5, 100))
        self.assertIsNone(r.check(day + 1 * 3_600_000, 5, 100))
        self.assertIn("时段", r.check(day + 12 * 3_600_000, 5, 100))
        self.assertIn("保留线", r.check(day + 23 * 3_600_000, 5, 52))
        with tempfile.NamedTemporaryFile() as f:
            r2 = RiskManager(RiskConfig(kill_switch_file=f.name))
            self.assertIn("急停", r2.check(day, 5, 100))


class BacktestTest(unittest.TestCase):
    def test_always_long_in_uptrend(self):
        res = run_backtest(rising(200), Always(Direction.LONG), FixedSizer(5, 5, 50),
                           risk(daily_max_orders=10_000, daily_loss_limit=1e9), 0.8)
        self.assertGreater(len(res.orders), 10)
        self.assertEqual(res.win_rate, 1.0)
        self.assertAlmostEqual(res.pnl, 4.0 * len(res.orders))
        self.assertEqual(res.max_drawdown, 0)
        # max_open_orders=1 且时长 10 分钟 -> 订单不重叠
        for a, b in zip(res.orders, res.orders[1:]):
            self.assertGreaterEqual(b.placed_ts, a.expire_ts)
        self.assertIn("盈亏平衡", res.report())

    def test_always_short_in_uptrend_loses(self):
        res = run_backtest(rising(200), Always(Direction.SHORT), FixedSizer(5, 5, 50),
                           risk(daily_max_orders=10_000, daily_loss_limit=1e9,
                                max_consecutive_losses=10_000), 0.8)
        self.assertEqual(res.win_rate, 0.0)
        self.assertAlmostEqual(res.pnl, -5.0 * len(res.orders))
        self.assertFalse(res.significant)
        self.assertEqual(res.max_losing_streak, len(res.orders))

    def test_entry_and_settle_prices(self):
        res = run_backtest(rising(30), Always(Direction.LONG), FixedSizer(5, 5, 50), risk(), 0.8)
        o = res.orders[0]
        self.assertEqual(o.placed_ts, MINUTE_MS)          # 第 0 根收盘 = 第 1 根开盘
        self.assertEqual(o.open_price, 101.0)
        self.assertEqual(o.close_price, 111.0)            # 10 分钟后那根的开盘

    def test_wilson(self):
        self.assertEqual(wilson_lower(0, 0), 0.0)
        self.assertLess(wilson_lower(60, 100), 0.6)
        self.assertGreater(wilson_lower(600, 1000), 0.5556)

    def test_rsi(self):
        s = RsiReversion("BTCUSDT", 10, period=5, oversold=20, overbought=80)
        self.assertEqual(s.on_bar(rising(6)).direction, Direction.SHORT)
        self.assertEqual(s.on_bar(rising(6, 200, -1)).direction, Direction.LONG)
        self.assertIsNone(s.on_bar(rising(3)))
        with self.assertRaises(ValueError):
            build_strategy("nope", "BTCUSDT", 10, {})


class FakeMarket:
    def __init__(self, candles, clock):
        self.candles, self.clock = candles, clock

    def closed_candles(self, symbol, limit, now_ms):
        return [c for c in self.candles if c.ts + MINUTE_MS <= now_ms][-limit:]

    def price_at(self, symbol, ts_ms):
        minute = ts_ms - ts_ms % MINUTE_MS
        if minute > self.clock():
            return None
        return next((c.open for c in self.candles if c.ts == minute), None)


class TimeoutExchange(EventExchange):
    name = "timeout"

    def __init__(self):
        self.calls = 0

    def place_order(self, *a):
        self.calls += 1
        raise NetworkError("timed out")

    def fetch_settlement(self, order):
        return None

    def balance(self):
        return 100.0


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.now = 5 * MINUTE_MS + 1000
        self.clock = lambda: self.now

    def engine(self, exchange, market, store=None):
        return Engine(exchange, market, Always(), FixedSizer(5, 5, 50), risk(),
                      store or Store(":memory:"), 0.8, clock_ms=self.clock, sleep=lambda s: None)

    def test_paper_place_then_settle(self):
        market = FakeMarket(rising(60), self.clock)
        paper = PaperExchange(market, 0.8, clock_ms=self.clock)
        eng = self.engine(paper, market)
        eng.step()
        orders = eng.store.all()
        self.assertEqual(len(orders), 1)
        self.assertEqual((orders[0].status, orders[0].open_price), (OrderStatus.OPEN, 105.0))
        self.assertEqual(paper.balance(), 995.0)
        eng.step()                                         # 同一根 K 线不重复下单
        self.assertEqual(len(eng.store.all()), 1)
        self.now += 2 * MINUTE_MS                          # 新 K 线，但已有未结算订单
        eng.step()
        self.assertEqual(len(eng.store.all()), 1)
        self.now = orders[0].expire_ts + 4000
        eng.step()
        first = eng.store.all()[0]
        self.assertEqual((first.status, first.pnl, first.close_price),
                         (OrderStatus.WON, 4.0, 115.0))
        self.assertIsNone(eng.halted)

    def test_unknown_order_halts_and_never_retries(self):
        market = FakeMarket(rising(60), self.clock)
        ex = TimeoutExchange()
        store = Store(":memory:")
        eng = self.engine(ex, market, store)
        eng.step()
        self.assertEqual(ex.calls, 1)
        self.assertEqual(store.all()[0].status, OrderStatus.UNKNOWN)
        self.assertIsNotNone(eng.halted)
        self.now += MINUTE_MS
        eng.step()
        self.assertEqual(ex.calls, 1)
        # 重启后仍然停机，直到人工 resolve
        self.assertIsNotNone(self.engine(ex, market, store).halted)

    def test_stale_bar_is_skipped(self):
        self.now = 5 * MINUTE_MS + 30_000                  # 收盘 30 秒后才看到
        market = FakeMarket(rising(60), self.clock)
        eng = self.engine(PaperExchange(market, 0.8, clock_ms=self.clock), market)
        eng.step()
        self.assertEqual(eng.store.all(), [])


class ConfigTest(unittest.TestCase):
    def test_defaults_and_unknown_keys(self):
        cfg = config_mod.from_dict({"exchange": {"paper_balance": 1200}, "risk": {"max_open_orders": 2}})
        self.assertEqual((cfg.exchange.paper_balance, cfg.risk.max_open_orders, cfg.sizing.mode),
                         (1200, 2, "fixed"))
        with self.assertRaises(ValueError):
            config_mod.from_dict({"risk": {"daily_los_limit": 1}})
        with self.assertRaises(ValueError):
            config_mod.from_dict({"rsik": {}})

    def test_example_config_loads(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "config.example.toml")
        self.assertEqual(config_mod.load(path).contract.symbol, "BTCUSDT")


def walk(n, seed=7, start_ts=0):
    rng, price, out = random.Random(seed), 50_000.0, []
    for i in range(n):
        o = price
        c = o * (1 + rng.gauss(0, 0.0008))
        h, l = max(o, c) * (1 + abs(rng.gauss(0, 0.0003))), min(o, c) * (1 - abs(rng.gauss(0, 0.0003)))
        out.append(Candle(start_ts + i * MINUTE_MS, o, h, l, c, rng.uniform(1, 20)))
        price = c
    return out


class MfpiTest(unittest.TestCase):
    def test_model_file_and_registry(self):
        m = load_model()
        self.assertEqual((len(m["feature_names"]), len(m["weights"])), (53, 4))
        self.assertIsInstance(build_strategy("mfpi", "BTCUSDT", 30, {"level": "l1"}), Mfpi)
        with self.assertRaises(ValueError):
            build_strategy("mfpi", "BTCUSDT", 60, {})          # 没有 60 分钟模型
        with self.assertRaises(ValueError):
            build_strategy("mfpi", "BTCUSDT", 30, {"level": "l9"})

    def test_warmup_gap_and_feature_set(self):
        st, cs = MfpiState(), walk(WARMUP + 5)
        got = [st.update(k) for k in cs]
        self.assertTrue(all(f is None for f in got[:WARMUP]))
        self.assertEqual(set(got[WARMUP]), set(st.names))
        self.assertTrue(0 < st.score(got[-1], "p_30m_up") < 1)
        gap = Candle(cs[-1].ts + 2 * MINUTE_MS, 1, 1, 1, 1, 1)   # 缺一根 -> 重新预热
        self.assertIsNone(st.update(gap))
        self.assertEqual(len(st.c), 1)

    def test_live_window_matches_batch(self):
        cs = walk(3200)
        s = Mfpi("BTCUSDT", 30, level="l1")
        batch = s.batch_signals(cs)
        hits = [i for i, x in enumerate(batch) if x is not None]
        self.assertGreater(len(hits), 3)
        self.assertTrue(all(i > WARMUP for i in hits))
        for i in [h for h in hits if h >= 1999][:5] + [3199, 2500]:
            live = s.on_bar(cs[i - 1999:i + 1])                  # 实盘只看最近 2000 根
            self.assertEqual(live.direction if live else None,
                             batch[i].direction if batch[i] else None)
        self.assertEqual(batch[hits[0]].ts, cs[hits[0]].ts + MINUTE_MS)

    def test_backtest_uses_batch_and_start(self):
        cs = walk(3200)
        s = Mfpi("BTCUSDT", 30, level="l1")
        free = risk(daily_loss_limit=1e9, daily_max_orders=10**6, max_consecutive_losses=10**6)
        full = run_backtest(cs, s, FixedSizer(1, 1, 1), free, 0.85, tie_is_loss=False)
        self.assertGreater(len(full.orders), 0)
        cut = cs[2500].ts
        late = run_backtest(cs, s, FixedSizer(1, 1, 1),
                            risk(daily_loss_limit=1e9, daily_max_orders=10**6,
                                 max_consecutive_losses=10**6), 0.85, tie_is_loss=False,
                            trade_from_ms=cut)
        self.assertTrue(all(o.placed_ts >= cut for o in late.orders))
        self.assertLess(len(late.orders), len(full.orders))


class MarketCacheTest(unittest.TestCase):
    def test_closed_candles_paginates_and_caches(self):
        from ecquant.market import MarketData
        allc = walk(3000)
        calls = []

        def transport(method, url, headers, body, timeout):
            q = dict(urllib.parse.parse_qsl(url.split("?")[1]))
            calls.append(q)
            rows = [c for c in allc if c.ts <= self.now]          # 交易所会返回未收盘的当前这根
            if "startTime" in q:
                rows = [c for c in rows if c.ts >= int(q["startTime"])]
                if "endTime" in q:
                    rows = [c for c in rows if c.ts <= int(q["endTime"])]
                rows = rows[:int(q["limit"])]
            else:
                rows = rows[-int(q["limit"]):]
            return 200, json.dumps([[c.ts, c.open, c.high, c.low, c.close, c.volume] for c in rows]).encode()

        md = MarketData(http=HttpClient(transport))
        self.now = 2500 * MINUTE_MS + 5000
        first = md.closed_candles("BTCUSDT", 2000, self.now)
        self.assertEqual((len(first), first[-1].ts, first[0].ts),
                         (2000, 2499 * MINUTE_MS, 500 * MINUTE_MS))
        n = len(calls)
        self.assertGreaterEqual(n, 2)                              # 超过单次上限 -> 分页
        self.now += MINUTE_MS
        second = md.closed_candles("BTCUSDT", 2000, self.now)
        self.assertEqual(len(calls), n + 1)                        # 之后每次只取最近几根
        self.assertEqual((len(second), second[-1].ts), (2000, 2500 * MINUTE_MS))
        self.assertTrue(all(b.ts - a.ts == MINUTE_MS for a, b in zip(second, second[1:])))
        self.now += 30 * MINUTE_MS                                 # 断档太久 -> 重新拉全量
        third = md.closed_candles("BTCUSDT", 2000, self.now)
        self.assertEqual((len(third), third[-1].ts), (2000, 2530 * MINUTE_MS))
