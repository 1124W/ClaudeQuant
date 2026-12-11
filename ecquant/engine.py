"""实时引擎：模拟盘与实盘共用。循环 = 结算到期订单 -> 新 K 线 -> 策略 -> 风控 -> 下单。

安全原则：
- 下单请求结果不明（网络超时）时绝不重试：记为 UNKNOWN 并停机，等人工核对，避免重复下单。
- 凭证失效、余额不足、连续拒单 -> 停机并说明原因，不做任何自动登录。
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional

from .exchanges.base import AuthExpired, EventExchange, ExchangeError, InsufficientBalance
from .exchanges.http import NetworkError
from .models import MINUTE_MS, Order, OrderStatus, Signal
from .risk import DAY_MS, RiskManager
from .sizing import Sizer
from .store import Store
from .strategies import Strategy

log = logging.getLogger("ecquant")

SETTLE_GRACE_MS = 3_000       # 到期后等几秒再查结算
MAX_CONSECUTIVE_REJECTS = 3
MANUAL = "manual"             # 手动下单的 strategy 标记


class Engine:
    def __init__(self, exchange: EventExchange, market, strategy: Strategy, sizer: Sizer,
                 risk: RiskManager, store: Store, payout_ratio: float,
                 poll_seconds: float = 2.0, max_signal_age_sec: float = 10.0,
                 clock_ms: Callable[[], int] = lambda: int(time.time() * 1000),
                 sleep: Callable[[float], None] = time.sleep):
        self.exchange, self.market, self.strategy = exchange, market, strategy
        self.sizer, self.risk, self.store = sizer, risk, store
        self.payout_ratio = payout_ratio
        self.poll_seconds = poll_seconds
        self.max_signal_age_ms = int(max_signal_age_sec * 1000)
        self.clock_ms, self.sleep = clock_ms, sleep
        self.last_bar_ts = -1
        self.halted: Optional[str] = None
        self.last_reason = ""
        self._rejects = 0

        now = self.clock_ms()
        pending = store.by_status([OrderStatus.OPEN, OrderStatus.UNKNOWN], exchange.name)
        unknown = [o for o in pending if o.status is OrderStatus.UNKNOWN]
        history = sorted((o for o in store.all() if o.exchange == exchange.name and o.settled),
                         key=lambda o: o.expire_ts)
        risk.restore(now, store.since(now - now % DAY_MS, exchange.name), len(pending), history)
        if unknown:
            self.halt(f"台账中有 {len(unknown)} 笔结果不明的订单（id: "
                      f"{[o.id for o in unknown]}），请到交易所核对后用 resolve 命令处理")

    def halt(self, reason: str) -> None:
        if not self.halted:
            self.halted = reason
            log.error("停机: %s", reason)

    # ---- 结算 ----
    def settle_due(self) -> None:
        now = self.clock_ms()
        for o in self.store.by_status([OrderStatus.OPEN], self.exchange.name):
            if o.expire_ts + SETTLE_GRACE_MS > now:
                continue
            try:
                s = self.exchange.fetch_settlement(o)
            except AuthExpired as e:
                self.halt(f"凭证失效: {e}")
                return
            except (ExchangeError, NetworkError, RuntimeError) as e:
                log.warning("查询订单 %s 结算失败，稍后重试: %s", o.id, e)
                continue
            if s is None:
                continue
            o.status, o.pnl = s.status, s.pnl
            o.close_price = s.close_price
            if s.open_price is not None:
                o.open_price = s.open_price
            self.store.update(o)
            if o.strategy != MANUAL:      # 手动单不影响仓位模块（如马丁层数）
                self.sizer.on_result(s.status)
            self.risk.on_settled(now, s.status, s.pnl)
            log.info("结算 #%s %s %s %g -> %s 盈亏 %+.2f（今日 %+.2f）", o.id, o.symbol,
                     o.direction.value, o.amount, s.status.value, s.pnl, self.risk.day_pnl)

    # ---- 下单 ----
    def _balance(self) -> Optional[float]:
        try:
            return self.exchange.balance()
        except AuthExpired:
            raise
        except (ExchangeError, NetworkError) as e:
            log.warning("查询余额失败: %s", e)
            return None

    def execute(self, sig: Signal, amount: Optional[float] = None) -> Optional[Order]:
        """执行信号。amount 为 None 时由仓位模块决定；未下单的原因记在 self.last_reason。"""
        self.last_reason = ""
        now = self.clock_ms()
        try:
            balance = self._balance()
        except AuthExpired as e:
            self.halt(f"凭证失效: {e}")
            self.last_reason = self.halted
            return None
        if amount is None:
            amount = self.sizer.next_amount(balance)
        reason = self.risk.check(now, amount, balance)
        if reason:
            self.last_reason = f"风控拦截: {reason}"
            log.info("信号 %s %s 被风控拦截: %s", sig.direction.value, sig.reason, reason)
            return None

        order = Order(self.exchange.name, sig.symbol, sig.direction, amount, sig.duration_min,
                      self.payout_ratio, now, now + sig.duration_min * MINUTE_MS,
                      sig.strategy, note=sig.reason)
        try:
            placed = self.exchange.place_order(sig.symbol, sig.direction, amount, sig.duration_min)
        except NetworkError as e:
            order.status, order.note = OrderStatus.UNKNOWN, f"下单请求结果不明: {e}"
            self.store.add(order)
            self.risk.on_placed(now)
            self.halt(f"下单请求结果不明（订单 #{order.id}），为避免重复下单已停机，请到交易所核对")
            self.last_reason = self.halted
            return order
        except AuthExpired as e:
            self.halt(f"凭证失效: {e}")
            self.last_reason = self.halted
            return None
        except ExchangeError as e:
            self.last_reason = f"交易所拒单: {e}"
            order.status, order.note = OrderStatus.REJECTED, str(e)
            self.store.add(order)
            self._rejects += 1
            log.warning("下单被拒 #%s: %s", order.id, e)
            if isinstance(e, InsufficientBalance):
                self.halt("余额不足")
            elif self._rejects >= MAX_CONSECUTIVE_REJECTS:
                self.halt(f"连续 {self._rejects} 次下单被拒，最后一次: {e}")
            return order

        self._rejects = 0
        order.exchange_order_id = placed.exchange_order_id
        order.open_price = placed.open_price
        if placed.payout_ratio:
            order.payout_ratio = placed.payout_ratio
        self.store.add(order)
        self.risk.on_placed(now)
        log.info("下单 #%s %s %s %g USDT %d 分钟（%s）交易所单号 %s", order.id, order.symbol,
                 order.direction.value, amount, order.duration_min, sig.reason,
                 order.exchange_order_id)
        return order

    # ---- 主循环 ----
    def manual_order(self, symbol: str, direction, amount: float, duration_min: int) -> Optional[Order]:
        """手动下单：同样经过风控，记入台账，strategy 标记为 manual。"""
        if self.halted:
            self.last_reason = f"引擎已停机: {self.halted}"
            return None
        sig = Signal(symbol, direction, duration_min, MANUAL, self.clock_ms(), "手动下单")
        return self.execute(sig, amount)

    def clear_halt(self) -> Optional[str]:
        """解除停机。仍有结果不明的订单时不允许解除，返回原因。"""
        unknown = self.store.by_status([OrderStatus.UNKNOWN], self.exchange.name)
        if unknown:
            return f"还有 {len(unknown)} 笔结果不明的订单未处理"
        self.halted, self._rejects = None, 0
        return None

    def step(self) -> None:
        self.settle_due()
        self.poll_strategy()

    def poll_strategy(self) -> None:
        if self.halted:
            return
        now = self.clock_ms()
        try:
            candles = self.market.closed_candles(self.strategy.symbol, self.strategy.lookback, now)
        except (NetworkError, RuntimeError) as e:
            log.warning("获取行情失败: %s", e)
            return
        if not candles or candles[-1].ts == self.last_bar_ts:
            return
        self.last_bar_ts = candles[-1].ts
        if now - (candles[-1].ts + MINUTE_MS) > self.max_signal_age_ms:
            return  # 这根 K 线收盘太久了（刚启动或轮询卡顿），不追
        sig = self.strategy.on_bar(candles)
        if sig is not None:
            self.execute(sig)

    def run(self) -> None:
        log.info("引擎启动: 交易所=%s 标的=%s 时长=%d 分钟 策略=%s", self.exchange.name,
                 self.strategy.symbol, self.strategy.duration_min, self.strategy.name)
        try:
            while not self.halted:
                self.step()
                self.sleep(self.poll_seconds)
        except KeyboardInterrupt:
            log.info("收到中断信号，退出（未结算订单保留在台账中，下次启动继续结算）")
            return
        log.error("引擎已停机: %s", self.halted)
