"""模拟盘：不触达任何交易账户，用真实行情按事件合约规则结算。"""
from __future__ import annotations

import time
from typing import Callable, Optional

from ..models import Direction, Order, Placed, Settlement, settle
from .base import EventExchange, ExchangeError, InsufficientBalance
from .http import NetworkError

PAPER_DURATIONS = (10, 30)


class PaperExchange(EventExchange):
    name = "paper"

    def __init__(self, market, payout_ratio: float = 0.80, tie_is_loss: bool = True,
                 starting_balance: float = 1000.0, durations: tuple = PAPER_DURATIONS,
                 clock_ms: Callable[[], int] = lambda: int(time.time() * 1000)):
        self.market = market            # 需提供 price_at(symbol, ts_ms) -> Optional[float]
        self.payout_ratio = payout_ratio
        self.tie_is_loss = tie_is_loss
        self._balance = starting_balance
        self.durations = durations
        self.clock_ms = clock_ms
        self._seq = 0
        self._paid: set = set()

    def place_order(self, symbol: str, direction: Direction, amount: float,
                    duration_min: int) -> Placed:
        self.check_duration(duration_min)
        if amount > self._balance:
            raise InsufficientBalance("模拟盘余额不足")
        try:
            price = self.market.price_at(symbol, self.clock_ms())
        except (NetworkError, RuntimeError) as exc:
            raise ExchangeError("模拟盘行情暂不可用") from exc
        if price is None:
            raise ExchangeError("模拟盘无法获取当前价格")
        self._balance -= amount
        self._seq += 1
        return Placed(f"paper-{self.clock_ms()}-{self._seq}", price, self.payout_ratio)

    def fetch_settlement(self, order: Order) -> Optional[Settlement]:
        if self.clock_ms() < order.expire_ts or order.open_price is None:
            return None
        close = self.market.price_at(order.symbol, order.expire_ts)
        if close is None:
            return None
        s = settle(order.direction, order.open_price, close, order.amount,
                   order.payout_ratio, self.tie_is_loss)
        if order.exchange_order_id not in self._paid:
            self._paid.add(order.exchange_order_id)
            self._balance += order.amount + s.pnl
        return s

    def balance(self) -> Optional[float]:
        return self._balance
