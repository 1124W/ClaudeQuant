"""核心数据模型。所有时间戳均为 UTC 毫秒整数。"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

MINUTE_MS = 60_000


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class OrderStatus(str, Enum):
    OPEN = "OPEN"          # 已下单，等待到期结算
    WON = "WON"
    LOST = "LOST"
    TIE = "TIE"            # 平局退款（仅当交易所/配置按退款处理时）
    REJECTED = "REJECTED"  # 交易所明确拒单
    UNKNOWN = "UNKNOWN"    # 请求发出但结果不明（超时等），需人工核对


@dataclass(frozen=True)
class Candle:
    ts: int        # 开盘时间
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    quote_volume: float = 0.0     # 成交额（USDT）
    trades: int = 0               # 成交笔数
    taker_buy_volume: float = 0.0  # 主动买入成交量（与 volume 同单位）


@dataclass(frozen=True)
class Signal:
    symbol: str            # 统一格式，如 BTCUSDT
    direction: Direction
    duration_min: int
    strategy: str
    ts: int                # 信号产生时间（触发它的 K 线收盘时刻）
    reason: str = ""


@dataclass
class Order:
    exchange: str
    symbol: str
    direction: Direction
    amount: float
    duration_min: int
    payout_ratio: float
    placed_ts: int
    expire_ts: int
    strategy: str = ""
    status: OrderStatus = OrderStatus.OPEN
    exchange_order_id: str = ""
    open_price: Optional[float] = None
    close_price: Optional[float] = None
    pnl: float = 0.0
    note: str = ""
    id: Optional[int] = None  # 本地数据库主键

    @property
    def settled(self) -> bool:
        return self.status in (OrderStatus.WON, OrderStatus.LOST, OrderStatus.TIE)


@dataclass(frozen=True)
class Placed:
    """交易所下单成功的回执。"""
    exchange_order_id: str
    open_price: Optional[float] = None
    payout_ratio: Optional[float] = None
    raw: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Settlement:
    status: OrderStatus          # WON / LOST / TIE
    pnl: float
    close_price: Optional[float] = None
    open_price: Optional[float] = None


def settle(direction: Direction, open_price: float, close_price: float,
           amount: float, payout_ratio: float, tie_is_loss: bool = True) -> Settlement:
    """事件合约结算规则：方向正确赢得 amount*payout，错误亏掉 amount。"""
    if close_price == open_price:
        if tie_is_loss:
            return Settlement(OrderStatus.LOST, -amount, close_price, open_price)
        return Settlement(OrderStatus.TIE, 0.0, close_price, open_price)
    up = close_price > open_price
    won = up if direction is Direction.LONG else not up
    if won:
        return Settlement(OrderStatus.WON, round(amount * payout_ratio, 8), close_price, open_price)
    return Settlement(OrderStatus.LOST, -amount, close_price, open_price)
