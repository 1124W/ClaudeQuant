"""交易所适配器统一接口。策略与引擎只依赖这一层。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ..models import Direction, Order, Placed, Settlement


class ExchangeError(Exception):
    """交易所明确返回的业务错误（拒单）。"""

    def __init__(self, message: str, code: str = "", raw: Optional[dict] = None):
        super().__init__(f"[{code}] {message}" if code else message)
        self.code = code
        self.raw = raw or {}


class AuthExpired(ExchangeError):
    """登录凭证失效，需要用户重新登录并更新 token 文件。"""


class InsufficientBalance(ExchangeError):
    pass


class EventExchange(ABC):
    name: str = ""
    #: 该交易所支持的到期时长（分钟）
    durations: tuple = ()
    #: 最近一次请求的回执（接口路径、HTTP 状态码、业务码、消息），只用于诊断，不含任何凭证
    last_http: dict = {}

    def _note(self, path: str, status: int, data) -> None:
        d = data if isinstance(data, dict) else {}
        self.last_http = {
            "path": path, "http_status": status, "json": isinstance(data, dict),
            "success": bool(d.get("success")), "code": str(d.get("code", ""))[:40],
            "message": str(d.get("message", ""))[:200],
        }

    @abstractmethod
    def place_order(self, symbol: str, direction: Direction, amount: float,
                    duration_min: int) -> Placed:
        """下单。业务拒单抛 ExchangeError；网络结果不明抛 NetworkError（不要重试）。"""

    @abstractmethod
    def fetch_settlement(self, order: Order) -> Optional[Settlement]:
        """查询订单结算结果；尚未结算返回 None。"""

    @abstractmethod
    def balance(self) -> Optional[float]:
        """可用余额（USDT）；无法获取返回 None。"""

    def check_duration(self, duration_min: int) -> None:
        if self.durations and duration_min not in self.durations:
            raise ExchangeError(
                f"{self.name} 不支持 {duration_min} 分钟合约，可选: {self.durations}")
