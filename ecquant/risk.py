"""风控：每一单下单前必须通过 check()。回测与实盘共用同一套规则。"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Iterable, Optional

from .models import MINUTE_MS, Order, OrderStatus

DAY_MS = 86_400_000


def _in_window(now_ms: int, window: str) -> bool:
    """window 形如 '08:00-16:30'（UTC），允许跨零点。"""
    start_s, end_s = window.split("-")
    to_min = lambda s: int(s[:2]) * 60 + int(s[3:5])  # noqa: E731
    start, end = to_min(start_s.strip()), to_min(end_s.strip())
    t = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)
    cur = t.hour * 60 + t.minute
    return start <= cur < end if start <= end else (cur >= start or cur < end)


class RiskManager:
    def __init__(self, cfg):
        """cfg: config.RiskConfig"""
        self.cfg = cfg
        self.day = -1
        self.day_pnl = 0.0
        self.day_orders = 0
        self.consec_losses = 0
        self.paused_until = 0
        self.open_count = 0

    def _roll(self, now_ms: int) -> None:
        day = now_ms // DAY_MS
        if day != self.day:
            self.day, self.day_pnl, self.day_orders = day, 0.0, 0

    def check(self, now_ms: int, amount: float, balance: Optional[float]) -> Optional[str]:
        """通过返回 None，否则返回拒绝原因。"""
        c = self.cfg
        self._roll(now_ms)
        if c.kill_switch_file and os.path.exists(c.kill_switch_file):
            return f"急停文件存在: {c.kill_switch_file}"
        if amount <= 0:
            return "下单金额为 0（仓位模块判定不下单）"
        if amount > c.max_order_amount:
            return f"单笔金额 {amount:g} 超过上限 {c.max_order_amount:g}"
        if c.trading_hours and not any(_in_window(now_ms, w) for w in c.trading_hours):
            return "不在交易时段内"
        if now_ms < self.paused_until:
            return f"连亏冷却中，还剩 {(self.paused_until - now_ms) // MINUTE_MS + 1} 分钟"
        if self.open_count >= c.max_open_orders:
            return f"未结算订单数已达上限 {c.max_open_orders}"
        if self.day_orders >= c.daily_max_orders:
            return f"当日下单数已达上限 {c.daily_max_orders}"
        if self.day_pnl <= -c.daily_loss_limit:
            return f"当日亏损 {-self.day_pnl:g} 已达上限 {c.daily_loss_limit:g}"
        if balance is not None and balance - amount < c.min_balance:
            return f"下单后余额将低于保留线 {c.min_balance:g}"
        return None

    def on_placed(self, now_ms: int) -> None:
        self._roll(now_ms)
        self.day_orders += 1
        self.open_count += 1

    def on_settled(self, now_ms: int, status: OrderStatus, pnl: float) -> None:
        self._roll(now_ms)
        self.open_count = max(0, self.open_count - 1)
        self.day_pnl += pnl
        if status is OrderStatus.WON:
            self.consec_losses = 0
        elif status is OrderStatus.LOST:
            self.consec_losses += 1
            if self.consec_losses >= self.cfg.max_consecutive_losses:
                self.paused_until = now_ms + self.cfg.cooldown_min * MINUTE_MS
                self.consec_losses = 0

    def restore(self, now_ms: int, todays_orders: Iterable[Order], open_count: int) -> None:
        """重启后根据台账恢复计数（连亏与冷却状态不恢复，从 0 开始）。

        open_count 应包含所有 OPEN 与 UNKNOWN 订单 —— UNKNOWN 未经人工核对前一直占用名额。
        """
        self._roll(now_ms)
        self.open_count = open_count
        for o in todays_orders:
            if o.status is OrderStatus.REJECTED:
                continue
            self.day_orders += 1
            if o.settled:
                self.day_pnl += o.pnl
