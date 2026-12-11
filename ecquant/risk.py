"""风控：每一单下单前必须通过 check()。回测与实盘共用同一套规则。

除单笔/当日/连亏/持仓上限外，还有两道账户级熔断：
- 回撤熔断 max_drawdown：累计已实现盈亏从历史峰值回撤达到上限后不再开新单，需人工处理；
- SPRT 优势检验 edge_p1：把每笔结果当作伯努利试验，序贯检验 H1「胜率 = edge_p1」对
  H0「胜率 = 盈亏平衡 1/(1+赔率)」。证据倾向 H0（优势消失）时暂停 edge_pause_min 分钟并重新计数；
  证据倾向 H1 时只重置计数、继续交易。比固定窗口胜率更早发现模型失效，误报率由 alpha/beta 控制。
"""
from __future__ import annotations

import math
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


class Sprt:
    """Wald 序贯概率比检验，H0: p = p0 对 H1: p = p1（p1 > p0）。"""

    def __init__(self, p0: float, p1: float, alpha: float = 0.05, beta: float = 0.05):
        if not 0 < p0 < p1 < 1:
            raise ValueError(f"SPRT 需要 0 < 盈亏平衡胜率 {p0:.4f} < edge_p1 {p1:.4f} < 1")
        self.win = math.log(p1 / p0)
        self.loss = math.log((1 - p1) / (1 - p0))
        self.upper = math.log((1 - beta) / alpha)     # 越过 -> 接受 H1（有优势）
        self.lower = math.log(beta / (1 - alpha))     # 越过 -> 接受 H0（优势消失）
        self.llr = 0.0
        self.n = 0

    def update(self, won: bool) -> int:
        """返回 +1（接受 H1）、-1（接受 H0）或 0（继续观察）；做出判定后重新计数。"""
        self.llr += self.win if won else self.loss
        self.n += 1
        if self.llr >= self.upper:
            self.llr, self.n = 0.0, 0
            return 1
        if self.llr <= self.lower:
            self.llr, self.n = 0.0, 0
            return -1
        return 0


class RiskManager:
    def __init__(self, cfg, payout_ratio: Optional[float] = None):
        """cfg: config.RiskConfig；启用 edge_p1 时需要 payout_ratio 算盈亏平衡胜率。"""
        self.cfg = cfg
        self.day = -1
        self.day_pnl = 0.0
        self.day_orders = 0
        self.consec_losses = 0
        self.paused_until = 0
        self.open_count = 0
        self.cum_pnl = 0.0
        self.peak_pnl = 0.0
        self.edge_paused_until = 0
        self.edge_trips = 0                  # SPRT 判定优势消失的次数
        self.sprt: Optional[Sprt] = None
        if getattr(cfg, "edge_p1", 0):
            if not payout_ratio:
                raise ValueError("启用 edge_p1 需要提供赔率")
            self.sprt = Sprt(1 / (1 + payout_ratio), cfg.edge_p1, cfg.edge_alpha, cfg.edge_beta)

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
        if now_ms < self.edge_paused_until:
            return (f"SPRT 判定近期胜率已无优势，暂停中，还剩 "
                    f"{(self.edge_paused_until - now_ms) // MINUTE_MS + 1} 分钟")
        if c.max_drawdown and self.peak_pnl - self.cum_pnl >= c.max_drawdown:
            return (f"累计回撤 {self.peak_pnl - self.cum_pnl:g} 已达熔断线 {c.max_drawdown:g}，"
                    "需人工检查后重启")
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
        self._track(now_ms, status, pnl)
        if status is OrderStatus.WON:
            self.consec_losses = 0
        elif status is OrderStatus.LOST:
            self.consec_losses += 1
            if self.consec_losses >= self.cfg.max_consecutive_losses:
                self.paused_until = now_ms + self.cfg.cooldown_min * MINUTE_MS
                self.consec_losses = 0

    def _track(self, now_ms: int, status: OrderStatus, pnl: float) -> None:
        """回撤与 SPRT 的状态更新（结算和重启恢复共用）。"""
        self.cum_pnl += pnl
        self.peak_pnl = max(self.peak_pnl, self.cum_pnl)
        if self.sprt and status in (OrderStatus.WON, OrderStatus.LOST):
            if self.sprt.update(status is OrderStatus.WON) < 0:
                self.edge_trips += 1
                self.edge_paused_until = now_ms + self.cfg.edge_pause_min * MINUTE_MS

    def restore(self, now_ms: int, todays_orders: Iterable[Order], open_count: int,
                history: Iterable[Order] = ()) -> None:
        """重启后根据台账恢复计数（连亏与冷却状态不恢复，从 0 开始）。

        open_count 应包含所有 OPEN 与 UNKNOWN 订单 —— UNKNOWN 未经人工核对前一直占用名额。
        history 为全部已结算订单（按时间升序），用于恢复回撤熔断和 SPRT 状态。
        """
        self._roll(now_ms)
        for o in history:
            if o.settled:
                self._track(o.expire_ts, o.status, o.pnl)
        if self.edge_paused_until <= now_ms:
            self.edge_paused_until = 0
        self.open_count = open_count
        for o in todays_orders:
            if o.status is OrderStatus.REJECTED:
                continue
            self.day_orders += 1
            if o.settled:
                self.day_pnl += o.pnl
