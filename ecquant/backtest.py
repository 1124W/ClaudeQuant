"""事件合约回测。

撮合假设：信号在 K 线收盘时产生，以下一根 K 线的开盘价入场（entry_delay_bars=1），
到期时刻所在分钟的开盘价结算。实盘的入场价/结算价来自交易所自己的指数价，
与合约 K 线存在基差和延迟，回测胜率应视为上限估计。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Sequence

from .models import MINUTE_MS, Candle, Order, OrderStatus, settle
from .risk import RiskManager
from .sizing import Sizer
from .strategies import Strategy


def wilson_lower(wins: int, n: int, z: float = 1.96) -> float:
    """胜率的 Wilson 95% 置信下界。"""
    if n == 0:
        return 0.0
    p = wins / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / denom


@dataclass
class BacktestResult:
    payout_ratio: float
    starting_balance: float
    orders: List[Order] = field(default_factory=list)
    equity: List[float] = field(default_factory=list)
    signals: int = 0
    blocked: int = 0          # 被风控/仓位拦下的信号数
    bars: int = 0
    first_ts: int = 0
    last_ts: int = 0

    @property
    def decided(self) -> List[Order]:
        return [o for o in self.orders if o.status in (OrderStatus.WON, OrderStatus.LOST)]

    @property
    def wins(self) -> int:
        return sum(o.status is OrderStatus.WON for o in self.orders)

    @property
    def win_rate(self) -> float:
        return self.wins / len(self.decided) if self.decided else 0.0

    @property
    def breakeven(self) -> float:
        return 1 / (1 + self.payout_ratio)

    @property
    def pnl(self) -> float:
        return sum(o.pnl for o in self.orders)

    @property
    def turnover(self) -> float:
        return sum(o.amount for o in self.orders)

    @property
    def max_drawdown(self) -> float:
        peak, dd = self.starting_balance, 0.0
        for e in self.equity:
            peak = max(peak, e)
            dd = max(dd, peak - e)
        return dd

    @property
    def max_losing_streak(self) -> int:
        best = cur = 0
        for o in self.orders:
            if o.status is OrderStatus.LOST:
                cur += 1
                best = max(best, cur)
            elif o.status is OrderStatus.WON:
                cur = 0
        return best

    @property
    def significant(self) -> bool:
        """胜率置信下界是否高于盈亏平衡点。"""
        return wilson_lower(self.wins, len(self.decided)) > self.breakeven

    def report(self) -> str:
        n = len(self.decided)
        fmt = lambda ts: datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")  # noqa: E731
        lo = wilson_lower(self.wins, n)
        lines = [
            f"区间        {fmt(self.first_ts)} ~ {fmt(self.last_ts)} UTC（{self.bars} 根 1m K 线）",
            f"信号 / 成交  {self.signals} / {len(self.orders)}（风控或仓位拦截 {self.blocked}）",
            f"胜率        {self.win_rate:.2%}（{self.wins}/{n}），95% 置信下界 {lo:.2%}",
            f"盈亏平衡胜率 {self.breakeven:.2%}（赔率 {self.payout_ratio:.2f}）",
            f"总盈亏      {self.pnl:+.2f}，成交额 {self.turnover:.2f}，"
            f"每单位成交额收益 {self.pnl / self.turnover if self.turnover else 0:+.2%}",
            f"最大回撤    {self.max_drawdown:.2f}，最长连亏 {self.max_losing_streak} 单",
            f"期末权益    {self.starting_balance + self.pnl:.2f}（起始 {self.starting_balance:.2f}）",
        ]
        if n == 0:
            lines.append("结论        没有成交，无法评估。")
        elif self.significant:
            lines.append("结论        胜率置信下界高于盈亏平衡点，样本内存在统计显著的优势。"
                         "仍需样本外数据和模拟盘验证。")
        else:
            lines.append("结论        胜率置信下界未超过盈亏平衡点，不能认为该策略有正期望，不应实盘。")
        return "\n".join(lines)


def run_backtest(candles: Sequence[Candle], strategy: Strategy, sizer: Sizer,
                 risk: RiskManager, payout_ratio: float, tie_is_loss: bool = True,
                 starting_balance: float = 1000.0, entry_delay_bars: int = 1,
                 trade_from_ms: int = 0) -> BacktestResult:
    """trade_from_ms 之前的 K 线只用于指标预热，不开仓。"""
    res = BacktestResult(payout_ratio, starting_balance)
    if not candles:
        return res
    res.bars, res.first_ts, res.last_ts = len(candles), candles[0].ts, candles[-1].ts
    index = {c.ts: i for i, c in enumerate(candles)}
    balance = starting_balance
    open_orders: List[Order] = []
    lb, dur = strategy.lookback, strategy.duration_min
    # 策略若提供 batch_signals（一次性算出整段信号），用它代替逐根调用，回测为 O(n)
    batch = getattr(strategy, "batch_signals", None)
    signals = batch(candles) if batch else None

    for i in range(0 if batch else lb - 1, len(candles)):
        now = candles[i].ts + MINUTE_MS  # 第 i 根收盘的时刻

        # 1) 结算已到期订单
        still_open = []
        for o in open_orders:
            if o.expire_ts > now:
                still_open.append(o)
                continue
            s = settle(o.direction, o.open_price, candles[index[o.expire_ts]].open,
                       o.amount, payout_ratio, tie_is_loss)
            o.status, o.pnl, o.close_price = s.status, s.pnl, s.close_price
            balance += o.amount + s.pnl
            sizer.on_result(s.status)
            risk.on_settled(now, s.status, s.pnl)
            res.equity.append(balance + sum(x.amount for x in open_orders if not x.settled))
        open_orders = still_open

        # 2) 策略信号
        sig = signals[i] if batch else strategy.on_bar(candles[i - lb + 1:i + 1])
        if sig is None or now < trade_from_ms:
            continue
        res.signals += 1
        entry_idx = i + entry_delay_bars
        entry_ts = candles[i].ts + entry_delay_bars * MINUTE_MS
        expire_ts = entry_ts + dur * MINUTE_MS
        # 入场和到期两根 K 线都必须存在（数据缺口或已到数据末尾则跳过）
        if entry_idx >= len(candles) or candles[entry_idx].ts != entry_ts or expire_ts not in index:
            res.blocked += 1
            continue
        amount = sizer.next_amount(balance)
        if risk.check(now, amount, balance) is not None:
            res.blocked += 1
            continue
        order = Order("backtest", sig.symbol, sig.direction, amount, dur, payout_ratio,
                      entry_ts, expire_ts, sig.strategy, open_price=candles[entry_idx].open,
                      note=sig.reason)
        balance -= amount
        risk.on_placed(now)
        open_orders.append(order)
        res.orders.append(order)

    # 数据末尾仍未到期的订单不计入统计
    res.orders = [o for o in res.orders if o.settled]
    return res
