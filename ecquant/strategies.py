"""策略。输入为已收盘的 1 分钟 K 线窗口，输出方向信号或 None。

新增策略：继承 Strategy，实现 on_bar，并用 @register 注册即可在配置里按名字使用。
内置策略只是可回测的起点，不代表有正期望 —— 上线前必须用 backtest 验证。
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Dict, Optional, Sequence, Type

from .models import MINUTE_MS, Candle, Direction, Signal

REGISTRY: Dict[str, Type["Strategy"]] = {}


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


class Strategy(ABC):
    name = ""

    def __init__(self, symbol: str, duration_min: int):
        self.symbol = symbol
        self.duration_min = duration_min

    @property
    @abstractmethod
    def lookback(self) -> int:
        """on_bar 需要的 K 线根数。"""

    @abstractmethod
    def on_bar(self, candles: Sequence[Candle]) -> Optional[Signal]:
        ...

    def _signal(self, candles: Sequence[Candle], direction: Direction, reason: str) -> Signal:
        return Signal(self.symbol, direction, self.duration_min, self.name,
                      candles[-1].ts + MINUTE_MS, reason)


@register
class RsiReversion(Strategy):
    """RSI 超卖做多、超买做空（均值回归）。"""
    name = "rsi_reversion"

    def __init__(self, symbol, duration_min, period: int = 14,
                 oversold: float = 25, overbought: float = 75):
        super().__init__(symbol, duration_min)
        self.period, self.oversold, self.overbought = int(period), oversold, overbought

    @property
    def lookback(self) -> int:
        return self.period + 1

    def on_bar(self, candles):
        if len(candles) < self.lookback:
            return None
        closes = [c.close for c in candles[-self.lookback:]]
        gains = losses = 0.0
        for a, b in zip(closes, closes[1:]):
            d = b - a
            if d > 0:
                gains += d
            else:
                losses -= d
        if gains + losses == 0:
            return None
        rsi = 100 * gains / (gains + losses)
        if rsi <= self.oversold:
            return self._signal(candles, Direction.LONG, f"RSI={rsi:.1f}")
        if rsi >= self.overbought:
            return self._signal(candles, Direction.SHORT, f"RSI={rsi:.1f}")
        return None


@register
class Momentum(Strategy):
    """近 window 根的涨跌幅相对波动率的 z 值超过阈值时顺势（fade=true 则反向）。"""
    name = "momentum"

    def __init__(self, symbol, duration_min, window: int = 5, vol_window: int = 60,
                 threshold: float = 2.0, fade: bool = False):
        super().__init__(symbol, duration_min)
        self.window, self.vol_window = int(window), int(vol_window)
        self.threshold, self.fade = threshold, bool(fade)

    @property
    def lookback(self) -> int:
        return self.vol_window + 1

    def on_bar(self, candles):
        if len(candles) < self.lookback:
            return None
        closes = [c.close for c in candles[-self.lookback:]]
        rets = [math.log(b / a) for a, b in zip(closes, closes[1:])]
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        if var <= 0:
            return None
        z = sum(rets[-self.window:]) / math.sqrt(var * self.window)
        if abs(z) < self.threshold:
            return None
        up = (z > 0) != self.fade
        return self._signal(candles, Direction.LONG if up else Direction.SHORT, f"z={z:.2f}")


@register
class Streak(Strategy):
    """连续 length 根同色 K 线后反向（fade=false 则顺势）。"""
    name = "streak"

    def __init__(self, symbol, duration_min, length: int = 4, fade: bool = True):
        super().__init__(symbol, duration_min)
        self.length, self.fade = int(length), bool(fade)

    @property
    def lookback(self) -> int:
        return self.length

    def on_bar(self, candles):
        if len(candles) < self.length:
            return None
        last = candles[-self.length:]
        if all(c.close > c.open for c in last):
            up = True
        elif all(c.close < c.open for c in last):
            up = False
        else:
            return None
        go_long = up != self.fade
        return self._signal(candles, Direction.LONG if go_long else Direction.SHORT,
                            f"{self.length} 连{'阳' if up else '阴'}")


def build_strategy(name: str, symbol: str, duration_min: int, params: dict) -> Strategy:
    if name not in REGISTRY:
        raise ValueError(f"未知策略 {name!r}，可选: {sorted(REGISTRY)}")
    return REGISTRY[name](symbol, duration_min, **params)


from . import mfpi  # noqa: E402,F401  注册 MFPI 策略（放在末尾避免循环导入）

try:  # AQT 需要 numpy 和 pandas；没装时其他策略照常可用
    from .aqt import strategy as _aqt  # noqa: E402,F401
except ModuleNotFoundError as _e:  # pragma: no cover - 取决于环境
    if _e.name not in ("numpy", "pandas"):
        raise
