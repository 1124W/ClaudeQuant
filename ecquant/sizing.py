"""仓位管理：固定金额 / 马丁阶梯 / 分数凯利。

注意：马丁（倍投）不改变单笔期望，只是把亏损集中到连败时一次性兑现。
胜率不超过盈亏平衡点 1/(1+赔率) 时，任何倍投方案长期都是亏的。
"""
from __future__ import annotations

from collections import deque
from typing import Optional, Sequence

from .models import OrderStatus


class Sizer:
    def __init__(self, min_amount: float, max_amount: float):
        self.min_amount, self.max_amount = min_amount, max_amount

    def _clamp(self, amount: float) -> float:
        return max(self.min_amount, min(self.max_amount, amount))

    def next_amount(self, balance: Optional[float]) -> float:
        """下一单金额；返回 0 表示本次不下单。"""
        raise NotImplementedError

    def on_result(self, status: OrderStatus) -> None:
        pass


class FixedSizer(Sizer):
    def __init__(self, base_amount: float, min_amount: float, max_amount: float):
        super().__init__(min_amount, max_amount)
        self.base_amount = base_amount

    def next_amount(self, balance):
        return self._clamp(self.base_amount)


class MartingaleSizer(Sizer):
    """按阶梯金额下单：输了进下一层，赢了回第一层；打穿最后一层后回第一层。"""

    def __init__(self, ladder: Sequence[float], min_amount: float, max_amount: float):
        super().__init__(min_amount, max_amount)
        if not ladder:
            raise ValueError("马丁阶梯 ladder 不能为空")
        self.ladder = list(ladder)
        self.level = 0

    def next_amount(self, balance):
        return self._clamp(self.ladder[self.level])

    def on_result(self, status):
        if status is OrderStatus.WON:
            self.level = 0
        elif status is OrderStatus.LOST:
            self.level = self.level + 1 if self.level + 1 < len(self.ladder) else 0


class KellySizer(Sizer):
    """用最近 window 笔的实际胜率估计优势，按 fraction 倍凯利下注。

    样本不足 min_samples 时用 base_amount；估计出的优势 <= 0 时返回 0（不下单）。
    """

    def __init__(self, payout_ratio: float, base_amount: float, min_amount: float,
                 max_amount: float, fraction: float = 0.25, window: int = 300,
                 min_samples: int = 100):
        super().__init__(min_amount, max_amount)
        self.b, self.base_amount, self.fraction = payout_ratio, base_amount, fraction
        self.min_samples = min_samples
        self.results: deque = deque(maxlen=window)

    def next_amount(self, balance):
        if len(self.results) < self.min_samples or balance is None:
            return self._clamp(self.base_amount)
        p = sum(self.results) / len(self.results)
        f = (p * (1 + self.b) - 1) / self.b
        if f <= 0:
            return 0.0
        return self._clamp(balance * f * self.fraction)

    def on_result(self, status):
        if status is OrderStatus.WON:
            self.results.append(1)
        elif status is OrderStatus.LOST:
            self.results.append(0)


def build_sizer(cfg, payout_ratio: float) -> Sizer:
    """cfg: config.SizingConfig"""
    if cfg.mode == "fixed":
        return FixedSizer(cfg.base_amount, cfg.min_amount, cfg.max_amount)
    if cfg.mode == "martingale":
        return MartingaleSizer(cfg.ladder, cfg.min_amount, cfg.max_amount)
    if cfg.mode == "kelly":
        return KellySizer(payout_ratio, cfg.base_amount, cfg.min_amount, cfg.max_amount,
                          cfg.kelly_fraction)
    raise ValueError(f"未知仓位模式 {cfg.mode!r}，可选: fixed / martingale / kelly")
