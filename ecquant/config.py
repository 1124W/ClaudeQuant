"""配置：TOML 文件 -> 带默认值的 dataclass。未知键直接报错，避免拼写错误被静默忽略。"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from typing import List


@dataclass
class GeneralConfig:
    db_path: str = "data/ecquant.db"
    poll_seconds: float = 2.0
    max_signal_age_sec: float = 10.0   # K 线收盘超过这么久才看到的信号直接丢弃


@dataclass
class MarketConfig:
    base_url: str = "https://fapi.binance.com"
    klines_path: str = "/fapi/v1/klines"


@dataclass
class ExchangeConfig:
    payout_ratio: float = 0.80
    tie_is_loss: bool = True           # 仅影响回测与模拟盘
    paper_balance: float = 1000.0


@dataclass
class ContractConfig:
    symbol: str = "BTCUSDT"
    duration_min: int = 30


@dataclass
class StrategyConfig:
    name: str = "mfpi"
    params: dict = field(default_factory=dict)


@dataclass
class SizingConfig:
    mode: str = "fixed"                # fixed | martingale | kelly
    base_amount: float = 5.0
    ladder: List[float] = field(default_factory=lambda: [5.0, 10.0, 20.0])
    kelly_fraction: float = 0.25
    min_amount: float = 5.0
    max_amount: float = 50.0


@dataclass
class RiskConfig:
    max_order_amount: float = 50.0
    daily_loss_limit: float = 50.0
    daily_max_orders: int = 50
    max_consecutive_losses: int = 4
    cooldown_min: int = 60
    max_open_orders: int = 1
    min_balance: float = 0.0
    trading_hours: List[str] = field(default_factory=list)   # UTC，如 ["00:00-08:00"]
    kill_switch_file: str = "data/STOP"
    max_drawdown: float = 0.0          # 累计已实现盈亏从峰值回撤达到该金额后停止开新单；0 = 关闭
    edge_p1: float = 0.0               # SPRT 优势检验：预期胜率（如模型验证胜率）；0 = 关闭
    edge_alpha: float = 0.05           # 误判「没有优势」的概率上限
    edge_beta: float = 0.05            # 漏判「没有优势」的概率上限
    edge_pause_min: int = 1440         # 检验判定优势消失后暂停的分钟数


@dataclass
class WebConfig:
    host: str = "127.0.0.1"            # 对外提供服务请放在 HTTPS 反向代理后面
    port: int = 8080
    password: str = ""                 # 也可用环境变量 ECQUANT_WEB_PASSWORD；非本机访问时必填


@dataclass
class Config:
    general: GeneralConfig = field(default_factory=GeneralConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    contract: ContractConfig = field(default_factory=ContractConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    sizing: SizingConfig = field(default_factory=SizingConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    web: WebConfig = field(default_factory=WebConfig)


def _fill(cls, data: dict, section: str):
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"配置 [{section}] 中有未知项: {sorted(unknown)}")
    return cls(**data)


def from_dict(data: dict) -> Config:
    cfg = Config()
    section_types = {f.name: type(getattr(cfg, f.name)) for f in fields(Config)}
    unknown = set(data) - set(section_types)
    if unknown:
        raise ValueError(f"配置中有未知段: {sorted(unknown)}")
    for name, cls in section_types.items():
        if name in data:
            setattr(cfg, name, _fill(cls, data[name], name))
    return cfg


def load(path: str) -> Config:
    with open(path, "rb") as f:
        return from_dict(tomllib.load(f))
