"""ClaudeQuant 模拟盘、行情下载和回测命令。"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from . import config as config_mod
from .backtest import run_backtest
from .exchanges import NetworkError
from .market import MarketData, load_csv, save_csv
from .models import OrderStatus
from .risk import DAY_MS, RiskManager
from .sizing import build_sizer
from .store import Store
from .strategies import REGISTRY, build_strategy
from .web import App, serve


def _strategy(cfg):
    return build_strategy(cfg.strategy.name, cfg.contract.symbol, cfg.contract.duration_min,
                          cfg.strategy.params)


def cmd_download(args):
    end = int(time.time() * 1000)
    start = end - args.days * DAY_MS
    md = MarketData(args.base_url, klines_path=args.klines_path)
    print(f"下载 {args.symbol} 最近 {args.days} 天 1m K 线 ...")
    candles = md.download(args.symbol, start, end)
    save_csv(args.out, candles)
    print(f"已保存 {len(candles)} 根到 {args.out}")


def _parse_time(text: str) -> int:
    """ISO 时间 -> 毫秒时间戳。不带时区按 UTC；北京时间写成 2026-08-01T00:00+08:00。"""
    from datetime import datetime, timezone
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return int(t.timestamp() * 1000)


def cmd_backtest(args):
    cfg = config_mod.load(args.config)
    candles = load_csv(args.data)
    start = _parse_time(args.start) if args.start else 0
    if args.end:
        end = _parse_time(args.end)
        candles = [c for c in candles if c.ts < end]
    res = run_backtest(candles, _strategy(cfg), build_sizer(cfg.sizing, cfg.exchange.payout_ratio),
                       RiskManager(cfg.risk), cfg.exchange.payout_ratio, cfg.exchange.tie_is_loss,
                       cfg.exchange.paper_balance, trade_from_ms=start)
    print(f"策略 {cfg.strategy.name} {cfg.strategy.params}，{cfg.contract.symbol} "
          f"{cfg.contract.duration_min} 分钟，仓位 {cfg.sizing.mode}")
    print(res.report())


def cmd_run(args):
    app = App(config_mod.load(args.config))
    app.engine.run()
    if app.engine.halted:
        sys.exit(1)


def cmd_web(args):
    cfg = config_mod.load(args.config)
    if args.port is not None:
        cfg.web.port = args.port
    serve(cfg)


def cmd_status(args):
    cfg = config_mod.load(args.config)
    store = Store(cfg.general.db_path)
    orders = [order for order in store.all() if order.exchange == "paper"]
    won = sum(order.status is OrderStatus.WON for order in orders)
    lost = sum(order.status is OrderStatus.LOST for order in orders)
    print(f"模拟单 {len(orders)} 笔，{won} 胜 {lost} 负，净盈亏 {sum(o.pnl for o in orders):+.2f}")
    for order in orders[-args.last:]:
        print(f"#{order.id} {order.symbol} {order.direction.value} {order.amount:g} "
              f"{order.duration_min}m {order.status.value} {order.pnl:+.2f}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ecquant", description="ClaudeQuant 事件合约模拟盘")
    sub = parser.add_subparsers(dest="cmd", required=True)

    download = sub.add_parser("download", help="下载币安公开 K 线")
    download.add_argument("--symbol", default="BTCUSDT")
    download.add_argument("--days", type=int, default=30)
    download.add_argument("--out", default="data/BTCUSDT-1m.csv")
    download.add_argument("--base-url", default="https://fapi.binance.com")
    download.add_argument("--klines-path", default="/fapi/v1/klines")
    download.set_defaults(fn=cmd_download)

    backtest = sub.add_parser("backtest", help="运行历史回测")
    backtest.add_argument("--config", default="config.toml")
    backtest.add_argument("--data", required=True)
    backtest.add_argument("--start", default="")
    backtest.add_argument("--end", default="")
    backtest.set_defaults(fn=cmd_backtest)

    run = sub.add_parser("run", help="运行模拟引擎")
    run.add_argument("--config", default="config.toml")
    run.set_defaults(fn=cmd_run)

    web = sub.add_parser("web", help="启动模拟盘控制台")
    web.add_argument("--config", default="config.toml")
    web.add_argument("--port", type=int)
    web.set_defaults(fn=cmd_web)

    status = sub.add_parser("status", help="查看模拟订单台账")
    status.add_argument("--config", default="config.toml")
    status.add_argument("--last", type=int, default=10)
    status.set_defaults(fn=cmd_status)

    sub.add_parser("strategies", help="列出内置策略").set_defaults(
        fn=lambda args: print("\n".join(sorted(REGISTRY)))
    )

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        args.fn(args)
    except (ValueError, FileNotFoundError, RuntimeError, NetworkError) as exc:
        parser.exit(1, f"错误：{exc}\n")
