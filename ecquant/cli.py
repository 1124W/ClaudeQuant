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
                       RiskManager(cfg.risk, cfg.exchange.payout_ratio), cfg.exchange.payout_ratio, cfg.exchange.tie_is_loss,
                       cfg.exchange.paper_balance, trade_from_ms=start)
    print(f"策略 {cfg.strategy.name} {cfg.strategy.params}，{cfg.contract.symbol} "
          f"{cfg.contract.duration_min} 分钟，仓位 {cfg.sizing.mode}")
    print(res.report())


def cmd_download_vision(args):
    from datetime import date, timedelta
    from .vision import download_klines, parse_date
    end = parse_date(args.end, date.today() - timedelta(days=1))
    start = parse_date(args.start, end - timedelta(days=args.days))
    print(f"从 data.binance.vision 下载 {args.symbol} {start} ~ {end} 1m K 线 ...")
    candles = download_klines(args.symbol, start, end, args.market, args.cache)
    save_csv(args.out, candles)
    print(f"已保存 {len(candles)} 根到 {args.out}")


def cmd_train_aqt(args):
    from .aqt import train
    candles = load_csv(args.data)
    pool = []
    for item in args.pool or []:
        sym, _, path = item.partition("=")
        if not path:
            raise ValueError("--pool 格式为 SYMBOL=文件路径")
        pool.append((sym.upper(), load_csv(path)))
    result = train.run(candles, args.symbol.upper(), args.horizon, args.val_start, args.test_start,
                       payout=args.payout, capacity=args.capacity,
                       band=(args.min_per_day, args.max_per_day), kind=args.model, pool=pool,
                       refit=not args.no_refit, threads=args.threads,
                       filter_margin=args.filter_margin)
    train.save(result, args.out)
    text = train.report(result)
    print(text)
    if args.report:
        with open(args.report, "a", encoding="utf-8") as f:
            f.write(text + "\n\n")
    print(f"模型已保存到 {args.out}")


def cmd_walkforward_aqt(args):
    import json
    import os
    from .aqt import walkforward
    candles = load_csv(args.data)
    pool = []
    for item in args.pool or []:
        sym, _, path = item.partition("=")
        if not path:
            raise ValueError("--pool 格式为 SYMBOL=文件路径")
        pool.append((sym.upper(), load_csv(path)))
    result = walkforward.run(candles, args.symbol.upper(), args.horizon, args.first_test,
                             args.step_months, args.val_months, args.payout, args.capacity,
                             (args.min_per_day, args.max_per_day), args.model, pool, args.threads,
                             args.filter_margin)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    text = walkforward.report(result)
    print(text)
    if args.report:
        with open(args.report, "a", encoding="utf-8") as f:
            f.write(text + "\n\n")


def cmd_export_aqt(args):
    from .aqt import export as E
    if args.refit:
        E.refit_boosters(args.boosters, args.data_dir)
    E.build(args.out, args.boosters, data_dir=args.data_dir, seed_days=args.seed_days)


def cmd_aqt_status(args):
    from datetime import datetime, timezone
    from .aqt.strategy import Aqt
    md = MarketData(args.base_url, klines_path=args.klines_path)
    now = int(time.time() * 1000)
    names = {"f_regime": "波动", "f_shock": "冲击"}
    tiers = "低中高"
    for sym in [s.upper() for s in args.symbol]:
        strategies = [Aqt(sym, h) for h in args.horizon]
        need = max(s.lookback for s in strategies)
        print(f"拉取 {sym} 最近 {need} 根 1m K 线 ...")
        candles = md.closed_candles(sym, need, now)
        for st in strategies:
            r = st.status(candles[-st.lookback:])
            when = datetime.fromtimestamp((r["ts"] + 60_000) / 1000, tz=timezone.utc)
            if r["score"] is None:
                print(f"{sym} {st.duration_min:>2}m  最新 K 线未就绪（数据缺口或预热不足）")
                continue
            filt = "，".join(f"{names.get(k, k)}{tiers[v['tier']]}档{'' if v['allowed'] else '(禁用)'}"
                            for k, v in r["filters"].items())
            rank = f"{r['rank']:.2%}" if r["rank"] is not None else "-"
            print(f"{sym} {st.duration_min:>2}m  {when:%m-%d %H:%M} UTC  价格 {r['close']:.2f}  "
                  f"评分 {r['score']:.4f}  阈值 [{r['lo']:.4f}, {r['hi']:.4f}]  "
                  f"窗口分位 {rank}（做多需 >= {r['q']:.2%}，做空需 <= {1 - r['q']:.2%}）  {filt}")
            print(f"        -> {r['signal'] + ' ' + r['reason'] if r['signal'] else '不出手'}")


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

    vision = sub.add_parser("download-vision", help="从 data.binance.vision 批量下载 1m K 线")
    vision.add_argument("--symbol", default="BTCUSDT")
    vision.add_argument("--start", default="", help="起始日期 YYYY-MM-DD（UTC）")
    vision.add_argument("--end", default="", help="结束日期（含），默认昨天")
    vision.add_argument("--days", type=int, default=365, help="未给 --start 时向前取的天数")
    vision.add_argument("--market", default="um", choices=["um", "spot"])
    vision.add_argument("--cache", default="data/vision-cache")
    vision.add_argument("--out", default="data/BTCUSDT-1m.csv")
    vision.set_defaults(fn=cmd_download_vision)

    tr = sub.add_parser("train-aqt", help="训练并评估 AQT 选择性预测模型")
    tr.add_argument("--data", required=True, help="download/download-vision 生成的 CSV")
    tr.add_argument("--symbol", default="BTCUSDT")
    tr.add_argument("--horizon", type=int, default=10, help="到期分钟数，如 10 或 30")
    tr.add_argument("--val-start", required=True, help="验证集起始日期（UTC）")
    tr.add_argument("--test-start", required=True, help="测试集起始日期（UTC）")
    tr.add_argument("--payout", type=float, default=0.8, help="净回报率，赢一单得 payout 倍本金")
    tr.add_argument("--capacity", type=int, default=5, help="同时持有上限 C")
    tr.add_argument("--min-per-day", type=float, default=10.0)
    tr.add_argument("--max-per-day", type=float, default=12.0)
    tr.add_argument("--model", default="lgbm", choices=["lgbm", "logreg"])
    tr.add_argument("--pool", action="append", help="合并训练的其他品种，SYMBOL=CSV，可重复")
    tr.add_argument("--no-refit", action="store_true", help="测试前不在训练+验证上重训")
    tr.add_argument("--filter-margin", type=float, default=0.0,
                    help="过滤档位需高于盈亏平衡多少才保留")
    tr.add_argument("--threads", type=int, default=0)
    tr.add_argument("--out", required=True, help="模型 JSON 输出路径")
    tr.add_argument("--report", default="", help="把 Markdown 报告追加到这个文件")
    tr.set_defaults(fn=cmd_train_aqt)

    wf = sub.add_parser("walkforward-aqt", help="AQT 滚动重训回测（定期重训 + 重新选参）")
    wf.add_argument("--data", required=True)
    wf.add_argument("--symbol", default="BTCUSDT")
    wf.add_argument("--horizon", type=int, default=10)
    wf.add_argument("--first-test", required=True, help="第一个测试段起始日期（月初）")
    wf.add_argument("--step-months", type=int, default=3, help="重训间隔（月）")
    wf.add_argument("--val-months", type=int, default=6, help="选参用的验证期长度（月）")
    wf.add_argument("--payout", type=float, default=0.8)
    wf.add_argument("--capacity", type=int, default=5)
    wf.add_argument("--min-per-day", type=float, default=10.0)
    wf.add_argument("--max-per-day", type=float, default=12.0)
    wf.add_argument("--model", default="lgbm", choices=["lgbm", "logreg"])
    wf.add_argument("--pool", action="append", help="合并训练的其他品种，SYMBOL=CSV，可重复")
    wf.add_argument("--filter-margin", type=float, default=0.0)
    wf.add_argument("--threads", type=int, default=0)
    wf.add_argument("--out", required=True, help="结果 JSON 输出路径")
    wf.add_argument("--report", default="", help="把 Markdown 报告追加到这个文件")
    wf.set_defaults(fn=cmd_walkforward_aqt)

    ex = sub.add_parser("export-aqt", help="把 AQT 模型导出成纯标准库推理包（LightGBM 文本模型 + 种子评分 + 校验样本）")
    ex.add_argument("--out", required=True, help="输出目录（同时生成同名 .zip）")
    ex.add_argument("--boosters", required=True, help="LightGBM 文本模型目录（{SYM}_{H}m-model-{seed}.txt）")
    ex.add_argument("--refit", action="store_true", help="先按打包模型的设置重训并保存文本模型（与打包模型逐位核对）")
    ex.add_argument("--data-dir", default="data")
    ex.add_argument("--seed-days", type=int, default=30)
    ex.set_defaults(fn=cmd_export_aqt)

    st = sub.add_parser("aqt-status", help="查看 AQT 模型当前评分、当天阈值和是否出手")
    st.add_argument("--symbol", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    st.add_argument("--horizon", nargs="+", type=int, default=[10, 30])
    st.add_argument("--base-url", default="https://fapi.binance.com")
    st.add_argument("--klines-path", default="/fapi/v1/klines")
    st.set_defaults(fn=cmd_aqt_status)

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
