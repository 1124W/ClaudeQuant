"""通过本机或 SSH 转发访问的模拟盘控制台。"""
from __future__ import annotations

import hmac
import json
import logging
import math
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .engine import Engine
from .exchanges import PAPER_DURATIONS, PaperExchange
from .market import MarketData
from .models import Direction, OrderStatus
from .risk import RiskManager
from .sizing import build_sizer
from .store import Store
from .strategies import build_strategy

log = logging.getLogger("ecquant.web")
_INDEX = Path(__file__).with_name("web_static") / "index.html"
_HOSTS = {"127.0.0.1", "localhost"}
_COOKIE = "ecq_session"


class App:
    def __init__(self, cfg, market=None, clock_ms=None):
        self.cfg = cfg
        if cfg.contract.duration_min not in PAPER_DURATIONS:
            raise ValueError("模拟合约只支持 10 和 30 分钟")
        self.market = market if market is not None else MarketData(
            cfg.market.base_url, klines_path=cfg.market.klines_path
        )
        self.clock_ms = clock_ms if clock_ms is not None else lambda: time.time_ns() // 1_000_000
        self.store = Store(cfg.general.db_path)
        past = [order for order in self.store.all() if order.exchange == "paper"]
        settings = cfg.exchange
        balance = (settings.paper_balance + sum(order.pnl for order in past if order.settled)
                   - sum(order.amount for order in past if order.status is OrderStatus.OPEN))
        exchange = PaperExchange(self.market, settings.payout_ratio, settings.tie_is_loss,
                                 balance, clock_ms=self.clock_ms)
        strategy = build_strategy(cfg.strategy.name, cfg.contract.symbol,
                                  cfg.contract.duration_min, cfg.strategy.params)
        self.engine = Engine(exchange, self.market, strategy,
                             build_sizer(cfg.sizing, settings.payout_ratio), RiskManager(cfg.risk, settings.payout_ratio),
                             self.store, settings.payout_ratio, cfg.general.poll_seconds,
                             cfg.general.max_signal_age_sec, clock_ms=self.clock_ms)
        self.lock = threading.RLock()
        self.auto = False
        self.price = None
        self.password = os.environ.get("ECQUANT_WEB_PASSWORD") or cfg.web.password
        self.sessions: set[str] = set()
        self._stop = threading.Event()

    def tick(self):
        with self.lock:
            self.engine.settle_due()
            if self.auto and not self.engine.halted:
                self.engine.poll_strategy()

    def _loop(self):
        ticks = 0
        while not self._stop.is_set():
            try:
                self.tick()
                if ticks % 5 == 0:
                    self.price = None
                    self.price = self.market.price_at(self.cfg.contract.symbol, self.clock_ms())
            except Exception as exc:
                log.warning("模拟盘循环出错：%s", exc)
            ticks += 1
            self._stop.wait(self.cfg.general.poll_seconds)

    def place(self, body):
        try:
            direction = Direction(str(body.get("direction", "")).upper())
            amount = float(body.get("amount"))
            value = body.get("duration_min")
            duration = int(value)
            if float(value) != duration:
                raise ValueError()
        except (ValueError, TypeError, OverflowError):
            return 400, {"ok": False, "message": "请填写方向、金额和完整的到期分钟数"}
        if isinstance(body.get("amount"), bool) or not math.isfinite(amount) or amount <= 0:
            return 400, {"ok": False, "message": "模拟金额必须是大于零的有限数值"}
        if duration not in PAPER_DURATIONS:
            return 400, {"ok": False, "message": "支持 10 分钟和 30 分钟"}
        with self.lock:
            order = self.engine.manual_order(self.cfg.contract.symbol, direction, amount, duration)
            if order is None or order.status is not OrderStatus.OPEN:
                return 200, {"ok": False, "message": self.engine.last_reason or "模拟订单未开仓"}
        return 200, {
            "ok": True,
            "id": order.id,
            "message": f"模拟单 #{order.id} 已开仓 · {direction.value} · {amount:g} USDT · {duration} 分钟",
        }

    def set_kill(self, on):
        path = self.cfg.risk.kill_switch_file
        if not path:
            raise ValueError("未配置急停文件")
        with self.lock:
            flag = Path(path)
            if on:
                flag.parent.mkdir(parents=True, exist_ok=True)
                flag.touch()
            else:
                flag.unlink(missing_ok=True)

    def state(self):
        engine, cfg = self.engine, self.cfg
        with self.lock:
            orders = [o for o in self.store.all() if o.exchange == "paper"]
            risk = engine.risk
            risk_view = {
                "day_pnl": risk.day_pnl, "day_orders": risk.day_orders,
                "open_count": risk.open_count, "paused_until": risk.paused_until,
                "daily_loss_limit": cfg.risk.daily_loss_limit,
                "daily_max_orders": cfg.risk.daily_max_orders,
                "max_order_amount": cfg.risk.max_order_amount,
            }
            halted, auto, balance = engine.halted, self.auto, engine.exchange.balance()
            kill = bool(cfg.risk.kill_switch_file and Path(cfg.risk.kill_switch_file).exists())
        return {
            "now": self.clock_ms(), "live": False, "exchange": "paper",
            "symbol": cfg.contract.symbol, "durations": list(PAPER_DURATIONS),
            "default_duration": cfg.contract.duration_min, "default_amount": cfg.sizing.base_amount,
            "payout_ratio": cfg.exchange.payout_ratio, "breakeven": 1 / (1 + cfg.exchange.payout_ratio),
            "strategy": {"name": cfg.strategy.name, "params": cfg.strategy.params, "sizing": cfg.sizing.mode},
            "auto": auto, "halted": halted, "kill": kill, "balance": balance, "price": self.price,
            "risk": risk_view,
            "stats": {"won": sum(o.status is OrderStatus.WON for o in orders),
                      "lost": sum(o.status is OrderStatus.LOST for o in orders),
                      "pnl": sum(o.pnl for o in orders), "total": len(orders)},
            "orders": [{
                "id": o.id, "placed_ts": o.placed_ts, "expire_ts": o.expire_ts,
                "direction": o.direction.value, "amount": o.amount, "duration_min": o.duration_min,
                "status": o.status.value, "open_price": o.open_price, "close_price": o.close_price,
                "pnl": o.pnl, "strategy": o.strategy, "note": o.note,
            } for o in orders[-50:][::-1]],
        }


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ClaudeQuant"

        def log_message(self, fmt, *args):
            log.debug(fmt, *args)

        def _send(self, code, body, content_type, headers=None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, data, headers=None):
            body = json.dumps(data, ensure_ascii=False).encode()
            self._send(code, body, "application/json; charset=utf-8", headers)

        def _error(self, code, message):
            self._json(code, {"ok": False, "message": message})

        def _local(self):
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            return host.partition(":")[0] in _HOSTS and origin in (None, f"http://{host}")

        def _authed(self):
            if not app.password:
                return True
            for part in self.headers.get("Cookie", "").split(";"):
                key, _, value = part.strip().partition("=")
                if key == _COOKIE and value in app.sessions:
                    return True
            return False

        def _body(self):
            if self.headers.get_content_type() != "application/json":
                return None
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    return None
                data = json.loads(self.rfile.read(size))
            except (ValueError, UnicodeError):
                return None
            return data if isinstance(data, dict) else None

        def do_GET(self):
            if not self._local():
                return self._error(403, "请使用本机地址")
            path = self.path.partition("?")[0]
            if path == "/":
                return self._send(200, _INDEX.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/state":
                if not self._authed():
                    return self._error(401, "请登录控制台")
                return self._json(200, app.state())
            self._error(404, "页面不存在")

        def do_POST(self):
            if not self._local():
                return self._error(403, "请使用本机地址")
            path = self.path.partition("?")[0]
            if path != "/api/auth" and not self._authed():
                return self._error(401, "请登录控制台")
            body = self._body()
            if body is None:
                return self._error(415, "请提交 JSON 对象")
            if path == "/api/auth":
                password = str(body.get("password", ""))
                if app.password and hmac.compare_digest(password.encode(), app.password.encode()):
                    session = secrets.token_urlsafe(32)
                    app.sessions.add(session)
                    return self._json(200, {"ok": True}, {
                        "Set-Cookie": f"{_COOKIE}={session}; HttpOnly; SameSite=Strict; Path=/"
                    })
                return self._error(401, "密码错误")
            if path == "/api/order":
                return self._json(*app.place(body))
            if path in ("/api/auto", "/api/kill"):
                on = body.get("on")
                if not isinstance(on, bool):
                    return self._error(400, "开关值必须为布尔值")
                if path == "/api/auto":
                    with app.lock:
                        app.auto = on
                    message = "自动模拟策略已开启" if on else "自动模拟策略已停止"
                else:
                    try:
                        app.set_kill(on)
                    except ValueError as exc:
                        return self._error(400, str(exc))
                    message = "急停已开启" if on else "急停已解除"
                return self._json(200, {"ok": True, "message": message})
            if path == "/api/halt/clear":
                with app.lock:
                    reason = app.engine.clear_halt()
                return self._json(200, {"ok": reason is None, "message": reason or "已解除停机"})
            self._error(404, "页面不存在")

    return Handler


def serve(cfg):
    host, port = cfg.web.host, cfg.web.port
    if host not in _HOSTS:
        raise ValueError("控制台仅监听 127.0.0.1 或 localhost")
    app = App(cfg)
    server = ThreadingHTTPServer((host, port), make_handler(app))
    worker = threading.Thread(target=app._loop, daemon=True, name="paper-engine")
    worker.start()
    log.info("ClaudeQuant 模拟控制台 http://%s:%d", host, server.server_port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app._stop.set()
        server.server_close()
