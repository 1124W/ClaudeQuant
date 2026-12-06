"""SQLite 订单台账。"""
from __future__ import annotations

import os
import sqlite3
import threading
from typing import Iterable, List

from .models import Direction, Order, OrderStatus

_COLS = ["exchange", "exchange_order_id", "symbol", "direction", "amount", "duration_min",
         "payout_ratio", "placed_ts", "expire_ts", "strategy", "status", "open_price",
         "close_price", "pnl", "note"]


def _values(o: Order) -> list:
    return [o.exchange, o.exchange_order_id, o.symbol, o.direction.value, o.amount,
            o.duration_min, o.payout_ratio, o.placed_ts, o.expire_ts, o.strategy,
            o.status.value, o.open_price, o.close_price, o.pnl, o.note]


class Store:
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.RLock()   # 网页服务下多线程共用一个连接
        self.db.row_factory = sqlite3.Row
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS orders (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "exchange TEXT, exchange_order_id TEXT, symbol TEXT, direction TEXT, amount REAL, "
            "duration_min INTEGER, payout_ratio REAL, placed_ts INTEGER, expire_ts INTEGER, "
            "strategy TEXT, status TEXT, open_price REAL, close_price REAL, pnl REAL, note TEXT)")
        self.db.commit()

    def add(self, o: Order) -> Order:
        with self.lock:
            cur = self.db.execute(
                f"INSERT INTO orders ({','.join(_COLS)}) VALUES ({','.join('?' * len(_COLS))})",
                _values(o))
            self.db.commit()
        o.id = cur.lastrowid
        return o

    def update(self, o: Order) -> None:
        with self.lock:
            self.db.execute(
                f"UPDATE orders SET {','.join(c + '=?' for c in _COLS)} WHERE id=?",
                _values(o) + [o.id])
            self.db.commit()

    @staticmethod
    def _order(r: sqlite3.Row) -> Order:
        return Order(
            exchange=r["exchange"], symbol=r["symbol"], direction=Direction(r["direction"]),
            amount=r["amount"], duration_min=r["duration_min"], payout_ratio=r["payout_ratio"],
            placed_ts=r["placed_ts"], expire_ts=r["expire_ts"], strategy=r["strategy"],
            status=OrderStatus(r["status"]), exchange_order_id=r["exchange_order_id"],
            open_price=r["open_price"], close_price=r["close_price"], pnl=r["pnl"],
            note=r["note"] or "", id=r["id"])

    def by_status(self, statuses: Iterable[OrderStatus], exchange: str = "") -> List[Order]:
        vals = [s.value for s in statuses]
        sql = f"SELECT * FROM orders WHERE status IN ({','.join('?' * len(vals))})"
        if exchange:
            sql += " AND exchange=?"
            vals.append(exchange)
        return self._query(sql + " ORDER BY id", vals)

    def _query(self, sql: str, vals=()) -> List[Order]:
        with self.lock:
            return [self._order(r) for r in self.db.execute(sql, vals).fetchall()]

    def since(self, ts_ms: int, exchange: str = "") -> List[Order]:
        sql, vals = "SELECT * FROM orders WHERE placed_ts>=?", [ts_ms]
        if exchange:
            sql += " AND exchange=?"
            vals.append(exchange)
        return self._query(sql + " ORDER BY id", vals)

    def all(self) -> List[Order]:
        return self._query("SELECT * FROM orders ORDER BY id")
