"""行情：币安 U 本位合约公开 K 线（无需任何凭证），以及 CSV 读写。"""
from __future__ import annotations

import csv
import os
from typing import List, Optional

from .exchanges.http import HttpClient
from .models import MINUTE_MS, Candle

_MAX_LIMIT = 1000   # 现货接口上限 1000，合约 1500，取两者都支持的值


class MarketData:
    def __init__(self, base_url: str = "https://fapi.binance.com",
                 http: Optional[HttpClient] = None, klines_path: str = "/fapi/v1/klines"):
        """合约: fapi.binance.com + /fapi/v1/klines；
        现货镜像: data-api.binance.vision + /api/v3/klines（两者返回格式相同）。"""
        self.base_url = base_url.rstrip("/")
        self.klines_path = klines_path
        self.http = http or HttpClient()
        self._cache: dict = {}   # symbol -> 已收盘 K 线（连续、按时间升序）

    def klines(self, symbol: str, limit: int = 500, start_ms: Optional[int] = None,
               end_ms: Optional[int] = None) -> List[Candle]:
        params = {"symbol": symbol.upper(), "interval": "1m", "limit": min(limit, _MAX_LIMIT)}
        if start_ms is not None:
            params["startTime"] = start_ms
        if end_ms is not None:
            params["endTime"] = end_ms
        status, data = self.http.request("GET", self.base_url + self.klines_path, params=params)
        if status != 200 or not isinstance(data, list):
            raise RuntimeError(f"K 线请求失败 (HTTP {status}): {str(data)[:200]}")
        return [parse_kline_row(r) for r in data]

    def closed_candles(self, symbol: str, limit: int, now_ms: int) -> List[Candle]:
        """最近 limit 根已收盘的 1 分钟 K 线（剔除尚未走完的当前这根）。"""
        cached = self._cache.get(symbol, [])
        if len(cached) >= limit:
            # 增量更新：只取最近几根，能接上缓存就拼接
            fresh = [c for c in self.klines(symbol, 5) if c.ts + MINUTE_MS <= now_ms]
            if fresh and fresh[0].ts <= cached[-1].ts + MINUTE_MS:
                cached = cached + [c for c in fresh if c.ts > cached[-1].ts]
            else:
                cached = []      # 断档太久，重新拉全量
        if len(cached) < limit:
            start = now_ms - now_ms % MINUTE_MS - (limit + 1) * MINUTE_MS
            cached = [c for c in self.download(symbol, start, now_ms) if c.ts + MINUTE_MS <= now_ms]
        self._cache[symbol] = cached = cached[-limit:]
        return list(cached)

    def price_at(self, symbol: str, ts_ms: int) -> Optional[float]:
        """ts 所在分钟的开盘价，作为该时刻价格的近似；该分钟尚未出现则返回 None。"""
        minute = ts_ms - ts_ms % MINUTE_MS
        rows = self.klines(symbol, 1, start_ms=minute)
        if rows and rows[0].ts == minute:
            return rows[0].open
        return None

    def download(self, symbol: str, start_ms: int, end_ms: int) -> List[Candle]:
        out: List[Candle] = []
        cursor = start_ms
        while cursor < end_ms:
            batch = self.klines(symbol, _MAX_LIMIT, start_ms=cursor, end_ms=end_ms - 1)
            if not batch:
                break
            out.extend(batch)
            cursor = batch[-1].ts + MINUTE_MS
        return out


def parse_kline_row(r) -> Candle:
    """币安 K 线数组（REST 与 data.binance.vision 归档格式相同）-> Candle。

    字段: 开盘时间, 开, 高, 低, 收, 成交量, 收盘时间, 成交额, 笔数, 主动买入量, ...
    现货归档 2025 年起时间戳为微秒，这里统一成毫秒。
    """
    ts = int(r[0])
    if ts > 10 ** 14:
        ts //= 1000
    extra = len(r) > 9
    return Candle(ts, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]),
                  float(r[7]) if extra else 0.0, int(float(r[8])) if extra else 0,
                  float(r[9]) if extra else 0.0)


CSV_FIELDS = ["ts", "open", "high", "low", "close", "volume", "quote_volume", "trades",
              "taker_buy_volume"]


def save_csv(path: str, candles: List[Candle]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_FIELDS)
        for c in candles:
            w.writerow([c.ts, c.open, c.high, c.low, c.close, c.volume, c.quote_volume,
                        c.trades, c.taker_buy_volume])


def load_csv(path: str) -> List[Candle]:
    """读取 save_csv 写出的文件；旧格式（只有 OHLCV）也能读，缺的列记为 0。"""
    with open(path, "r", newline="", encoding="utf-8") as f:
        return [Candle(int(r["ts"]), float(r["open"]), float(r["high"]), float(r["low"]),
                       float(r["close"]), float(r.get("volume") or 0),
                       float(r.get("quote_volume") or 0), int(float(r.get("trades") or 0)),
                       float(r.get("taker_buy_volume") or 0))
                for r in csv.DictReader(f)]
