"""从 data.binance.vision 公开归档批量下载 1 分钟 K 线（无需凭证，比 REST 分页快得多）。

整月用月度归档，当月剩余天数用日度归档。下载的 zip 缓存在 cache_dir，重复运行不重复下载。
U 本位合约路径 futures/um，现货路径 spot。归档按 UTC 日切分，当天的归档要次日才出现。
"""
from __future__ import annotations

import csv
import io
import logging
import os
import urllib.error
import urllib.request
import zipfile
from datetime import date, timedelta
from typing import Iterable, List, Optional

from .market import parse_kline_row
from .models import Candle

log = logging.getLogger("ecquant")

BASE = "https://data.binance.vision/data"
MARKETS = {"um": "futures/um", "spot": "spot"}


def _fetch(url: str, path: str, timeout: float = 60.0) -> bool:
    """下载到 path；归档不存在（404）返回 False。"""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise RuntimeError(f"下载失败 HTTP {e.code}: {url}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"下载失败: {url}: {e.reason}") from e
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return True


def _rows(path: str) -> Iterable[list]:
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            with z.open(name) as f:
                for row in csv.reader(io.TextIOWrapper(f, encoding="utf-8")):
                    if row and row[0].strip().lstrip("-").isdigit():   # 跳过表头
                        yield row


def _months(start: date, end: date) -> List[date]:
    out, cur = [], date(start.year, start.month, 1)
    while cur <= end:
        out.append(cur)
        cur = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
    return out


def download_klines(symbol: str, start: date, end: date, market: str = "um",
                    cache_dir: str = "data/vision-cache") -> List[Candle]:
    """[start, end] 两端含（UTC 日期）的 1 分钟 K 线，按时间升序、去重。"""
    if market not in MARKETS:
        raise ValueError(f"market 只能是 {sorted(MARKETS)}")
    symbol = symbol.upper()
    folder = os.path.join(cache_dir, market, symbol)
    os.makedirs(folder, exist_ok=True)
    prefix = f"{BASE}/{MARKETS[market]}"
    files: List[str] = []
    for m in _months(start, end):
        next_m = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
        name = f"{symbol}-1m-{m:%Y-%m}.zip"
        path = os.path.join(folder, name)
        whole_month = m >= date(start.year, start.month, 1) and next_m - timedelta(days=1) <= end
        if whole_month and _fetch(f"{prefix}/monthly/klines/{symbol}/1m/{name}", path):
            files.append(path)
            continue
        # 月度归档还没生成（当月）或只要部分日期：逐日下载
        d = max(m, start)
        while d < next_m and d <= end:
            name = f"{symbol}-1m-{d:%Y-%m-%d}.zip"
            path = os.path.join(folder, name)
            if _fetch(f"{prefix}/daily/klines/{symbol}/1m/{name}", path):
                files.append(path)
            else:
                log.info("归档不存在，跳过 %s", name)
            d += timedelta(days=1)
    lo = int(_ms(start))
    hi = int(_ms(end + timedelta(days=1)))
    seen = {}
    for path in files:
        for row in _rows(path):
            c = parse_kline_row(row)
            if lo <= c.ts < hi:
                seen[c.ts] = c
    return [seen[t] for t in sorted(seen)]


def _ms(d: date) -> float:
    from datetime import datetime, timezone
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000


def parse_date(text: Optional[str], default: date) -> date:
    return date.fromisoformat(text) if text else default
