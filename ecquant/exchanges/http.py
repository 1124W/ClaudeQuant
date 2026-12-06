"""极简 HTTP 客户端（仅标准库）。transport 可注入，便于离线测试。"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional, Tuple

# transport(method, url, headers, body, timeout) -> (status_code, body_bytes)
Transport = Callable[[str, str, dict, Optional[bytes], float], Tuple[int, bytes]]


class NetworkError(Exception):
    """请求未得到响应（超时、断连）。对下单请求而言，结果不明。"""


def urllib_transport(method: str, url: str, headers: dict,
                     body: Optional[bytes], timeout: float) -> Tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise NetworkError(str(e)) from e


class HttpClient:
    def __init__(self, transport: Optional[Transport] = None, timeout: float = 10.0,
                 user_agent: str = "ecquant/0.1"):
        self.transport = transport or urllib_transport
        self.timeout = timeout
        self.user_agent = user_agent

    def request(self, method: str, url: str, *, headers: Optional[dict] = None,
                params: Optional[dict] = None, json_body: Optional[dict] = None,
                form: Optional[dict] = None) -> Tuple[int, object]:
        """返回 (HTTP 状态码, 解析后的 JSON；无法解析时为原始文本)。"""
        if params:
            url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        h = {"user-agent": self.user_agent, "accept": "application/json"}
        body = None
        if json_body is not None:
            body = json.dumps(json_body, separators=(",", ":")).encode()
            h["content-type"] = "application/json"
        elif form is not None:
            body = urllib.parse.urlencode(form).encode()
            h["content-type"] = "application/x-www-form-urlencoded"
        h.update(headers or {})
        status, raw = self.transport(method, url, h, body, self.timeout)
        text = raw.decode("utf-8", errors="replace")
        try:
            return status, json.loads(text)
        except ValueError:
            return status, text
