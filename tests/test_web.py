import http.client
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from ecquant.config import from_dict
from ecquant.exchanges import NetworkError
from ecquant.models import MINUTE_MS
from ecquant.web import App, make_handler


class WebTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        self.now = 60 * MINUTE_MS
        self.cfg = from_dict({
            "general": {"db_path": str(directory / "orders.db")},
            "exchange": {"payout_ratio": 0.85},
            "risk": {"kill_switch_file": str(directory / "STOP"), "max_open_orders": 4},
        })
        self.app = App(self.cfg, market=self, clock_ms=lambda: self.now)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.app))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.port = server.server_port
        self.addCleanup(self.app.store.db.close)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def price_at(self, symbol, timestamp):
        return 100 + timestamp // MINUTE_MS

    def request(self, method, path, body=None, headers=None):
        request_headers = {"Content-Type": "application/json"}
        request_headers.update(headers or {})
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None, request_headers)
            result = conn.getresponse()
            raw = result.read()
            if result.getheader("Content-Type").startswith("application/json"):
                raw = json.loads(raw)
            return result.status, raw, result.getheader("Set-Cookie")
        finally:
            conn.close()

    def test_console_open_and_settle_both_directions_and_periods(self):
        self.assertIn(b"ClaudeQuant", self.request("GET", "/")[1])
        initial = self.request("GET", "/api/state")[1]
        self.assertEqual((initial["exchange"], initial["live"], initial["auto"]), ("paper", False, False))
        for duration in (10, 30):
            for direction in ("LONG", "SHORT"):
                status, body, _ = self.request("POST", "/api/order", {
                    "direction": direction, "amount": 5, "duration_min": duration,
                })
                self.assertEqual(status, 200)
                self.assertTrue(body["ok"], body)
        self.assertEqual(self.request("GET", "/api/state")[1]["balance"], 980)
        self.now += 10 * MINUTE_MS + 4_000
        self.app.tick()
        orders = self.request("GET", "/api/state")[1]["orders"]
        self.assertEqual({o["status"] for o in orders if o["duration_min"] == 10}, {"WON", "LOST"})
        self.assertEqual({o["status"] for o in orders if o["duration_min"] == 30}, {"OPEN"})
        self.now += 20 * MINUTE_MS
        self.app.tick()
        final = self.request("GET", "/api/state")[1]
        self.assertEqual(final["stats"], {"won": 2, "lost": 2, "pnl": -1.5, "total": 4})
        self.assertAlmostEqual(final["balance"], 998.5)
        restarted = App(self.cfg, market=self, clock_ms=lambda: self.now)
        self.addCleanup(restarted.store.db.close)
        self.assertEqual(restarted.state()["stats"], final["stats"])
        self.assertEqual(restarted.state()["balance"], final["balance"])

    def test_failed_public_quote_does_not_debit_or_create_unknown_order(self):
        order = {"direction": "LONG", "amount": 5, "duration_min": 10}
        with patch.object(self, "price_at", side_effect=NetworkError("timeout")):
            self.assertFalse(self.request("POST", "/api/order", order)[1]["ok"])
        state = self.request("GET", "/api/state")[1]
        self.assertIsNone(state["halted"])
        self.assertEqual(state["balance"], 1000)
        self.assertEqual(state["orders"][0]["status"], "REJECTED")
        self.assertTrue(self.request("POST", "/api/order", order)[1]["ok"])

    def test_access_validation_and_kill_switch(self):
        order = {"direction": "LONG", "amount": 5, "duration_min": 10}
        self.assertEqual(self.request("GET", "/api/state", headers={"Host": "example.invalid"})[0], 403)
        self.assertEqual(self.request("POST", "/api/order", order, {"Origin": "https://example.invalid"})[0], 403)
        self.assertEqual(self.request("POST", "/api/order", {**order, "amount": "infinity"})[0], 400)
        self.assertEqual(self.request("POST", "/api/order", {**order, "duration_min": 10.9})[0], 400)
        self.assertEqual(self.request("POST", "/api/order", order, {"Content-Type": "text/plain"})[0], 415)
        self.assertTrue(self.request("POST", "/api/kill", {"on": True})[1]["ok"])
        self.assertFalse(self.request("POST", "/api/order", order)[1]["ok"])
        self.assertTrue(self.request("POST", "/api/kill", {"on": False})[1]["ok"])
        self.app.password = "test"
        self.assertEqual(self.request("GET", "/api/state")[0], 401)
        status, _, cookie = self.request("POST", "/api/auth", {"password": "test"})
        self.assertEqual(status, 200)
        self.assertEqual(self.request("GET", "/api/state", headers={"Cookie": cookie.split(";")[0]})[0], 200)
