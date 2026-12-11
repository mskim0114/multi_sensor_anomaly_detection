"""SFH bridge: compact items, resend after a broken stream, duplicates stored once, key check.

Run with ./jetson_deploy/run_python.sh -m unittest tests.test_sfh_bridge
"""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "jetson_deploy"))

from sfh import bridge  # noqa: E402

SNAP = {"sequence": 7, "tick_start_utc": "2026-12-09T00:00:07Z", "quality": {"invalid_reasons": []},
        "sensors": {"ntc": {"status": "ok", "values": {"temperature_c": 24.1234}},
                    "ct1": {"status": "error", "values": {"current_a_nominal": 9.9}},
                    "sps30": {"status": "ok", "values": {"pm1_0_ug_m3": 1.111, "pm2_5_ug_m3": 2.222,
                                                         "pm10_ug_m3": 3.333}},
                    "flir": {"status": "ok", "values": {"min_c": 20.0, "max_c": 30.0, "mean_c": 25.0}}}}


class ItemTests(unittest.TestCase):
    def test_sensor_item_keeps_every_ok_sensor_and_marks_the_others(self):
        item = bridge.sensor_item("run1", SNAP)
        self.assertEqual((item["seq"], item["valid"]), (7, True))
        self.assertEqual(item["sensors"]["ntc"], {"temperature_c": 24.1234})
        self.assertEqual(item["sensors"]["ct1"], "error")
        self.assertEqual(item["sensors"]["sps30"]["pm2_5_ug_m3"], 2.222)
        self.assertLess(len(json.dumps(item)), 1500)

    def test_thermal_item_is_reduced_and_reversible(self):
        import base64
        import numpy as np
        c = np.linspace(20.0, 40.0, 120 * 160, dtype=np.float64).reshape(120, 160)
        raw = np.round((c + 273.15) * 100).astype("<u2")
        preview = {"snapshot": {"sequence": 3, "tick_start_utc": "t"},
                   "thermal": {"encoding": "base64", "dtype": "<u2", "shape": [120, 160],
                               "data": base64.b64encode(raw.tobytes()).decode()}}
        item = bridge.thermal_item("run1", preview, 2)
        self.assertEqual((item["w"], item["h"], item["seq"]), (80, 60, 3))
        q = np.frombuffer(base64.b64decode(item["q"]), np.uint8).reshape(60, 80)
        back = item["lo"] + q * (item["hi"] - item["lo"]) / 255.0
        ref = c.reshape(60, 2, 80, 2).mean(axis=(1, 3))
        self.assertLess(float(abs(back - ref).max()), 0.1)

    def test_metrics_item_summarises_otlp_json(self):
        def gauge(name, value, **attrs):
            return {"name": name, "gauge": {"dataPoints": [{"asDouble": value, "timeUnixNano": "5",
                    "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attrs.items()]}]}}
        otlp = {"resourceMetrics": [
            {"resource": {"attributes": []}, "scopeMetrics": [{"metrics": [
                gauge("system.cpu.utilization", 0.8, state="idle", cpu="cpu0"),
                gauge("system.cpu.utilization", 0.6, state="idle", cpu="cpu1"),
                gauge("system.memory.utilization", 0.45, state="used")]}]},
            {"resource": {"attributes": [{"key": "process.executable.name", "value": {"stringValue": "python"}},
                                         {"key": "process.pid", "value": {"intValue": "42"}}]},
             "scopeMetrics": [{"metrics": [gauge("process.cpu.utilization", 0.03, state="user"),
                                           gauge("process.cpu.utilization", 0.01, state="system")]}]}]}
        item = bridge.metrics_item(otlp, top=5)
        self.assertEqual((item["cpu_busy"], item["mem_used"], item["top"]), (0.3, 0.45, [["python:42", 0.04]]))


class FrameTests(unittest.TestCase):
    """Binary frames (GET /stream?fmt=bin) decode back to the exact JSON payload. The decoder below is
    the one in the SFH app 0.0.5 and the KETI collector 1.1 (kept identical there)."""

    @staticmethod
    def decode(data: bytes) -> dict:
        import base64
        import struct
        import zlib
        (n,) = struct.unpack(">I", data[:4])
        assert n == len(data) - 4
        (hl,) = struct.unpack(">H", data[4:6])
        item, blob = json.loads(data[6:6 + hl]), data[6 + hl:]
        enc, field = item.pop("enc", None), item.pop("f", None)
        if enc == "zjson":
            item["p"] = json.loads(zlib.decompress(blob))
        elif enc == "b64":
            item["p"][field] = base64.b64encode(blob).decode()
        elif enc == "zb64":
            item["p"][field] = base64.b64encode(zlib.decompress(blob)).decode()
        elif enc == "u16p":
            d = zlib.decompress(blob)
            raw = bytearray(len(d))
            raw[0::2], raw[1::2] = d[:len(d) // 2], d[len(d) // 2:]
            item["p"][field] = base64.b64encode(bytes(raw)).decode()
        return item

    def test_every_kind_round_trips(self):
        import base64
        import numpy as np
        u16 = (np.arange(120 * 160) % 900 + 29000).astype("<u2").tobytes()
        payloads = [
            {"k": "s", "run": "r", "seq": 1, "v": {"ntc": 21.5}},
            {"k": "p", "run": "r", "n": 0},
            {"k": "m", "run": "r", "points": [["cpu", "a:1", {"x": 1}, 0.5]] * 200},
            {"k": "t", "run": "r", "w": 160, "h": 120, "bits": 16, "raw": base64.b64encode(u16).decode()},
            {"k": "t", "run": "r", "w": 80, "h": 60, "lo": 1.0, "hi": 2.0, "q": base64.b64encode(bytes(4800)).decode()},
            {"k": "i", "run": "r", "seq": 3, "jpeg": base64.b64encode(b"\xff\xd8jpeg").decode()},
            {"k": "d", "run": "r", "seq": 3, "unit": "mm", "png": base64.b64encode(b"\x89PNG").decode()},
        ]
        for p in payloads:
            cmd = {"op": "echo", "id": "r:" + p["k"], "p": p}
            data = bridge.encode_frame(cmd)
            self.assertEqual(self.decode(data), cmd, p["k"])
        big = bridge.encode_frame({"op": "echo", "id": "m", "p": payloads[2]})
        self.assertLess(len(big), len(json.dumps(payloads[2])) / 5)


class FullRateTests(unittest.TestCase):
    def test_thermal_16bit_is_lossless_at_step_1(self):
        import base64
        import numpy as np
        frame = (np.arange(120 * 160, dtype=np.uint16) % 4000 + 29000).reshape(120, 160)
        preview = {"thermal": {"encoding": "base64", "dtype": "<u2", "shape": [120, 160],
                               "data": base64.b64encode(frame.astype("<u2").tobytes()).decode()},
                   "snapshot": {"sequence": 7, "tick_start_utc": "t"}}
        item = bridge.thermal_item("r", preview, 1, 16)
        back = np.frombuffer(base64.b64decode(item["raw"]), dtype="<u2").reshape(item["h"], item["w"])
        self.assertEqual((item["w"], item["h"], item["bits"]), (160, 120, 16))
        self.assertTrue(np.array_equal(back, frame))

    def test_queue_byte_limit_drops_oldest(self):
        box = bridge.Outbox(1000, 30, limit_bytes=25_000)
        for i in range(5):
            box.put(f"x{i}", {"blob": "a" * 10_000})
        self.assertLessEqual(box.nbytes, 25_000)
        self.assertEqual([c["id"] for c in box.waiting], ["x3", "x4"])
        cmd = box.take(0.1)
        box.returned(cmd["id"])
        self.assertLess(box.nbytes, 15_000)


class OutboxTests(unittest.TestCase):
    def test_broken_stream_resends_in_order_and_duplicates_are_stored_once(self):
        box = bridge.Outbox(limit=10, resend_after_s=999)
        for i in range(3):
            box.put(f"id{i}", {"i": i})
        first = [box.take(0)["id"] for _ in range(3)]
        self.assertTrue(box.returned("id0"))
        box.stream_broke()
        again = [box.take(0)["id"] for _ in range(2)]
        self.assertEqual((first, again), (["id0", "id1", "id2"], ["id1", "id2"]))
        self.assertTrue(box.returned("id1"))
        self.assertFalse(box.returned("id1"), "second copy is a duplicate")

    def test_queue_is_bounded_oldest_dropped(self):
        box = bridge.Outbox(limit=2, resend_after_s=999)
        for i in range(4):
            box.put(f"id{i}", {})
        self.assertEqual([box.take(0)["id"] for _ in range(2)], ["id2", "id3"])


class HttpTests(unittest.TestCase):
    def test_stream_and_data_need_the_key_and_returned_items_are_written(self):
        tmp = Path(tempfile.mkdtemp(prefix="sfh_test_"))
        key = "k" * 43
        box = bridge.Outbox(limit=100, resend_after_s=999)
        returned = bridge.Returned(str(tmp / "ret"))
        stop = threading.Event()
        server = bridge.serve("127.0.0.1:0", bridge.make_public_handler({}, key, box, returned, stop))
        port = server.server_address[1]
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/stream", headers={"Authorization": "Bearer wrong"})
            self.assertEqual(conn.getresponse().status, 401)
            box.put("run:s:1", {"k": "s", "seq": 1})
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/stream", headers={"Authorization": "Bearer " + key})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            line = b""
            while not line.startswith(b"data: "):
                line = resp.readline()
            cmd = json.loads(line[6:])
            self.assertEqual((cmd["op"], cmd["id"]), ("echo", "run:s:1"))
            body = json.dumps({"sfh": "t", "v": "0.0.3", "tp": 2.0,
                               "items": [{"k": "echo", "id": cmd["id"], "t1": 1.0, "p": cmd["p"]}] * 2})
            post = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            post.request("POST", "/data", body=body, headers={"Authorization": "Bearer " + key,
                                                              "Content-Type": "application/json"})
            self.assertEqual(post.getresponse().status, 200)
            rows = [json.loads(x) for f in (tmp / "ret").glob("*.jsonl") for x in f.read_text().splitlines()]
            self.assertEqual([(r["id"], r["p"]["seq"]) for r in rows], [("run:s:1", 1)])
            box.put("run:s:2", {"k": "s", "seq": 2})
            time.sleep(1.5)                     # the open stream takes it in flight
            ack = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            ack.request("POST", "/ack", body=json.dumps({"ids": ["run:s:2", "run:s:2"]}),
                        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            self.assertEqual(ack.getresponse().status, 200)
            self.assertEqual({k: box.state()[k] for k in ("waiting", "inflight", "mb")},
                         {"waiting": 0, "inflight": 0, "mb": 0.0})
            rows = [x for f in (tmp / "ret").glob("*.jsonl") for x in f.read_text().splitlines()]
            self.assertEqual(len(rows), 1)       # acked items are not stored on the Jetson
        finally:
            stop.set()
            time.sleep(1.2)
            server.shutdown()


if __name__ == "__main__":
    unittest.main()
