#!/usr/bin/env python3
"""SFH bridge: live acquisition data -> SFH app (app 131) -> back to KETI, over HTTPS only.

Speaks the "Route 2" protocol of the AIADWS SFH test app 0.0.3 (meetings/2026-12_SFH-Training/.test/
app_0.0.3/agent.py, decided at the SFH training on 2026-12-08). The app on the SFH opens OUTBOUND
HTTPS connections to this relay; nothing has to reach into the factory network:

    collector snapshots.jsonl ─┐
    zed/people_SS.jsonl ───────┼─▶ bridge queue ─GET /stream (SSE)─▶ SFH app ─POST /data─▶ bridge
    otelcol tee (optional) ────┘                                                          └▶ returned/*.jsonl

* Every item is sent as an ``echo`` command ``{"op":"echo","id":..,"p":<compact item>}``; the app stamps
  its receive time ``t1`` and posts it back. What comes back is written to ``returned/YYYY-MM-DD.jsonl``
  (proof the SFH app received it; later the KETI server stores it).
* Items sent over a stream that broke before they came back are sent again on the next stream; an
  item that comes back twice is stored once.
* Two ports. PUBLIC (``listen``, put a TLS tunnel or reverse proxy in front): only /stream and /data,
  Bearer key required. LOCAL (``local_listen``, loopback): /v1/metrics (OTLP/HTTP JSON tee from the
  Siemens collector, optional) and /status.
* App 0.0.4 and later post the data to the KETI collector (석우 PC) instead and send only the ids
  back here: ``POST /ack {"ids":[..]}``. Those count as returned; nothing is written on the Jetson.
* What is sent is set in ``sfh.json`` (DEFAULTS below): sensor values (1 Hz, every sensor), thermal
  (8-bit reduced or 16-bit raw), people metadata (ZED AI lines), metric summaries or full metrics, and,
  since 2026-12-11 with the user's approval, ZED camera JPEG and depth PNG from the recorder's live frame.
* ``GET /stream?fmt=bin`` (app 0.0.5+): the same items as compressed binary frames (see ``encode_frame``).
* Standard library only. It reads the run directory; it never writes into it.

usage: bridge.py run | status | key
"""
from __future__ import annotations

import collections
import datetime as dt
import hmac
import http.server
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from zedcap import control as zed_control  # noqa: E402  (standard library only)


def live_preview_path(run_dir: Path) -> Path:
    """The collector's RAM preview file for run_dir (sensors/live.py; imported late: it needs numpy)."""
    from sensors.live import preview_path
    return preview_path(Path(run_dir))

VERSION = "1.3.0"
CONFIG_PATH = Path("~/.config/factory_safety/sfh.json").expanduser()
DEFAULTS = {
    "enabled": True,
    "listen": "127.0.0.1:7843",            # public side: behind the TLS tunnel / reverse proxy
    "local_listen": "127.0.0.1:7844",      # loopback only: /v1/metrics tee, /status
    "key_file": "~/.config/factory_safety/sfh_relay.key",
    "roots": [str(ROOT.parent / "dataset"), str(ROOT / "results" / "sensor_collection")],
    "send_sensors": True,
    "send_people": True,
    "send_metrics": True,
    "sensor_every_s": 1,                   # 1 = every collector tick
    "send_thermal": True,                  # thermal image, reduced (see thermal_item)
    "thermal_every_s": 2,                  # one thermal image every N seconds (0 = never)
    "thermal_step": 2,                     # 160x120 -> 80x60 (2x2 mean)
    "thermal_bits": 8,                     # 8 = scaled to the frame's min..max; 16 = raw collector units (K x 100)
    "metrics_top": 5,                      # processes listed in a metric summary
    "metrics_full": False,                 # True: every Siemens data point (not only the summary)
    "send_images": False,                  # ZED left JPEG from the recorder's live frame (zedcap live_every_s)
    "send_depth": False,                   # ZED depth PNG (mm) from the same live frame, when depth is on
    "queue_items": 20000,                  # items waiting for the app; oldest dropped beyond this
    "queue_mb": 100,                       # ... or beyond this many MB queued + in flight (images are large);
                                           # keeps the process well inside its MemoryMax=300M (200 MB measured 291 MB)
    "resend_after_s": 600,                 # in-flight items not acked after this are sent again (a broken
                                           # stream resends at once; 30 s caused duplicate floods when the
                                           # SFH->PC leg was slower than the Jetson->SFH leg, 2026-12-11)
    "returned_dir": str(ROOT / "results" / "sfh_returned"),
}
KEEPALIVE_S = 15
STATS = collections.Counter()
LAST: dict = {}
STATE = {"started_utc": None, "agent": None, "agent_seen": None, "stream_open": False, "run": None}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def load_config(path: Path = CONFIG_PATH) -> dict:
    config = dict(DEFAULTS)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            config.update({k: v for k, v in raw.items() if k in DEFAULTS})
    except FileNotFoundError:
        pass
    return config


def read_key(config: dict) -> str:
    return Path(config["key_file"]).expanduser().read_text(encoding="ascii").strip()


def r(value, digits):
    return None if value is None else round(float(value), digits)


# --------------------------------------------------------------------------- compact items
SKIP_KEYS = ("monotonic_ns", "_sequence", "shape")


def sensor_item(run_id: str, snap: dict) -> dict:
    """One collector snapshot -> about 1 kB: every sensor whose status is ok with all of its values
    (acquisition clock fields left out), every other sensor as its status string only."""
    sensors = {}
    for name, sensor in (snap.get("sensors") or {}).items():
        if not isinstance(sensor, dict):
            continue
        if sensor.get("status") != "ok":
            sensors[name] = sensor.get("status") or "unknown"
            continue
        values = {}
        for key, value in (sensor.get("values") or {}).items():
            if any(key.endswith(x) for x in SKIP_KEYS):
                continue
            if isinstance(value, bool) or value is None:
                values[key] = value
            elif isinstance(value, (int, float)):
                values[key] = r(value, 4) if isinstance(value, float) else value
        sensors[name] = values
    quality = snap.get("quality") or {}
    return {"k": "s", "run": run_id, "seq": snap.get("sequence"), "t": snap.get("tick_start_utc"),
            "jit_ms": r(snap.get("tick_jitter_ms"), 1), "valid": not quality.get("invalid_reasons"),
            "bad": quality.get("invalid_reasons") or None, "sensors": sensors}


# --------------------------------------------------------------------------- binary frames
# GET /stream?fmt=bin (app 0.0.5+). Each frame: u32 big-endian length of the rest, u16 big-endian header
# length, header JSON, blob. The header is the item without its large field; "enc" says how the blob
# rebuilds it (the app and the KETI collector decode with the same rules, so stored records are identical
# to the JSON stream):  zjson: p = JSON of zlib(blob)   b64: p[f] = base64(blob)
#   zb64: p[f] = base64(zlib(blob))   u16p: p[f] = base64(interleave(zlib(blob)))  (16-bit byte planes)
FRAME_TYPE = "application/x-keti-frames"


def frame(header: dict, blob: bytes = b"") -> bytes:
    import struct
    h = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack(">IH", 2 + len(h) + len(blob), len(h)) + h + blob


def encode_frame(cmd: dict) -> bytes:
    """One queued command -> one compressed binary frame (lossless)."""
    import base64
    import zlib
    p = cmd.get("p") or {}
    k = p.get("k")
    head = {key: v for key, v in cmd.items() if key != "p"}
    if k == "m":                               # Siemens metrics: JSON compresses about 10x
        return frame({**head, "p": {"k": "m"}, "enc": "zjson"},
                     zlib.compress(json.dumps(p, separators=(",", ":")).encode(), 6))
    for kind, field in (("i", "jpeg"), ("d", "png")):   # already compressed: just drop base64 (-25 %)
        if k == kind and field in p:
            return frame({**head, "p": {x: v for x, v in p.items() if x != field}, "enc": "b64", "f": field},
                         base64.b64decode(p[field]))
    if k == "t" and "raw" in p:                # 16-bit thermal: low/high byte planes + zlib, about 2.3x
        b = base64.b64decode(p["raw"])
        return frame({**head, "p": {x: v for x, v in p.items() if x != "raw"}, "enc": "u16p", "f": "raw"},
                     zlib.compress(b[0::2] + b[1::2], 6))
    if k == "t" and "q" in p:
        return frame({**head, "p": {x: v for x, v in p.items() if x != "q"}, "enc": "zb64", "f": "q"},
                     zlib.compress(base64.b64decode(p["q"]), 6))
    return frame(cmd)                          # small items (sensors, people) as they are


def thermal_item(run_id: str, preview: dict, step: int, bits: int = 8) -> dict | None:
    """Latest FLIR frame from the collector's live preview -> (160/step)x(120/step), 8-bit between
    its own min and max (about 4.8 kB raw at step 2). Celsius = lo + q * (hi - lo) / 255."""
    import base64
    import numpy as np
    th = preview.get("thermal") or {}
    if th.get("encoding") != "base64" or th.get("dtype") != "<u2" or len(th.get("shape") or []) != 2:
        return None
    h, w = (int(x) for x in th["shape"])
    frame = np.frombuffer(base64.b64decode(th["data"]), dtype="<u2")
    if frame.size != h * w:
        return None
    step = max(1, int(step))
    snap = preview.get("snapshot") or {}
    if int(bits) == 16:                       # raw collector units: Celsius = v / 100 - 273.15
        u = frame.reshape(h, w)
        if step > 1:
            u = u[: h - h % step, : w - w % step].reshape(h // step, step, w // step, step).mean(axis=(1, 3))
            u = np.round(u).astype("<u2")
        return {"k": "t", "run": run_id, "seq": snap.get("sequence"), "t": snap.get("tick_start_utc"),
                "w": int(u.shape[1]), "h": int(u.shape[0]), "bits": 16, "unit": "K*100",
                "raw": base64.b64encode(np.ascontiguousarray(u, dtype="<u2").tobytes()).decode("ascii")}
    c = frame.reshape(h, w).astype(np.float32) / 100.0 - 273.15
    c = c[: h - h % step, : w - w % step].reshape(h // step, step, w // step, step).mean(axis=(1, 3))
    lo, hi = float(c.min()), float(c.max())
    q = np.zeros(c.shape, np.uint8) if hi - lo < 1e-6 else np.round((c - lo) * (255.0 / (hi - lo))).astype(np.uint8)
    return {"k": "t", "run": run_id, "seq": snap.get("sequence"), "t": snap.get("tick_start_utc"),
            "w": int(c.shape[1]), "h": int(c.shape[0]), "lo": round(lo, 2), "hi": round(hi, 2),
            "q": base64.b64encode(q.tobytes()).decode("ascii")}


def people_item(run_id: str, line: dict) -> dict:
    return {"k": "p", "run": run_id, "tick": line.get("tick"), "img_ns": line.get("image_timestamp_ns"),
            "n": line.get("n"), "people": line.get("people")}


def _attrs(items) -> dict:
    out = {}
    for a in items or []:
        value = a.get("value") or {}
        out[a.get("key")] = next(iter(value.values()), None) if value else None
    return out


def metrics_item(otlp: dict, top: int, full: bool = False) -> dict | None:
    """OTLP/HTTP JSON metrics batch -> whole-system CPU/memory and the busiest processes
    (full=True also lists every data point as [metric, process, attributes, value])."""
    idle, mem_used, procs, t_ns = [], [], collections.defaultdict(float), 0
    points_all = []
    for rm in otlp.get("resourceMetrics") or []:
        res = _attrs((rm.get("resource") or {}).get("attributes"))
        name = res.get("process.executable.name")
        pid = res.get("process.pid")
        for sm in rm.get("scopeMetrics") or []:
            for m in sm.get("metrics") or []:
                points = (m.get("gauge") or m.get("sum") or {}).get("dataPoints") or []
                for p in points:
                    value = p.get("asDouble", p.get("asInt"))
                    if value is None:
                        continue
                    t_ns = max(t_ns, int(p.get("timeUnixNano") or 0))
                    at = _attrs(p.get("attributes"))
                    if full:
                        points_all.append([m.get("name"), f"{name}:{pid}" if name else None, at or None, value])
                    if m.get("name") == "system.cpu.utilization" and at.get("state") == "idle":
                        idle.append(float(value))
                    elif m.get("name") == "system.memory.utilization" and at.get("state") == "used":
                        mem_used.append(float(value))
                    elif m.get("name") == "process.cpu.utilization" and name:
                        procs[f"{name}:{pid}"] += float(value)
    if not (idle or mem_used or procs):
        return None
    busiest = sorted(procs.items(), key=lambda kv: -kv[1])[:top]
    item = {"k": "m", "t_ns": t_ns, "cpu_busy": r(1 - sum(idle) / len(idle), 3) if idle else None,
            "mem_used": r(mem_used[-1], 3) if mem_used else None,
            "top": [[k, r(v, 3)] for k, v in busiest]}
    if full:
        item["points"] = points_all
    return item


# --------------------------------------------------------------------------- queue
class Outbox:
    """Items waiting for the SFH app, and items sent but not yet returned."""

    def __init__(self, limit: int, resend_after_s: float, limit_bytes: int = 200_000_000):
        self.limit, self.resend_after, self.limit_bytes = limit, resend_after_s, limit_bytes
        self.nbytes = 0                       # payload bytes waiting + in flight
        self.sizes: dict[str, int] = {}
        self.waiting: collections.deque = collections.deque()
        self.inflight: dict[str, tuple[float, dict]] = {}
        self.done: collections.OrderedDict = collections.OrderedDict()   # recently returned ids
        self.cv = threading.Condition()

    def put(self, item_id: str, payload: dict) -> None:
        size = len(json.dumps(payload, separators=(",", ":")))
        with self.cv:
            self.waiting.append({"op": "echo", "id": item_id, "p": payload})
            self.nbytes += size - self.sizes.get(item_id, 0)
            self.sizes[item_id] = size
            STATS["queued"] += 1
            STATS["queued_bytes"] += size
            kind = payload.get("k", "?")
            LAST[kind] = payload                     # newest payload per kind (loopback /sample, diagnostics)
            STATS[f"n_{kind}"] += 1                 # per kind: items and JSON bytes offered
            STATS[f"bytes_{kind}"] += size
            while self.waiting and (len(self.waiting) > self.limit or self.nbytes > self.limit_bytes):
                old = self.waiting.popleft()
                self.nbytes -= self.sizes.pop(old["id"], 0)
                STATS["dropped"] += 1
            self.cv.notify_all()

    def take(self, timeout: float) -> dict | None:
        with self.cv:
            if not self.waiting:
                self._requeue_overdue()
            if not self.waiting:
                self.cv.wait(timeout)
            if not self.waiting:
                return None
            cmd = self.waiting.popleft()
            self.inflight[cmd["id"]] = (time.monotonic(), cmd)
            return cmd

    def _requeue_overdue(self) -> None:
        now = time.monotonic()
        late = [cmd for sent, cmd in self.inflight.values() if now - sent > self.resend_after]
        for cmd in sorted(late, key=lambda c: c["id"]):
            del self.inflight[cmd["id"]]
            self.waiting.append(cmd)
            STATS["resent"] += 1

    def stream_broke(self) -> None:
        """A broken stream may have lost what it carried: send all of it again, in order."""
        with self.cv:
            for _, cmd in sorted(self.inflight.values(), key=lambda sc: sc[0], reverse=True):
                self.waiting.appendleft(cmd)
                STATS["resent"] += 1
            self.inflight.clear()
            self.cv.notify_all()

    def returned(self, item_id: str) -> bool:
        """True the first time an id comes back (store it), False for a duplicate."""
        with self.cv:
            if self.inflight.pop(item_id, None) is not None:
                self.nbytes -= self.sizes.pop(item_id, 0)
            if item_id in self.done:
                return False
            self.done[item_id] = None
            while len(self.done) > 200_000:
                self.done.popitem(last=False)
            return True

    def state(self) -> dict:
        with self.cv:
            return {"waiting": len(self.waiting), "inflight": len(self.inflight), "mb": round(self.nbytes / 1e6, 2)}


# --------------------------------------------------------------------------- tailing the run
class Tailer(threading.Thread):
    """Follows the active collection run read-only and queues new lines as compact items."""

    def __init__(self, config: dict, outbox: Outbox, stop: threading.Event, runtime_root: Path | None = None):
        super().__init__(name="sfh-tailer", daemon=True)
        self.config, self.outbox, self.stop, self.runtime_root = config, outbox, stop, runtime_root
        self.offsets: dict[Path, int] = {}
        self.run_dir: Path | None = None
        self.thermal_due = 0.0
        self.thermal_seq = None

    def run(self) -> None:
        while not self.stop.wait(0.5):
            try:
                self.step()
            except Exception as exc:              # keep following; the error is visible in /status
                STATS["tail_errors"] += 1
                STATE["tail_error"] = f"{type(exc).__name__}: {exc}"[:200]

    def step(self) -> None:
        run, _ = zed_control.active_run(self.config["roots"], self.runtime_root)
        if run is None:
            STATE["run"] = None
            return
        if run["run_dir"] != self.run_dir:
            self.run_dir, self.offsets = run["run_dir"], {}
            STATE["run"] = run["run_id"]
            # start at the current end: the bridge carries live data, the uplink carries the archive
            for path in self._files():
                self.offsets[path] = path.stat().st_size
        run_id = self.run_dir.name
        every = max(1, int(self.config["sensor_every_s"]))
        for path in self._files():
            for line in self._new_lines(path):
                if path.name == "snapshots.jsonl":
                    seq = line.get("sequence")
                    if self.config["send_sensors"] and isinstance(seq, int) and seq % every == 0:
                        self.outbox.put(f"{run_id}:s:{seq}", sensor_item(run_id, line))
                elif self.config["send_people"]:
                    self.outbox.put(f"{run_id}:p:{path.stem}:{line.get('frame_monotonic_ns')}",
                                    people_item(run_id, line))
        every_t = float(self.config["thermal_every_s"])
        if self.config["send_thermal"] and every_t > 0 and time.monotonic() >= self.thermal_due:
            self.thermal_due = time.monotonic() + every_t
            self._thermal(run_id)

    def _thermal(self, run_id: str) -> None:
        path = live_preview_path(self.run_dir)
        try:
            preview = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        seq = (preview.get("snapshot") or {}).get("sequence")
        if preview.get("run_dir") != str(self.run_dir) or seq is None or seq == self.thermal_seq:
            return
        item = thermal_item(run_id, preview, int(self.config["thermal_step"]), int(self.config.get("thermal_bits", 8)))
        if item is not None:
            self.thermal_seq = seq
            self.outbox.put(f"{run_id}:t:{seq}", item)

    def _files(self) -> list[Path]:
        files = [self.run_dir / "snapshots.jsonl"]
        files += sorted((self.run_dir / "zed").glob("people_*.jsonl"))
        return [p for p in files if p.is_file()]

    def _new_lines(self, path: Path):
        start = self.offsets.get(path, 0)
        with open(path, "rb") as stream:
            stream.seek(start)
            data = stream.read(4 << 20)
        end = data.rfind(b"\n")
        if end < 0:
            return
        self.offsets[path] = start + end + 1
        for raw in data[:end].split(b"\n"):
            try:
                line = json.loads(raw)
            except ValueError:
                STATS["bad_lines"] += 1
                continue
            if isinstance(line, dict):
                yield line


# --------------------------------------------------------------------------- HTTP
class LiveImages(threading.Thread):
    """Sends each new ZED live frame (zedcap live_every_s) as an image item and, when present, a depth item.
    Polls the recorder's RAM file at 20 Hz and only reads it when it changed."""

    def __init__(self, config: dict, outbox: Outbox, stop: threading.Event, runtime_root: Path | None = None):
        super().__init__(name="sfh-images", daemon=True)
        self.config, self.outbox, self.stop = config, outbox, stop
        self.path = (runtime_root or zed_control.runtime_root()) / zed_control.LIVE_NAME
        self.mtime, self.last = None, None

    def run(self) -> None:
        while not self.stop.wait(0.05):
            try:
                st = self.path.stat()
            except FileNotFoundError:
                continue
            if st.st_mtime_ns == self.mtime:
                continue
            self.mtime = st.st_mtime_ns
            try:
                f = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue                          # replaced while reading: next poll
            key = (f.get("run_id"), f.get("seq"))
            if key == self.last or STATE.get("run") != f.get("run_id"):
                continue                          # only frames of the run being streamed
            self.last = key
            base = {"run": f["run_id"], "seq": f.get("seq"), "frame_ns": f.get("frame_ns"), "t": f.get("utc")}
            if self.config["send_images"] and f.get("jpeg_b64"):
                STATS["images"] += 1
                self.outbox.put(f"{f['run_id']}:i:{f['seq']}", {"k": "i", **base, "w": f.get("w"), "h": f.get("h"),
                                                                 "jpeg": f["jpeg_b64"]})
            if self.config["send_depth"] and f.get("depth_png_b64"):
                STATS["depths"] += 1
                self.outbox.put(f"{f['run_id']}:d:{f['seq']}", {"k": "d", **base, "w": f.get("depth_w"),
                                                                 "h": f.get("depth_h"), "unit": "mm",
                                                                 "png": f["depth_png_b64"]})


class Returned:
    """Items the SFH app posted back, one JSON line each, a file per UTC day."""

    def __init__(self, directory: str):
        self.dir = Path(directory).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def write(self, rows: list[dict]) -> None:
        if not rows:
            return
        path = self.dir / (dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d") + ".jsonl")
        text = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
        with self.lock, open(path, "a", encoding="utf-8") as stream:
            stream.write(text)


def make_public_handler(config: dict, key: str, outbox: Outbox, returned: Returned, stop: threading.Event):
    class Public(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "keti-sfh-bridge/" + VERSION

        def log_message(self, *args):         # no per-request log lines (they would carry paths only)
            pass

        def _authorized(self) -> bool:
            given = self.headers.get("Authorization", "")
            if hmac.compare_digest(given.encode(), ("Bearer " + key).encode()):
                return True
            STATS["unauthorized"] += 1
            self._reply(401, b'{"error":"unauthorized"}')
            return False

        def _reply(self, code: int, body: bytes, ctype="application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0] == "/speedtest":     # diagnostics: N MB of zeros, key required
                if not self._authorized():
                    return
                try:
                    mb = min(100, max(1, int(self.path.split("mb=")[1].split("&")[0]))) if "mb=" in self.path else 10
                except ValueError:
                    mb = 10
                STATS["speedtests"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(mb * 1_000_000))
                self.end_headers()
                chunk = b"\0" * 100_000
                try:
                    for _ in range(mb * 10):
                        self.wfile.write(chunk)
                except OSError:
                    pass
                return
            if self.path.split("?")[0] != "/stream":
                return self._reply(404, b'{"error":"not found"}')
            if not self._authorized():
                return
            if "fmt=bin" in self.path:
                return self._stream_frames()
            STATS["stream_connects"] += 1
            STATE["stream_open"] = True
            STATE["agent_seen"] = utc_now()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            last_write = time.monotonic()
            sent_here = 0
            try:
                self.wfile.write(b": hello\n\n")
                self.wfile.flush()
                status_due = time.monotonic() + 60
                while not stop.is_set():
                    cmd = outbox.take(timeout=1.0)
                    if cmd is not None:
                        self.wfile.write(b"data: " + json.dumps(cmd, separators=(",", ":")).encode() + b"\n\n")
                        sent_here += 1
                        STATS["sent"] += 1
                        last_write = time.monotonic()
                    elif time.monotonic() - last_write >= KEEPALIVE_S:
                        self.wfile.write(b": keep-alive\n\n")
                        last_write = time.monotonic()
                    if time.monotonic() >= status_due:   # ask the app for its counters once a minute
                        self.wfile.write(b'data: {"op":"status"}\n\n')
                        status_due = time.monotonic() + 60
                    self.wfile.flush()
            except (OSError, ValueError):
                pass
            finally:
                STATE["stream_open"] = False
                STATS["stream_breaks"] += 1
                outbox.stream_broke()

        def _stream_frames(self):
            """Binary variant of /stream: compressed frames, several written per flush."""
            STATS["stream_connects"] += 1
            STATS["frame_streams"] += 1
            STATE["stream_open"] = True
            STATE["agent_seen"] = utc_now()
            self.send_response(200)
            self.send_header("Content-Type", FRAME_TYPE)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            last_write = time.monotonic()
            try:
                self.wfile.write(frame({"op": "hello"}))
                self.wfile.flush()
                status_due = time.monotonic() + 60
                while not stop.is_set():
                    cmd, pending = outbox.take(timeout=1.0), 0
                    while cmd is not None:
                        f = encode_frame(cmd)
                        self.wfile.write(f)
                        STATS["sent"] += 1
                        STATS["frame_bytes"] += len(f)
                        STATS["wire_" + str((cmd.get("p") or {}).get("k", "?"))] += len(f)
                        pending += len(f)
                        last_write = time.monotonic()
                        if pending >= 256_000:
                            break
                        cmd = outbox.take(timeout=0)
                    if pending == 0 and time.monotonic() - last_write >= KEEPALIVE_S:
                        self.wfile.write(frame({"op": "ping"}))
                        last_write = time.monotonic()
                    if time.monotonic() >= status_due:
                        self.wfile.write(frame({"op": "status"}))
                        status_due = time.monotonic() + 60
                    self.wfile.flush()
            except (OSError, ValueError):
                pass
            finally:
                STATE["stream_open"] = False
                STATS["stream_breaks"] += 1
                outbox.stream_broke()

        def do_POST(self):
            route = self.path.split("?")[0]
            if route not in ("/data", "/ack"):
                return self._reply(404, b'{"error":"not found"}')
            if not self._authorized():
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > 8_000_000:
                return self._reply(413, b'{"error":"size"}')
            try:
                doc = json.loads(self.rfile.read(length))
            except ValueError:
                return self._reply(400, b'{"error":"json"}')
            if route == "/ack":                # app 0.0.4: data went to the KETI collector, only ids come here
                for item_id in doc.get("ids") or []:
                    if isinstance(item_id, str):
                        STATS["acked" if outbox.returned(item_id) else "duplicates"] += 1
                if isinstance(doc.get("agent"), dict):
                    a = doc["agent"]
                    STATE["agent"] = {k: a.get(k) for k in ("v", "sfh", "rx", "sent", "buf_items", "dropped",
                                                            "post_fail", "connects", "err")}
                STATE["agent_seen"] = utc_now()
                return self._reply(200, b'{"ok":true}')
            t_rx = utc_now()
            rows = []
            for item in doc.get("items") or []:
                if not isinstance(item, dict):
                    continue
                if item.get("k") == "echo" and isinstance(item.get("id"), str):
                    if outbox.returned(item["id"]):
                        STATS["returned"] += 1
                        rows.append({"id": item["id"], "sfh": doc.get("sfh"), "app_v": doc.get("v"),
                                     "t_sfh_rx_ms": item.get("t1"), "t_sfh_tx_ms": doc.get("tp"),
                                     "t_keti_rx": t_rx, "p": item.get("p")})
                    else:
                        STATS["duplicates"] += 1
                elif item.get("k") == "agent":
                    STATE["agent"] = {k: item.get(k) for k in ("v", "sfh", "rx", "sent", "buf_items", "dropped",
                                                                "post_fail", "connects", "err")}
            STATE["agent_seen"] = t_rx
            returned.write(rows)
            self._reply(200, b'{"ok":true}')

    return Public


def make_local_handler(config: dict, outbox: Outbox):
    top = int(config["metrics_top"])
    full = bool(config.get("metrics_full"))

    class Local(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _reply(self, code: int, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/sample?k="):     # loopback only: newest payload of one kind
                k = self.path.split("=", 1)[1]
                return self._reply(200 if k in LAST else 404, json.dumps(LAST.get(k, {})).encode())
            if self.path != "/status":
                return self._reply(404, b"{}")
            self._reply(200, json.dumps(status_doc(outbox), indent=1).encode())

        def do_POST(self):                    # OTLP/HTTP JSON from the Siemens collector tee
            if self.path != "/v1/metrics":
                return self._reply(404, b"{}")
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if 0 < length <= 32_000_000 else b""
            if config["send_metrics"] and body:
                try:
                    item = metrics_item(json.loads(body), top, full)
                except ValueError:
                    item = None
                    STATS["bad_metrics"] += 1
                if item is not None:
                    STATS["metric_batches"] += 1
                    outbox.put(f"m:{item['t_ns']}:{STATS['metric_batches']}", item)
            self._reply(200, b"{}")

    return Local


def status_doc(outbox: Outbox) -> dict:
    return {"version": VERSION, **STATE, "queue": outbox.state(), "counters": dict(STATS)}


def serve(address: str, handler) -> http.server.ThreadingHTTPServer:
    host, port = address.rsplit(":", 1)
    server = http.server.ThreadingHTTPServer((host, int(port)), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name=f"http-{port}", daemon=True).start()
    return server


def run(config: dict, stop: threading.Event | None = None, runtime_root: Path | None = None) -> None:
    stop = stop or threading.Event()
    key = read_key(config)
    if len(key) < 32:
        raise SystemExit("relay key too short; create it with: bridge.py key")
    outbox = Outbox(int(config["queue_items"]), float(config["resend_after_s"]), int(float(config["queue_mb"]) * 1e6))
    returned = Returned(config["returned_dir"])
    STATE["started_utc"] = utc_now()
    public = serve(config["listen"], make_public_handler(config, key, outbox, returned, stop))
    local = serve(config["local_listen"], make_local_handler(config, outbox))
    Tailer(config, outbox, stop, runtime_root).start()
    if config.get("send_images") or config.get("send_depth"):
        LiveImages(config, outbox, stop, runtime_root).start()
    print(json.dumps({"event": "start", "version": VERSION, "listen": config["listen"],
                      "local": config["local_listen"]}), flush=True)
    last = 0.0
    while not stop.wait(1.0):
        if time.monotonic() - last >= 60:      # one short line a minute: counters only
            last = time.monotonic()
            print(json.dumps({"event": "status", "run": STATE["run"], "stream_open": STATE["stream_open"],
                              **outbox.state(), **{k: STATS[k] for k in ("queued", "sent", "returned", "acked",
                                                                         "dropped", "resent")}}), flush=True)
    public.shutdown()
    local.shutdown()


def main(argv=None) -> int:
    import argparse
    import signal
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["run", "status", "key"])
    args = parser.parse_args(argv)
    config = load_config()
    if args.command == "key":
        path = Path(config["key_file"]).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            stream.write(secrets.token_urlsafe(32) + "\n")
        print(f"new relay key written to {path} (mode 600). Put the same value into the SFH app "
              "version's environment KETI_RELAY_KEY; the old key stops working when the bridge restarts.")
        return 0
    if args.command == "status":
        try:
            with urllib.request.urlopen(f"http://{config['local_listen']}/status", timeout=3) as resp:
                print(resp.read().decode())
            return 0
        except OSError as exc:
            print(json.dumps({"running": False, "error": str(exc)}))
            return 1
    if not config["enabled"]:
        print(json.dumps({"event": "disabled", "config": str(CONFIG_PATH)}), flush=True)
        return 0
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    run(config, stop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
