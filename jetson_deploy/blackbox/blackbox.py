#!/usr/bin/env python3
"""Black-box retention for this Jetson edge: keep only the newest MAX_GB of collected data and logs,
delete the oldest first. The edge only collects and streams; this local copy exists for crash recovery.

    ./jetson_deploy/run_python.sh jetson_deploy/blackbox/blackbox.py run              (systemd service)
    ./jetson_deploy/run_python.sh jetson_deploy/blackbox/blackbox.py once [--dry-run]
    ./jetson_deploy/run_python.sh jetson_deploy/blackbox/blackbox.py status
    ./jetson_deploy/run_python.sh jetson_deploy/blackbox/blackbox.py continuous on|off

What is counted (one shared budget):
  * collection runs   jetson_deploy/results/sensor_collection/<UTC timestamp>/   (incl. zed/, collector.log)
  * SFH bridge logs   jetson_deploy/results/sfh_returned/YYYY-MM-DD.jsonl
  * this tool's log   ~/.cache/factory_safety/blackbox/blackbox.log (rotated at 2 MB, never deleted here)
Deleted oldest first until the total is within the budget. Never deleted: the run that is being
recorded, a run younger than 3 minutes, anything that is not a direct child with the expected name,
symlinks. Nothing else on the disk is touched.

Continuous mode: a run cannot be trimmed while it records, so "collect until stopped" is recorded as
back-to-back 1-hour runs. When continuous is on and the last run ended "completed", the next one is
started. A run that ended "failed" or "stopped" switches continuous off (first error is kept; no retry).

Config ~/.config/factory_safety/blackbox.json (all optional):
  {"max_gb": 1.0, "interval_s": 60, "segment_s": 3600}
"""
import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPLOY = HERE.parent
COLLECT = DEPLOY / "collect.sh"
RUNS = DEPLOY / "results" / "sensor_collection"
SFH_LOGS = DEPLOY / "results" / "sfh_returned"
CFG = Path("~/.config/factory_safety/blackbox.json").expanduser()
CONT = Path("~/.config/factory_safety/continuous.json").expanduser()
LOGDIR = Path("~/.cache/factory_safety/blackbox").expanduser()
LOG = LOGDIR / "blackbox.log"
RUN_RE = re.compile(r"^\d{8}T\d{6}(\.\d+)?Z$")
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\.jsonl$")
DEFAULTS = {"max_gb": 1.0, "interval_s": 60, "segment_s": 3600}
MIN_AGE_S = 180


def utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    if LOG.exists() and LOG.stat().st_size > 2_000_000:
        LOG.replace(LOG.with_suffix(".log.1"))
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{utc_now()} {msg}\n")
    print(msg, flush=True)


def config():
    c = dict(DEFAULTS)
    try:
        c.update(json.loads(CFG.read_text()))
    except FileNotFoundError:
        pass
    return c


def read_json(p, default):
    try:
        return json.loads(Path(p).read_text())
    except (FileNotFoundError, ValueError):
        return default


def write_json(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    tmp.replace(p)


def start_cmd(duration_s):
    """Start a collection run in its own systemd scope, so restarting this service (or closing the
    panel / ending the desktop session) never takes the recording run down with it."""
    unit = "factory-run-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit={unit}",
            str(COLLECT), "start", "--duration", str(int(duration_s))]


def collect_status():
    try:
        out = subprocess.run([str(COLLECT), "status"], capture_output=True, text=True, timeout=30).stdout
        return json.loads(out[out.index("{"):])
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return None


def tree_size(path: Path) -> int:
    if path.is_symlink():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, dirs, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
                total += st.st_size
            except FileNotFoundError:
                pass
    return total


def items():
    """All counted entries, oldest first: (sort_key, kind, path, bytes)."""
    out = []
    if RUNS.is_dir():
        for p in RUNS.iterdir():
            if p.is_dir() and not p.is_symlink() and RUN_RE.match(p.name):
                key = p.name.replace("Z", "").split(".")[0]                      # 20261210T014006
                out.append((key, "run", p, tree_size(p)))
    if SFH_LOGS.is_dir():
        for p in SFH_LOGS.iterdir():
            if p.is_file() and not p.is_symlink() and DAY_RE.match(p.name):
                key = p.name[:10].replace("-", "") + "T235959"                   # end of that day
                out.append((key, "sfh_log", p, p.stat().st_size))
    out.sort(key=lambda x: x[0])
    return out


def own_logs_bytes():
    return sum(p.stat().st_size for p in LOGDIR.glob("blackbox.log*")) if LOGDIR.exists() else 0


def prune(dry_run=False):
    budget = int(float(config()["max_gb"]) * 1024 ** 3)
    st = collect_status()
    if st is None:
        log("skip: could not read collection status (nothing deleted)")
        return {"error": "status"}
    active = Path(st["run_dir"]).resolve() if st.get("alive") and st.get("run_dir") else None
    entries = items()
    total = sum(e[3] for e in entries) + own_logs_bytes()
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d.jsonl")
    deleted, freed = [], 0
    for key, kind, path, size in entries:
        if total - freed <= budget:
            break
        if active is not None and path.resolve() == active:
            continue
        if kind == "sfh_log" and path.name == today:
            continue                                         # the bridge is appending to it
        if time.time() - path.stat().st_mtime < MIN_AGE_S:
            continue
        if dry_run:
            deleted.append((path.name, size))
            freed += size
            continue
        try:
            if kind == "run":
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError as e:
            log(f"delete failed {kind} {path.name}: {e}")
            continue
        freed += size
        deleted.append((path.name, size))
        log(f"deleted {kind} {path.name} ({size / 1e6:.1f} MB) - over budget {budget / 1024 ** 3:g} GB")
    after = total - freed
    if deleted and not dry_run:
        log(f"total {total / 1e6:.0f} MB -> {after / 1e6:.0f} MB (budget {budget / 1e6:.0f} MB)")
    return {"total_before": total, "total_after": after, "budget": budget, "deleted": deleted,
            "over_budget_active_only": after > budget}


def continuous_tick(st):
    c = read_json(CONT, {"on": False})
    if not c.get("on") or st is None or st.get("alive") or st.get("status") == "starting":
        return
    last = st.get("run_dir") or ""
    if st.get("status") != "completed":
        write_json(CONT, {"on": False, "changed_utc": utc_now(), "by": "blackbox",
                          "reason": f"last run {Path(last).name} ended '{st.get('status')}'"})
        log(f"continuous off: last run {Path(last).name} ended '{st.get('status')}' "
            f"({st.get('first_error') or st.get('failure') or ''}) - not restarted")
        return
    if c.get("last_started_after") == last:                 # already started a successor for this run
        return
    seg = int(config()["segment_s"])
    r = subprocess.run(start_cmd(seg), capture_output=True, text=True, timeout=90)
    c.update(last_started_after=last, last_start_utc=utc_now(), last_start_ok=r.returncode == 0)
    write_json(CONT, c)
    log(f"continuous: next {seg // 60}-min run started after {Path(last).name}" if r.returncode == 0
        else f"continuous: start failed ({(r.stdout + r.stderr).strip()[-200:]})")


def status():
    c = config()
    entries = items()
    total = sum(e[3] for e in entries) + own_logs_bytes()
    st = collect_status() or {}
    return {"max_gb": c["max_gb"], "used_mb": round(total / 1e6, 1),
            "runs": sum(1 for e in entries if e[1] == "run"),
            "oldest": entries[0][2].name if entries else None,
            "recording": Path(st["run_dir"]).name if st.get("alive") else None,
            "continuous": read_json(CONT, {"on": False}),
            "last_log": LOG.read_text().splitlines()[-1] if LOG.exists() and LOG.stat().st_size else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "once", "status", "continuous"))
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "status":
        print(json.dumps(status(), ensure_ascii=False, indent=1))
    elif a.cmd == "once":
        r = prune(dry_run=a.dry_run)
        print(json.dumps({**r, "deleted": [f"{n} {s / 1e6:.1f}MB" for n, s in r.get("deleted", [])]},
                         ensure_ascii=False, indent=1))
    elif a.cmd == "continuous":
        if a.arg not in ("on", "off"):
            ap.error("continuous on|off")
        c = read_json(CONT, {})
        c.pop("reason", None)                              # a manual switch replaces any automatic reason
        c.update(on=a.arg == "on", changed_utc=utc_now(), by="cli")
        if a.arg == "on":
            st = collect_status() or {}
            c["last_started_after"] = st.get("run_dir")  # the run already recording is not "ended"
        write_json(CONT, c)
        print(json.dumps(c, ensure_ascii=False))
    else:
        log(f"service start, budget {config()['max_gb']} GB")
        last_prune = 0.0
        while True:                                      # continuous check every 10 s, prune every interval_s
            try:
                continuous_tick(collect_status())
                if time.monotonic() - last_prune >= float(config()["interval_s"]):
                    prune()
                    last_prune = time.monotonic()
            except Exception as e:                       # keep the service alive; report the error
                log(f"error: {type(e).__name__}: {e}")
            time.sleep(10)


if __name__ == "__main__":
    sys.exit(main())
