"""Black-box retention: oldest first, budget respected, active/young/foreign entries untouched."""
import importlib.util
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("blackbox", ROOT / "jetson_deploy/blackbox/blackbox.py")
bb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bb)


def mkrun(base, name, mb, age_s=3600):
    d = base / name
    d.mkdir(parents=True)
    (d / "data.bin").write_bytes(b"x" * int(mb * 1e6))
    old = time.time() - age_s
    os.utime(d, (old, old))
    return d


class T(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.runs, self.logs = self.tmp / "runs", self.tmp / "sfh"
        self.logs.mkdir()
        self.p = [mock.patch.object(bb, "RUNS", self.runs), mock.patch.object(bb, "SFH_LOGS", self.logs),
                  mock.patch.object(bb, "LOGDIR", self.tmp / "log"), mock.patch.object(bb, "LOG", self.tmp / "log/b.log"),
                  mock.patch.object(bb, "config", lambda: {"max_gb": 10e6 / 1024 ** 3, "interval_s": 1, "segment_s": 60})]
        for x in self.p:
            x.start()
        self.cfg = bb.config

    def tearDown(self):
        for x in self.p:
            x.stop()
        bb.config = self.cfg

    def test_oldest_first_and_protections(self):
        bb.config = lambda: {"max_gb": 3e6 / 1024 ** 3, "interval_s": 1, "segment_s": 60}
        a = mkrun(self.runs, "20260101T000000Z", 4)
        b = mkrun(self.runs, "20260102T000000.1Z", 4)
        c = mkrun(self.runs, "20260103T000000Z", 4)           # active
        d = mkrun(self.runs, "20260104T000000Z", 4, age_s=10)  # too young
        keep = mkrun(self.runs, "not_a_run", 50)                # foreign name: never counted or deleted
        with mock.patch.object(bb, "collect_status", lambda: {"alive": True, "run_dir": str(c)}):
            r = bb.prune()
        self.assertFalse(a.exists())
        self.assertFalse(b.exists())
        self.assertTrue(c.exists() and d.exists() and keep.exists())
        self.assertTrue(r["over_budget_active_only"])        # 8 MB left (active + young) > 3 MB budget
    def test_within_budget_deletes_nothing(self):
        a = mkrun(self.runs, "20260101T000000Z", 3)
        with mock.patch.object(bb, "collect_status", lambda: {"alive": False, "run_dir": str(a)}):
            r = bb.prune()
        self.assertTrue(a.exists())
        self.assertEqual(r["deleted"], [])

    def test_status_unknown_deletes_nothing(self):
        a = mkrun(self.runs, "20260101T000000Z", 30)
        with mock.patch.object(bb, "collect_status", lambda: None):
            bb.prune()
        self.assertTrue(a.exists())


    def test_continuous_restarts_only_after_completed(self):
        cont = self.tmp / "cont.json"
        calls = []
        fake = mock.Mock(side_effect=lambda cmd, **k: calls.append(cmd) or mock.Mock(returncode=0, stdout="", stderr=""))
        with mock.patch.object(bb, "CONT", cont), mock.patch.object(bb.subprocess, "run", fake):
            bb.write_json(cont, {"on": True, "last_started_after": "/r/A"})
            bb.continuous_tick({"alive": True, "status": "running", "run_dir": "/r/B"})
            bb.continuous_tick({"alive": False, "status": "completed", "run_dir": "/r/A"})   # already handled
            self.assertEqual(calls, [])
            bb.continuous_tick({"alive": False, "status": "completed", "run_dir": "/r/B"})
            self.assertEqual(len(calls), 1)
            self.assertIn("--duration", calls[0])
            bb.continuous_tick({"alive": False, "status": "completed", "run_dir": "/r/B"})   # no double start
            self.assertEqual(len(calls), 1)
            bb.continuous_tick({"alive": False, "status": "failed", "run_dir": "/r/C"})
            self.assertFalse(bb.read_json(cont, {})["on"])
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
