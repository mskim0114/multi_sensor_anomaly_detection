#!/usr/bin/env python3
"""Desktop control panel: start/stop the sensor-module collection and the Siemens collector,
and show whether the data is reaching SFH.

Talks only to what already exists on this Jetson:
  sensor module : jetson_deploy/collect.sh start|stop|status   (ZED recorder follows it on its own)
  Siemens       : systemd unit otelcol-contrib (+ hub receiver over ssh, best effort, as kibsis.sh does)
  SFH           : SFH bridge status http://127.0.0.1:7844/status (read only)
No data, keys or images are shown or written.
"""
import datetime as dt
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import gi
import sys

gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk, Gdk  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]                 # ~/projects/factory_safety
COLLECT = ROOT / "jetson_deploy" / "collect.sh"
SVC = "otelcol-contrib"
HUB = os.environ.get("KIBSIS_HUB", "10.252.219.59")
BRIDGE = "http://127.0.0.1:7844/status"
BLACKBOX = ROOT / "jetson_deploy" / "blackbox" / "blackbox.py"
sys.path.insert(0, str(BLACKBOX.parent))
import blackbox  # noqa: E402  (black-box retention: budget, continuous flag)
POLL_S = 3

DURATIONS = [("정지할 때까지 계속 (1시간 단위로 저장)", 0), ("1시간", 3600), ("4시간", 4 * 3600),
             ("8시간", 8 * 3600), ("24시간", 24 * 3600)]

CSS = b"""
window { background: #f4f5f7; }
.title { font-size: 20px; font-weight: bold; }
.card { background: #ffffff; border-radius: 10px; padding: 16px; border: 1px solid #dde0e4; }
.card-title { font-size: 16px; font-weight: bold; }
.sub { color: #5f6670; }
.badge { border-radius: 12px; padding: 3px 12px; font-weight: bold; color: #ffffff; }
.on { background: #1e8e3e; }
.off { background: #80868b; }
.warn { background: #e37400; }
.bad { background: #d93025; }
.big { font-size: 16px; font-weight: bold; padding: 10px 22px; }
.start { background: #1a73e8; color: #ffffff; }
.stop { background: #d93025; color: #ffffff; }
.banner { border-radius: 10px; padding: 12px 16px; color: #ffffff; font-size: 15px; font-weight: bold; }
"""


def run(cmd, timeout=120):
    """Run a command, return (ok, combined output)."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode == 0, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return False, "시간 초과: " + " ".join(map(str, cmd[:3]))
    except OSError as e:
        return False, str(e)


def utc(s):
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None


def human(sec):
    sec = int(max(0, sec))
    h, m = divmod(sec // 60, 60)
    return f"{h}시간 {m}분" if h else f"{m}분 {sec % 60}초"


def is_sps30(err):
    return isinstance(err, dict) and str(err.get("operation", "")).startswith("sps30")


def friendly(err):
    """One readable line for the card; the full text goes to the clipboard via [오류 내용 복사]."""
    if not isinstance(err, dict):
        return str(err)[:200]
    when = ""
    t = utc(err.get("timestamp_utc") or "")
    if t:
        when = t.astimezone().strftime("%H:%M:%S") + " "
    sensor = str(err.get("operation", "")).split(".")[0].upper() or "?"
    msg = str(err.get("message", ""))
    if "Errno 110" in msg or "timed out" in msg:
        msg = "I2C 응답 없음 (timeout)"
    return f"{when}{sensor} · {msg[:120]}"


# --------------------------------------------------------------------------- state readers
def sensor_state():
    ok, out = run([str(COLLECT), "status"], timeout=20)
    try:
        d = json.loads(out[out.index("{"):])
    except ValueError:
        return {"alive": False, "error": out[-200:] or "상태를 읽지 못했습니다"}
    run_dir = d.get("run_dir") or ""
    started = None
    name = Path(run_dir).name
    try:
        started = dt.datetime.strptime(name, "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        pass
    cont = blackbox.read_json(blackbox.CONT, {"on": False})
    used = sum(e[3] for e in blackbox.items()) + blackbox.own_logs_bytes()
    return {"alive": bool(d.get("alive")), "continuous": bool(cont.get("on")), "cont_reason": cont.get("reason"),
            "used": used, "budget_gb": float(blackbox.config()["max_gb"]),
            "status": d.get("status"), "started": started,
            "first_error": d.get("first_error") or d.get("failure"), "run": name,
            "raw": {k: v for k, v in d.items() if k not in ("token", "identity")}}


def siemens_state():
    ok, out = run(["systemctl", "is-active", SVC], timeout=10)
    st = {"alive": out.strip() == "active", "raw": out.strip()}
    if st["alive"]:
        _, pid = run(["systemctl", "show", SVC, "-p", "MainPID", "--value"], timeout=10)
        _, ps = run(["ps", "-o", "rss=", "-p", pid.strip()], timeout=10)
        try:
            st["mem_mb"] = int(ps.split()[0]) // 1024
        except (IndexError, ValueError):
            pass
        _, ss = run(["ss", "-tn", "state", "established", "( dport = :4317 )"], timeout=10)
        st["hub_conn"] = len(ss.splitlines()) > 1
    return st


def bridge_state():
    try:
        with urllib.request.urlopen(BRIDGE, timeout=3) as r:
            return json.load(r)
    except Exception:
        return None


# --------------------------------------------------------------------------- UI
class Panel(Gtk.ApplicationWindow):
    def __init__(self, app):
        super().__init__(application=app, title="현장 데이터 송신 제어")
        self.set_default_size(620, 640)
        self.set_border_width(18)
        self.busy = {"sensor": False, "siemens": False}
        self.last_acked = None          # (monotonic, acked)
        self.rate_hist = []             # (monotonic, acked) for the last minute
        self.prev_metric = None

        prov = Gtk.CssProvider()
        prov.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), prov,
                                                 Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
        self.add(box)
        t = Gtk.Label(label="현장 데이터 → SFH 송신 제어", xalign=0)
        t.get_style_context().add_class("title")
        box.pack_start(t, False, False, 0)

        self.banner = Gtk.Label(label="상태 확인 중…", xalign=0)
        self.banner.set_line_wrap(True)
        self.banner.get_style_context().add_class("banner")
        self.banner.get_style_context().add_class("off")
        box.pack_start(self.banner, False, False, 0)

        # sensor card
        self.s_badge, self.s_info, self.s_btn, s_card, s_extra = self.card(
            "센서 모듈 수집", "환경센서 · 열화상 · ZED 스켈레톤 (ZED는 수집을 따라 자동으로 켜지고 꺼집니다)",
            self.on_sensor)
        self.dur = Gtk.ComboBoxText()
        for label, _ in DURATIONS:
            self.dur.append_text(label)
        self.dur.set_active(0)
        lab = Gtk.Label(label="수집 시간:")
        lab.get_style_context().add_class("sub")
        s_extra.pack_start(lab, False, False, 0)
        s_extra.pack_start(self.dur, False, False, 0)
        self.copy_btn = Gtk.Button(label="오류 내용 복사")
        self.copy_btn.connect("clicked", self.on_copy_error)
        self.reset_btn = Gtk.Button(label="SPS30 리셋")
        self.reset_btn.set_tooltip_text("SPS30 소프트웨어 리셋 후 짧은 측정 1회로 확인합니다 (수집이 멈춰 있을 때만)")
        self.reset_btn.connect("clicked", self.on_sps30_reset)
        s_extra.pack_end(self.copy_btn, False, False, 0)
        s_extra.pack_end(self.reset_btn, False, False, 0)
        self.copy_btn.set_no_show_all(True)
        self.reset_btn.set_no_show_all(True)
        self.reset_ok_run = None        # run whose SPS30 error was followed by a successful reset
        self.last_reset_out = ""
        box.pack_start(s_card, False, False, 0)

        # siemens card
        self.m_badge, self.m_info, self.m_btn, m_card, _ = self.card(
            "지멘스 수집기 (KIbSIS)", "Jetson 시스템 지표 → 지멘스 허브, 요약본은 SFH로도 송신", self.on_siemens)
        box.pack_start(m_card, False, False, 0)

        # log
        lrow = Gtk.Box(spacing=8)
        lg = Gtk.Label(label="작업 기록", xalign=0)
        lg.get_style_context().add_class("sub")
        lrow.pack_start(lg, False, False, 0)
        lcopy = Gtk.Button(label="작업 기록 복사")
        lcopy.connect("clicked", self.on_copy_log)
        lrow.pack_end(lcopy, False, False, 0)
        box.pack_start(lrow, False, False, 0)
        self.log_buf = Gtk.TextBuffer()
        tv = Gtk.TextView(buffer=self.log_buf, editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        sw = Gtk.ScrolledWindow()
        sw.set_min_content_height(120)
        sw.add(tv)
        self.log_view = tv
        box.pack_start(sw, True, True, 0)

        self.log("프로그램 시작")
        self.refresh()
        GLib.timeout_add_seconds(POLL_S, self.refresh)

    def card(self, title, sub, handler):
        frame = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        frame.get_style_context().add_class("card")
        top = Gtk.Box(spacing=10)
        tl = Gtk.Label(label=title, xalign=0)
        tl.get_style_context().add_class("card-title")
        badge = Gtk.Label(label="확인 중")
        badge.get_style_context().add_class("badge")
        badge.get_style_context().add_class("off")
        top.pack_start(tl, False, False, 0)
        top.pack_start(badge, False, False, 0)
        btn = Gtk.Button(label="…")
        btn.get_style_context().add_class("big")
        btn.connect("clicked", handler)
        top.pack_end(btn, False, False, 0)
        frame.pack_start(top, False, False, 0)
        sl = Gtk.Label(label=sub, xalign=0)
        sl.set_line_wrap(True)
        sl.get_style_context().add_class("sub")
        frame.pack_start(sl, False, False, 0)
        info = Gtk.Label(label="", xalign=0)
        info.set_line_wrap(True)
        info.set_selectable(True)
        frame.pack_start(info, False, False, 0)
        extra = Gtk.Box(spacing=8)
        frame.pack_start(extra, False, False, 0)
        return badge, info, btn, frame, extra

    # ------------------------------------------------------------------ helpers
    def log(self, msg):
        stamp = time.strftime("%H:%M:%S")
        self.log_buf.insert(self.log_buf.get_end_iter(), f"[{stamp}] {msg}\n")
        self.log_view.scroll_to_iter(self.log_buf.get_end_iter(), 0, False, 0, 1)

    @staticmethod
    def set_badge(badge, text, cls):
        ctx = badge.get_style_context()
        for c in ("on", "off", "warn", "bad"):
            ctx.remove_class(c)
        ctx.add_class(cls)
        badge.set_text(text)

    @staticmethod
    def set_button(btn, running, busy):
        ctx = btn.get_style_context()
        ctx.remove_class("start")
        ctx.remove_class("stop")
        if busy:
            btn.set_label("처리 중…")
            btn.set_sensitive(False)
            return
        btn.set_sensitive(True)
        btn.set_label("■ 정지" if running else "▶ 시작")
        ctx.add_class("stop" if running else "start")

    def confirm(self, text):
        d = Gtk.MessageDialog(transient_for=self, modal=True, message_type=Gtk.MessageType.QUESTION,
                              buttons=Gtk.ButtonsType.YES_NO, text=text)
        r = d.run()
        d.destroy()
        return r == Gtk.ResponseType.YES

    def in_thread(self, key, fn):
        self.busy[key] = True
        self.refresh(only_buttons=True)

        def work():
            msgs = fn()
            GLib.idle_add(self.done, key, msgs)
        threading.Thread(target=work, daemon=True).start()

    def done(self, key, msgs):
        for m in msgs:
            self.log(m)
        self.busy[key] = False
        self.refresh()
        return False

    # ------------------------------------------------------------------ copy / SPS30 reset
    def to_clipboard(self, text, what):
        cb = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        cb.set_text(text, -1)
        cb.store()
        self.log(f"{what}을(를) 클립보드에 복사했습니다 (Ctrl+V로 붙여넣기)")

    def error_report(self):
        sn = self.state.get("sensor", {})
        lines = [f"[현장 데이터 송신 제어] 오류 보고 {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
                 f"run: {sn.get('run')}", f"status: {sn.get('status')}",
                 "first_error:", json.dumps(sn.get("first_error") or sn.get("error"), ensure_ascii=False, indent=1)]
        if sn.get("cont_reason"):
            lines.append(f"continuous: {sn['cont_reason']}")
        run_dir = (sn.get("raw") or {}).get("run_dir")
        if run_dir:
            try:
                tail = (Path(run_dir) / "collector.log").read_text(errors="replace").splitlines()[-25:]
                lines += ["", "collector.log (마지막 25줄):", *tail]
            except OSError:
                pass
        if self.last_reset_out:
            lines += ["", "SPS30 리셋 결과:", self.last_reset_out]
        return "\n".join(lines)

    def on_copy_error(self, _btn):
        self.to_clipboard(self.error_report(), "오류 내용")

    def on_copy_log(self, _btn):
        b = self.log_buf
        self.to_clipboard(b.get_text(b.get_start_iter(), b.get_end_iter(), False), "작업 기록")

    def on_sps30_reset(self, _btn):
        if not self.confirm("SPS30 소프트웨어 리셋을 할까요?\n(수집이 멈춰 있을 때만 동작합니다. 자동으로 다시 시작하지는 않습니다)"):
            return
        run_name = self.state.get("sensor", {}).get("run")
        self.log("SPS30 리셋 요청")

        def work():
            ok, out = run([str(ROOT / "jetson_deploy" / "run_python.sh"),
                           str(ROOT / "jetson_deploy" / "scripts" / "13_reset_sps30.py")], timeout=120)
            self.last_reset_out = out[-3000:]
            try:
                d = json.loads(out[out.index("{"):].splitlines()[0])
            except (ValueError, IndexError):
                d = {}
            if ok and d.get("ok"):
                self.reset_ok_run = run_name
                m = d.get("measurement") or {}
                return [f"SPS30 리셋 성공 · 확인 측정 PM2.5 {m.get('pm2_5', 0):.1f} µg/m³ → [▶ 시작]으로 새로 수집하세요"]
            hint = " · 전원을 뽑았다 꽂아야 합니다" if "power cycle" in out.lower() else ""
            return [f"SPS30 리셋 실패{hint} ([오류 내용 복사]로 결과 확인)"]
        self.in_thread("sensor", work)

    # ------------------------------------------------------------------ actions
    def on_sensor(self, _btn):
        sn = self.state.get("sensor", {})
        if sn.get("alive") or sn.get("continuous"):
            if not self.confirm("센서 모듈 수집을 정지할까요?\n(ZED 기록과 SFH 송신도 함께 멈춥니다)"):
                return
            self.log("센서 모듈 수집 정지 요청")

            def stop():
                run([str(ROOT / "jetson_deploy" / "run_python.sh"), str(BLACKBOX), "continuous", "off"], timeout=60)
                ok, out = run([str(COLLECT), "stop"], timeout=150)
                return ["센서 모듈 수집 정지됨" if ok else "정지 실패: " + out[-300:]]
            self.in_thread("sensor", stop)
        else:
            label, secs = DURATIONS[max(0, self.dur.get_active())]
            self.log(f"센서 모듈 수집 시작 요청 ({label})")

            def start():
                py = str(ROOT / "jetson_deploy" / "run_python.sh")
                if secs == 0:      # continuous = back-to-back 1-hour runs, so the black box can drop old hours
                    run([py, str(BLACKBOX), "continuous", "on"], timeout=60)
                seg = int(blackbox.config()["segment_s"]) if secs == 0 else secs
                ok, out = run(blackbox.start_cmd(seg), timeout=90)
                if not ok and secs == 0:
                    run([py, str(BLACKBOX), "continuous", "off"], timeout=60)
                return ["센서 모듈 수집 시작됨" if ok else "시작 실패: " + out[-300:]]
            self.in_thread("sensor", start)

    def on_siemens(self, _btn):
        if self.state.get("siemens", {}).get("alive"):
            if not self.confirm("지멘스 수집기를 정지할까요?"):
                return
            self.log("지멘스 수집기 정지 요청")
            self.in_thread("siemens", lambda: self.systemctl("stop"))
        else:
            self.log("지멘스 수집기 시작 요청")

            def start():
                msgs = []
                ok, out = run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", HUB,
                               "systemctl --user start keti-metrics-receiver"], timeout=15)
                msgs.append("지멘스 허브 수신기 확인" if ok else
                            "지멘스 허브에 연결하지 못했습니다 (허브 송신분은 Jetson 디스크에 쌓였다가 나중에 전송, SFH 송신은 계속)")
                return msgs + self.systemctl("start")
            self.in_thread("siemens", start)

    @staticmethod
    def systemctl(action):
        word = "시작" if action == "start" else "정지"
        ok, _ = run(["sudo", "-n", "/usr/bin/systemctl", action, SVC], timeout=60)
        if not ok:                                   # no sudo rule: ask for the password in a dialog
            ok, out = run(["pkexec", "/usr/bin/systemctl", action, SVC], timeout=180)
            if not ok:
                return [f"지멘스 수집기 {word} 실패 (비밀번호 취소 또는 오류): {out[-200:]}"]
        return [f"지멘스 수집기 {word}됨"]

    # ------------------------------------------------------------------ polling
    state: dict = {}

    def refresh(self, only_buttons=False):
        if not only_buttons and not getattr(self, "_polling", False):
            self._polling = True

            def poll():
                s = {"sensor": sensor_state(), "siemens": siemens_state(), "bridge": bridge_state(),
                     "disk": shutil.disk_usage(str(ROOT))}
                GLib.idle_add(self.apply, s)
            threading.Thread(target=poll, daemon=True).start()
        self.paint_buttons()
        return True

    def paint_buttons(self):
        sn = self.state.get("sensor", {})
        err = sn.get("first_error") or sn.get("error")
        failed = bool(err) and sn.get("status") not in ("completed", "stopped") and not sn.get("alive")
        self.copy_btn.set_visible(failed)
        self.reset_btn.set_visible(failed and is_sps30(err) and not sn.get("continuous"))
        self.reset_btn.set_sensitive(not self.busy["sensor"])
        self.set_button(self.s_btn, sn.get("alive") or sn.get("continuous"), self.busy["sensor"] or not self.state)
        self.set_button(self.m_btn, self.state.get("siemens", {}).get("alive"), self.busy["siemens"] or not self.state)
        self.dur.set_sensitive(not (sn.get("alive") or sn.get("continuous")) and not self.busy["sensor"])

    def apply(self, s):
        self._polling = False
        self.state = s
        now = dt.datetime.now(dt.timezone.utc)
        sn, sm, br = s["sensor"], s["siemens"], s["bridge"]

        # sensor
        if sn.get("alive"):
            self.set_badge(self.s_badge, "수집 중", "on")
            el = (now - sn["started"]).total_seconds() if sn.get("started") else 0
            mode = " · 계속 수집(1시간 단위)" if sn.get("continuous") else ""
            self.s_info.set_text(f"이번 구간 경과 {human(el)} · 기록 폴더 {sn.get('run')}{mode}")
        elif sn.get("continuous"):
            self.set_badge(self.s_badge, "수집 중", "on")
            self.s_info.set_text("다음 1시간 구간을 시작하는 중…")
        else:
            err = sn.get("first_error") or sn.get("error")
            if err and sn.get("status") not in ("completed", "stopped"):
                self.set_badge(self.s_badge, "오류", "bad")
                self.s_info.set_text(f"마지막 실행 오류: {friendly(err)}" + (
                    "\n→ SPS30 리셋 완료. [▶ 시작]으로 새로 수집할 수 있습니다" if self.reset_ok_run == sn.get("run") else
                    "\n→ [SPS30 리셋] 후 다시 시작하세요" if is_sps30(err) else ""))
            else:
                self.set_badge(self.s_badge, "정지", "off")
                why = f" · 계속 수집 꺼짐: {sn['cont_reason'][:80]}" if sn.get("cont_reason") else ""
                self.s_info.set_text(f"마지막 실행: {sn.get('run') or '-'} ({sn.get('status') or '-'}){why}")
        free = s["disk"].free / 1e9
        if "used" in sn:
            self.s_info.set_text(self.s_info.get_text() + f"\n블랙박스 보관 {sn['used'] / 1e9:.2f} / {sn['budget_gb']:g} GB "
                                 f"(오래된 것부터 자동 삭제, 1시간 약 0.09 GB) · 남은 디스크 {free:.0f} GB")

        # siemens
        if sm.get("alive"):
            self.set_badge(self.m_badge, "수집 중", "on")
            hub = "연결됨" if sm.get("hub_conn") else "연결 안 됨"
            tee = ""
            if br:
                mb, t = br["counters"].get("metric_batches", 0), time.monotonic()
                self.metric_hist = [(a, b) for a, b in getattr(self, "metric_hist", []) if t - a <= 20] + [(t, mb)]
                if t - self.metric_hist[0][0] >= 8:
                    tee = " · SFH 송신 " + ("동작" if mb > self.metric_hist[0][1] else "멈춤")
                else:
                    tee = " · SFH 송신 확인 중"
            self.m_info.set_text(f"메모리 {sm.get('mem_mb', '?')} MB · 지멘스 허브 {hub}{tee}")
        else:
            self.set_badge(self.m_badge, "정지", "off")
            self.m_info.set_text(f"상태: {sm.get('raw') or '-'}")
            self.metric_hist = []

        # SFH banner
        ctx = self.banner.get_style_context()
        for c in ("on", "off", "warn", "bad"):
            ctx.remove_class(c)
        if not br:
            ctx.add_class("bad")
            self.banner.set_text("SFH 브리지가 응답하지 않습니다 (factory-sfh-bridge 서비스 확인 필요)")
        else:
            seen = utc(br.get("agent_seen") or "")
            age = (now - seen).total_seconds() if seen else 1e9
            acked = br["counters"].get("acked", 0) + br["counters"].get("returned", 0)
            t = time.monotonic()
            self.rate_hist = [(a, b) for a, b in self.rate_hist if t - a <= 60] + [(t, acked)]
            per_min = self.rate_hist[-1][1] - self.rate_hist[0][1]
            span = self.rate_hist[-1][0] - self.rate_hist[0][0]
            waiting = br["queue"]["waiting"] + br["queue"]["inflight"]
            v = (br.get("agent") or {}).get("v") or "?"
            if age < 30 and br.get("stream_open"):
                ctx.add_class("on")
                rate = f"최근 {int(span)}초 {per_min}건 전달" if span >= 5 else "전달량 계산 중"
                self.banner.set_text(f"● SFH 앱 {v} 연결됨 · {rate} · 대기 {waiting}건")
            else:
                ctx.add_class("warn")
                self.banner.set_text(f"● SFH 앱이 연결되어 있지 않습니다 (마지막 응답 {human(age) if age < 1e8 else '없음'} 전) · "
                                     f"대기 {waiting}건은 연결되면 전송")
        self.paint_buttons()
        return False


class App(Gtk.Application):
    def __init__(self):
        super().__init__(application_id="kr.re.keti.factorysafety.ControlPanel")

    def do_activate(self):
        win = self.props.active_window or Panel(self)
        win.show_all()
        win.present()


if __name__ == "__main__":
    App().run(None)
