"use strict";
// Experimental digital twin: renders the latest /api/state snapshot as a pseudo-3D scene.
// Display only: no thresholds here feed decisions; colours are visual cues.
(() => {
  const TOKEN_KEY = "factory-safety-dashboard-token";
  const canvas = document.getElementById("scene");
  const ctx = canvas.getContext("2d");
  const byId = (id) => document.getElementById(id);

  let token = "";
  let state = null;
  let receivedAt = 0;
  let pollBusy = false;
  let connected = false;
  let lastThermalKey = null;
  const thermal = document.createElement("canvas");
  thermal.width = 160; thermal.height = 120;
  let thermalReady = false;
  let hotPixel = null;

  const view = { yaw: -0.65, pitch: 0.55, zoom: 1, spin: false };
  const shown = { pm: 0, co2: 400, amps: 0, ntc: 25, bmeT: 25, rh: 40 };
  const particles = [];
  let flow = 0;
  let fan = 0;

  function getToken() {
    const provided = new URLSearchParams(location.hash.slice(1)).get("token");
    try {
      if (provided) sessionStorage.setItem(TOKEN_KEY, provided);
      token = provided || sessionStorage.getItem(TOKEN_KEY) || "";
    } catch (_) { token = provided || ""; }
    if (provided) history.replaceState(null, "", location.pathname);
  }

  async function poll() {
    if (!token || pollBusy) return;
    pollBusy = true;
    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), 4000);
    try {
      const response = await fetch("/api/state", { cache: "no-store", signal: abort.signal,
                                                   headers: { "X-Dashboard-Token": token } });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      state = await response.json();
      receivedAt = performance.now();
      connected = true;
      decodeThermal();
      updatePanel();
    } catch (_) {
      connected = false;
      updatePanel();
    } finally {
      clearTimeout(timer);
      pollBusy = false;
    }
  }

  // ---- data access -------------------------------------------------------
  const snap = () => state?.preview?.snapshot || null;
  const sensor = (name) => snap()?.sensors?.[name] || null;
  function value(name, key) {
    const s = sensor(name);
    const v = s?.status === "ok" ? s.values?.[key] : null;
    return typeof v === "number" && Number.isFinite(v) ? v : null;
  }
  function stale() {
    if (!connected || !snap()) return true;
    if (state.mode === "replay") return false; // replay cycles recorded snapshots; age is meaningless
    const age = (state.preview_age_ms ?? 0) + (performance.now() - receivedAt);
    return !state.preview_current || age > 3500;
  }
  function led(name) {
    const s = sensor(name);
    if (!s || s.status === "disabled") return "#4a5566";
    if (s.status === "warming_up") return "#e7ba76";
    if (s.status !== "ok") return "#f49999";
    return s.fresh === false || stale() ? "#e7ba76" : "#71e0bc";
  }

  // FLIR frame -> ironbow-like texture, normalised to the frame's own min/max.
  function ironbow(t) {
    const r = Math.min(1, Math.max(0, 1.6 * t - 0.1));
    const g = Math.min(1, Math.max(0, 2.2 * t - 1.1));
    const b = Math.min(1, Math.max(0, t < 0.35 ? 0.3 + 1.5 * t : 1.6 - 2.6 * t));
    return [r * 255, g * 255, (t > 0.85 ? (t - 0.85) * 5 : b) * 255];
  }
  function decodeThermal() {
    const t = state?.preview?.thermal;
    const s = snap();
    if (!t || !s || t.snapshot_sequence !== s.sequence || t.encoding !== "base64" || t.dtype !== "<u2" ||
        t.shape?.[0] !== 120 || t.shape?.[1] !== 160) return;
    const key = `${state.preview.run_id}:${s.sequence}:${t.frame_sequence}`;
    if (key === lastThermalKey) return;
    lastThermalKey = key;
    const bin = atob(t.data);
    if (bin.length !== 120 * 160 * 2) return;
    const raw = new Uint16Array(120 * 160);
    let lo = 65535, hi = 0, hiAt = 0;
    for (let i = 0; i < raw.length; i++) {
      const v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
      raw[i] = v;
      if (v < lo) lo = v;
      if (v > hi) { hi = v; hiAt = i; }
    }
    const tctx = thermal.getContext("2d");
    const img = tctx.createImageData(160, 120);
    const span = Math.max(1, hi - lo);
    for (let i = 0; i < raw.length; i++) {
      const [r, g, b] = ironbow((raw[i] - lo) / span);
      img.data[4 * i] = r; img.data[4 * i + 1] = g; img.data[4 * i + 2] = b; img.data[4 * i + 3] = 255;
    }
    tctx.putImageData(img, 0, 0);
    thermalReady = true;
    hotPixel = { u: (hiAt % 160) / 160, v: Math.floor(hiAt / 160) / 120, c: hi / 100 - 273.15 };
  }

  // ---- side panel --------------------------------------------------------
  const ROWS = [
    ["CT1 전류", "ct1", "current_a_nominal", 2, "A"],
    ["NTC 표면", "ntc", "temperature_c", 1, "°C"],
    ["PM1.0", "sps30", "pm1_0_ug_m3", 1, "µg/m³"],
    ["PM2.5", "sps30", "pm2_5_ug_m3", 1, "µg/m³"],
    ["PM10", "sps30", "pm10_ug_m3", 1, "µg/m³"],
    ["CO₂", "scd30", "co2_ppm", 0, "ppm"],
    ["온도 (BME680)", "bme680", "temperature_c", 1, "°C"],
    ["습도 (BME680)", "bme680", "humidity_pct", 0, "%"],
    ["기압", "bme680", "pressure_hpa", 0, "hPa"],
    ["가스 저항", "bme680", "gas_ohm", 0, "Ω"],
    ["열화상 최대", "flir", "max_c", 1, "°C"],
    ["열화상 평균", "flir", "mean_c", 1, "°C"],
    ["TVOC (SGP30)", "sgp30", "tvoc_ppb", 0, "ppb"],
  ];
  function updatePanel() {
    const mode = byId("mode");
    const s = snap();
    if (!token) { mode.textContent = "토큰 없음"; mode.className = "pill down"; }
    else if (!connected) { mode.textContent = "연결 끊김"; mode.className = "pill down"; }
    else if (state.mode === "replay") { mode.textContent = "기록 재생"; mode.className = "pill replay"; }
    else { mode.textContent = stale() ? "LIVE · 지연" : "LIVE"; mode.className = "pill live"; }
    byId("seq").textContent = s ? `#${s.sequence}` : "—";
    byId("stamp").textContent = s?.timestamp_utc ? new Date(s.timestamp_utc).toLocaleTimeString() : "—";
    const list = byId("values");
    list.replaceChildren();
    for (const [label, name, key, digits, unit] of ROWS) {
      const dt = document.createElement("dt");
      const dot = document.createElement("i");
      dot.className = "led";
      dot.style.background = led(name);
      dt.append(dot, label);
      const dd = document.createElement("dd");
      const v = value(name, key);
      dd.textContent = v === null ? (sensor(name)?.status === "disabled" ? "비활성" : "—") : `${v.toFixed(digits)} ${unit}`;
      list.append(dt, dd);
    }
    const overlay = byId("overlay");
    let message = "";
    if (!token) message = "collect.sh dashboard 가 출력한 토큰 주소로 대시보드를 먼저 열어 주세요.";
    else if (!connected) message = "대시보드 서버에 연결할 수 없습니다.";
    else if (!s) message = "수집 중인 스냅샷이 없습니다. 대시보드에서 수집을 시작하세요.";
    else if (stale()) message = "최신 스냅샷이 아닙니다 · 마지막 값을 표시 중";
    overlay.textContent = message;
    overlay.hidden = !message;
  }

  // ---- projection --------------------------------------------------------
  let W = 0, H = 0, scale = 1;
  function resize() {
    const r = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    W = r.width; H = r.height;
  }
  function rot(x, y, z) {
    const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw);
    const cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
    const rx = x * cy - y * sy, ry = x * sy + y * cy;
    return [rx, ry * cp - z * sp, ry * sp + z * cp];
  }
  function P(x, y, z) {
    const [rx, depth, up] = rot(x, y, z);
    return { x: W / 2 + rx * scale, y: H * 0.62 - up * scale, d: depth };
  }

  // ---- drawables (painter's algorithm) ----------------------------------
  let items = [];
  const add = (d, draw) => items.push({ d, draw });
  const LIGHT = (() => { const l = [0.4, -0.5, 0.75]; const n = Math.hypot(...l); return l.map((v) => v / n); })();
  function shade(hex, k) {
    const n = parseInt(hex.slice(1), 16);
    const f = (c) => Math.round(Math.min(255, c * k));
    return `rgb(${f(n >> 16)},${f((n >> 8) & 255)},${f(n & 255)})`;
  }
  function poly(points, fill, stroke = "rgba(0,0,0,.35)", alpha = 1) {
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.closePath();
    ctx.fillStyle = fill; ctx.fill();
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
    ctx.globalAlpha = 1;
  }
  // Axis-aligned box; faces[name] may override a face drawing (e.g. textures).
  function box(x0, y0, z0, x1, y1, z1, color, faces = {}) {
    const c = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
               [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
    const defs = { bottom: [[0, 3, 2, 1], [0, 0, -1]], top: [[4, 5, 6, 7], [0, 0, 1]],
                   front: [[0, 1, 5, 4], [0, -1, 0]], back: [[2, 3, 7, 6], [0, 1, 0]],
                   left: [[3, 0, 4, 7], [-1, 0, 0]], right: [[1, 2, 6, 5], [1, 0, 0]] };
    for (const [name, [idx, n]] of Object.entries(defs)) {
      const nr = rot(...n);
      if (nr[1] >= 0) continue; // faces away from camera
      const pts = idx.map((i) => P(...c[i]));
      const depth = pts.reduce((s, p) => s + p.d, 0) / 4;
      const k = 0.55 + 0.6 * Math.max(0, n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]);
      add(depth, () => (faces[name] ? faces[name](pts) : poly(pts, shade(color, k))));
    }
  }
  function line3(a, b, color, width = 2, dash = null) {
    const p = P(...a), q = P(...b);
    add((p.d + q.d) / 2, () => {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []);
      ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke(); ctx.setLineDash([]);
    });
  }
  function path3(points, color, width) {
    for (let i = 1; i < points.length; i++) line3(points[i - 1], points[i], color, width);
  }
  function along(points, t) {
    const lens = [];
    let total = 0;
    for (let i = 1; i < points.length; i++) {
      const l = Math.hypot(...points[i].map((v, k) => v - points[i - 1][k]));
      lens.push(l); total += l;
    }
    let s = (((t % 1) + 1) % 1) * total;
    for (let i = 0; i < lens.length; i++) {
      if (s <= lens[i]) return points[i].map((v, k) => v + (points[i + 1][k] - v) * (s / lens[i]));
      s -= lens[i];
    }
    return points[points.length - 1];
  }
  function dot3(a, r, color, glow = 0) {
    const p = P(...a);
    add(p.d - 0.001, () => {
      if (glow) { ctx.shadowColor = color; ctx.shadowBlur = glow; }
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0;
    });
  }
  function ring3(center, radius, axis, color, width) {
    const pts = [];
    for (let i = 0; i <= 24; i++) {
      const a = (i / 24) * Math.PI * 2;
      const u = Math.cos(a) * radius, v = Math.sin(a) * radius;
      pts.push(axis === "y" ? [center[0] + u, center[1], center[2] + v] : [center[0], center[1] + u, center[2] + v]);
    }
    path3(pts, color, width);
  }
  const labels = [];
  function label(anchor, title, text, color) { labels.push({ p: P(...anchor), title, text, color }); }

  // ---- scene -------------------------------------------------------------
  const CABLE = [[-2, -0.5, 1.2], [-2, -1.6, 1.2], [-2, -1.6, 0.02], [0.2, -1.6, 0.02], [0.2, -3.2, 0.02]];
  const CT_AT = [-0.9, -1.6, 0.02];

  function levelColor(v, good, warn) { return v === null ? "#8d9cb0" : v < good ? "#71e0bc" : v < warn ? "#e7ba76" : "#f49999"; }

  function scene(dt) {
    items = []; labels.length = 0;
    const live = !stale();
    const amps = value("ct1", "current_a_nominal");
    const pm = value("sps30", "pm2_5_ug_m3");
    const co2 = value("scd30", "co2_ppm");
    const ntc = value("ntc", "temperature_c");
    const k = 1 - Math.exp(-dt / 0.5);
    if (amps !== null) shown.amps += (amps - shown.amps) * k;
    if (pm !== null) shown.pm += (pm - shown.pm) * k;
    if (co2 !== null) shown.co2 += (co2 - shown.co2) * k;
    if (ntc !== null) shown.ntc += (ntc - shown.ntc) * k;

    // floor grid
    for (let i = -4; i <= 4; i++) {
      line3([i, -3.5, 0], [i, 3, 0], "rgba(118,179,250,.10)", 1);
      line3([-4, i * 0.8 - 0.2, 0], [4, i * 0.8 - 0.2, 0], "rgba(118,179,250,.10)", 1);
    }
    items.forEach((it) => { it.d += 100; }); // grid always behind

    // machine with FLIR texture on its +x face
    const flirTex = (pts) => {
      if (!thermalReady || sensor("flir")?.status !== "ok") return poly(pts, "#3b4656");
      // pts = right face: (x1,y0,z0),(x1,y1,z0),(x1,y1,z1),(x1,y0,z1) -> image top-left = (y0,z1)
      const tl = pts[3], tr = pts[2], bl = pts[0];
      ctx.save();
      ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y))); ctx.closePath(); ctx.clip();
      ctx.setTransform(...dprTransform((tr.x - tl.x) / 160, (tr.y - tl.y) / 160, (bl.x - tl.x) / 120, (bl.y - tl.y) / 120, tl.x, tl.y));
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(thermal, 0, 0);
      ctx.restore();
      if (hotPixel) {
        const hx = tl.x + (tr.x - tl.x) * hotPixel.u + (bl.x - tl.x) * hotPixel.v;
        const hy = tl.y + (tr.y - tl.y) * hotPixel.u + (bl.y - tl.y) * hotPixel.v;
        ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(hx, hy, 7, 0, Math.PI * 2); ctx.stroke();
      }
    };
    box(-3, -0.9, 0, -1, 0.9, 1.8, "#4b5a6e", { right: flirTex });
    box(-2.9, -0.8, 1.8, -1.1, 0.8, 1.95, "#3c4858");
    label([-1, 0.9, 1.8], "설비 (FLIR 대상)", sensor("flir")?.status === "ok"
      ? `최대 ${value("flir", "max_c")?.toFixed(1)} °C · 평균 ${value("flir", "mean_c")?.toFixed(1)} °C` : "열화상 없음", led("flir"));

    // power cable with CT1 clamp; pulse speed follows current
    path3(CABLE, "#1d2633", 7);
    path3(CABLE, "#2f3d52", 4);
    const ampsOn = sensor("ct1")?.status === "ok";
    flow += dt * (live && ampsOn ? Math.min(1.5, 0.04 + shown.amps * 0.15) : 0);
    const pulses = ampsOn ? Math.min(14, 3 + Math.round(shown.amps * 2)) : 0;
    for (let i = 0; i < pulses; i++) dot3(along(CABLE, flow + i / pulses), 3, "#76b3fa", 10);
    ring3(CT_AT, 0.22, "x", led("ct1"), 5);
    path3([CT_AT, [-0.9, -1.6, 0.6], [1.2, -0.3, 0.86]], "rgba(141,156,176,.5)", 1.5);
    label([-0.9, -1.6, 0.3], "CT1 (SCT024TS)", amps === null ? "—" : `${amps.toFixed(2)} A`, led("ct1"));

    // NTC probe from board to machine face
    const ntcColor = levelColor(shown.ntc, 40, 60);
    path3([[1.2, 0.3, 0.86], [0, 0.6, 0.9], [-1, 0.4, 0.9]], "rgba(141,156,176,.6)", 1.5);
    dot3([-1, 0.4, 0.9], 5, sensor("ntc")?.status === "ok" ? ntcColor : "#4a5566", 12);
    label([-1, 0.4, 0.75], "NTC 표면온도", ntc === null ? "—" : `${ntc.toFixed(1)} °C`, led("ntc"));

    // FLIR camera on a post, aimed at the machine
    box(0.6, 1.4, 0, 0.7, 1.5, 1.0, "#2a3442");
    box(0.45, 1.3, 1.0, 0.85, 1.6, 1.25, "#56657a");
    line3([0.45, 1.45, 1.12], [-1, 0.9, 1.8], "rgba(244,153,153,.25)", 1, [4, 4]);
    line3([0.45, 1.45, 1.12], [-1, -0.9, 0], "rgba(244,153,153,.25)", 1, [4, 4]);

    // sensor station: table, PCB, Jetson, modules
    box(1, -0.8, 0, 3, 0.8, 0.8, "#283444");
    box(1.1, -0.7, 0.8, 2.9, 0.7, 0.84, "#1f6b4f");
    box(2.3, 0.15, 0.84, 2.85, 0.65, 1.05, "#2b2f36");
    label([2.85, 0.65, 1.05], "Jetson Orin Nano", state?.mode === "replay" ? "기록 재생" : (live ? "수집 중" : "대기"), live ? "#71e0bc" : "#e7ba76");
    const modules = [
      ["ADS1115", "ct1", [1.2, -0.25, 0.84], [0.35, 0.25, 0.08], "#3b4f86"],
      ["BME680", "bme680", [1.2, 0.2, 0.84], [0.25, 0.25, 0.06], "#6b3b86"],
      ["SGP30", "sgp30", [1.6, 0.25, 0.84], [0.25, 0.2, 0.06], "#7a2f3a"],
      ["SPS30", "sps30", [1.7, -0.6, 0.84], [0.5, 0.45, 0.22], "#c9ccd1"],
      ["SCD30", "scd30", [2.35, -0.55, 0.84], [0.45, 0.3, 0.08], "#2b6e3b"],
    ];
    for (const [name, key, [x, y, z], [w, d, h], color] of modules) {
      box(x, y, z, x + w, y + d, z + h, color);
      dot3([x + w - 0.05, y + 0.05, z + h + 0.01], 3.5, led(key), 8);
    }
    // SPS30 fan
    fan += dt * (sensor("sps30")?.status === "ok" && live ? 9 : 0);
    const fc = [1.95, -0.6, 1.0];
    for (let b = 0; b < 3; b++) {
      const a = fan + (b * 2 * Math.PI) / 3;
      line3(fc, [fc[0] + Math.cos(a) * 0.14, fc[1], fc[2] + Math.sin(a) * 0.08], "#6f7782", 3);
    }

    // air: particles ~ PM2.5, drifting toward the SPS30 inlet
    const pmOn = sensor("sps30")?.status === "ok";
    const want = pmOn ? Math.min(420, Math.round(25 + shown.pm * 6)) : 0;
    while (particles.length < want) particles.push(spawn());
    particles.length = Math.min(particles.length, want);
    const pmColor = levelColor(shown.pm, 15, 35);
    for (const q of particles) {
      if (live) {
        const dx = fc[0] - q.x, dy = fc[1] - q.y, dz = fc[2] - q.z;
        const r = Math.hypot(dx, dy, dz) + 1e-6;
        const pull = r < 1.2 ? 0.5 / r : 0;
        q.x += (q.vx + dx * pull * 0.3) * dt; q.y += (q.vy + dy * pull * 0.3) * dt; q.z += (q.vz + dz * pull * 0.3) * dt;
        q.life -= dt;
        if (q.life <= 0 || r < 0.12) Object.assign(q, spawn());
      }
      dot3([q.x, q.y, q.z], q.s, pmColor);
    }
    label([1.95, -0.6, 1.1], "SPS30 미세먼지", pm === null ? "—" : `PM2.5 ${pm.toFixed(1)} µg/m³`, led("sps30"));

    // CO2 haze around the station: opacity ~ (CO2-400)/1600
    const haze = sensor("scd30")?.status === "ok" ? Math.min(0.5, Math.max(0, (shown.co2 - 400) / 1600) * 0.5 + 0.04) : 0;
    const hc = P(2, 0, 1.2);
    add(-1e3, () => {
      if (!haze) return;
      const g = ctx.createRadialGradient(hc.x, hc.y, 10, hc.x, hc.y, scale * 2.2);
      const col = shown.co2 < 1000 ? "188,161,250" : shown.co2 < 2000 ? "231,186,118" : "244,153,153";
      g.addColorStop(0, `rgba(${col},${haze})`); g.addColorStop(1, `rgba(${col},0)`);
      ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
    });
    label([2.6, -0.4, 0.95], "SCD30 CO₂", co2 === null ? "—" : `${co2.toFixed(0)} ppm`, led("scd30"));
    const bt = value("bme680", "temperature_c"), bh = value("bme680", "humidity_pct");
    label([1.3, 0.35, 0.92], "BME680", bt === null ? "—" : `${bt.toFixed(1)} °C · ${bh?.toFixed(0)} %`, led("bme680"));
  }

  function spawn() {
    return { x: 0.4 + Math.random() * 3.2, y: -1.6 + Math.random() * 3, z: 0.3 + Math.random() * 1.8,
             vx: (Math.random() - 0.5) * 0.15, vy: (Math.random() - 0.5) * 0.15, vz: (Math.random() - 0.5) * 0.08,
             life: 3 + Math.random() * 6, s: 1 + Math.random() * 1.6 };
  }

  function dprTransform(a, b, c, d, e, f) {
    const r = window.devicePixelRatio || 1;
    return [a * r, b * r, c * r, d * r, e * r, f * r];
  }

  function drawLabels() {
    ctx.font = "12px 'Noto Sans CJK KR', system-ui, sans-serif";
    const placed = [];
    for (const l of labels.sort((a, b) => a.p.y - b.p.y)) {
      let x = l.p.x + 14, y = l.p.y - 30;
      const w = Math.max(ctx.measureText(l.title).width, ctx.measureText(l.text).width) + 20, h = 36;
      for (const r of placed) if (x < r.x + r.w && x + w > r.x && y < r.y + r.h && y + h > r.y) y = r.y + r.h + 4;
      placed.push({ x, y, w, h });
      ctx.strokeStyle = "rgba(141,156,176,.5)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(l.p.x, l.p.y); ctx.lineTo(x, y + h / 2); ctx.stroke();
      ctx.fillStyle = "rgba(18,27,38,.88)"; ctx.strokeStyle = "#263345";
      ctx.beginPath(); ctx.roundRect(x, y, w, h, 6); ctx.fill(); ctx.stroke();
      ctx.fillStyle = l.color; ctx.beginPath(); ctx.arc(x + 9, y + 11, 3, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#8d9cb0"; ctx.fillText(l.title, x + 16, y + 15);
      ctx.fillStyle = "#e8edf4"; ctx.fillText(l.text, x + 8, y + 30);
    }
  }

  let last = performance.now();
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (view.spin) view.yaw += dt * 0.15;
    scale = Math.min(W / 9, H / 6) * view.zoom;
    ctx.clearRect(0, 0, W, H);
    scene(dt);
    items.sort((a, b) => b.d - a.d).forEach((it) => it.draw());
    drawLabels();
    requestAnimationFrame(frame);
  }

  // ---- interaction -------------------------------------------------------
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; canvas.classList.add("drag"); canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    view.yaw += (e.clientX - drag.x) * 0.008;
    view.pitch = Math.min(1.35, Math.max(0.1, view.pitch + (e.clientY - drag.y) * 0.006));
    drag = { x: e.clientX, y: e.clientY };
  });
  canvas.addEventListener("pointerup", () => { drag = null; canvas.classList.remove("drag"); });
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); view.zoom = Math.min(3, Math.max(0.5, view.zoom * Math.exp(-e.deltaY * 0.001))); }, { passive: false });
  canvas.addEventListener("dblclick", () => { Object.assign(view, { yaw: -0.65, pitch: 0.55, zoom: 1 }); });
  byId("spin").addEventListener("click", (e) => { view.spin = !view.spin; e.currentTarget.classList.toggle("on", view.spin); });
  window.addEventListener("resize", resize);

  getToken();
  resize();
  updatePanel();
  void poll();
  setInterval(() => { void poll(); }, 1000);
  requestAnimationFrame(frame);
})();
