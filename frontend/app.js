/* Driver Monitoring System - browser client.
 * Captures webcam (or a video file), streams JPEG frames to the Python backend
 * over a WebSocket, and renders the analysis: overlay, scores, charts, alerts.
 * One frame is in flight at a time, so the frame rate adapts to the backend speed.
 */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const video = $("video"), overlay = $("overlay"), stage = $("stage");
  const octx = overlay.getContext("2d");
  const grab = document.createElement("canvas");
  const gctx = grab.getContext("2d");
  const SEND_WIDTH = 640;

  const state = {
    ws: null, stream: null, running: false, inFlight: false, mirror: false,
    sound: true, config: null, defaults: null, last: null,
    sentAt: 0, fpsTimes: [], history: [], audio: null, lastBeep: 0,
  };

  // ------------------------------------------------------------ WebSocket
  function connect() {
    return new Promise((resolve, reject) => {
      if (state.ws && state.ws.readyState === WebSocket.OPEN) return resolve();
      const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
      ws.binaryType = "arraybuffer";
      ws.onopen = () => { setConn(true); resolve(); };
      ws.onerror = () => reject(new Error("Could not connect to the backend"));
      ws.onclose = () => { setConn(false); state.inFlight = false; if (state.running) stop(); };
      ws.onmessage = (ev) => onMessage(JSON.parse(ev.data));
      state.ws = ws;
    });
  }

  function onMessage(msg) {
    if (msg.type === "hello" || msg.type === "ack") {
      state.config = msg.config;
      if (msg.type === "hello") setCnn(msg.cnn_available);
      return;
    }
    if (msg.type !== "result") return;
    state.inFlight = false;
    const now = performance.now();
    $("chip-latency").textContent = `${Math.round(now - state.sentAt)} ms`;
    state.fpsTimes.push(now);
    while (state.fpsTimes.length && now - state.fpsTimes[0] > 1000) state.fpsTimes.shift();
    $("chip-fps").textContent = `${state.fpsTimes.length} fps`;
    state.last = msg;
    render(msg);
    if (state.running) sendFrame();  // drive the loop from the socket, not timers (timers get throttled)
  }

  function send(obj) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify(obj));
  }

  function sendFrame() {
    if (!state.running || state.inFlight || video.readyState < 2 || !video.videoWidth) {
      if (state.running && !state.inFlight) setTimeout(sendFrame, 30);
      return;
    }
    const scale = Math.min(1, SEND_WIDTH / video.videoWidth);
    grab.width = Math.round(video.videoWidth * scale);
    grab.height = Math.round(video.videoHeight * scale);
    gctx.drawImage(video, 0, 0, grab.width, grab.height);
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    // Synchronous encode: canvas.toBlob is scheduled at low priority and can stall for seconds.
    const b64 = grab.toDataURL("image/jpeg", 0.75).split(",")[1];
    const bin = atob(b64), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    state.inFlight = true;
    state.sentAt = performance.now();
    state.ws.send(bytes.buffer);
  }

  // ------------------------------------------------------------ sources
  async function startCamera() {
    try {
      await connect();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
      stopSource();
      state.stream = stream;
      video.srcObject = stream;
      video.loop = false;
      await video.play();
      begin(true);
    } catch (err) {
      alert(`Could not start the camera: ${err.message}`);
    }
  }

  async function startFile(file) {
    try {
      await connect();
      stopSource();
      video.srcObject = null;
      video.src = URL.createObjectURL(file);
      video.loop = true;
      await video.play();
      begin(false);
    } catch (err) {
      alert(`Could not play that file: ${err.message}`);
    }
  }

  function begin(mirror) {
    state.mirror = mirror;
    stage.classList.toggle("mirror", mirror);
    $("placeholder").hidden = true;
    state.running = true;
    state.history = [];
    send({ type: "reset" });
    $("btn-stop").disabled = false;
    $("btn-calibrate").disabled = false;
    unlockAudio();
    sendFrame();
  }

  function stopSource() {
    if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
    if (video.src && video.src.startsWith("blob:")) URL.revokeObjectURL(video.src);
    video.removeAttribute("src");
    video.srcObject = null;
  }

  function stop() {
    state.running = false;
    stopSource();
    $("placeholder").hidden = false;
    $("btn-stop").disabled = true;
    $("btn-calibrate").disabled = true;
    $("calib").hidden = true;
    stage.classList.remove("alert");
    setStatus("IDLE", "Start the camera to begin");
    $("alert-stack").innerHTML = "";
    octx.clearRect(0, 0, overlay.width, overlay.height);
  }

  // ------------------------------------------------------------ rendering
  const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
  const deg = (v) => (v === undefined ? "–" : `${v > 0 ? "+" : ""}${v.toFixed(0)}°`);

  function setStatus(status, text) {
    const b = $("status-banner");
    b.dataset.status = status;
    $("status-text").textContent = text;
  }

  function render(r) {
    const m = r.metrics || {};
    // status
    const statusText = {
      ATTENTIVE: "ATTENTIVE", CALIBRATING: "CALIBRATING", "NO FACE": "NO FACE DETECTED",
      WARNING: r.alerts.map((a) => a.message).join(" · "),
      ALERT: r.alerts.filter((a) => a.level === "critical").map((a) => a.message).join(" · "),
    }[r.status] || r.status;
    setStatus(r.status, statusText);
    stage.classList.toggle("alert", r.status === "ALERT");
    $("alert-stack").innerHTML = r.alerts
      .map((a) => `<span class="alert-pill ${a.level}">${a.message}</span>`).join("");

    // calibration
    $("calib").hidden = !(r.calibration.active && r.face_detected);
    $("calib-bar").style.width = `${Math.round(r.calibration.progress * 100)}%`;

    drawOverlay(r);
    setCnn(r.cnn_available);

    if (r.face_detected) {
      setRing("fatigue", m.fatigue_score);
      setRing("distraction", m.distraction_score);
      $("m-ear").textContent = fmt(m.ear, 3);
      $("m-ear-thr").textContent = `closed < ${fmt(m.ear_threshold, 3)}`;
      const eyes = $("m-eyes");
      eyes.textContent = m.eyes_closed ? `Closed ${m.closure_seconds.toFixed(1)}s` : "Open";
      eyes.className = m.eyes_closed ? "closed" : "open";
      $("m-pclosed").textContent = `P(closed) ${fmt(m.p_closed, 2)}`;
      $("m-perclos").textContent = m.perclos_window_seconds >= (state.config?.perclos_min_seconds ?? 10)
        ? `${(m.perclos * 100).toFixed(1)}%` : `${(m.perclos * 100).toFixed(1)}%*`;
      $("m-blink").textContent = fmt(m.blink_rate_per_min, 0);
      $("b-ear").style.width = `${Math.round(m.p_closed_ear * 100)}%`;
      const cnnBar = $("b-cnn").parentElement;
      cnnBar.classList.toggle("na", m.p_closed_cnn === null);
      $("b-cnn").style.width = m.p_closed_cnn === null ? "0" : `${Math.round(m.p_closed_cnn * 100)}%`;
      $("m-mar").textContent = fmt(m.mar, 2);
      $("m-mar-thr").textContent = `yawn ≥ ${fmt(m.mar_threshold, 2)}`;
      $("m-yawns").textContent = m.yawns_recent;
      $("m-yawning").textContent = m.yawning ? "Yawning now" : m.yawn_seconds > 0 ? "Mouth open" : "–";
      $("m-yaw").textContent = deg(m.yaw);
      $("m-pitch").textContent = deg(m.pitch);
      $("m-roll").textContent = deg(m.roll);
      $("m-head").textContent = m.head_direction;
      $("m-gaze").textContent = m.gaze_direction;
      $("m-offroad").textContent = m.off_road_seconds > 0 ? `· off road ${m.off_road_seconds.toFixed(1)}s (${m.distraction_reasons.join(", ")})` : "";
      drawGaze(m);
      state.history.push({ t: performance.now(), ear: m.ear, mar: m.mar, thr: m.ear_threshold, marThr: m.mar_threshold, closed: m.eyes_closed });
    } else {
      $("m-offroad").textContent = "";
      $("m-head").textContent = "–";
      $("m-gaze").textContent = "–";
      $("m-eyes").textContent = "–";
      $("m-eyes").className = "";
      state.history.push({ t: performance.now(), ear: null, mar: null });
    }
    const cutoff = performance.now() - 30000;
    while (state.history.length && state.history[0].t < cutoff) state.history.shift();
    drawChart();

    for (const ev of r.new_events) {
      logEvent(ev);
      if (ev.level === "warning") beep("warning");
      speak(ev.message);
    }
    if (r.status === "ALERT") beep("critical");
  }

  function setRing(name, value) {
    const v = Math.max(0, Math.min(100, value || 0));
    const ring = $(`ring-${name}`);
    ring.style.strokeDashoffset = `${263.9 * (1 - v / 100)}`;
    ring.style.stroke = v >= 100 ? "var(--crit)" : v >= 60 ? "var(--warn)" : "var(--ok)";
    $(`val-${name}`).textContent = Math.round(v);
  }

  function drawOverlay(r) {
    const rect = stage.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    if (overlay.width !== Math.round(rect.width * dpr) || overlay.height !== Math.round(rect.height * dpr)) {
      overlay.width = Math.round(rect.width * dpr);
      overlay.height = Math.round(rect.height * dpr);
    }
    octx.setTransform(1, 0, 0, 1, 0, 0);
    octx.clearRect(0, 0, overlay.width, overlay.height);
    if (!r.overlay) return;
    // Map normalised frame coords into the letterboxed video area (object-fit: contain).
    const [fw, fh] = r.frame_size;
    const s = Math.min(overlay.width / fw, overlay.height / fh);
    const ox = (overlay.width - fw * s) / 2, oy = (overlay.height - fh * s) / 2;
    const P = ([x, y]) => [ox + x * fw * s, oy + y * fh * s];
    const m = r.metrics, o = r.overlay;
    const poly = (pts, color, width, close = true, fill = null) => {
      if (!pts || !pts.length) return;
      octx.beginPath();
      pts.forEach((p, i) => { const [x, y] = P(p); i ? octx.lineTo(x, y) : octx.moveTo(x, y); });
      if (close) octx.closePath();
      if (fill) { octx.fillStyle = fill; octx.fill(); }
      octx.strokeStyle = color; octx.lineWidth = width * dpr; octx.stroke();
    };
    poly(o.face_oval, "rgba(139,152,168,.35)", 1);
    const eyeColor = m.eyes_closed ? "#ef4b4b" : "#2fbf71";
    poly(o.right_eye, eyeColor, 1.6, true, m.eyes_closed ? "rgba(239,75,75,.25)" : null);
    poly(o.left_eye, eyeColor, 1.6, true, m.eyes_closed ? "rgba(239,75,75,.25)" : null);
    poly(o.mouth, m.yawning ? "#f2a93b" : "#c77dff", 1.6, true, m.yawning ? "rgba(242,169,59,.25)" : null);
    for (const iris of [o.right_iris, o.left_iris]) {
      if (!iris || m.eyes_closed) continue;
      const [cx, cy] = P(iris[0]);
      const [ex] = P(iris[1]);
      octx.beginPath(); octx.arc(cx, cy, Math.max(Math.abs(ex - cx), 2), 0, Math.PI * 2);
      octx.strokeStyle = "#4aa3ff"; octx.lineWidth = 1.5 * dpr; octx.stroke();
      octx.beginPath(); octx.arc(cx, cy, 1.8 * dpr, 0, Math.PI * 2); octx.fillStyle = "#4aa3ff"; octx.fill();
    }
    if (o.pose_axes) {
      const [n, x, y, z] = o.pose_axes.map(P);
      [[x, "#ef4b4b"], [y, "#2fbf71"], [z, "#4aa3ff"]].forEach(([p, c]) => {
        octx.beginPath(); octx.moveTo(...n); octx.lineTo(...p);
        octx.strokeStyle = c; octx.lineWidth = 2.5 * dpr; octx.stroke();
      });
    }
  }

  function drawGaze(m) {
    const lim = state.config || { gaze_horizontal_limit: 0.55, gaze_vertical_limit: 0.6 };
    const zone = $("gaze-zone"), dot = $("gaze-dot");
    // Driver's left (gaze_x > 0) is drawn on the left, as the driver sees it.
    const toX = (g) => 50 - g * 50 * 0.9, toY = (g) => 50 + g * 50 * 0.9;
    zone.style.left = `${toX(lim.gaze_horizontal_limit)}%`;
    zone.style.right = `${100 - toX(-lim.gaze_horizontal_limit)}%`;
    zone.style.top = "8%";
    zone.style.bottom = `${100 - toY(lim.gaze_vertical_limit)}%`;
    dot.style.left = `${toX(Math.max(-1, Math.min(1, m.gaze_x)))}%`;
    dot.style.top = `${toY(Math.max(-1, Math.min(1, m.gaze_y)))}%`;
    dot.classList.toggle("off", m.gaze_direction !== "center");
  }

  function drawChart() {
    const c = $("chart"), ctx = c.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight;
    if (c.width !== w * dpr) { c.width = w * dpr; c.height = h * dpr; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const now = performance.now(), span = 30000, maxV = 0.9;
    const X = (t) => w - ((now - t) / span) * w, Y = (v) => h - 6 - (v / maxV) * (h - 12);
    // grid
    ctx.strokeStyle = "#243040"; ctx.lineWidth = 1;
    ctx.fillStyle = "#8b98a8"; ctx.font = "10px system-ui";
    for (const v of [0, 0.3, 0.6, 0.9]) {
      ctx.beginPath(); ctx.moveTo(0, Y(v)); ctx.lineTo(w, Y(v)); ctx.stroke();
      ctx.fillText(v.toFixed(1), 2, v >= maxV ? Y(v) + 11 : Y(v) - 2);
    }
    const hist = state.history;
    // shade eye-closed periods
    ctx.fillStyle = "rgba(239,75,75,.15)";
    for (let i = 1; i < hist.length; i++) {
      if (hist[i].closed) ctx.fillRect(X(hist[i - 1].t), 0, X(hist[i].t) - X(hist[i - 1].t) + 1, h);
    }
    const line = (key, color, dash = false) => {
      ctx.beginPath(); let pen = false;
      for (const p of hist) {
        if (p[key] === null || p[key] === undefined) { pen = false; continue; }
        const x = X(p.t), y = Y(Math.min(p[key], maxV));
        pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y); pen = true;
      }
      ctx.setLineDash(dash ? [4, 4] : []);
      ctx.strokeStyle = color; ctx.lineWidth = dash ? 1 : 2; ctx.stroke();
      ctx.setLineDash([]);
    };
    const css = getComputedStyle(document.documentElement);
    line("thr", css.getPropertyValue("--c-ear"), true);
    line("marThr", css.getPropertyValue("--c-mar"), true);
    line("ear", css.getPropertyValue("--c-ear"));
    line("mar", css.getPropertyValue("--c-mar"));
  }

  function logEvent(ev) {
    const log = $("log");
    log.querySelector(".empty")?.remove();
    const li = document.createElement("li");
    li.className = ev.level;
    li.innerHTML = `<time>${new Date().toLocaleTimeString([], { hour12: false })}</time><span></span>`;
    li.querySelector("span").textContent = ev.message;
    log.prepend(li);
    while (log.children.length > 100) log.lastChild.remove();
  }

  // ------------------------------------------------------------ audio alerts
  function unlockAudio() {
    if (!state.audio) state.audio = new (window.AudioContext || window.webkitAudioContext)();
    if (state.audio.state === "suspended") state.audio.resume();
  }

  function tone(freq, start, dur, gain = 0.25) {
    const ctx = state.audio, o = ctx.createOscillator(), g = ctx.createGain();
    o.type = "square"; o.frequency.value = freq;
    g.gain.setValueAtTime(gain, ctx.currentTime + start);
    g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + start + dur);
    o.connect(g).connect(ctx.destination);
    o.start(ctx.currentTime + start); o.stop(ctx.currentTime + start + dur);
  }

  function beep(kind) {
    if (!state.sound || !state.audio) return;
    const now = performance.now();
    if (kind === "critical") {
      if (now - state.lastBeep < 450) return;
      state.lastBeep = now;
      tone(1200, 0, 0.18, 0.3); tone(900, 0.2, 0.18, 0.3);
    } else {
      tone(700, 0, 0.12); tone(700, 0.18, 0.12);
    }
  }

  function speak(text) {
    if (!state.sound || !("speechSynthesis" in window)) return;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text.replace(" - ", ". "));
    u.rate = 1.05;
    speechSynthesis.speak(u);
  }

  // ------------------------------------------------------------ misc UI
  function setConn(on) {
    const c = $("chip-conn");
    c.classList.toggle("on", on);
    c.querySelector("b").textContent = on ? "Backend connected" : "Disconnected";
  }

  function setCnn(available) {
    const c = $("chip-cnn");
    c.textContent = available ? "CNN: active" : "CNN: not trained (EAR only)";
    c.classList.toggle("good", !!available);
  }

  const SETTINGS = [
    ["ear_closed_ratio", "Eye closed at % of calibrated EAR", 0.5, 0.9, 0.01],
    ["microsleep_seconds", "Microsleep alert after (s)", 0.5, 3, 0.1],
    ["perclos_warning", "PERCLOS warning", 0.05, 0.4, 0.01],
    ["cnn_weight", "CNN weight in eye-state fusion", 0, 1, 0.05],
    ["mar_yawn", "Yawn mouth ratio", 0.3, 1.0, 0.01],
    ["yawn_warning_count", "Yawns in 5 min for warning", 1, 10, 1],
    ["yaw_limit_deg", "Head turn limit (°)", 10, 60, 1],
    ["pitch_down_limit_deg", "Head down limit (°)", 5, 45, 1],
    ["gaze_horizontal_limit", "Gaze side limit", 0.2, 1.0, 0.05],
    ["distraction_seconds", "Distraction alert after (s)", 0.5, 6, 0.1],
  ];

  function buildSettings() {
    const box = $("settings-fields");
    box.innerHTML = "";
    const cfg = state.config || state.defaults;
    for (const [key, label, min, max, step] of SETTINGS) {
      const row = document.createElement("div");
      row.className = "field";
      row.innerHTML = `<label for="s-${key}">${label}</label>
        <input type="range" id="s-${key}" min="${min}" max="${max}" step="${step}" value="${cfg[key]}">
        <output>${cfg[key]}</output>`;
      const input = row.querySelector("input"), out = row.querySelector("output");
      input.addEventListener("input", () => {
        out.textContent = input.value;
        send({ type: "config", values: { [key]: Number(input.value) } });
        if (state.config) state.config[key] = Number(input.value);
      });
      box.appendChild(row);
    }
  }

  $("btn-camera").addEventListener("click", startCamera);
  $("file-input").addEventListener("change", (e) => { if (e.target.files[0]) startFile(e.target.files[0]); e.target.value = ""; });
  $("btn-stop").addEventListener("click", stop);
  $("btn-calibrate").addEventListener("click", () => send({ type: "calibrate" }));
  $("btn-sound").addEventListener("click", (e) => {
    state.sound = !state.sound;
    e.target.setAttribute("aria-pressed", String(state.sound));
    e.target.textContent = state.sound ? "Sound on" : "Sound off";
    if (state.sound) unlockAudio(); else speechSynthesis?.cancel();
  });
  $("btn-settings").addEventListener("click", () => { buildSettings(); $("settings").showModal(); });
  $("btn-defaults").addEventListener("click", () => {
    send({ type: "config", values: state.defaults });
    state.config = { ...state.defaults };
    buildSettings();
  });
  $("btn-clear").addEventListener("click", () => { $("log").innerHTML = '<li class="empty">No events yet</li>'; });
  window.addEventListener("resize", () => state.last && drawOverlay(state.last));

  fetch("/api/config").then((r) => r.json()).then((cfg) => { state.defaults = cfg; if (!state.config) state.config = { ...cfg }; });
  fetch("/api/health").then((r) => r.json()).then((h) => setCnn(h.cnn.available)).catch(() => {});
  drawChart();
})();
