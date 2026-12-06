// Live inference page: pick a test image (or upload one), the server runs the chosen model and we
// draw its polygons. The confidence slider filters the returned detections client-side.
import { CLASS_COLORS } from "../colors.js";

const MODELS = ["R4_final", "rayen_f1"];
const MAX_UPLOAD = 11 * 1024 * 1024; // server limit is 15 MB of JSON; base64 inflates by 4/3;

let abort = null; // set by mount; unmount flips it so late responses are ignored

function drawPolys(canvas, img, polys, labelOf) {
  canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
  const g = canvas.getContext("2d");
  g.drawImage(img, 0, 0);
  const lw = Math.max(2, img.naturalWidth / 320), fs = Math.max(13, Math.round(img.naturalWidth / 40));
  g.lineWidth = lw; g.lineJoin = "round"; g.font = `600 ${fs}px "Segoe UI", sans-serif`; g.textBaseline = "top";
  for (const d of polys) {
    if (d.poly.length < 2) continue;
    const col = CLASS_COLORS[d.cls] || "#fff";
    g.beginPath();
    d.poly.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.closePath();
    g.globalAlpha = 0.4; g.fillStyle = col; g.fill();
    g.globalAlpha = 1; g.strokeStyle = col; g.stroke();
    const label = labelOf(d);
    if (!label) continue;
    const x0 = Math.min(...d.poly.map((p) => p[0])), y0 = Math.min(...d.poly.map((p) => p[1]));
    const tw = g.measureText(label).width + 8, th = fs + 6;
    const ly = y0 - th >= 0 ? y0 - th : y0, lx = Math.min(Math.max(0, x0), canvas.width - tw);
    g.fillStyle = "rgba(11,16,22,.85)"; g.fillRect(lx, ly, tw, th);
    g.fillStyle = col; g.fillText(label, lx + 4, ly + 3);
  }
}

export function mount(el, ctx) {
  let alive = true;
  abort = () => { alive = false; };
  const st = { model: MODELS[0], conf: 0.25, img: null, name: null, res: null, busy: false, seq: 0 };

  el.innerHTML = `
    <div class="inf-page">
      <div class="page-head"><h1>Live inference</h1>
        <p>Pick a test image or drop your own. The model runs here, offline, on this laptop.</p></div>
      <div class="inf-bar card">
        <div class="inf-ctl"><label>Model</label>
          <div class="seg" id="inf-model">${MODELS.map((m) => `<button data-m="${m}">${m}</button>`).join("")}</div></div>
        <div class="inf-ctl inf-conf"><label>Confidence ≥ <b class="mono" id="inf-cv">0.25</b></label>
          <input type="range" id="inf-conf" min="0.1" max="0.95" step="0.01" value="0.25" aria-label="Confidence threshold"></div>
        <div class="stat-strip" id="inf-stats"></div>
        <span class="chip" id="inf-status"><span class="dot"></span><span id="inf-status-t">Checking model…</span></span>
      </div>
      <div class="error-banner" id="inf-err" hidden></div>
      <div class="inf-main">
        <aside class="inf-side card">
          <h2>Test images</h2>
          <div class="inf-drop" id="inf-drop" tabindex="0" role="button">
            <b>Drop an image here</b><span>or click to choose a file</span>
            <input type="file" id="inf-file" accept="image/*" hidden>
          </div>
          <div class="inf-gallery" id="inf-gal"></div>
        </aside>
        <section class="inf-view">
          <div class="card inf-pane"><h2>Prediction <span class="tag measured" id="inf-ptag">LIVE</span></h2>
            <div class="inf-cv"><canvas id="inf-pred"></canvas><div class="inf-empty" id="inf-empty">Select an image to run the model</div>
            <div class="inf-busy" id="inf-busy" hidden>Running model…</div></div></div>
          <div class="card inf-pane" id="inf-gt-pane"><h2>Ground truth <span class="tag measured">MEASURED</span></h2>
            <div class="inf-cv"><canvas id="inf-gt"></canvas></div></div>
        </section>
      </div>
      <div class="inf-legend" id="inf-legend"></div>
    </div>`;

  const $ = (s) => el.querySelector(s);
  const errEl = $("#inf-err"), statusT = $("#inf-status-t"), statusChip = $("#inf-status");
  const gtPane = $("#inf-gt-pane"), predC = $("#inf-pred"), gtC = $("#inf-gt");
  const showErr = (m) => { errEl.textContent = m; errEl.hidden = !m; };
  gtPane.hidden = true;

  // Legend (class colours).
  const names = ctx.mission.world.classes;
  $("#inf-legend").innerHTML = names.map((n, c) => `<span><i style="background:${CLASS_COLORS[c]}"></i>${n}</span>`).join("");

  // Model segmented control.
  const segBtns = [...el.querySelectorAll("#inf-model button")];
  const syncSeg = () => segBtns.forEach((b) => b.classList.toggle("active", b.dataset.m === st.model));
  segBtns.forEach((b) => b.addEventListener("click", () => {
    if (st.model === b.dataset.m) return;
    st.model = b.dataset.m; syncSeg(); run();
  }));
  syncSeg();

  // Slider: client-side re-filter only.
  const conf = $("#inf-conf");
  conf.addEventListener("input", () => { st.conf = +conf.value; $("#inf-cv").textContent = st.conf.toFixed(2); render(); });

  function stats() {
    const r = st.res;
    const vis = r ? r.dets.filter((d) => d.conf >= st.conf).length : null;
    const cell = (l, v, u = "") => `<div class="stat"><label>${l}</label><span class="v">${v}</span><span class="u">${u}</span></div>`;
    $("#inf-stats").innerHTML = cell("Inference", r ? Math.round(r.ms) : "—", "ms") +
      cell("Detections", vis ?? "—") + cell("Model", r ? r.model : st.model);
  }

  function render() {
    stats();
    if (!st.img || !st.res) return;
    const dets = st.res.dets.filter((d) => d.conf >= st.conf);
    drawPolys(predC, st.img, dets, (d) => `${d.name} ${d.conf.toFixed(2)}`);
    const hasGt = Array.isArray(st.res.gt);
    gtPane.hidden = !hasGt;
    el.querySelector(".inf-view").classList.toggle("single", !hasGt);
    if (hasGt) drawPolys(gtC, st.img, st.res.gt, (d) => d.name);
  }

  async function post(body) {
    const r = await fetch("/api/infer", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    let j = {};
    try { j = await r.json(); } catch { /* non-JSON error body */ }
    if (!r.ok) throw new Error(j.error || `Server error ${r.status}`);
    return j;
  }

  async function run() {
    if (!st.src) return;
    const seq = ++st.seq;
    showErr("");
    $("#inf-busy").hidden = false; $("#inf-empty").hidden = true;
    try {
      const j = await post({ ...st.src, model: st.model });
      if (!alive || seq !== st.seq) return;
      st.res = j;
      await loadImg();
      if (!alive || seq !== st.seq) return;
      render();
    } catch (e) {
      if (!alive || seq !== st.seq) return;
      st.res = null; st.img = null;
      for (const c of [predC, gtC]) c.getContext("2d").clearRect(0, 0, c.width, c.height);
      gtPane.hidden = true;
      $("#inf-empty").hidden = false;
      stats();
      showErr(e.message);
    } finally {
      if (alive && seq === st.seq) $("#inf-busy").hidden = true;
    }
  }

  function loadImg() {
    return new Promise((res, rej) => {
      if (st.img && st.img._key === st.key) return res();
      const im = new Image();
      im.onload = () => { im._key = st.key; st.img = im; res(); };
      im.onerror = () => rej(new Error("Could not decode the image in the browser"));
      im.src = st.url;
    });
  }

  function choose(src, url, key) {
    st.src = src; st.url = url; st.key = key; st.res = null; st.img = null;
    gtPane.hidden = true; stats();
    run();
  }

  // Gallery.
  fetch("/api/images").then((r) => r.json()).then((list) => {
    if (!alive) return;
    const gal = $("#inf-gal");
    gal.replaceChildren(...list.map((it) => {
      const b = document.createElement("button");
      b.className = "inf-th"; b.dataset.n = it.name; b.title = it.name;
      const im = document.createElement("img");
      im.loading = "lazy"; im.src = it.url; im.alt = it.name;
      b.append(im);
      return b;
    }));
    gal.addEventListener("click", (e) => {
      const b = e.target.closest(".inf-th"); if (!b) return;
      gal.querySelectorAll(".inf-th.active").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      const it = list.find((x) => x.name === b.dataset.n);
      choose({ image: it.name }, it.url, it.name);
    });
  }).catch(() => showErr("Could not load the image list. Is the dashboard server running?"));

  // Upload.
  const drop = $("#inf-drop"), file = $("#inf-file");
  function upload(f) {
    if (!f) return;
    if (f.size > MAX_UPLOAD) { showErr("File is larger than 11 MB (server limit)."); return; }
    const fr = new FileReader();
    fr.onerror = () => showErr("Could not read the file.");
    fr.onload = () => {
      el.querySelectorAll(".inf-th.active").forEach((x) => x.classList.remove("active"));
      choose({ upload: fr.result }, fr.result, "upload:" + f.name + f.size);
    };
    fr.readAsDataURL(f);
  }
  drop.addEventListener("click", () => file.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } });
  file.addEventListener("change", () => { upload(file.files[0]); file.value = ""; });
  for (const ev of ["dragenter", "dragover"]) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); });
  for (const ev of ["dragleave", "drop"]) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); });
  drop.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));

  // Model readiness.
  let timer = null;
  async function health() {
    try {
      const h = await (await fetch("/api/health")).json();
      if (!alive) return;
      if (h.error) { statusChip.className = "chip bad"; statusT.textContent = "Model error"; showErr(h.error); return; }
      if (h.ready) { statusChip.className = "chip ok"; statusT.textContent = "Models ready"; return; }
      statusChip.className = "chip warn"; statusT.textContent = "Model loading…";
    } catch { if (!alive) return; statusChip.className = "chip bad"; statusT.textContent = "Server unreachable"; }
    timer = setTimeout(health, 1000);
  }
  health();
  stats();
  el._inferCleanup = () => clearTimeout(timer);
  mount.cleanup = () => clearTimeout(timer);
}

export function unmount() {
  abort?.();
  mount.cleanup?.();
  abort = null;
}
