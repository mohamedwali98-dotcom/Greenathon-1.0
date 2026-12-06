// Telemetry page: replay sparklines (altitude, speed) plus survey, Gazebo and phone-benchmark cards.
// All numbers come from mission.json / results.json; tags say whether they are measured or estimated.
import { bar } from "../charts.js";
import { C } from "../colors.js";

const f = (v, d = 1) => (v == null || Number.isNaN(+v) ? "–" : (+v).toFixed(d));
const modelLabel = (m) => m.replace("best_", "").replace(".tflite", "");
const debounce = (fn, ms = 150) => { let t; return () => { clearTimeout(t); t = setTimeout(fn, ms); }; };

// Inline SVG sparkline with a cursor line that tick() moves to the current replay frame.
function spark(vals, ts, color) {
  const W = 400, H = 90, p = 4;
  const lo = Math.min(...vals), hi = Math.max(...vals), span = hi - lo || 1, t1 = ts[ts.length - 1] || 1;
  const x = (t) => p + (t / t1) * (W - 2 * p), y = (v) => H - p - ((v - lo) / span) * (H - 2 * p);
  const d = vals.map((v, i) => (i ? "L" : "M") + x(ts[i]).toFixed(1) + " " + y(v).toFixed(1)).join("");
  return {
    svg: `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" class="spark" role="img">
      <path d="${d}" fill="none" stroke="${color}" stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>
      <line class="cur" x1="0" x2="0" y1="0" y2="${H}" stroke="${C.text}" stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg>`,
    lo, hi, move: (svg, t) => { const l = svg.querySelector(".cur"); l.setAttribute("x1", x(t)); l.setAttribute("x2", x(t)); },
  };
}

export function mount(el, ctx) {
  const { mission, results } = ctx;
  const fr = mission.frames;
  const ts = fr.map((q) => q.t);
  const alt = fr.map((q) => q.alt);
  const spd = fr.map((q, i) => {
    const a = fr[Math.max(i - 1, 0)], b = fr[Math.min(i + 1, fr.length - 1)];
    const dt = b.t - a.t;
    return dt > 0 ? Math.hypot(b.e - a.e, b.n - a.n) / dt : 0;
  });
  const sA = spark(alt, ts, C.drone), sS = spark(spd, ts, C.base);

  const sm = results.sim_mission.find((r) => r.run === "alt5m_x1");
  const gz = ["gazebo", "gazebo-wind4"].map((k) => results.gazebo_metrics.find((r) => r.run === k));
  const bench = results.bench_phone;
  const chk = results.int8_full_check; // same condition as models.js: full-int8 outputs collapse
  const collapsed = (b) => b.model === "best_int8.tflite" && chk && chk.max_class_score_over_images === 0;
  const rowLabel = (b) => collapsed(b) ? "int8 full · no detections" : modelLabel(b.model);
  const estW = sm && sm.watts_source === "given";
  const fpsLabel = sm && sm.fps_source === "laptop" ? "laptop FPS" : "FPS";

  const kv = (label, val, unit = "", tag = "") =>
    `<div class="kv"><label>${label}${tag ? ` <span class="tag ${tag.toLowerCase()}">${tag}</span>` : ""}</label><b class="mono">${val}</b><span class="u">${unit}</span></div>`;

  const gzRows = [
    ["Cross-track RMS", (g) => f(g.xtrack_rms_m * 100, 1), "cm"],
    ["Altitude in band", (g) => f(g.alt_in_band_pct, 1), "%"],
    ["Battery used", (g) => f(g.battery_used_pct, 1), "%"],
    ["Endurance", (g) => f(g.endurance_min, 1), "min"],
  ];

  el.innerHTML = `
    <div class="page-head"><h1>Telemetry</h1><p>Replay flight, survey budget, simulator and phone measurements.</p></div>
    <div class="tel-grid">
      <div class="card"><h2>Replay flight <span class="tag replay">REPLAY</span></h2>
        <div class="spark-row"><div class="spark-lab"><label>Altitude</label><b class="mono" id="t-alt">–</b><span class="u">m</span>
          <small class="mono">${f(sA.lo, 1)}–${f(sA.hi, 1)} m</small></div><div class="spark-box">${sA.svg}</div></div>
        <div class="spark-row"><div class="spark-lab"><label>Ground speed</label><b class="mono" id="t-spd">–</b><span class="u">m/s</span>
          <small class="mono">max ${f(sS.hi, 2)} m/s</small></div><div class="spark-box">${sS.svg}</div></div>
      </div>
      <div class="card"><h2>Survey budget · batch run (alt ${f(sm?.alt_m, 0)} m)</h2>
        <p class="note">CSV row <span class="mono">${sm?.run}</span> is a batch run (seed 1; sim/run_demo.py uses base seed + run index); the replay on the map is seed ${mission.seed}.</p>
        <div class="kv-grid">
          ${kv("FPS needed", f(sm?.fps_needed, 2), "fps")}
          ${kv("FPS achieved", f(sm?.fps_achieved, 1), "fps", "")}
          ${kv("Real-time margin", f(sm?.rt_margin, 1), "×")}
          ${kv("Energy per image", f(sm?.J_per_img, 3), "J", estW ? "ESTIMATED" : "")}
          ${kv("Energy per area", f(sm?.J_per_m2, 4), "J/m²", estW ? "ESTIMATED" : "")}
        </div>
        <p class="note">${sm?.fps_source === "laptop" ? "FPS achieved is " + fpsLabel + " (not the phone)." : ""}
          ${estW ? `Energy uses a placeholder board power of ${f(sm.board_watts, 1)} W (given, not measured).` : ""}</p>
      </div>
      <div class="card"><h2>Gazebo flight sim <span class="tag measured">MEASURED · Gazebo sim</span></h2>
        <table class="tbl"><thead><tr><th></th><th>Still air</th><th>Wind ${f(gz[1]?.wind_mean_ms, 0)} m/s</th></tr></thead><tbody>
        ${gzRows.map(([n, fn, u]) => `<tr><td>${n} <span class="u">${u}</span></td><td class="mono">${gz[0] ? fn(gz[0]) : "–"}</td><td class="mono">${gz[1] ? fn(gz[1]) : "–"}</td></tr>`).join("")}
        </tbody></table>
      </div>
      <div class="card"><h2>Phone benchmark <span class="tag measured">MEASURED · phone bench</span></h2>
        <div id="t-fps" class="bar-box"></div>
        <table class="tbl"><thead><tr><th>Model</th><th>Delegate</th><th>Mean ms</th><th>p95 ms</th><th>FPS</th><th>Mem MB</th><th>Size MB</th></tr></thead><tbody>
        ${bench.map((b) => `<tr${collapsed(b) ? ' class="muted" style="opacity:.55"' : ""}><td>${rowLabel(b)}</td><td>${b.delegate.toUpperCase()}</td><td class="mono">${f(b.mean_ms, 1)}</td><td class="mono">${f(b.p95_ms, 1)}</td><td class="mono">${f(b.fps, 1)}</td><td class="mono">${f(b.peak_mem_mb, 0)}</td><td class="mono">${f(b.model_mb, 1)}</td></tr>`).join("")}
        </tbody></table>
        ${bench.some(collapsed) ? `<p class="note">Full-int8 latency only; its outputs collapse (mAP ≈ 0) — see Models.</p>` : ""}
      </div>
    </div>`;

  const q = (s) => el.querySelector(s);
  const svgs = el.querySelectorAll(".spark");
  const drawBar = () => bar(q("#t-fps"), bench.map((b) => ({ name: `${rowLabel(b)} · ${b.delegate.toUpperCase()}`, fps: b.fps, dead: collapsed(b) })),
    { x: "name", y: "fps", color: (r) => (r.dead ? C.muted : C.drone), fmt: (v) => v.toFixed(1) + " fps" });
  drawBar();
  ro = new ResizeObserver(debounce(drawBar));
  ro.observe(q("#t-fps"));

  const altEl = q("#t-alt"), spdEl = q("#t-spd");
  el._tick = (st) => {
    const i = Math.min(st.frameIdx, fr.length - 1);
    altEl.textContent = f(alt[i], 2); spdEl.textContent = f(spd[i], 2);
    sA.move(svgs[0], fr[i].t); sS.move(svgs[1], fr[i].t);
  };
  tickRef = el._tick;
  el._tick({ frameIdx: ctx.stateAt(mission, ctx.clock.t).frameIdx });
}

let tickRef = null, ro = null;
export function tick(st) { tickRef?.(st); }
export function unmount() { tickRef = null; ro?.disconnect(); ro = null; }
