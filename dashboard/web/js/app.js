// App shell: hash router, sidebar active state, top bar, clock -> page tick.
import { loadData, clock, stateAt, mappedAt } from "./store.js";
import * as map from "./pages/map.js";
import * as infer from "./pages/infer.js";
import * as telemetry from "./pages/telemetry.js";
import * as models from "./pages/models.js";
import * as report from "./pages/report.js";

const PAGES = { map, infer, telemetry, models, report };
const $ = (id) => document.getElementById(id);
const pageEl = $("page");
let ctx = null, active = null;

const fmtClock = (t) => {
  const m = Math.floor(t / 60), s = t - m * 60;
  return String(m).padStart(2, "0") + ":" + s.toFixed(1).padStart(4, "0");
};

function route() {
  const name = location.hash.slice(1);
  if (!PAGES[name]) { location.replace("#map"); return; }
  for (const a of document.querySelectorAll("#nav a")) a.classList.toggle("active", a.dataset.route === name);
  if (!ctx) return;
  active?.unmount?.();
  active = PAGES[name];
  pageEl.replaceChildren();
  pageEl.scrollTop = 0;
  active.mount(pageEl, ctx);
  update();
}

function update() {
  const { mission } = ctx;
  const st = stateAt(mission, clock.t);
  const phase = $("phase");
  phase.classList.toggle("done", st.done);
  phase.classList.toggle("playing", clock.playing && !st.done);
  phase.querySelector("b").textContent = st.done ? "DONE" : "SURVEY";
  $("s-clock").textContent = fmtClock(clock.t);
  $("s-frames").textContent = st.frameIdx + 1;
  $("s-mapped").textContent = mappedAt(mission, clock.t);
  $("s-raw").textContent = "· " + st.dets.length + " raw";
  $("s-cov").textContent = (st.coverage * 100).toFixed(1);
  active?.tick?.(st);
}

async function start() {
  route();
  try {
    const { mission, results } = await loadData();
    ctx = { mission, results, clock, stateAt };
    clock.duration = mission.frames.length ? mission.frames[mission.frames.length - 1].t : 0;
    const measured = (mission.detector || "").includes("ultralytics");
    $("detector").textContent = mission.detector || "–";
    $("det-tag").textContent = measured ? "MEASURED" : "ESTIMATED";
    $("det-tag").className = "tag " + (measured ? "measured" : "estimated");
    $("s-dur").textContent = "/ " + fmtClock(clock.duration);
    $("s-nframes").textContent = "/ " + mission.frames.length;
    const [fw, fh] = mission.footprint_m;
    $("side-foot").innerHTML =
      `<div><span>Run</span><span>${mission.run}</span></div>` +
      `<div><span>Altitude</span><span>${mission.alt} m AGL</span></div>` +
      `<div><span>Footprint</span><span>${fw} × ${fh} m</span></div>` +
      `<div><span>Area</span><span>${mission.world.w} × ${mission.world.h} m</span></div>`;
    clock.on(update);
    window.addEventListener("hashchange", route);
    route();
  } catch (err) {
    pageEl.innerHTML = `<div class="error-banner">Could not load mission data: ${err.message}. Start the server with <code>python dashboard/server.py</code>.</div>`;
    console.error(err);
  }
}

start();
