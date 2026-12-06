// Mission report page: post-mission litter report. Two data sources are kept apart and labelled:
//  - "this replay (seed from mission.seed)": mission.json (map, ground truth, TP/FP/FN)
//  - "batch run": results.json sim_mission / sim_zone_density / llm_priority
import { line } from "../charts.js";
import { CLASS_COLORS, C } from "../colors.js";

const RADIUS_M = 1.5; // same as sim/litter_map.match_to_truth
const N_ZONES = 4;    // same as sim/litter_map.zone_density: split along East
const BATCH_RUN = "alt5m_x1";
const ALT_RUNS = ["alt3m_x1", "alt5m_x1", "alt7m_x1", "alt10m_x1"];
const VIEWS = [["labelled", "Labelled"], ["heat", "Heatmap"], ["zones", "Zones"]];

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const f = (v, d = 1) => (v == null || Number.isNaN(+v) ? "–" : (+v).toFixed(d));
const fmt = (t) => { const m = Math.floor(t / 60), s = t - m * 60; return String(m).padStart(2, "0") + ":" + s.toFixed(1).padStart(4, "0"); };
const tagReplay = (m) => `<span class="tag replay">THIS REPLAY · SEED ${m.seed}</span>`;
const TAG_BATCH = `<span class="tag batch">BATCH RUN</span>`;

// Greedy one-to-one matching, same class, nearest first, within RADIUS_M (port of match_to_truth).
function matchToTruth(gt, pred) {
  const pairs = [];
  gt.forEach((g, i) => pred.forEach((p, j) => {
    if (g.cls !== p.cls) return;
    const d = Math.hypot(g.e - p.e, g.n - p.n);
    if (d <= RADIUS_M) pairs.push([d, i, j]);
  }));
  pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const usedG = new Set(), usedP = new Set();
  for (const [, i, j] of pairs) if (!usedG.has(i) && !usedP.has(j)) { usedG.add(i); usedP.add(j); }
  return { usedG, usedP };
}

const table = (head, rows, hl = () => false) =>
  `<table class="tbl"><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>` +
  rows.map((r) => `<tr class="${hl(r) ? "hl" : ""}">${r.cells.map((c, i) => `<td class="${i ? "mono" : ""}">${c}</td>`).join("")}</tr>`).join("") +
  `</tbody></table>`;

function download(name, type, text) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

let map = null, unsub = null, ro = null, tickImpl = null;

export function mount(el, ctx) {
  const { mission, results: R, clock } = ctx;
  const { world } = mission;
  const names = world.classes;
  const dur = clock.duration || 0;

  // Litter items (skip cls < 0) and per-item TP/FP/FN, computed client-side.
  const items = mission.map.filter((c) => c.cls >= 0);
  const gts = mission.gt.filter((g) => g.cls >= 0);
  const { usedG, usedP } = matchToTruth(gts, items);
  const mine = { tp: usedP.size, fp: items.length - usedP.size, fn: gts.length - usedG.size };
  const M = mission.match;
  const same = mine.tp === M.tp && mine.fp === M.fp && mine.fn === M.fn;
  const tot = same ? mine : { tp: M.tp, fp: M.fp, fn: M.fn };
  items.forEach((c, i) => { c.status = usedP.has(i) ? "tp" : "fp"; });
  gts.forEach((g, i) => { g.matched = usedG.has(i); });

  const sim = Object.fromEntries(R.sim_mission.map((r) => [r.run, r]));
  const b5 = sim[BATCH_RUN];
  const zoneRows = R.sim_zone_density.filter((r) => r.run === BATCH_RUN);
  const zoneW = world.w / N_ZONES, zoneArea = zoneW * world.h;

  const bmax = b5 ? Math.max(1, ...names.flatMap((n) => [b5[`n_gt_${n}`], b5[`n_pred_${n}`]])) : 1;
  const clsRows = b5 ? names.map((n, c) => ({ cells: [
    `<i class="rp-sw" style="background:${CLASS_COLORS[c]}"></i>${esc(n)}`,
    f(b5[`n_gt_${n}`], 0), f(b5[`n_pred_${n}`], 0),
    `<span class="rp-bar"><b style="width:${(b5[`n_gt_${n}`] / bmax) * 100}%"></b></span>`,
    `<span class="rp-bar"><b class="p" style="width:${(b5[`n_pred_${n}`] / bmax) * 100}%"></b></span>`] })) : [];
  if (b5) {
    const gtSum = names.reduce((s, n) => s + b5[`n_gt_${n}`], 0), prSum = names.reduce((s, n) => s + b5[`n_pred_${n}`], 0);
    clsRows.push({ cells: ["<b>Total</b>", `<b>${f(gtSum, 0)}</b>`, `<b>${f(prSum, 0)}</b>`, "", ""] });
  }
  const clsBlock = b5
    ? `${table(["Class", "GT", "Predicted", "GT scale", "Predicted scale"], clsRows)}
          <p class="note">Batch run ${BATCH_RUN} (seed 1; sim/run_demo.py uses base seed + run index), not the replay above. Bars share one scale (max ${bmax} items).</p>`
    : `<p class="note">No batch data (run ${BATCH_RUN} missing from sim_mission).</p>`;

  const altRows = ALT_RUNS.map((k) => sim[k]).filter(Boolean).map((r) => ({ run: r.run, cells: [
    `${r.alt_m} m`, f(r.precision * 100, 1), f(r.recall * 100, 1),
    r.J_per_m2 == null ? "–" : `${f(r.J_per_m2, 3)} ${r.watts_source === "given" ? `<span class="tag estimated">ESTIMATED</span>` : `<span class="tag measured">MEASURED</span>`}`] }));
  const anyGiven = ALT_RUNS.some((k) => sim[k]?.watts_source === "given");

  const zoneTab = [];
  for (let z = 0; z < N_ZONES; z++) {
    const rs = zoneRows.filter((r) => r.zone === z);
    const gtD = rs.reduce((s, r) => s + r.gt_per_100m2, 0), prD = rs.reduce((s, r) => s + r.pred_per_100m2, 0);
    const top = rs.slice().sort((a, b) => b.pred_per_100m2 - a.pred_per_100m2)[0];
    zoneTab.push({ cells: [`Z${z + 1} <span class="u">E ${f(z * zoneW, 1)}–${f((z + 1) * zoneW, 1)} m</span>`, f(gtD, 2), f(prD, 2), top ? esc(top.class) : "–"] });
  }

  const prio = R.llm_priority.slice().sort((a, b) => a.rank - b.rank);
  const prioRows = prio.map((p) => ({ cells: [
    f(p.rank, 0), esc(p.zone), f(p.items, 0), f(p.covered_area_m2, 2), f(p.dist_to_water_m, 0), f(p.proximity, 2), f(p.score_norm, 1)] }));

  el.innerHTML = `
    <div class="rp-page">
      <div class="page-head"><h1>Mission report</h1>
        <p>Run <span class="mono">${esc(mission.run)}</span> · ${mission.alt} m AGL · ${world.w} × ${world.h} m beach</p></div>
      <div class="rp-banner" id="rp-banner"></div>
      <div class="card rp-mapcard">
        <h2>Litter map ${tagReplay(mission)} <span class="rp-count mono" id="rp-count"></span></h2>
        <div class="rp-tools">
          <div class="tl-speed" id="rp-views">${VIEWS.map(([k, l]) => `<button data-view="${k}">${l}</button>`).join("")}</div>
          <div class="rp-chips" id="rp-chips">${names.map((n, c) =>
            `<button class="rp-chip on" data-cls="${c}" style="--cc:${CLASS_COLORS[c]}" aria-pressed="true"><i></i>${esc(n)}</button>`).join("")}</div>
          <label class="rp-gt"><input type="checkbox" id="rp-gt"> Ground truth overlay</label>
          <div class="rp-export"><button class="rp-btn" id="rp-json">Export JSON</button><button class="rp-btn" id="rp-csv">Export CSV</button></div>
        </div>
        <div class="rp-mapwrap"><div id="rp-map"></div></div>
        <div class="rp-legend" id="rp-legend"></div>
      </div>
      <div class="rp-grid">
        <div class="card"><h2>Per-class count: ground truth vs predicted ${TAG_BATCH}</h2>
          ${clsBlock}</div>
        <div class="card"><h2>Altitude comparison ${TAG_BATCH}</h2>
          ${table(["Altitude", "Precision %", "Recall %", "J / m²"], altRows, (r) => r.run === BATCH_RUN)}
          <div id="rp-alt" class="rp-altchart"></div>
          <p class="note">Batch runs alt3m / alt5m / alt7m / alt10m (×1 drone). ${anyGiven ? "J/m² uses an assumed board power (watts_source = given), so it is ESTIMATED." : ""}</p></div>
        <div class="card"><h2>Zone density, items per 100 m² ${TAG_BATCH}</h2>
          ${table(["Zone (along East)", "GT", "Predicted", "Top predicted class"], zoneTab)}
          <p class="note">Batch run ${BATCH_RUN}, summed over classes; 4 zones of ${f(zoneW, 1)} × ${world.h} m. The Zones map view above uses this replay's own map instead.</p></div>
        <div class="card"><h2>Cleanup priority</h2>
          ${table(["Rank", "Zone", "Items", "Covered m²", "To water m", "Proximity", "Score (0–100)"], prioRows)}
          <p class="note">From results.json llm_priority; zones Z1–Z3 are its own priority zones, not the 4 density zones.</p></div>
      </div>
    </div>`;

  // ---- Map ----
  const bounds = [[-world.h, 0], [0, world.w]];
  map = L.map(el.querySelector("#rp-map"), {
    crs: L.CRS.Simple, zoomSnap: 0.25, zoomDelta: 0.5, minZoom: 1, maxZoom: 7,
    attributionControl: false, maxBounds: L.latLngBounds(bounds).pad(0.3),
  });
  L.imageOverlay(world.image, bounds).addTo(map);
  map.fitBounds(bounds);
  L.control.scale({ metric: true, imperial: false, position: "bottomleft", maxWidth: 160 }).addTo(map);
  const layer = L.layerGroup().addTo(map);
  const gtLayer = L.layerGroup().addTo(map);

  let view = "labelled", showGt = false;
  const on = new Set(names.keys());
  const STATUS_COL = { tp: C.base, fp: C.bad, fn: C.warn };

  const zoneCounts = () => {
    const n = new Array(N_ZONES).fill(0);
    for (const c of items) if (on.has(c.cls)) n[Math.min(Math.floor(c.e / zoneW), N_ZONES - 1)]++;
    return n;
  };

  function render() {
    layer.clearLayers(); gtLayer.clearLayers();
    const vis = items.filter((c) => on.has(c.cls));
    el.querySelector("#rp-count").textContent = `${vis.length} of ${items.length} items shown`;
    const tip = (c) => `<b style="color:${CLASS_COLORS[c.cls]}">${esc(names[c.cls])}</b><br>conf <span class="mono">${c.score.toFixed(2)}</span> · views <span class="mono">${c.n_views}</span>` +
      (showGt ? `<br>${c.status === "tp" ? "true positive" : "false positive"}` : "");
    const dot = (c, r) => L.circleMarker([c.n, c.e], showGt
      ? { radius: r, color: STATUS_COL[c.status], weight: 3, fillColor: CLASS_COLORS[c.cls], fillOpacity: 0.95 }
      : { radius: r, color: C.bg, weight: 1.5, fillColor: CLASS_COLORS[c.cls], fillOpacity: 0.95 })
      .bindTooltip(tip(c), { direction: "top", className: "map-tip" });
    let legend = "";
    if (view === "labelled") {
      vis.forEach((c) => layer.addLayer(dot(c, 6.5)));
      legend = "Each dot is one mapped item, coloured by class.";
    } else if (view === "heat") {
      layer.addLayer(L.heatLayer(vis.map((c) => [c.n, c.e, 1]), { radius: 26, blur: 22, maxZoom: 4, minOpacity: 0.3 }));
      legend = "Heat = local density of predicted items (relative, not calibrated).";
    } else {
      const cnt = zoneCounts(), dens = cnt.map((k) => (k / zoneArea) * 100), mx = Math.max(...dens, 1e-9);
      dens.forEach((d, z) => {
        layer.addLayer(L.rectangle([[-world.h, z * zoneW], [0, (z + 1) * zoneW]],
          { color: C.drone, weight: 1.5, dashArray: "5 4", fillColor: C.drone, fillOpacity: 0.08 + 0.27 * (d / mx) }).bindTooltip(`Zone Z${z + 1}: ${cnt[z]} items, ${d.toFixed(2)} per 100 m²`, { sticky: true, className: "map-tip" }));
        layer.addLayer(L.marker([-world.h * 0.06, (z + 0.5) * zoneW], {
          interactive: false, keyboard: false,
          icon: L.divIcon({ className: "rp-zlab", iconSize: [130, 58], iconAnchor: [65, 0], html: `<b>Z${z + 1}</b><span>${d.toFixed(2)} / 100 m²</span><small>${cnt[z]} items</small>` }),
        }));
      });
      vis.forEach((c) => layer.addLayer(dot(c, 2.5)));
      legend = `Shade = predicted items per 100 m² in this replay (seed ${mission.seed}) for the selected classes; zones split along East, ${f(zoneW, 1)} m each.`;
    }
    if (showGt) {
      let fn = 0;
      for (const g of gts) {
        if (!on.has(g.cls) || g.matched) continue;
        fn++;
        gtLayer.addLayer(L.circleMarker([g.n, g.e], { radius: 10, color: C.warn, weight: 2, fill: false, dashArray: "3 3" })
          .bindTooltip(`<b>Missed (FN)</b> · ${esc(names[g.cls])}<br>size ${g.size_m} m`, { direction: "top", className: "map-tip" }));
      }
    }
    const lg = showGt
      ? `<span class="rp-k"><i style="border-color:${C.base}"></i>TP ${tot.tp}</span><span class="rp-k"><i style="border-color:${C.bad}"></i>FP ${tot.fp}</span>` +
        `<span class="rp-k"><i class="dash" style="border-color:${C.warn}"></i>FN ${tot.fn}</span>` +
        `<span class="rp-note">${same ? `Computed per item (greedy, same class, ≤ ${RADIUS_M} m); totals equal mission.match.` : `Per-item matching gave TP ${mine.tp} / FP ${mine.fp} / FN ${mine.fn}, which differs from mission.match; totals shown are mission.match.`} Totals cover all classes; the map shows selected classes.</span>`
      : "";
    el.querySelector("#rp-legend").innerHTML = `<span class="rp-note">${legend}</span>` + lg;
  }

  for (const b of el.querySelectorAll("#rp-views button")) {
    b.addEventListener("click", () => { view = b.dataset.view; sync(); render(); });
  }
  for (const b of el.querySelectorAll("#rp-chips .rp-chip")) {
    b.addEventListener("click", () => {
      const c = +b.dataset.cls;
      on.has(c) ? on.delete(c) : on.add(c);
      b.classList.toggle("on", on.has(c)); b.setAttribute("aria-pressed", on.has(c));
      render();
    });
  }
  el.querySelector("#rp-gt").addEventListener("change", (e) => { showGt = e.target.checked; render(); });
  const sync = () => { for (const b of el.querySelectorAll("#rp-views button")) b.classList.toggle("active", b.dataset.view === view); };
  sync(); render();

  // ---- Export (all mapped litter items, unaffected by chips) ----
  el.querySelector("#rp-json").addEventListener("click", () =>
    download(`detections_${mission.run}.json`, "application/json",
      JSON.stringify(items.map((c) => ({ cls: names[c.cls], e: c.e, n: c.n, score: c.score, n_views: c.n_views })), null, 2)));
  el.querySelector("#rp-csv").addEventListener("click", () =>
    download(`detections_${mission.run}.csv`, "text/csv",
      "cls,e,n,score,n_views\n" + items.map((c) => [names[c.cls], c.e, c.n, c.score, c.n_views].join(",")).join("\n") + "\n"));

  // ---- Altitude chart ----
  const alts = ALT_RUNS.map((k) => sim[k]).filter(Boolean);
  const drawAlt = () => line(el.querySelector("#rp-alt"), [
    { name: "Precision %", color: C.drone, pts: alts.map((r) => [r.alt_m, r.precision * 100]) },
    { name: "Recall %", color: C.base, pts: alts.map((r) => [r.alt_m, r.recall * 100]) },
  ], { xLabel: "Altitude (m)", yLabel: "%" });
  drawAlt();

  // Refit after a window resize unless the user has panned/zoomed since mount; charts redraw (debounced).
  let touched = false, tm;
  const userTouch = (e) => { if (!e.target.closest(".leaflet-control") || e.target.closest(".leaflet-control-zoom")) touched = true; };
  for (const ev of ["pointerdown", "wheel", "keydown"]) map.getContainer().addEventListener(ev, userTouch, { passive: true });
  ro = new ResizeObserver(() => {
    if (!map) return;
    map.invalidateSize();
    if (!touched) map.fitBounds(bounds, { animate: false });
    clearTimeout(tm); tm = setTimeout(drawAlt, 150);
  });
  ro.observe(el.querySelector(".rp-mapwrap"));

  // ---- Banner ----
  const banner = el.querySelector("#rp-banner");
  let doneShown = null;
  const setBanner = () => {
    const done = dur > 0 && clock.t >= dur;
    if (done === doneShown && done) return;
    doneShown = done;
    banner.classList.toggle("done", done);
    banner.innerHTML = done
      ? `<b>Mission complete</b><span>${mission.frames.length} frames · ${items.length} litter items mapped · ${f(mission.survey.area_m2, 0)} m² surveyed</span>`
      : `<b>Replay in progress</b><span class="mono">${fmt(clock.t)} / ${fmt(dur)}</span><span>Report below is for the full mission.</span>`;
  };
  setBanner();
  tickImpl = setBanner;
  unsub = clock.on(setBanner);
}

export function tick() {
  tickImpl?.();
}

export function unmount() {
  unsub?.();
  ro?.disconnect();
  map?.remove();
  map = unsub = ro = tickImpl = null;
}
