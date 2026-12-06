// Mission map page: replays the survey on the world mosaic (Leaflet CRS.Simple, 1 unit = 1 m,
// lat = north, lng = east). Mapped items are the deduplicated mission.map clusters, each shown
// from its first-seen time; raw per-frame dets only flash for FLASH_S under the drone.
import { CELL, firstSeen } from "../store.js";
import { CLASS_COLORS, C } from "../colors.js";

const FLASH_S = 1; // seconds of replay time a raw detection stays visible
const SPEEDS = [1, 2, 5, 10];

let map = null, unsub = null, ro = null, view = null;

const fmt = (t) => {
  const m = Math.floor(t / 60), s = t - m * 60;
  return String(m).padStart(2, "0") + ":" + s.toFixed(1).padStart(4, "0");
};

function control(position, className, html) {
  const Ctl = L.Control.extend({
    onAdd() {
      const div = L.DomUtil.create("div", className);
      div.innerHTML = html;
      L.DomEvent.disableClickPropagation(div);
      L.DomEvent.disableScrollPropagation(div);
      return div;
    },
  });
  return new Ctl({ position });
}

export function mount(el, ctx) {
  const { mission, clock } = ctx;
  const { world, frames } = mission;
  const [fw, fh] = mission.footprint_m;
  const names = world.classes;
  const dur = clock.duration || 1;

  el.innerHTML = `
    <div class="map-page">
      <div class="page-head"><h1>Mission map</h1>
        <p>Replay of run <span class="mono">${mission.run}</span> · ${mission.alt} m AGL ·
        ${fw} × ${fh} m footprint · ${world.w} × ${world.h} m beach</p></div>
      <div class="map-wrap"><div id="map"></div></div>
      <div class="timeline card">
        <button class="tl-play" id="tl-play" aria-label="Play"></button>
        <div class="tl-speed" id="tl-speed">${SPEEDS.map((x) => `<button data-x="${x}">${x}×</button>`).join("")}</div>
        <div class="tl-time mono"><span id="tl-t">00:00.0</span><span class="u"> / ${fmt(dur)}</span></div>
        <div class="tl-track">
          <svg class="tl-ticks" viewBox="0 0 1000 24" preserveAspectRatio="none" aria-hidden="true">
            <defs><clipPath id="tl-clip"><rect id="tl-clip-r" x="0" y="0" width="0" height="24"/></clipPath></defs>
            <g id="tl-base" fill="${C.muted}" opacity=".45"></g>
            <g id="tl-past" fill="${C.drone}" clip-path="url(#tl-clip)"></g>
          </svg>
          <input type="range" id="tl-range" min="0" max="${dur}" step="any" value="0" aria-label="Mission time">
        </div>
      </div>
    </div>`;

  // Event ticks: one per frame with detections, height by detection count.
  const counts = frames.map((f) => f.dets.filter((d) => d.cls >= 0).length);
  const maxC = Math.max(1, ...counts);
  const ticks = frames
    .map((f, k) => counts[k] ? `<rect x="${(f.t / dur) * 1000 - 0.8}" width="1.6" y="${24 - 4 - (counts[k] / maxC) * 20}" height="${4 + (counts[k] / maxC) * 20}"/>` : "")
    .join("");
  el.querySelector("#tl-base").innerHTML = ticks;
  el.querySelector("#tl-past").innerHTML = ticks;

  // Map + mosaic.
  const bounds = [[-world.h, 0], [0, world.w]];
  map = L.map(el.querySelector("#map"), {
    crs: L.CRS.Simple, zoomSnap: 0.25, zoomDelta: 0.5, minZoom: 1, maxZoom: 7,
    attributionControl: false, maxBounds: L.latLngBounds(bounds).pad(0.3),
  });
  L.imageOverlay(world.image, bounds).addTo(map);
  const FIT_PAD = { paddingTopLeft: [56, 12], paddingBottomRight: [190, 12], animate: false }; // keep the mosaic clear of the panels
  map.fitBounds(bounds, FIT_PAD);

  // Layers (bottom to top).
  const coverage = L.layerGroup().addTo(map);
  const path = L.polyline(frames.map((f) => [f.n, f.e]), { color: C.bg, weight: 2, opacity: 0.75, dashArray: "5 6", interactive: false }).addTo(map);
  const trail = L.polyline([], { color: C.drone, weight: 3, opacity: 0.9, interactive: false }).addTo(map);
  const gt = L.layerGroup(mission.gt.filter((g) => g.cls >= 0).map((g) =>
    L.circleMarker([g.n, g.e], { radius: 9, color: CLASS_COLORS[g.cls], weight: 2, fill: false, dashArray: "3 3" })
      .bindTooltip(`<b>Ground truth</b> · ${names[g.cls]}<br>size ${g.size_m} m`, { direction: "top", className: "map-tip" })));
  const footprint = L.rectangle([[0, 0], [0, 0]], { color: C.drone, weight: 1.5, dashArray: "5 4", fillColor: C.drone, fillOpacity: 0.07, interactive: false });
  const items = L.layerGroup().addTo(map);
  const flash = L.layerGroup().addTo(map);
  const drone = L.marker([0, 0], {
    interactive: false, keyboard: false, zIndexOffset: 1000,
    icon: L.divIcon({
      className: "drone-icon", iconSize: [36, 36], iconAnchor: [18, 18],
      html: `<svg viewBox="0 0 36 36"><circle cx="18" cy="18" r="16" fill="rgba(34,211,238,.18)" stroke="${C.drone}" stroke-width="1.5"/><path d="M18 5 L27 27 L18 22 L9 27 Z" fill="${C.drone}" stroke="${C.bg}" stroke-width="1.5" stroke-linejoin="round"/></svg>`,
    }),
  });

  // Mapped items, created once; shown from their first-seen time.
  const fs = firstSeen(mission);
  const shown = new Array(mission.map.length).fill(false);
  const markers = mission.map.map((c, i) => c.cls < 0 ? null :
    L.circleMarker([c.n, c.e], { radius: 6.5, color: C.bg, weight: 1.5, fillColor: CLASS_COLORS[c.cls], fillOpacity: 0.95 })
      .bindTooltip(`<b style="color:${CLASS_COLORS[c.cls]}">${names[c.cls]}</b><br>` +
        `conf <span class="mono">${c.score.toFixed(2)}</span> · views <span class="mono">${c.n_views}</span><br>` +
        `first seen <span class="mono">${fmt(fs[i])}</span>`, { direction: "top", className: "map-tip" }));
  const covRects = new Map();

  // Controls.
  L.control.scale({ metric: true, imperial: false, position: "bottomleft", maxWidth: 160 }).addTo(map);
  control("topleft", "north-arrow", `<svg viewBox="0 0 30 40" aria-label="North"><path d="M15 3 L23 26 L15 21 L7 26 Z" fill="${C.text}"/><path d="M15 3 L15 21 L7 26 Z" fill="${C.muted}"/><text x="15" y="38" text-anchor="middle">N</text></svg>`).addTo(map);
  const layerDefs = [
    ["items", "Mapped items", items, true],
    ["flash", "Live detections", flash, true],
    ["trail", "Flight trail", trail, true],
    ["path", "Planned path", path, true],
    ["coverage", "Coverage", coverage, true],
    ["gt", "Ground truth", gt, false],
  ];
  control("topright", "map-panel",
    `<h3>Layers</h3>` +
    layerDefs.map(([k, label, , on]) => `<label><input type="checkbox" data-layer="${k}" ${on ? "checked" : ""}> ${label}</label>`).join("") +
    `<hr><label><input type="checkbox" id="follow"> Follow drone</label>`).addTo(map);
  control("bottomright", "map-panel legend",
    `<h3>Litter classes</h3>` +
    names.map((n, c) => `<div class="lg-row"><i style="background:${CLASS_COLORS[c]}"></i><span>${n}</span><b class="mono" data-cls="${c}">0</b></div>`).join("") +
    `<div class="lg-row lg-gt"><i></i><span>Ground truth</span></div>`).addTo(map);

  const panel = el.querySelector(".map-panel");
  for (const cb of panel.querySelectorAll("[data-layer]")) {
    const layer = layerDefs.find((d) => d[0] === cb.dataset.layer)[2];
    cb.addEventListener("change", () => (cb.checked ? map.addLayer(layer) : map.removeLayer(layer)));
  }
  const followCb = panel.querySelector("#follow");
  let follow = false;
  followCb.addEventListener("change", () => { follow = followCb.checked; if (follow && view) view(); });
  map.on("dragstart", () => { follow = false; followCb.checked = false; });
  const legendCounts = [...el.querySelectorAll(".legend [data-cls]")];

  // Timeline controls.
  const playBtn = el.querySelector("#tl-play"), range = el.querySelector("#tl-range");
  const speedBtns = [...el.querySelectorAll("#tl-speed button")];
  const tLabel = el.querySelector("#tl-t"), clipR = el.querySelector("#tl-clip-r");
  playBtn.addEventListener("click", () => (clock.playing ? clock.pause() : clock.play()));
  for (const b of speedBtns) b.addEventListener("click", () => clock.setSpeed(+b.dataset.x));
  range.addEventListener("input", () => clock.seek(+range.value));
  const syncControls = () => {
    playBtn.classList.toggle("playing", clock.playing);
    playBtn.setAttribute("aria-label", clock.playing ? "Pause" : "Play");
    for (const b of speedBtns) b.classList.toggle("active", +b.dataset.x === clock.speed);
    range.value = clock.t;
    tLabel.textContent = fmt(clock.t);
    clipR.setAttribute("width", (clock.t / dur) * 1000);
  };
  unsub = clock.on(syncControls);
  syncControls();

  // Redraw everything from the replay state (called by app.js on every clock change).
  let lastPose = null;
  const perCls = new Array(names.length).fill(0);
  tickImpl = (st) => {
    const t = clock.t;
    const pose = st.pose;
    lastPose = pose;
    trail.setLatLngs(st.trail);

    if (pose) {
      footprint.setBounds([[pose.n - fh / 2, pose.e - fw / 2], [pose.n + fh / 2, pose.e + fw / 2]]);
      drone.setLatLng([pose.n, pose.e]);
      if (!map.hasLayer(footprint)) footprint.addTo(map);
      if (!map.hasLayer(drone)) drone.addTo(map);
      const svg = drone.getElement()?.firstElementChild;
      if (svg) svg.style.transform = `rotate(${pose.yaw}deg)`;
      if (follow) view();
    } else {
      map.removeLayer(footprint);
      map.removeLayer(drone);
    }

    for (const [k, r] of covRects) if (!st.coveredCells.has(k)) { coverage.removeLayer(r); covRects.delete(k); }
    for (const k of st.coveredCells) if (!covRects.has(k)) {
      const [i, j] = k.split(",").map(Number);
      const r = L.rectangle([[-(j + 1) * CELL, i * CELL], [-j * CELL, (i + 1) * CELL]],
        { stroke: false, fillColor: C.drone, fillOpacity: 0.13, interactive: false });
      covRects.set(k, r);
      coverage.addLayer(r);
    }

    perCls.fill(0);
    markers.forEach((m, i) => {
      if (!m) return;
      const want = fs[i] <= t;
      if (want) perCls[mission.map[i].cls]++;
      if (want !== shown[i]) { want ? items.addLayer(m) : items.removeLayer(m); shown[i] = want; }
    });
    legendCounts.forEach((b, c) => (b.textContent = perCls[c]));

    flash.clearLayers();
    for (const d of st.dets) {
      const age = t - d.t;
      if (age >= FLASH_S) continue;
      const a = 1 - age / FLASH_S;
      flash.addLayer(L.circleMarker([d.n, d.e], {
        radius: 4, color: "#ffffff", weight: 1, opacity: a, fillColor: CLASS_COLORS[d.cls], fillOpacity: 0.85 * a, interactive: false,
      }));
    }
  };
  view = () => lastPose && map.panTo([lastPose.n, lastPose.e], { animate: false });

  // Refit after a window resize unless the user has panned/zoomed since mount.
  let touched = false;
  const userTouch = (e) => { if (!e.target.closest(".leaflet-control") || e.target.closest(".leaflet-control-zoom")) touched = true; };
  for (const ev of ["pointerdown", "wheel", "keydown"]) map.getContainer().addEventListener(ev, userTouch, { passive: true });
  const refit = () => map.fitBounds(bounds, FIT_PAD);
  ro = new ResizeObserver(() => { if (!map) return; map.invalidateSize(); if (!touched) refit(); });
  ro.observe(el.querySelector(".map-wrap"));
}

let tickImpl = null;
export function tick(state) {
  tickImpl?.(state);
}

export function unmount() {
  unsub?.();
  ro?.disconnect();
  map?.remove();
  map = unsub = ro = view = tickImpl = null;
}
