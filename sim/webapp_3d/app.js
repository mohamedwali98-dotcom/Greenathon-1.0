/**
 * Plage de Rejiche (Mahdia, Tunisia) — Photorealistic 3D Google Maps + Physics-Based Thermal LWIR
 *
 * Official Google Maps Platform APIs:
 *  - Maps JavaScript API (`maps3d`): Map3DElement, Model3DInteractiveElement,
 *    Polygon3DElement, Polyline3DElement, Marker3DElement, PopoverElement
 *  - Places API (New): Place.searchByText("Plage de Rejiche, Mahdia, Tunisia")
 *  - Geometry library: spherical area, offset, heading
 *
 * Key Realism Upgrades:
 *  - Natural thrown poses: Y-up glTF aligned upright via tilt=270 + random 360° heading +
 *    subtle organic tilt/roll variation + RELATIVE_TO_GROUND lift so models sit cleanly ON the sand
 *  - Physics-based LWIR Thermal Mode: swaps 3D models to radiometrically calibrated GLBs
 *    (assets/glb_thermal/) passed through a YOSEEN Ironbow / White-Hot SVG LUT so each trash
 *    material gets its real sun-heated & emissivity-driven heat color!
 *  - Variable-Density Spatial Distribution: Natural Hotspots (adjustable count & clustering),
 *    Click-to-Add Custom Hotspots, Shoreline Wrack Gradient, and Uniform Grid + Total & Per-Class controls.
 */

const ATTRIBUTION_ID = "gmp_git_agentskills_v1";

const GLOBAL_CLASSES = [
  { id: 0, name: "Cardboard", color: "#f97316" },
  { id: 1, name: "Fabrics",   color: "#ec4899" },
  { id: 2, name: "Glass",     color: "#22c55e" },
  { id: 3, name: "Metal",     color: "#ef4444" },
  { id: 4, name: "Other",     color: "#a855f7" },
  { id: 5, name: "Plastic",   color: "#06b6d4" },
  { id: 6, name: "Wood",      color: "#eab308" },
];

const state = {
  map3D: null,
  maps3dLib: null,
  geometryLib: null,
  catalog: [],
  placedItems: [],
  scale: 1,
  sensorMode: "rgb",         // "rgb" | "ironbow" | "whitehot"
  classCounts: { 0: 12, 1: 12, 2: 12, 3: 12, 4: 12, 5: 12, 6: 12 },
  distMode: "hotspots",      // "hotspots" | "wrack" | "grid"
  numHotspots: 4,
  clusterStrength: 0.70,     // 0.0 (uniform) .. 1.0 (dense hotspots)
  customHotspots: [],        // [{ lat, lng }, ...]
  hotspotMarkers: [],
  placingHotspot: false,
  seed: 2026,
  popover: null,

  // Area control (Rejiche Beach)
  beachOrigin: null,
  stripLengthM: 320,
  stripWidthM: 30,
  stripAngleDeg: 162,        // Rejiche coastline runs NNW-SSE (~162°)
  customPolygon: null,
  activePolygon: [],
  areaSqM: 0,
  showZone: true,
  areaPolyOverlay: null,

  // Custom polygon drawing
  drawingPoly: false,
  draftVertices: [],
  draftMarkers: [],
  draftLine: null,
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randGauss(rng) {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function debounce(fn, ms) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

function loadGoogleMapsBootstrap(apiKey) {
  return new Promise((resolve, reject) => {
    if (window.google?.maps?.importLibrary) { resolve(); return; }
    const script = document.createElement("script");
    script.async = true;
    script.src = `https://maps.googleapis.com/maps/api/js?key=${encodeURIComponent(apiKey)}&v=beta&loading=async&libraries=maps3d,places,geometry`;
    script.onload = () => {
      const check = () => (window.google?.maps?.importLibrary ? resolve() : setTimeout(check, 50));
      check();
    };
    script.onerror = () => reject(new Error("Failed to load Google Maps JavaScript API. Check your API key."));
    document.head.appendChild(script);
  });
}

async function resolveApiKey() {
  try {
    const res = await fetch("/api/config");
    if (res.ok) {
      const cfg = await res.json();
      if (cfg.apiKey) return cfg.apiKey;
    }
  } catch (_) {}
  return localStorage.getItem("gmp_la_marsa_api_key") || "";
}

async function loadTrashCatalog() {
  const res = await fetch("./assets/trash_catalog.json");
  if (!res.ok) throw new Error("Failed to load assets/trash_catalog.json");
  const json = await res.json();
  state.catalog = json.models || [];
}

/** Resolve Plage de Rejiche (Mahdia, Tunisia) live via Google Places API (New). */
async function resolveRejicheFromPlaces() {
  const { Place } = await google.maps.importLibrary("places");
  const { places } = await Place.searchByText({
    textQuery: "Plage de Rejiche, Mahdia, Tunisia",
    fields: ["displayName", "location", "viewport", "formattedAddress"],
    maxResultCount: 1,
    internalUsageAttributionIds: [ATTRIBUTION_ID],
  });

  if (!places || places.length === 0 || !places[0].location) {
    throw new Error("Places API (New) returned no results for Plage de Rejiche.");
  }

  const place = places[0];
  const center = { lat: place.location.lat(), lng: place.location.lng() };
  document.getElementById("place-title").textContent = place.displayName || "Plage de Rejiche";
  document.getElementById("place-subtitle").textContent =
    `${place.formattedAddress || "Rejiche, Mahdia, Tunisia"} · ${center.lat.toFixed(5)}°N, ${center.lng.toFixed(5)}°E`;

  state.beachOrigin = center;
  return center;
}

function buildStripPolygon() {
  const spherical = state.geometryLib.spherical;
  const c = new google.maps.LatLng(state.beachOrigin.lat, state.beachOrigin.lng);
  const halfL = state.stripLengthM * 0.5;
  const halfW = state.stripWidthM * 0.5;
  const hAlong = state.stripAngleDeg;
  const hBack = (hAlong + 180) % 360;
  const hRight = (hAlong + 90) % 360;
  const hLeft = (hAlong + 270) % 360;

  const endA = spherical.computeOffset(c, halfL, hBack);
  const endB = spherical.computeOffset(c, halfL, hAlong);
  const p1 = spherical.computeOffset(endA, halfW, hLeft);
  const p2 = spherical.computeOffset(endB, halfW, hLeft);
  const p3 = spherical.computeOffset(endB, halfW, hRight);
  const p4 = spherical.computeOffset(endA, halfW, hRight);
  return [p1, p2, p3, p4].map(p => ({ lat: p.lat(), lng: p.lng() }));
}

function pointInPolygon(lat, lng, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].lng, yi = poly[i].lat;
    const xj = poly[j].lng, yj = poly[j].lat;
    const intersect = ((yi > lat) !== (yj > lat)) &&
      (lng < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-15) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

function polygonBounds(poly) {
  let minLat = Infinity, maxLat = -Infinity, minLng = Infinity, maxLng = -Infinity;
  for (const p of poly) {
    if (p.lat < minLat) minLat = p.lat;
    if (p.lat > maxLat) maxLat = p.lat;
    if (p.lng < minLng) minLng = p.lng;
    if (p.lng > maxLng) maxLng = p.lng;
  }
  return { minLat, maxLat, minLng, maxLng };
}

function polygonCentroid(poly) {
  let sLat = 0, sLng = 0;
  for (const p of poly) { sLat += p.lat; sLng += p.lng; }
  return { lat: sLat / poly.length, lng: sLng / poly.length };
}

function renderZoneOverlay() {
  if (state.areaPolyOverlay) {
    state.areaPolyOverlay.remove();
    state.areaPolyOverlay = null;
  }
  const poly = state.activePolygon;
  if (!poly || poly.length < 3) return;

  const latLngs = poly.map(p => new google.maps.LatLng(p.lat, p.lng));
  state.areaSqM = state.geometryLib.spherical.computeArea(latLngs);
  document.getElementById("stat-area").textContent =
    state.areaSqM >= 10000
      ? `${(state.areaSqM / 10000).toFixed(2)} ha`
      : `${Math.round(state.areaSqM).toLocaleString()} m²`;

  if (!state.showZone) return;

  const { Polygon3DElement, AltitudeMode } = state.maps3dLib;
  const polyEl = new Polygon3DElement({
    fillColor: "rgba(43, 127, 255, 0.16)",
    strokeColor: "rgba(94, 179, 255, 0.88)",
    strokeWidth: 3,
    altitudeMode: AltitudeMode.CLAMP_TO_GROUND,
  });
  polyEl.outerCoordinates = [...poly, poly[0]].map(p => ({ lat: p.lat, lng: p.lng, altitude: 0 }));
  state.map3D.append(polyEl);
  state.areaPolyOverlay = polyEl;
}

function clearDraftDrawing() {
  for (const m of state.draftMarkers) m.remove();
  state.draftMarkers = [];
  if (state.draftLine) { state.draftLine.remove(); state.draftLine = null; }
  state.draftVertices = [];
}

function updateDraftPreview() {
  if (state.draftLine) { state.draftLine.remove(); state.draftLine = null; }
  if (state.draftVertices.length < 2) return;
  const { Polyline3DElement, AltitudeMode } = state.maps3dLib;
  const line = new Polyline3DElement({
    strokeColor: "#f59e0b",
    strokeWidth: 4,
    altitudeMode: AltitudeMode.CLAMP_TO_GROUND,
  });
  const pts = state.draftVertices.map(p => ({ lat: p.lat, lng: p.lng, altitude: 0 }));
  if (pts.length >= 3) pts.push(pts[0]);
  line.coordinates = pts;
  state.map3D.append(line);
  state.draftLine = line;
}

function clearHotspotMarkers() {
  for (const m of state.hotspotMarkers) m.remove();
  state.hotspotMarkers = [];
}

function randomPointInPoly(poly, b, rng) {
  for (let g = 0; g < 60; g++) {
    const lat = b.minLat + rng() * (b.maxLat - b.minLat);
    const lng = b.minLng + rng() * (b.maxLng - b.minLng);
    if (pointInPolygon(lat, lng, poly)) return { lat, lng };
  }
  return polygonCentroid(poly);
}

/**
 * Sample N points inside the active beach polygon supporting realistic variable densities:
 *  - "hotspots": realistic multi-zone beach clusters (some dense areas, some sparse areas!)
 *  - "wrack":    exponentially denser along the seaward shoreline edge, sparser inland
 *  - "grid":     stratified uniform spread
 */
function samplePointsInPolygon(poly, count, rng) {
  const b = polygonBounds(poly);
  const pts = [];
  if (count <= 0) return pts;

  if (state.distMode === "grid") {
    const latSpan = Math.max(1e-7, b.maxLat - b.minLat);
    const lngSpan = Math.max(1e-7, b.maxLng - b.minLng);
    const aspect = (lngSpan * Math.cos(b.minLat * Math.PI / 180)) / latSpan;
    for (let mult = 1.35; mult <= 6.0; mult += 0.65) {
      const targetCells = Math.ceil(count * mult);
      const nCols = Math.max(2, Math.round(Math.sqrt(targetCells * aspect)));
      const nRows = Math.max(2, Math.ceil(targetCells / nCols));
      const cands = [];
      for (let r = 0; r < nRows; r++) {
        for (let c = 0; c < nCols; c++) {
          const lat = b.minLat + ((r + 0.18 + rng() * 0.64) / nRows) * latSpan;
          const lng = b.minLng + ((c + 0.18 + rng() * 0.64) / nCols) * lngSpan;
          if (pointInPolygon(lat, lng, poly)) cands.push({ lat, lng });
        }
      }
      if (cands.length >= count) {
        const step = cands.length / count;
        for (let i = 0; i < count; i++) pts.push(cands[Math.floor(i * step)]);
        return pts;
      }
    }
  }

  if (state.distMode === "wrack") {
    // Seaward edge is edge poly[0]->poly[1] (or eastmost side); bias points strongly toward that edge
    const e0 = poly[0], e1 = poly[1];
    const opposite = poly[Math.min(3, poly.length - 1)];
    let guard = 0;
    while (pts.length < count && guard < count * 80) {
      guard++;
      const u = rng();
      // Exponential bias toward shoreline wrack zone (dense near shore, sparse further inland)
      const v = Math.min(0.98, Math.pow(rng(), 2.3));
      const baseLat = e0.lat + (e1.lat - e0.lat) * u;
      const baseLng = e0.lng + (e1.lng - e0.lng) * u;
      const lat = baseLat + (opposite.lat - e0.lat) * v;
      const lng = baseLng + (opposite.lng - e0.lng) * v;
      if (pointInPolygon(lat, lng, poly)) pts.push({ lat, lng });
    }
    while (pts.length < count) pts.push(randomPointInPoly(poly, b, rng));
    return pts;
  }

  // Default: "hotspots" — realistic variable density across areas of the beach!
  const centers = state.customHotspots.length > 0
    ? state.customHotspots
    : Array.from({ length: state.numHotspots }, () => randomPointInPoly(poly, b, rng));

  // Give hotspots varying weights (e.g., 1 very dense zone, 1 medium, 2 lighter zones)
  const weights = centers.map((_, i) => 0.45 + 1.4 * Math.pow(0.65, i));
  const wSum = weights.reduce((a, v) => a + v, 0);
  const pickHotspot = () => {
    let r = rng() * wSum;
    for (let i = 0; i < centers.length; i++) {
      r -= weights[i];
      if (r <= 0) return centers[i];
    }
    return centers[0];
  };

  // Cluster spread radius proportional to beach area size
  const charRadiusM = Math.max(8, Math.min(38, Math.sqrt(state.areaSqM) * 0.16));
  const spherical = state.geometryLib.spherical;

  for (let i = 0; i < count; i++) {
    let placed = null;
    if (rng() < state.clusterStrength) {
      const h = pickHotspot();
      const hLatLng = new google.maps.LatLng(h.lat, h.lng);
      for (let tries = 0; tries < 25; tries++) {
        const dist = Math.abs(randGauss(rng)) * charRadiusM;
        const brg = rng() * 360;
        const cand = spherical.computeOffset(hLatLng, dist, brg);
        if (pointInPolygon(cand.lat(), cand.lng(), poly)) {
          placed = { lat: cand.lat(), lng: cand.lng() };
          break;
        }
      }
    }
    pts.push(placed || randomPointInPoly(poly, b, rng));
  }
  return pts;
}

function clearPlacedTrash() {
  for (const item of state.placedItems) item.el.remove();
  state.placedItems = [];
  if (state.popover) state.popover.open = false;
}

function apparentTempC(baseC, emissivity, skyC = 4.0) {
  return (emissivity * baseC + (1.0 - emissivity) * skyC).toFixed(1);
}

function modelSrcFor(file) {
  const folder = state.sensorMode === "rgb" ? "glb" : "glb_thermal";
  return `${window.location.origin}/assets/${folder}/${file}`;
}

function rebuildAreaAndTrash() {
  state.activePolygon = state.customPolygon ? state.customPolygon : buildStripPolygon();
  renderZoneOverlay();
  distributeTrashInActivePolygon();
}

function distributeTrashInActivePolygon() {
  clearPlacedTrash();
  const poly = state.activePolygon;
  if (!poly || poly.length < 3) return;

  const rng = mulberry32(state.seed);
  const { Model3DInteractiveElement, AltitudeMode } = state.maps3dLib;

  const byClass = new Map();
  for (const g of GLOBAL_CLASSES) byClass.set(g.id, []);
  for (const m of state.catalog) byClass.get(m.global_id).push(m);

  const remaining = {};
  let maxCount = 0;
  for (const g of GLOBAL_CLASSES) {
    const c = Math.max(0, state.classCounts[g.id] || 0);
    remaining[g.id] = c;
    if (c > maxCount) maxCount = c;
  }

  const sequence = [];
  for (let round = 0; round < maxCount; round++) {
    const ids = [0, 1, 2, 3, 4, 5, 6];
    for (let i = ids.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [ids[i], ids[j]] = [ids[j], ids[i]];
    }
    for (const gid of ids) {
      if (round < remaining[gid]) {
        const variants = byClass.get(gid);
        sequence.push(variants[round % variants.length]);
      }
    }
  }

  if (sequence.length === 0) {
    updateDensityStats();
    return;
  }

  const pts = samplePointsInPolygon(poly, sequence.length, rng);

  pts.forEach((pt, idx) => {
    const modelSpec = sequence[idx];

    // Natural thrown orientation on Google Maps 3D (Z-up ENU):
    // glTF is Y-up -> tilt = 270 stands it upright on the ground;
    // add full 360° random heading + subtle natural thrown tilt/roll jitter!
    const heading = rng() * 360;
    const isFlatOrSheet = modelSpec.global_id === 1 || modelSpec.sub_id === 3 || modelSpec.sub_id === 4 || modelSpec.sub_id === 8 || modelSpec.sub_id === 13;
    const jitterDeg = isFlatOrSheet ? 5 : 11;
    const tilt = 270 + (rng() * 2 - 1) * jitterDeg;
    const roll = (rng() * 2 - 1) * jitterDeg;

    // Slight altitude lift (4 cm) above RELATIVE_TO_GROUND guarantees models sit cleanly ON the surface
    const modelEl = new Model3DInteractiveElement({
      src: modelSrcFor(modelSpec.file),
      position: { lat: pt.lat, lng: pt.lng, altitude: 0.04 },
      altitudeMode: AltitudeMode.RELATIVE_TO_GROUND,
      orientation: { heading, tilt, roll },
      scale: state.scale,
    });

    modelEl.addEventListener("gmp-click", () => {
      openTrashPopover(modelSpec, pt.lat, pt.lng);
    });

    state.map3D.append(modelEl);
    state.placedItems.push({
      el: modelEl,
      data: modelSpec,
      lat: pt.lat,
      lng: pt.lng,
      globalId: modelSpec.global_id,
    });
  });

  updateDensityStats();
}

function applySensorMode(mode) {
  state.sensorMode = mode;
  const wrapper = document.getElementById("map-wrapper");
  const legend = document.getElementById("thermal-legend");
  const bar = document.getElementById("legend-bar");

  wrapper.classList.remove("sensor-ironbow", "sensor-whitehot");
  if (mode === "rgb") {
    legend.classList.add("hidden");
  } else {
    wrapper.classList.add(`sensor-${mode}`);
    legend.classList.remove("hidden");
    bar.className = `legend-bar ${mode}`;
  }

  // Swap every placed 3D model between photorealistic RGB and radiometric LWIR Thermal GLB!
  for (const item of state.placedItems) {
    item.el.src = modelSrcFor(item.data.file);
  }
}

function updateDensityStats() {
  const total = state.placedItems.length;
  document.getElementById("stat-count").textContent = `${total}`;
  document.getElementById("density-label").textContent = `${total} items`;
  const per100m2 = state.areaSqM > 1 ? ((total / state.areaSqM) * 100).toFixed(2) : "—";
  document.getElementById("stat-density").textContent = `${per100m2}/100m²`;
}

function openTrashPopover(spec, lat, lng) {
  const { PopoverElement, AltitudeMode } = state.maps3dLib;
  if (!state.popover) {
    state.popover = new PopoverElement({
      altitudeMode: AltitudeMode.RELATIVE_TO_GROUND,
      lightDismissDisabled: false,
    });
    state.map3D.append(state.popover);
  }
  const gInfo = GLOBAL_CLASSES.find(g => g.id === spec.global_id);
  const d = spec.dimensions_cm;
  const tApp = apparentTempC(spec.temp_c, spec.emissivity);

  state.popover.positionAnchor = { lat, lng, altitude: 0.6 };
  state.popover.innerHTML = `
    <div class="popover-card">
      <span class="popover-tag" style="background:${gInfo.color}">Class ${spec.global_id}: ${spec.global_class}</span>
      <h3>${spec.sub_class}</h3>
      <div class="popover-meta">
        <span>French (TUN-MED):</span><span>${spec.sub_class_fr}</span>
        <span>Real Dimensions:</span><span><strong>${d.length} × ${d.width} × ${d.height} cm</strong></span>
        <span>Solar Surface Temp:</span><span>${spec.temp_c.toFixed(1)} °C (ε = ${spec.emissivity})</span>
        <span>LWIR Apparent:</span><span><strong>${tApp} °C</strong> (8–14 µm)</span>
        <span>GPS Location:</span><span>${lat.toFixed(6)}, ${lng.toFixed(6)}</span>
      </div>
    </div>
  `;
  state.popover.open = true;
}

function applyScale(newScale) {
  state.scale = newScale;
  document.getElementById("scale-label").textContent =
    newScale === 1 ? "1× True Real Size" : `${newScale}× Visibility Boost`;
  for (const item of state.placedItems) item.el.scale = newScale;
}

function flyToPreset(preset) {
  if (!state.map3D || !state.activePolygon.length) return;
  const c = polygonCentroid(state.activePolygon);

  if (preset === "overview") {
    state.map3D.center = { lat: c.lat, lng: c.lng, altitude: 5 };
    state.map3D.range = Math.max(200, Math.sqrt(state.areaSqM) * 3.5);
    state.map3D.tilt = 60;
    state.map3D.heading = 335;
  } else if (preset === "closeup") {
    const sample = state.placedItems[Math.floor(state.placedItems.length / 2)];
    const target = sample ? { lat: sample.lat, lng: sample.lng, altitude: 0.1 } : { lat: c.lat, lng: c.lng, altitude: 0.1 };
    state.map3D.center = target;
    state.map3D.range = 6.0;
    state.map3D.tilt = 52;
    state.map3D.heading = 250;
  } else if (preset === "nadir") {
    state.map3D.center = { lat: c.lat, lng: c.lng, altitude: 2 };
    state.map3D.range = Math.max(60, Math.sqrt(state.areaSqM) * 1.45);
    state.map3D.tilt = 0;
    state.map3D.heading = state.stripAngleDeg;
  }
}

function wireUI() {
  const debouncedRebuild = debounce(rebuildAreaAndTrash, 120);
  const debouncedDensity = debounce(distributeTrashInActivePolygon, 120);

  // Collapse toggle
  const btnCol = document.getElementById("btn-collapse");
  const body = document.getElementById("hud-body");
  btnCol.addEventListener("click", () => {
    body.classList.toggle("hidden");
    btnCol.textContent = body.classList.contains("hidden") ? "+" : "−";
  });

  // Show/hide zone boundary
  document.getElementById("chk-show-area").addEventListener("change", (e) => {
    state.showZone = e.target.checked;
    renderZoneOverlay();
  });

  // Area strip sliders
  const slLen = document.getElementById("sl-length");
  const slWid = document.getElementById("sl-width");
  const slAng = document.getElementById("sl-angle");
  slLen.addEventListener("input", () => {
    state.customPolygon = null;
    state.stripLengthM = Number(slLen.value);
    document.getElementById("val-length").textContent = `${state.stripLengthM} m`;
    debouncedRebuild();
  });
  slWid.addEventListener("input", () => {
    state.customPolygon = null;
    state.stripWidthM = Number(slWid.value);
    document.getElementById("val-width").textContent = `${state.stripWidthM} m`;
    debouncedRebuild();
  });
  slAng.addEventListener("input", () => {
    state.customPolygon = null;
    state.stripAngleDeg = Number(slAng.value);
    document.getElementById("val-angle").textContent = `${state.stripAngleDeg}°`;
    debouncedRebuild();
  });

  // Move strip center to current camera target
  document.getElementById("btn-center-view").addEventListener("click", () => {
    if (!state.map3D?.center) return;
    state.customPolygon = null;
    state.beachOrigin = { lat: state.map3D.center.lat, lng: state.map3D.center.lng };
    document.getElementById("area-status").textContent = "Beach zone centered on your current 3D view!";
    rebuildAreaAndTrash();
  });

  // Custom polygon drawing
  const btnDraw = document.getElementById("btn-draw-poly");
  const btnFinish = document.getElementById("btn-finish-poly");
  const areaStatus = document.getElementById("area-status");
  btnDraw.addEventListener("click", () => {
    state.drawingPoly = !state.drawingPoly;
    state.placingHotspot = false;
    document.getElementById("btn-add-hotspot").classList.remove("armed");
    clearDraftDrawing();
    btnDraw.classList.toggle("armed", state.drawingPoly);
    btnDraw.textContent = state.drawingPoly ? "Cancel" : "Draw Polygon";
    btnFinish.classList.add("hidden");
    areaStatus.textContent = state.drawingPoly
      ? "Click 3+ corners on the Rejiche sand to outline your custom area..."
      : "Polygon drawing cancelled.";
  });

  btnFinish.addEventListener("click", () => {
    if (state.draftVertices.length < 3) return;
    state.customPolygon = [...state.draftVertices];
    state.drawingPoly = false;
    clearDraftDrawing();
    btnDraw.classList.remove("armed");
    btnDraw.textContent = "Draw Polygon";
    btnFinish.classList.add("hidden");
    areaStatus.textContent = `Custom ${state.customPolygon.length}-point zone active!`;
    rebuildAreaAndTrash();
  });

  document.getElementById("btn-reset-area").addEventListener("click", () => {
    state.drawingPoly = false;
    state.customPolygon = null;
    clearDraftDrawing();
    btnDraw.classList.remove("armed");
    btnDraw.textContent = "Draw Polygon";
    btnFinish.classList.add("hidden");
    areaStatus.textContent = "Reset to rectangular Rejiche beach strip.";
    rebuildAreaAndTrash();
  });

  // Spatial distribution modes + hotspot controls
  const hotspotBox = document.getElementById("hotspot-controls");
  document.querySelectorAll("[data-dist]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-dist]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.distMode = btn.dataset.dist;
      hotspotBox.classList.toggle("hidden", state.distMode !== "hotspots");
      distributeTrashInActivePolygon();
    });
  });

  const slHot = document.getElementById("sl-hotspots");
  slHot.addEventListener("input", () => {
    state.numHotspots = Number(slHot.value);
    document.getElementById("val-hotspots").textContent = String(state.numHotspots);
    debouncedDensity();
  });
  const slClust = document.getElementById("sl-cluster");
  slClust.addEventListener("input", () => {
    state.clusterStrength = Number(slClust.value) / 100.0;
    document.getElementById("val-cluster").textContent = `${slClust.value}%`;
    debouncedDensity();
  });

  const btnAddHot = document.getElementById("btn-add-hotspot");
  btnAddHot.addEventListener("click", () => {
    state.placingHotspot = !state.placingHotspot;
    state.drawingPoly = false;
    btnDraw.classList.remove("armed");
    btnAddHot.classList.toggle("armed", state.placingHotspot);
    btnAddHot.textContent = state.placingHotspot ? "Done Placing Hotspots" : "Click Map to Add Hotspot";
  });

  document.getElementById("btn-clear-hotspots").addEventListener("click", () => {
    state.customHotspots = [];
    clearHotspotMarkers();
    state.placingHotspot = false;
    btnAddHot.classList.remove("armed");
    btnAddHot.textContent = "Click Map to Add Hotspot";
    distributeTrashInActivePolygon();
  });

  // Master Total Items slider + Per-Class sliders
  const slTotal = document.getElementById("sl-total");
  const valTotal = document.getElementById("val-total");
  const sliderWrap = document.getElementById("class-sliders");
  const sliderRefs = new Map();

  function syncAllCountUI() {
    let total = 0;
    for (const g of GLOBAL_CLASSES) {
      const cnt = state.classCounts[g.id] || 0;
      total += cnt;
      const ref = sliderRefs.get(g.id);
      if (ref) {
        ref.input.value = String(cnt);
        ref.val.textContent = String(cnt);
        ref.row.classList.toggle("zero", cnt === 0);
      }
    }
    slTotal.value = String(Math.min(240, Math.max(7, total)));
    valTotal.textContent = String(total);
    document.getElementById("density-label").textContent = `${total} items`;
  }

  // Scaling total slider proportionally scales all active per-class counts!
  slTotal.addEventListener("input", () => {
    const targetTotal = Number(slTotal.value);
    const curSum = GLOBAL_CLASSES.reduce((s, g) => s + (state.classCounts[g.id] || 0), 0);
    if (curSum === 0) {
      const each = Math.floor(targetTotal / 7);
      let rem = targetTotal - each * 7;
      for (const g of GLOBAL_CLASSES) {
        state.classCounts[g.id] = each + (rem-- > 0 ? 1 : 0);
      }
    } else {
      let assigned = 0;
      const active = GLOBAL_CLASSES.filter(g => state.classCounts[g.id] > 0);
      active.forEach((g, idx) => {
        if (idx === active.length - 1) {
          state.classCounts[g.id] = Math.max(0, targetTotal - assigned);
        } else {
          const scaled = Math.round((state.classCounts[g.id] / curSum) * targetTotal);
          state.classCounts[g.id] = scaled;
          assigned += scaled;
        }
      });
    }
    syncAllCountUI();
    debouncedDensity();
  });

  sliderWrap.innerHTML = "";
  for (const g of GLOBAL_CLASSES) {
    const row = document.createElement("div");
    row.className = "class-slider-row";
    row.innerHTML = `
      <span class="class-name-wrap">
        <span class="swatch" style="background:${g.color}"></span>
        <span>${g.name}</span>
      </span>
      <input type="range" min="0" max="60" step="1" value="${state.classCounts[g.id]}" style="accent-color:${g.color}" />
      <span class="val-pill">${state.classCounts[g.id]}</span>
    `;
    const input = row.querySelector("input");
    const val = row.querySelector(".val-pill");
    input.addEventListener("input", () => {
      state.classCounts[g.id] = Number(input.value);
      syncAllCountUI();
      debouncedDensity();
    });
    sliderRefs.set(g.id, { row, input, val });
    sliderWrap.appendChild(row);
  }

  function applyPreset(counts) {
    for (const g of GLOBAL_CLASSES) state.classCounts[g.id] = counts[g.id] ?? 0;
    syncAllCountUI();
    distributeTrashInActivePolygon();
  }
  document.getElementById("btn-preset-equal").addEventListener("click", () => {
    applyPreset({ 0: 12, 1: 12, 2: 12, 3: 12, 4: 12, 5: 12, 6: 12 });
  });
  document.getElementById("btn-preset-real").addEventListener("click", () => {
    applyPreset({ 0: 6, 1: 8, 2: 6, 3: 6, 4: 8, 5: 38, 6: 4 });
  });
  document.getElementById("btn-preset-zero").addEventListener("click", () => {
    applyPreset({ 0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0 });
  });
  document.getElementById("btn-rescatter").addEventListener("click", () => {
    state.seed = Math.floor(Math.random() * 100000);
    distributeTrashInActivePolygon();
  });

  // Map mode, Sensor mode, Camera, Scale
  document.querySelectorAll("[data-mode]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-mode]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.map3D.mode = btn.dataset.mode;
    });
  });

  document.querySelectorAll("[data-sensor]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-sensor]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      applySensorMode(btn.dataset.sensor);
    });
  });

  document.querySelectorAll("[data-cam]").forEach(btn => {
    btn.addEventListener("click", () => flyToPreset(btn.dataset.cam));
  });

  document.querySelectorAll("[data-scale]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-scale]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      applyScale(Number(btn.dataset.scale));
    });
  });

  document.getElementById("btn-change-key").addEventListener("click", () => {
    localStorage.removeItem("gmp_la_marsa_api_key");
    window.location.reload();
  });
}

async function initApp(apiKey) {
  await loadTrashCatalog();
  await loadGoogleMapsBootstrap(apiKey);

  state.maps3dLib = await google.maps.importLibrary("maps3d");
  state.geometryLib = await google.maps.importLibrary("geometry");

  const center = await resolveRejicheFromPlaces();
  const { Map3DElement, Marker3DElement, AltitudeMode } = state.maps3dLib;

  const map3D = new Map3DElement({
    center: { lat: center.lat, lng: center.lng, altitude: 5 },
    range: 340,
    tilt: 60,
    heading: 335,
    mode: "SATELLITE",
  });
  map3D.setAttribute("internal-usage-attribution-ids", ATTRIBUTION_ID);

  map3D.addEventListener("gmp-click", (ev) => {
    if (!ev.position) return;
    const pt = { lat: ev.position.lat, lng: ev.position.lng };

    // Mode 1: Drawing custom polygon area
    if (state.drawingPoly) {
      state.draftVertices.push(pt);
      const marker = new Marker3DElement({
        position: { lat: pt.lat, lng: pt.lng, altitude: 0 },
        altitudeMode: AltitudeMode.CLAMP_TO_GROUND,
        label: String(state.draftVertices.length),
      });
      map3D.append(marker);
      state.draftMarkers.push(marker);
      updateDraftPreview();

      const n = state.draftVertices.length;
      const areaStatus = document.getElementById("area-status");
      const btnFinish = document.getElementById("btn-finish-poly");
      if (n < 3) {
        areaStatus.textContent = `${n} corner(s) placed — click ${3 - n} more on the sand.`;
      } else {
        btnFinish.classList.remove("hidden");
        areaStatus.textContent = `${n} corners placed — click "Finish" to populate this zone!`;
      }
      return;
    }

    // Mode 2: Placing custom high-density hotspot pins on the beach
    if (state.placingHotspot) {
      state.customHotspots.push(pt);
      const marker = new Marker3DElement({
        position: { lat: pt.lat, lng: pt.lng, altitude: 0.5 },
        altitudeMode: AltitudeMode.RELATIVE_TO_GROUND,
        label: `H${state.customHotspots.length}`,
      });
      map3D.append(marker);
      state.hotspotMarkers.push(marker);
      distributeTrashInActivePolygon();
    }
  });

  const container = document.getElementById("map-container");
  container.innerHTML = "";
  container.append(map3D);
  state.map3D = map3D;

  document.getElementById("hud").classList.remove("hidden");
  wireUI();
  rebuildAreaAndTrash();
}

async function boot() {
  const modal = document.getElementById("api-key-modal");
  const key = await resolveApiKey();
  if (key) {
    try {
      await initApp(key);
      return;
    } catch (err) {
      alert(err.message);
      localStorage.removeItem("gmp_la_marsa_api_key");
    }
  }

  modal.classList.remove("hidden");
  document.getElementById("btn-launch-map").addEventListener("click", async () => {
    const val = document.getElementById("api-key-input").value.trim();
    if (!val) return;
    localStorage.setItem("gmp_la_marsa_api_key", val);
    modal.classList.add("hidden");
    try {
      await initApp(val);
    } catch (err) {
      alert(err.message);
      localStorage.removeItem("gmp_la_marsa_api_key");
      modal.classList.remove("hidden");
    }
  });
}

boot();
