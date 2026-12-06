// Data loading, the shared replay clock, and the pure replay state function.

export async function loadData() {
  const get = async (url) => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.json();
  };
  const [mission, results] = await Promise.all([get("data/mission.json"), get("data/results.json")]);
  return { mission, results };
}

// Replay clock (seconds of mission time). Runs on requestAnimationFrame; keeps running
// whichever page is shown. Listeners get the clock itself on every change.
const listeners = new Set();
let last = null;

export const clock = {
  t: 0,
  speed: 1,
  playing: false,
  duration: 0,
  play() {
    if (this.t >= this.duration) this.t = 0;
    this.playing = true;
    last = null;
    emit();
  },
  pause() {
    this.playing = false;
    emit();
  },
  seek(t) {
    this.t = Math.min(Math.max(t, 0), this.duration);
    emit();
  },
  setSpeed(x) {
    this.speed = x;
    emit();
  },
  on(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  },
};

function emit() {
  for (const fn of listeners) fn(clock);
}

function loop(now) {
  if (clock.playing) {
    if (last !== null) {
      const dt = Math.min((now - last) / 1000, 0.25); // no jump after a background tab
      clock.t = Math.min(clock.t + dt * clock.speed, clock.duration);
      if (clock.t >= clock.duration) clock.playing = false;
      emit();
    }
    last = now;
  } else {
    last = null;
  }
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);

// Coverage grid: CELL-metre cells over the world rect (east 0..w, north -h..0).
// Cell key "i,j": i = column from the west edge, j = row from the north edge, so cell bounds
// in Leaflet [n, e] are [[-(j + 1) * CELL, i * CELL], [-j * CELL, (i + 1) * CELL]].
export const CELL = 2;

// A cell counts as covered when its centre lies inside a passed frame's footprint
// (footprint_m [fw, fh] centred on the frame's e, n; yaw ignored, the footprint is square).
export function stateAt(mission, t) {
  const { frames, world } = mission;
  const [fw, fh] = mission.footprint_m;
  const cols = Math.ceil(world.w / CELL), rows = Math.ceil(world.h / CELL);
  const trail = [], dets = [], coveredCells = new Set();
  let frameIdx = -1;
  for (let k = 0; k < frames.length && frames[k].t <= t; k++) {
    const f = frames[k];
    frameIdx = k;
    trail.push([f.n, f.e]);
    for (const d of f.dets) if (d.cls >= 0) dets.push({ ...d, t: f.t });
    const i0 = Math.max(0, Math.ceil((f.e - fw / 2) / CELL - 0.5));
    const i1 = Math.min(cols - 1, Math.floor((f.e + fw / 2) / CELL - 0.5));
    const j0 = Math.max(0, Math.ceil((-f.n - fh / 2) / CELL - 0.5));
    const j1 = Math.min(rows - 1, Math.floor((-f.n + fh / 2) / CELL - 0.5));
    for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) coveredCells.add(i + "," + j);
  }
  const f = frames[frameIdx];
  return {
    frameIdx,
    pose: f ? { t: f.t, e: f.e, n: f.n, alt: f.alt, yaw: f.yaw } : null,
    trail,
    dets,
    coveredCells,
    coverage: coveredCells.size / (cols * rows),
    done: frames.length > 0 && t >= frames[frames.length - 1].t,
  };
}

// Mapped items: mission.map holds the deduplicated clusters. A cluster is revealed at its
// first-seen time = the earliest frame t with a same-class raw det within 1.5 m of it
// (Infinity if none, or cls < 0). Computed once per mission.
const firstSeenCache = new WeakMap();
export function firstSeen(mission) {
  let ts = firstSeenCache.get(mission);
  if (ts) return ts;
  ts = mission.map.map((c) => {
    if (c.cls < 0) return Infinity;
    for (const f of mission.frames)
      for (const d of f.dets)
        if (d.cls === c.cls && Math.hypot(d.e - c.e, d.n - c.n) <= 1.5) return f.t;
    return Infinity;
  });
  firstSeenCache.set(mission, ts);
  return ts;
}

export function mappedAt(mission, t) {
  let n = 0;
  for (const ft of firstSeen(mission)) if (ft <= t) n++;
  return n;
}
