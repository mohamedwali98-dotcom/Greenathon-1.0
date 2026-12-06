// Small SVG chart helpers. Each renders into el (replacing its content) and returns nothing.
// Size follows el's box at render time (height falls back to 220 px).
import { C } from "./colors.js";

const MONO = "var(--mono)";
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const num = (v) => String(+v.toFixed(Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2));

function size(el) {
  return { W: Math.max(el.clientWidth, 240), H: el.clientHeight > 40 ? el.clientHeight : 220 };
}

function svg(el, W, H, body) {
  el.innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img"
    style="display:block;max-width:100%;height:auto;font:.86rem var(--sans)">${body}</svg>`;
}

// "Nice" axis ticks covering [lo, hi].
function ticks(lo, hi, n = 5) {
  if (lo === hi) { lo -= 1; hi += 1; }
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let v = Math.floor(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
  if (out[out.length - 1] < hi) out.push(out[out.length - 1] + step);
  return out;
}

function axes(W, H, m, xt, yt, sx, sy, xLabel, yLabel) {
  let s = "";
  for (const v of yt) {
    const y = sy(v);
    s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}" stroke="${C.grid}"/>`;
    s += `<text x="${m.l - 6}" y="${y + 4}" text-anchor="end" fill="${C.muted}" style="font-family:${MONO}">${num(v)}</text>`;
  }
  for (const v of xt) {
    const x = sx(v);
    s += `<line x1="${x}" x2="${x}" y1="${H - m.b}" y2="${H - m.b + 4}" stroke="${C.line}"/>`;
    s += `<text x="${x}" y="${H - m.b + 17}" text-anchor="middle" fill="${C.muted}" style="font-family:${MONO}">${num(v)}</text>`;
  }
  s += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="${C.line}"/>`;
  if (xLabel) s += `<text x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle" fill="${C.muted}">${esc(xLabel)}</text>`;
  if (yLabel) s += `<text transform="translate(12 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle" fill="${C.muted}">${esc(yLabel)}</text>`;
  return s;
}

// Horizontal bars. rows: array of objects; x: key of the category label, y: key of the value;
// color: a colour string or row => colour; fmt: value => label text.
export function bar(el, rows, { x, y, color = C.drone, fmt = num } = {}) {
  const { W } = size(el);
  const rowH = 26, labelW = Math.min(170, Math.max(60, ...rows.map((r) => String(r[x]).length * 8 + 12)));
  const H = rows.length * rowH + 8, valW = 64, max = Math.max(...rows.map((r) => r[y]), 0) || 1;
  const bw = W - labelW - valW;
  let s = "";
  rows.forEach((r, k) => {
    const yy = 4 + k * rowH, w = Math.max((r[y] / max) * bw, r[y] > 0 ? 2 : 0);
    const col = typeof color === "function" ? color(r) : color;
    s += `<g><title>${esc(r[x])}: ${esc(fmt(r[y]))}</title>`;
    s += `<text x="${labelW - 8}" y="${yy + rowH / 2 + 4}" text-anchor="end" fill="${C.text}">${esc(r[x])}</text>`;
    s += `<rect x="${labelW}" y="${yy + 4}" width="${bw}" height="${rowH - 8}" rx="3" fill="${C.grid}"/>`;
    s += `<rect x="${labelW}" y="${yy + 4}" width="${w}" height="${rowH - 8}" rx="3" fill="${col}"/>`;
    s += `<text x="${labelW + w + 6}" y="${yy + rowH / 2 + 4}" fill="${C.text}" style="font-family:${MONO}">${esc(fmt(r[y]))}</text></g>`;
  });
  svg(el, W, H, s);
}

function legend(series, W, m) {
  let s = "", x = m.l;
  for (const sr of series) {
    s += `<rect x="${x}" y="6" width="12" height="3" rx="1" fill="${sr.color}"/>`;
    s += `<text x="${x + 17}" y="12" fill="${C.text}">${esc(sr.name)}</text>`;
    x += 30 + sr.name.length * 8;
  }
  return s;
}

function empty(el) {
  const { W, H } = size(el);
  svg(el, W, H, `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="${C.muted}">No data</text>`);
}

// Line chart. series: [{name, pts: [[x, y], ...], color}].
export function line(el, series, { xLabel = "", yLabel = "" } = {}) {
  if (!series.some((s) => s.pts.length)) return empty(el);
  const { W, H } = size(el);
  const m = { l: yLabel ? 60 : 46, r: 14, t: series.length > 1 ? 22 : 10, b: xLabel ? 38 : 24 };
  const all = series.flatMap((s) => s.pts);
  const xt = ticks(Math.min(...all.map((p) => p[0])), Math.max(...all.map((p) => p[0])));
  const yt = ticks(Math.min(0, ...all.map((p) => p[1])), Math.max(...all.map((p) => p[1])), 4);
  const sx = (v) => m.l + ((v - xt[0]) / (xt[xt.length - 1] - xt[0])) * (W - m.l - m.r);
  const sy = (v) => H - m.b - ((v - yt[0]) / (yt[yt.length - 1] - yt[0])) * (H - m.t - m.b);
  let s = axes(W, H, m, xt, yt, sx, sy, xLabel, yLabel);
  for (const sr of series) {
    const d = sr.pts.map((p, k) => (k ? "L" : "M") + sx(p[0]).toFixed(1) + " " + sy(p[1]).toFixed(1)).join("");
    s += `<path d="${d}" fill="none" stroke="${sr.color}" stroke-width="2" stroke-linejoin="round"><title>${esc(sr.name)}</title></path>`;
  }
  if (series.length > 1) s += legend(series, W, m);
  svg(el, W, H, s);
}

// Scatter plot. pts: [{x, y, label, color}].
export function scatter(el, pts, { xLabel = "", yLabel = "" } = {}) {
  if (!pts.length) return empty(el);
  const { W, H } = size(el);
  const m = { l: yLabel ? 60 : 46, r: 18, t: 14, b: xLabel ? 38 : 24 };
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const padX = (Math.max(...xs) - Math.min(...xs)) * 0.08 || 1, padY = (Math.max(...ys) - Math.min(...ys)) * 0.12 || 1;
  const xt = ticks(Math.min(...xs) - padX, Math.max(...xs) + padX);
  const yt = ticks(Math.min(...ys) - padY, Math.max(...ys) + padY, 4);
  const sx = (v) => m.l + ((v - xt[0]) / (xt[xt.length - 1] - xt[0])) * (W - m.l - m.r);
  const sy = (v) => H - m.b - ((v - yt[0]) / (yt[yt.length - 1] - yt[0])) * (H - m.t - m.b);
  let s = axes(W, H, m, xt, yt, sx, sy, xLabel, yLabel);
  for (const p of pts) {
    const x = sx(p.x), y = sy(p.y), right = x < W - 120;
    s += `<g><title>${esc(p.label ?? "")} (${num(p.x)}, ${num(p.y)})</title>`;
    s += `<circle cx="${x}" cy="${y}" r="5.5" fill="${p.color || C.drone}" stroke="${C.bg}" stroke-width="1.5"/>`;
    if (p.label) s += `<text x="${right ? x + 9 : x - 9}" y="${y + 4}" text-anchor="${right ? "start" : "end"}" fill="${C.text}">${esc(p.label)}</text>`;
    s += `</g>`;
  }
  svg(el, W, H, s);
}
