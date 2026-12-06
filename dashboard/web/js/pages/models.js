// Models page: how the student was made, how the training variants compare, and what runs on the phone.
import { bar, scatter } from "../charts.js";
import { C } from "../colors.js";

const f = (v, d = 1) => (v == null || Number.isNaN(+v) ? "–" : (+v).toFixed(d));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const FINAL = "R4_fmcp_long";
const ORDER = ["R0_baseline", "R0_long", "R1_hires", "R2_fmcp", "R3_full", "R4_fmcp_long"];

const PIPE = `
  <div class="pipe">
    <div class="stage teach"><small>Foundation-model teachers</small><span>SAM 2</span><span>DINOv2</span><span>OWLv2</span></div>
    <div class="arrow">→</div>
    <div class="stage"><b>Pseudo-labels</b><small>+ FM copy-paste</small></div>
    <div class="arrow">→</div>
    <div class="stage student"><b>YOLO11n-seg student</b><small>R4_final</small></div>
    <div class="arrow">→</div>
    <div class="stage"><b>fp16 / int8</b><small>TFLite</small></div>
    <div class="arrow">→</div>
    <div class="stage"><b>Phone</b><small>on-device inference</small></div>
  </div>`;

const table = (head, rows, hl = () => false) =>
  `<table class="tbl"><thead><tr>${head.map((h, i) => `<th class="${i ? "num" : ""}">${h}</th>`).join("")}</tr></thead><tbody>` +
  rows.map((r) => `<tr class="${hl(r) ? "hl" : ""}">${r.cells.map((c, i) => `<td class="${i ? "mono" : ""}">${c}</td>`).join("")}</tr>`).join("") +
  `</tbody></table>`;

export function mount(el, ctx) {
  const R = ctx.results;
  const runs = ORDER.map((e) => Object.values(R.runs).find((r) => r.exp === e)).filter(Boolean);
  const runRows = runs.map((r) => ({ exp: r.exp, cells: [
    esc(r.exp) + (r.exp === FINAL ? " <span class='tag replay'>R4_final</span>" : ""),
    f(r.metrics.mask_map50_95), f(r.metrics.mask_map50), f(r.metrics.box_map50_95), f(r.metrics.miou),
    f(r.metrics.val_mask_map50_95), r.train_time_s ? f(r.train_time_s / 60, 0) : "–"] }));

  const seeds = ORDER.map((e) => R.seeds_test.find((s) => s.exp === e)).filter(Boolean);
  const sv = seeds.map((s) => s.test_mask_map50_95);
  const seedSeeds = [...new Set(R.seeds_test.map((s) => s.seed))].join(", ");

  const qSplit = R.quant_loss.some((q) => q.split === "test") ? "test" : "val";
  const ql = R.quant_loss.filter((q) => q.split === qSplit);
  const cx = Object.fromEntries(R.model_complexity.map((m) => [m.model, m]));
  const qRows = ql.map((q) => ({ cells: [esc(q.model === "tflite_int8" ? "tflite_int8 (dynamic)" : q.model), f(q.mask_map50_95 * 100, 2), (q.loss_pt >= 0 ? "" : "+") + f(-q.loss_pt, 2), f(cx[q.model]?.size_mb, 2), f(cx[q.model]?.params / 1e6, 2), f(cx[q.model]?.gflops, 2)] }));

  const chk = R.int8_full_check;
  const col = (b) => (b.delegate === "gpu" ? C.drone : C.warn);
  const pts = [];
  for (const b of R.bench_phone) {
    if (b.model === "best_fp16.tflite") {
      const q = ql.find((r) => r.model === "tflite_fp16");
      if (q) pts.push({ x: b.mean_ms, y: q.mask_map50_95 * 100, color: col(b), label: `fp16 · ${b.delegate.toUpperCase()}` });
    } else if (b.model === "best_int8.tflite" && chk && chk.max_class_score_over_images === 0) {
      pts.push({ x: b.mean_ms, y: 0, color: col(b), label: `int8 full · scores collapse · ${b.delegate.toUpperCase()}` });
    }
  }

  el.innerHTML = `
    <div class="page-head"><h1>Models</h1><p>Student YOLO11n-seg, distilled from foundation-model teachers.</p></div>
    <div class="mod-grid">
      <div class="card wide"><h2>Pipeline</h2>${PIPE}</div>
      <div class="card wide"><h2>Training variants · test split <span class="tag measured">MEASURED</span></h2>
        ${table(["Run", "Mask mAP50-95", "Mask mAP50", "Box mAP50-95", "mIoU", "Val mask mAP50-95", "Train min"], runRows, (r) => r.exp === FINAL)}
        <p class="note">All numbers in %, seed 0. Highlighted: the model deployed to the phone.</p></div>
      <div class="card"><h2>Test mask mAP50-95 by variant <span class="tag measured">MEASURED</span></h2>
        <div id="m-seeds" class="bar-box"></div>
        <p class="note">One seed (${esc(seedSeeds)}) per variant, so this is spread across variants (${f(Math.min(...sv), 2)}–${f(Math.max(...sv), 2)}, range ${f(Math.max(...sv) - Math.min(...sv), 2)} pts), not across seeds.</p></div>
      <div class="card"><h2>Architecture comparison <span class="tag measured">MEASURED</span></h2>
        ${table(["Model / head", "Params M", "Test mask mAP50-95", "Test mask mAP50", "Post ms (GPU)", "FPS (GPU)"],
          R.multiarch.map((m) => ({ cells: [`${esc(m.model)}<br><small class="u">${esc(m.head)}</small>`, f(m.params_m, 2), f(m.test_mask_map50_95, 2), f(m.test_mask_map50, 2), f(m.infer_post_ms_gpu, 2), f(m.fps_gpu, 1)] })))}
        <p class="note">FPS and post-processing ms are laptop GPU, not phone.</p></div>
      <div class="card"><h2>Quantisation loss · ${qSplit} split <span class="tag measured">MEASURED</span></h2>
        ${table(["Format", "Mask mAP50-95 %", "Change pts", "Size MB", "Params M", "GFLOPs"], qRows)}
        <p class="note">Change is relative to fp32 (negative means lower). ${chk ? `Full-integer int8 collapses: ${esc(chk.consequence)}.` : ""}</p></div>
      <div class="card"><h2>Accuracy vs phone latency <span class="tag measured">MEASURED</span></h2>
        <div id="m-scatter" class="scatter-box"></div>
        <p class="note">fp16: ${qSplit} split mask mAP50-95 ${qSplit === "val" ? "(no test-split quantisation run exists)" : ""}, phone mean ms per delegate (cyan GPU, amber CPU). Full-integer int8 is plotted at 0: its output tensor mixes pixel boxes and 0-1 scores under one int8 scale, so no detection survives (int8_full_check, ${chk ? chk.n_images : "–"} val images). Dynamic-range int8 accuracy is in the table only; it has no phone timing.</p></div>
    </div>`;

  const drawSeeds = () => bar(el.querySelector("#m-seeds"), seeds.map((s) => ({ name: s.exp, v: s.test_mask_map50_95 })), { x: "name", y: "v", color: (r) => (r.name === FINAL ? C.base : C.drone), fmt: (v) => v.toFixed(2) });
  const drawScatter = () => scatter(el.querySelector("#m-scatter"), pts, { xLabel: "Phone mean latency (ms)", yLabel: `Mask mAP50-95 % (${qSplit})` });
  const redraw = () => { drawSeeds(); drawScatter(); };
  redraw();
  let t;
  ro = new ResizeObserver(() => { clearTimeout(t); t = setTimeout(redraw, 150); });
  ro.observe(el.querySelector("#m-scatter"));
}

let ro = null;
export function unmount() { ro?.disconnect(); ro = null; }
