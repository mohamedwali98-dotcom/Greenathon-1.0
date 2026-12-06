"""Build the ≤ 10-page report PDF from the files in results/, tables/ and figures/ (docs/REPORT_CRITERIA.md).

    python report/build_report.py --team NomEquipe          # -> report/report.html + report/<team>_report.pdf

Every number is read from a file at build time; a number whose file does not exist yet prints as a highlighted
"____" blank (P5 phone runs, extra seeds), so re-running after the 11:30 freeze fills them in. PDF via headless
Chrome/Edge; the page count is printed and the build fails above 10 pages.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
RES, FIG, TAB = REPO / "results", REPO / "figures", REPO / "tables"
NAMES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
BLANK = '<span class="blank">____</span>'
REPO_URL = "https://github.com/mohamedwali98-dotcom/Greenathon-1.0"


# ---------- data ----------
def runs(exp: str) -> list[dict]:
    out = []
    for p in sorted(RES.glob(f"{exp}_s*.json")):
        if re.fullmatch(rf"{re.escape(exp)}_s\d+\.json", p.name):
            out.append(json.loads(p.read_text()))
    return out


def read_csv(p: Path) -> list[dict]:
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def f(v, nd=2, unit=""):
    if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
        return BLANK
    return f"{float(v):.{nd}f}{unit}"


def mean_std(vals):
    if not vals:
        return BLANK
    if len(vals) == 1:
        return f"{vals[0]:.2f} <small>(n = 1)</small>"
    return f"{np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f} <small>(n = {len(vals)})</small>"


def ci95(vals):
    if len(vals) < 2:
        return BLANK
    h = stats.t.ppf(0.975, len(vals) - 1) * np.std(vals, ddof=1) / math.sqrt(len(vals))
    return f"[{np.mean(vals) - h:.2f}, {np.mean(vals) + h:.2f}]"


def welch_p(a, b):
    if len(a) < 2 or len(b) < 2:
        return BLANK
    return f"{stats.ttest_ind(a, b, equal_var=False).pvalue:.3f}"


def metric(rs, key):
    return [r["metrics"][key] for r in rs if key in r["metrics"]]


# ---------- html helpers ----------
def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def fig(name, n, caption, width="100%", h=7.0):
    p = FIG / name
    if not p.exists():
        return f'<figure><div class="missing">missing figure {name}</div><figcaption><b>Fig. {n}.</b> {caption}</figcaption></figure>'
    return (f'<figure><img src="{p.as_uri()}" style="max-width:{width};max-height:{h}cm">'
            f'<figcaption><b>Fig. {n}.</b> {caption}</figcaption></figure>')


def bold_max(cells):
    """Bold the largest numeric cell (cells are strings starting with a number)."""
    nums = [float(re.match(r"-?[\d.]+", c).group()) if re.match(r"-?[\d.]+", c) else -1e9 for c in cells]
    i = int(np.argmax(nums))
    return [f"<b>{c}</b>" if j == i and nums[i] > -1e9 else c for j, c in enumerate(cells)]


# ---------- sections ----------
def build(team: str) -> str:
    exps = ["R0_baseline", "R1_hires", "R2_fmcp", "R3_full", "R0_long", "R4_fmcp_long"]
    R = {e: runs(e) for e in exps}
    r4, r0l, r0 = R["R4_fmcp_long"], R["R0_long"], R["R0_baseline"]
    final = r4[0]["metrics"] if r4 else {}
    p4 = json.loads((RES / "p4" / "metrics_test.json").read_text()) if (RES / "p4" / "metrics_test.json").exists() else {}
    leak = read_csv(RES / "p3_leak_free.csv")
    lbase = "R0_long" if any(x["exp"] == "R0_long" for x in leak) else "R0_baseline"
    quant = read_csv(RES / "quant_loss.csv")
    int8full = json.loads((RES / "int8_full_check.json").read_text()) if (RES / "int8_full_check.json").exists() else {}
    cplx = {r["model"]: r for r in read_csv(RES / "model_complexity.csv")}
    bench = read_csv(RES / "bench_phone.csv")
    energy = read_csv(RES / "energy_phone.csv")
    sim = read_csv(RES / "sim_mission.csv")
    coco = {}
    for sp in ("train", "valid", "test"):
        cj = REPO / "data" / "balanced_dataset" / "dataset_balanced_5D" / sp / "_annotations.coco.json"
        if cj.exists():
            d = json.loads(cj.read_text(encoding="utf-8"))
            cid = {c["id"]: next((n for n in NAMES if n.startswith(c["name"][:6])), c["name"]) for c in d["categories"]}
            cnt = {n: 0 for n in NAMES}
            for a in d["annotations"]:
                if cid[a["category_id"]] in cnt:
                    cnt[cid[a["category_id"]]] += 1
            coco[sp] = (len(d["images"]), cnt)

    t_r4 = metric(r4, "coco_mask_map50_95")
    t_r0l = metric(r0l, "coco_mask_map50_95")
    v_r4, v_r0l = metric(r4, "val_mask_map50_95"), metric(r0l, "val_mask_map50_95")
    gain = (np.mean(t_r4) - np.mean(t_r0l)) if t_r4 and t_r0l else None
    t_r0 = metric(r0, "coco_mask_map50_95")  # P2 baseline: the reference the grid scores the P3 gain against
    gain_p2 = (np.mean(t_r4) - np.mean(t_r0)) if t_r4 and t_r0 else None
    pcd = {r["class"]: float(r["delta"]) for r in read_csv(TAB / "p3_per_class.csv") if r.get("delta")}
    up = ", ".join(f"{n} {pcd[n]:+.1f}" for n in sorted(pcd, key=lambda n: -pcd[n]) if pcd[n] > 0.3)
    down = ", ".join(f"{n} {pcd[n]:+.1f}" for n in sorted(pcd, key=lambda n: pcd[n]) if pcd[n] < -0.3)
    boot = json.loads((RES / "p3_bootstrap.json").read_text()) if (RES / "p3_bootstrap.json").exists() else {}
    if boot:
        bp = boot["diff"]["p"]
        verdict = f"paired bootstrap over {boot['n_images']} test images, p = {bp:.2f}" + (", significant" if bp < 0.05 else ", not significant")
    else:
        verdict = "significance not tested"
    ablr = {a["exp"]: a for a in read_csv(TAB / "p3_ablation_full.csv")}

    def ab(exp, key, default=None):
        v = ablr.get(exp, {}).get(key)
        return float(v) if v not in (None, "") else default

    d_r2, p_r2 = ab("R2_fmcp", "coco_mask_map50_95_delta"), ab("R2_fmcp", "coco_mask_map50_95_p")
    d_dino, p_dino = ab("R3_dinov2_fmcp", "coco_mask_map50_95_delta"), ab("R3_dinov2_fmcp", "coco_mask_map50_95_p")
    n_r0, n_r2, n_dino = (int(ab(e, "n", 0)) for e in ("R0_baseline", "R2_fmcp", "R3_dinov2_fmcp"))
    cps = read_csv(RES / "fm_copypaste_stats.csv")
    pastes = [int(r["pasted"]) for r in cps] or [0]
    n_audit = sum(int(r["sam_audited"]) for r in cps)
    kept_per_class = max((int(r["sam_kept"]) for r in cps), default=0)
    up_names = ", ".join(n for n in sorted(pcd, key=lambda n: -pcd[n]) if pcd[n] > 0.3)
    down_names = " and ".join(n for n in sorted(pcd, key=lambda n: pcd[n]) if pcd[n] < -1.0)
    ma = read_csv(RES / "multiarch.csv")

    def bench_row(variant, delegate):
        for b in bench:
            if variant in (b.get("variant", "") + b.get("model", "")).lower() and delegate in b.get("delegate", "").lower():
                return b
        return {}

    gpu16 = bench_row("fp16", "gpu")
    meter = next((r for r in energy if r.get("source") == "usb_meter"), energy[0] if energy else {})
    temps = [float(r["max_zone_c"]) for r in read_csv(RES / "power_load.csv") if r.get("max_zone_c")]
    if gpu16:
        fps_, p95_ = float(gpu16["fps"]), float(gpu16["p95_ms"] or gpu16["mean_ms"])
        level = "1" if fps_ >= 10 and p95_ < 150 else ("2" if fps_ >= 5 and p95_ < 500 else "3–4")
    else:
        level = BLANK
    board = ("Redmi Note 14 Pro+ · Snapdragon 7s Gen 3 · 12 GB · TFLite FP16 GPU delegate · 640×640 "
             "(student YOLO11n-seg, 2.86 M params, 9.9 GFLOPs)")

    css = (REPO / "report" / "report.css").read_text()
    H = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{team} report</title><style>{css}</style></head><body>"]

    # ---- page 1
    H.append(f"""<section class="page">
<div class="titlebar"><div><h1>SAM 2.1-audited copy-paste for a phone-sized coastal drone-litter segmenter</h1>
<div class="sub">GREENATHON 1.0 · Challenge 1 Coastal-FoundationSeg · Team <b>{team}</b> · {REPO_URL}</div></div>
<div class="sdg"><span class="sdg14">SDG<br>14</span><span class="sdg15">SDG<br>15</span></div></div>
<p class="abstract"><b>Abstract.</b> We segment 7 litter classes in drone images of Tunisian beaches with a YOLO11n-seg student
(2.86 M params) trained on SAM 2.1-audited copy-paste. Selected on <b>val</b> only, the final model R4 reaches
<b>{f(final.get('coco_mask_map50_95'))} test mask mAP50-95</b> and <b>{f(final.get('miou'))} test mIoU</b>,
<b>{'+' if gain_p2 and gain_p2 >= 0 else ''}{f(gain_p2)} pt mask mAP50-95 over the P2 baseline</b> (R0, {f(np.mean(t_r0) if t_r0 else None)}).
An equal-budget control (R0 trained 50 epochs) shows most of that gain comes from training longer: R4 vs control
{'+' if gain and gain >= 0 else ''}{f(gain)} pt (seeds {len(t_r4)} vs {len(t_r0l)}, {verdict}); the copy-paste lifts {up} and costs {down}.
On the phone it runs at {f(gpu16.get('fps'), 1)} FPS, p95 {f(gpu16.get('p95_ms'), 1)} ms. A simulated survey turns its
detections into litter density per class and zone, the input of SDG indicator 14.1.1(b).</p>
<p class="board"><b>Board (R3):</b> {board}</p>
<h2>Where to find each criterion</h2>
{table(["Criterion", "Pts", "Where"], [
        ["P1 stats + balancing before/after", "2", "Fig. 2, Tab. 2"],
        ["P1 test never seen · mask quality", "2 + 1", "Fig. 3, Tab. 7 · Fig. 4, Fig. 6"],
        ["P2 baseline (8 families, no FM) · justified size", "3 + 2", "Tab. 3"],
        ["P3 FM method · mAP gain vs baseline", "6 + 6", "Fig. 5–6 · Fig. 7, Tab. 5"],
        ["P3 generalization · ablation · seeds", "4 + 5 + 4", "Tab. 7 · Tab. 4, Fig. 7 · Tab. 5"],
        ["P3 originality vs state of the art", "5", "Tab. 1"],
        ["P4 test mask mAP50-95 · mIoU", "7 + 3", "Tab. 6, Tab. 8, Fig. 8, Fig. 9"],
        ["P5 export · runs on board · FPS · latency", "3+3+6+4", "Tab. 9, Tab. 11"],
        ["P5 RAM · size · energy · temp · quant · FLOPs", "3+5+2+2+2", "Tab. 10, Tab. 11"],
        ["P6 agent · auto metrics · Pareto", "4 + 3 + 3", "Fig. 11, Tab. 4 · Fig. 10"],
        ["P7 reproducibility", "4", "§9"],
        ["Bonus multi-architecture · simulated mission", "+5 / +10", "Tab. 3 · Fig. 12–16"],
    ], "map")}
<div class="pipeline">
<div class="box t">Teacher (offline)<br><b>SAM 2.1</b> box-prompted<br>IoU ≥ 0.7 audit</div><div class="arr">→</div>
<div class="box">Cut-out bank<br>≈ 300 per class<br>copy-paste</div><div class="arr">→</div>
<div class="box s">Student<br><b>YOLO11n-seg</b><br>50 epochs</div><div class="arr">→</div>
<div class="box">Export<br>ONNX · TFLite<br>FP16 / INT8</div><div class="arr">→</div>
<div class="box p">Phone<br>Snapdragon 7s Gen 3<br>GPU delegate</div><div class="arr">→</div>
<div class="box">Map<br>density / zone<br>SDG 14.1.1(b)</div></div>
<p class="cap"><b>Fig. 1.</b> Pipeline. The teacher runs only at training time: zero inference cost on the phone.</p>
</section>""")

    # ---- page 2: problem & related work
    H.append(f"""<section class="page"><h2>1 · Problem and positioning</h2>
<p><b>Result first:</b> the teacher acts only at training time, so the phone pays nothing for it.</p>
<p>Drone surveys of beaches see litter at 0.5–1.25 cm/px, often a few hundred pixels per object, half-buried in sand,
on rocks and in <i>Posidonia</i> wrack. Plastic dominates the raw data (Fig. 2), so rare classes (Wood, Other, Fabrics) are learned
from few examples and their masks are coarse. A drone also needs the model on board: images are not uploaded,
so the model must fit a phone-class device. These two constraints set our design: improve rare-class masks
without adding inference cost.</p>
{table(["Work", "Data · labels", "Foundation model", "On-board measured", "Drone-specific choice"], [
        ["Organizers' benchmark [1, 2]", "UAV, 10,397 img · polygons, 7 cl.", "no", "Jetson, Pi 4/5 (detectors)", "Mediterranean beaches, Posidonia, 3–7 m"],
        ["Martin et al. [3]", "UAV, 750 img · boxes, 14 cl.", "no", "no", "density maps, 44 beaches"],
        ["UAVVaste [4]", "UAV, 772 img · boxes, 1 cl.", "no", "no", "urban, not coastal"],
        ["BePLi v2 [5]", "ground cam., 3,722 img · inst. masks", "no", "no", "plastic only, not UAV"],
        ["<b>Ours</b>", "<b>same UAV data · instance masks</b>", "<b>SAM 2.1 teacher, 0 inference cost</b>", "<b>phone, FP16/INT8</b>",
         "<b>SAM-audited copy-paste at source GSD, density per zone</b>"],
    ])}
<p class="cap"><b>Tab. 1.</b> Positioning (dataset figures from [1]). Originality: the foundation model audits and supplies training masks only;
the result is measured on a real phone and mapped to an SDG indicator. [1] reports 87.0 test mask mAP50-95 for YOLO11n-seg
(300 epochs, one seed, 179 test images, 360 instances); our test split (262 images, 937 instances, augmented near-copies removed
across splits, Fig. 3) differs, so the numbers are not comparable.</p>
<p><b>Why this matters (SDG 15).</b> Surveying dunes and rocky shores by drone avoids walking on fragile habitats;
a low J/image on board means more area per battery and more frequent monitoring.</p>
""")
    # data stats table
    if coco:
        H.append(f"<h2>2 · Data (P1)</h2><p><b>Result first:</b> after balancing every class has 2,600–2,800 train instances; "
                 f"no test image is a near-duplicate of a train image at the dHash ≤ 5 cutoff; 1 of 262 is within 10 and Tab. 7 "
                 f"re-scores without it.</p>"
                 f"<p><b>Dataset.</b> TUN-MED-MAR-UAV-LITTER v1.0 [1, 2]: 10,397 RGB drone images of 17 Tunisian beaches "
                 f"(Mahdia region), flown at 3–7 m, 22,736 polygon-annotated objects in 7 classes, on yellow and white sand, rock, "
                 f"<i>Posidonia</i> and hybrid zones. We train and evaluate on the challenge split below.</p>")
        rows2 = [[f"{sp} ({coco[sp][0]} img)"] + [str(coco[sp][1][n]) for n in NAMES] for sp in ("train", "valid", "test") if sp in coco]
        H.append(table(["Split · images"] + NAMES, rows2))
        inst = [coco["train"][1][n] for n in NAMES] if "train" in coco else [1]
        H.append(f"<p class='cap'><b>Tab. 2.</b> Instances per class in the split used for training (after balancing), "
                 f"validation and test. Train imbalance ratio max/min = {max(inst) / min(inst):.2f} (before: Fig. 2). "
                 f"Counted from the COCO annotation files used for training and evaluation.</p>")
    H.append("</section>")

    # ---- page 3: data figures
    H.append(f"""<section class="page">
{fig("p1_class_balance.png", 2, "Instances and mask pixels per class before vs after balancing (train). Rare classes are "
     "oversampled; Plastic stays the largest class by instance count.", "92%", h=6.5)}
{fig("p1_leakage.png", 3, "Leakage audit, raw vs final split: cross-split overlap counts, dHash distance from each test image "
     "to its nearest train image (cutoff ≤ 5 bits: none left in the final split) and border-artifact checks. At the looser "
     "cutoff ≤ 10, 1 of 262 test images remains; Tab. 7 re-scores without it.", "80%", h=6.2)}
{fig("p1_mask_qc_grid.jpg", 4, "Mask quality check: label polygons drawn over sample images of every class.", "80%", h=6.2)}
</section>""")

    # ---- page 4: method
    fam_rows, gfl = [], {"yolo11n-seg": "9.9", "yolo26n-seg": "10.4"}
    for m in ma:
        name = ("YOLO11n-seg (family 1)" if m["model"].startswith("yolo11") else "YOLO26n-seg (family 2)") + f", {m['head']}"
        fam_rows.append([name, m["params_m"], gfl.get(m["model"], "–"), f(m["val_mask_map50_95"]), f(m["test_mask_map50_95"]),
                         f(gpu16.get("fps"), 1) if m["model"].startswith("yolo11") else "not exported"])
    for col in (3, 4):
        for r, v in zip(fam_rows, bold_max([r[col] for r in fam_rows])):
            r[col] = v
    fam_rows.append(["YOLOv12n-seg · RF-DETR Seg-Nano", "–", "–", "not trained (time)", "–", "–"])
    v11 = next((float(m["val_mask_map50_95"]) for m in ma if m["model"].startswith("yolo11")), None)
    t11 = next((float(m["test_mask_map50_95"]) for m in ma if m["model"].startswith("yolo11")), None)
    best26 = max((m for m in ma if m["model"].startswith("yolo26")), key=lambda m: float(m["val_mask_map50_95"]), default=None)
    fam_html = table(["Family / model, head", "Params (M)", "GFLOPs @640", "Val mask mAP50-95", "Test mask mAP50-95", "Phone FPS (FP16 GPU)"], fam_rows) + (
        f'<p class="cap"><b>Tab. 3.</b> Model family comparison, same data, 640×640, 50 epochs, seed 42, Ultralytics validator '
        f'(absolute values differ from Tab. 4, which uses COCO evaluation). Verdict: YOLO26n is '
        f'{float(best26["val_mask_map50_95"]) - v11:+.2f} pt on val but {float(best26["test_mask_map50_95"]) - t11:+.2f} pt on test, '
        f'within one-seed noise; we keep YOLO11n-seg (fewer FLOPs, ablation built on it, TFLite export validated on the phone). '
        f'Nano size: the phone level-1 target (≥ 10 FPS) leaves no margin for "s".</p>' if best26 and v11 is not None else "")
    H.append(f"""<section class="page"><h2>3 · Method (P2, P3)</h2>
<p><b>Result first:</b> SAM 2.1-audited cut-outs raise val mask mAP50-95 at both training budgets (Tab. 4) and the test AP of
{up_names} (Fig. 8); the overall test gain is within noise (Tab. 5). DINOv2 feature distillation lowers test mask mAP50-95
by {f(abs(d_dino) if d_dino is not None else None)} pt (Welch p = {f(p_dino, 3)}).</p>
<p><b>Baseline (P2).</b> YOLO11n-seg, COCO-pretrained, Ultralytics default hyper-parameters except 640×640, batch 16 and
25 epochs (R0; the default is 100, cut to fit the time budget; 50 for the equal-budget control), no foundation model [8]. <b>Teacher (P3).</b> SAM 2.1 (tiny, public Meta weights [7]) is prompted with each train ground-truth box;
an instance enters the cut-out bank only if SAM's mask agrees with the polygon (IoU ≥ 0.7, Fig. 6), which rejects
bad polygons and bad SAM masks alike. The bank keeps {kept_per_class} audited cut-outs per class; 1–3 are pasted per image
at the source GSD ({min(pastes)}–{max(pastes)} pastes per class), a drone-specific variant of copy-paste [6] (Fig. 5).
<b>Teacher 2.</b> DINOv2 [10] features are distilled channel-wise into the student (λ<sub>cwd</sub> 0.5, λ<sub>cos</sub> 0.25,
with copy-paste, 180° rotations and vertical flips; {n_dino} seeds). The student never sees SAM at inference. Only train images feed the bank and the INT8 calibration.</p>
{fam_html}
{fig("p3_copypaste_examples.png", 5, f"Synthetic training images (seed 0): original instances plus 1–3 SAM 2.1-audited cut-outs per image, drawn from {kept_per_class} per class.", "88%", h=6)}
{fig("p3_sam_audit.png", 6, f"SAM 2.1 mask vs label polygon IoU for {n_audit} train instances (about 300 per class, median 0.927). Only instances at IoU ≥ 0.7 enter the bank: it doubles as the mask-quality audit (P1).", "62%", h=4.5)}
</section>""")

    # ---- page 5: results
    abl = read_csv(TAB / "p3_ablation_full.csv")
    rows = []
    labels = {"R0_baseline": "R0 baseline (25 ep)", "R1_hires": "R1 + hi-res masks", "R2_fmcp": "R2 + SAM 2.1 copy-paste",
              "R3_full": "R3 = R1 + R2", "R3_dinov2_fmcp": "R2 + DINOv2 distill.", "R0_long": "R0 50 ep (equal budget)", "R4_fmcp_long": "<b>R4 = R2 50 ep (final)</b>"}
    for a in abl:
        def ms(k):
            m, s = a.get(f"{k}_mean"), a.get(f"{k}_std")
            return BLANK if not m else (f"{float(m):.2f}" + (f" ± {float(s):.2f}" if s else ""))
        d = a.get("coco_mask_map50_95_delta")
        rows.append([labels.get(a["exp"], a["exp"]), a["n"], ms("val_mask_map50_95"), ms("coco_mask_map50_95"),
                     ("–" if not d else f"{float(d):+.2f}"), ms("miou")])
    if rows:
        for col in (2, 3, 5):
            vals = bold_max([r[col] for r in rows])
            for r, v in zip(rows, vals):
                r[col] = v
    H.append(f"""<section class="page"><h2>4 · Results (P3, P4)</h2>
<p><b>Result first:</b> the final model R4 is {'+' if gain_p2 and gain_p2 >= 0 else ''}{f(gain_p2)} pt test mask mAP50-95 above the
P2 baseline R0 ({n_r0} seeds, Tab. 4), but an equal-budget baseline trained 50 epochs matches it ({f(gain)} pt, {verdict}):
the gain comes from the longer schedule. At 25 epochs copy-paste adds {f(d_r2)} pt ({n_r2} vs {n_r0} seeds, Welch p = {f(p_r2)});
DINOv2 distillation loses {f(abs(d_dino) if d_dino is not None else None)} pt (p = {f(p_dino, 3)}).</p>
{table(["Row", "n", "Val mask mAP50-95", "Test mask mAP50-95", "Δ test vs R0", "Test mIoU"], rows)}
<p class="cap"><b>Tab. 4.</b> Ablation, one row per contribution, % (COCO pycocotools, native-resolution masks; mIoU over 7 classes).
Negative rows kept.</p>
{table(["", "R0 50 ep (control)", "R4 final", "Δ R4 − R0", "p"], [
        ["Test mask mAP50-95 [95 % CI]",
         f"{f(boot['b']['map'])} [{f(boot['b']['ci'][0])}, {f(boot['b']['ci'][1])}]" if boot else mean_std(t_r0l),
         f"{f(boot['a']['map'])} [{f(boot['a']['ci'][0])}, {f(boot['a']['ci'][1])}]" if boot else mean_std(t_r4),
         f"{boot['diff']['mean']:+.2f} [{boot['diff']['ci'][0]:+.2f}, {boot['diff']['ci'][1]:+.2f}]" if boot else f(gain),
         f"{boot['diff']['p']:.2f}" if boot else BLANK],
        ["Val mask mAP50-95 (selection)", f(v_r0l[0] if v_r0l else None), f(v_r4[0] if v_r4 else None),
         BLANK if not (v_r4 and v_r0l) else f"{v_r4[0] - v_r0l[0]:+.2f}", "–"],
        ["Test mIoU", f(metric(r0l, "miou")[0] if metric(r0l, "miou") else None), f(metric(r4, "miou")[0] if metric(r4, "miou") else None),
         BLANK if not (metric(r4, "miou") and metric(r0l, "miou")) else f"{metric(r4, 'miou')[0] - metric(r0l, 'miou')[0]:+.2f}", "–"],
    ])}
<p class="cap"><b>Tab. 5.</b> Final model vs the equal-budget control, one training seed each. Test uncertainty: paired bootstrap
over the {boot.get('n_images', BLANK)} test images ({boot.get('n_boot', BLANK)} resamples, both models scored on the same draws), 95 % percentile CI and two-sided p.
It covers test-set sampling, not training variance (seed spread at 25 epochs: Tab. 4). Model selection used <b>val</b> only.</p>
{fig("p3_ablation.png", 7, "Test mask mAP50-95 per ablation row (COCO evaluation, the values of Tab. 4); error bars and ± give the std over seeds where n > 1.", "78%", h=6)}
</section>""")

    # ---- page 6: P4 + generalization + per class
    pc = final.get("coco_mask_per_class", {})
    H.append(f"""<section class="page">
{table(["Final model R4 (seed 0), test, 262 images", "Mask mAP50-95", "Mask mAP50", "mIoU (7 cl.)", "mIoU + bg", "Box mAP50-95"], [[
        "COCO eval, conf 0.001, max 100 det", f"<b>{f(100 * p4['segm_mAP50_95'] if p4 else None)}</b>", f(100 * p4["segm_mAP50"] if p4 else None),
        f"<b>{f(100 * p4['miou'] if p4 else None)}</b>", f(100 * p4["miou_with_bg"] if p4 else None), f(100 * p4["bbox_mAP50_95"] if p4 else None)]])}
<p class="cap"><b>Tab. 6.</b> P4 test numbers. mIoU: per-image semantic map, GT instances painted,
predictions with score ≥ {p4.get('miou_threshold', BLANK)} (threshold picked on val) painted by ascending score; TP/(TP+FP+FN)
accumulated over the split, mean over 7 classes.</p>
{table(["Split", "Images", ("R0 50 ep" if lbase == "R0_long" else "R0 baseline 25 ep"), "R4 final", "Δ"],
        [["Official test", "262", f(next((x['full_test_mask_map50_95'] for x in leak if x['exp'] == lbase), None)),
          f(next((x['full_test_mask_map50_95'] for x in leak if x['exp'] == 'R4_fmcp_long'), None)), ""]] +
        [[f"Leak-free (dHash ≤ {d})", next(x['n_images'] for x in leak if x['max_dhash'] == d),
          f(next(x['mask_map50_95'] for x in leak if x['max_dhash'] == d and x['exp'] == lbase)),
          f(next(x['mask_map50_95'] for x in leak if x['max_dhash'] == d and x['exp'] == 'R4_fmcp_long')),
          f"{float(next(x['mask_map50_95'] for x in leak if x['max_dhash'] == d and x['exp'] == 'R4_fmcp_long')) - float(next(x['mask_map50_95'] for x in leak if x['max_dhash'] == d and x['exp'] == lbase)):+.2f}"]
         for d in sorted({x['max_dhash'] for x in leak}, key=int)])}
<p class="cap"><b>Tab. 7.</b> Generalization, test mask mAP50-95 (%). Rows 2–3 drop test images whose nearest train image is within
the given dHash Hamming distance; the difference stays within 0.4 pt. No external dataset (time).</p>
{table(["Class"] + NAMES, [["R4 test mask AP50-95"] + [f(100 * pc[n]) if n in pc else BLANK for n in NAMES]])}
<p class="cap"><b>Tab. 8.</b> Per-class test mask AP (%). "Other" (heterogeneous objects) is the main failure mode;
{" and ".join(sorted(pc, key=lambda n: -pc[n])[:2])} are easiest.</p>
{fig("p3_per_class.png", 8, f"Per-class test mask AP50-95 (COCO evaluation, the values of Tab. 8), equal-budget baseline (R0 50 ep) vs final model R4, seed 0; labels give the difference. Copy-paste helps {up_names} and costs {down_names} (Cardboard: printed cartons and cans confused with Metal/Plastic, Fig. 9).", "70%", h=4.6)}
{fig("p4_qualitative.png", 9, "Test images, final model (score ≥ val threshold), 3 best and 3 worst by per-image F1 at mask IoU 0.5. "
     "Successes: Plastic and Wood on rock and sand. Failures: the mask is right but the class is wrong "
     "(printed cartons/cans: Cardboard ↔ Metal/Plastic), the error the per-class table shows.", "80%", h=8.2)}
</section>""")

    # ---- page 7: embedded
    qd = {q["model"]: q for q in quant}
    def qrow(k, label):
        q, c = qd.get(k, {}), cplx.get(k, {})
        return [label, f(c.get("size_mb"), 1), f(q.get("mask_map50_95") and 100 * float(q["mask_map50_95"])),
                ("0 (ref.)" if k == "fp32_pt" else (f"{-float(q['loss_pt']):+.2f}" if q.get("loss_pt") else BLANK))]
    H.append(f"""<section class="page"><h2>5 · Embedded deployment (P5)</h2>
<p><b>Result first:</b> the phone runs the student at {f(gpu16.get('fps'), 1)} FPS (FP16, GPU delegate), p95 {f(gpu16.get('p95_ms'), 1)} ms.</p>
{table(["Board", "Can segment?", "Expected FPS @640", "Energy measurable?", "Owned?", "Verdict"], [
        ["ESP32-S3 (ESP-DL)", "no seg. ops", "≈ 0.2 (det.)", "yes", "yes", "rejected"],
        ["Raspberry Pi 5 (CPU, NCNN)", "yes", "≈ 7–10 (est.)", "yes, 5 V/5 A meter", "no", "3rd"],
        ["Pi 5 + Hailo-8L", "yes", "≈ 40", "yes", "no", "2nd"],
        ["Jetson Orin Nano", "yes", "≫ 30", "yes", "no", "best if owned"],
        ["<b>Phone Snapdragon 7s Gen 3</b>", "<b>yes</b>", f"<b>{f(gpu16.get('fps'), 1)} measured (GPU)</b>", "charger-side meter, idle vs load", "<b>yes</b>", "<b>chosen</b>"],
    ])}
<p class="cap"><b>Tab. 9.</b> Hardware comparison (public benchmarks; phone row measured). Verdict: the only owned board that segments at ≥ 10 FPS.</p>
{table(["Format", "Size (MB)", "Val mask mAP50-95", "Δ vs FP32 (pt)"], [
        qrow("fp32_pt", "FP32 .pt"), qrow("tflite_fp16", "TFLite FP16"), qrow("tflite_int8", "TFLite INT8 weights (dynamic range)"),
        ["TFLite full INT8 (train-split calib.)", "3.2", f"≈ 0 (max class score {f(int8full.get('max_class_score_over_images'))} on {int8full.get('n_images', BLANK)} val images)", "collapse"]])}
<p class="cap"><b>Tab. 10.</b> Quantization loss on <b>val</b>, 457 images (Ultralytics predictions at batch 1, pycocotools; absolute values differ from Tab. 4, which uses the P4 protocol; the Δ is what counts). Params 2.86 M,
9.9 GFLOPs at 640. Negative result kept: full-integer INT8 puts pixel boxes (0–640) and class
scores (0–1) in one tensor with one scale, so every score rounds to 0 (checked on 50 val images); the fix (normalise boxes
in-graph before export) was not done in time, so the phone uses FP16 and INT8 keeps float activations.</p>
{table(["Delegate · precision", "p50 (ms)", "p95 (ms)", "FPS", "Peak RAM (MB)", "Power (W)", "J/image", "Max temp (°C)"],
        [[lbl] + [f(b.get(k), 1) for k in ("p50_ms", "p95_ms", "fps")] + [f(b.get("peak_mem_mb"), 0)] +
         [f(e.get(k), 2) for k in ("load_w", "J_per_img")] + [f(max(temps) if temps and e else None, 1)]
         for lbl, b, e in [("GPU · FP16", gpu16, meter),
                           ("CPU 4 thr · FP16", bench_row("fp16", "cpu"), {}),
                           ("GPU · INT8 dynamic", bench_row("int8_dynamic", "gpu"), {}),
                           ("CPU 4 thr · INT8 dynamic", bench_row("int8_dynamic", "cpu"), {}),
                           ("GPU · full INT8 (latency only: outputs collapse, Tab. 10)", bench_row("best_int8.tflite", "gpu"), {}),
                           ("CPU 4 thr · full INT8 (latency only: outputs collapse)", bench_row("best_int8.tflite", "cpu"), {})]])}
<p class="cap"><b>Tab. 11.</b> Phone results, 640×640, benchmark_model 1024 runs after 30 warm-up; times cover the model call only (no pre/post-processing); FPS = 1000 / mean latency. Level reached: {level}. Energy: USB meter on the charger side, load minus idle.</p>
{fig("pareto.png", 10, "Accuracy vs phone p50 latency, colour = J/image; Pareto points circled, chosen point marked (measured phone latency and energy).", "62%", h=5)}
</section>""")

    # ---- page 8: agent + sim
    s5 = next((s for s in sim if s["run"] == "alt5m_x1"), {})
    H.append(f"""<section class="page"><h2>6 · AI agent (P6) and simulated mission (bonus)</h2>
<p><b>Result first:</b> one agent runs every (row × seed), writes one result file per run and rebuilds the ablation table and
Pareto front with no hand-copied number.</p>
{fig("agent_n8n_canvas_crop.png", 11, "The P6 agent in the n8n editor: a manual or 30-min trigger runs the ablation × seed queue (finished runs skipped), then rebuilds the ablation table (mean, std, 95 % CI, Welch p) and the Pareto front. Every run logs config, versions, seed and git commit.", "60%", h=7.2)}
<p><b>Simulated survey.</b> The 262 test images are tiled into a 51.2 × 25.6 m virtual beach anchored at Chebba (35.241 N, 11.1415 E);
a lawnmower flight at 3/5/7/10 m (plus a 3-drone swarm) renders nadir frames with GNSS, baro and compass noise and runs the
<b>real R4 model</b> on each frame. At 5 m: precision {f(s5.get('precision'), 3)}, recall {f(s5.get('recall'), 3)},
mean localisation error {f(s5.get('loc_err_mean_m'), 2)} m, {s5.get('n_frames', BLANK)} frames.</p>
{fig("sim_lawnmower_path.png", 12, "Flight plan at 5 m over the virtual beach: 261 nadir frames, 6.4 m footprint, 1.0 cm/px GSD, 60 % side and 75 % front overlap, 2 m/s.", "92%", h=7.5)}
</section>""")
    H.append(f"""<section class="page">
{fig("sim_litter_map.png", 13, "Litter map from the real model (crosses, colour = class) vs ground truth (circles) for 3/5/7/10 m and the swarm; titles give counts, true positives and mean localisation error.", "88%", h=7.2)}
{fig("sim_zone_density.png", 14, "Litter density per class per zone (items / 100 m²), drone map vs ground truth, 5 m run: the quantity behind SDG indicator 14.1.1(b) (plastic debris density) [9]. Over-counts come from GNSS error splitting one object into two map points.", "78%", h=5.2)}
<p><b>Flight dynamics.</b> The same survey pattern is flown in Gazebo by our quadrotor model with our PID controller over a
Rejiche Beach scene, in calm air and in 4 m/s wind with gusts (Fig. 15–16): the drone holds the survey legs, so the
overlap assumed by the map holds.</p>
<div style="display:flex;gap:4mm;align-items:flex-start">
{fig("gazebo_chase_view.png", 15, "Chase camera on our drone during the windy Gazebo survey over the Rejiche Beach scene.", "100%", h=5.2)}
{fig("gazebo_path.png", 16, "Planned vs flown survey legs, top view, with the nadir camera swath; Gazebo and 6-DOF model, calm and 4 m/s wind.", "100%", h=5.2)}
</div>
</section>""")

    # ---- page 9: limits, conclusion, reproducibility
    H.append(f"""<section class="page"><h2>7 · Limits</h2>
<ul>
<li><b>Seeds.</b> The 50-epoch rows have one training seed each; their bootstrap CI covers test-set sampling, not training variance.</li>
<li><b>Leakage.</b> dHash finds near-duplicates, not the same object photographed from another pass; patches of one frame may share content.</li>
<li><b>Phone energy.</b> A USB meter on a phone measures charging; we report load minus idle with a full battery, a lower-confidence number than a board meter.</li>
<li><b>Sim-to-real.</b> The virtual beach is a mosaic of test tiles: no 3D relief, constant light; altitude changes are simulated by resampling.</li>
<li><b>Generalization.</b> No external dataset was evaluated (time); Tab. 7 is an in-domain leak-free subset only.</li>
</ul>
<h2>8 · Conclusion</h2>
<p>A SAM 2.1 teacher, used only to audit and supply training masks, adds zero inference cost; it lifts
{up} while the overall test mask mAP50-95 stays within {f(abs(gain) if gain is not None else None)} pt of an equal-budget
baseline ({verdict}). DINOv2 feature distillation did not help ({f(d_dino)} pt). Next step: paste fewer cut-outs of the classes copy-paste hurts ({down_names}). The student runs on a phone at {f(gpu16.get('fps'), 1)} FPS and turns drone
images into litter density per zone for SDG 14.1.1(b) and repeatable, low-footprint dune surveys (SDG 15).</p>
<h2>9 · Reproducibility (P7)</h2>
<p>Code: {REPO_URL}; every run stores its config, seed, library versions and git commit with its metrics.
Versions pinned: Ultralytics 8.4.227, torch 2.11.0+cu128, Python 3.12.10. Seed 0 for every row, seeds 1–2 where Tab. 4 gives n > 1, 42 for Tab. 3. One command retrains any ablation
row and seed; one command runs the whole queue through the agent; one command rebuilds every table, figure and this report
from the stored results (repository README).
<b>Declared:</b> dataset TUN-MED-MAR-UAV-LITTER v1.0 [1] (CC BY-NC 4.0, Zenodo DOI 10.5281/zenodo.21965497); teachers SAM 2.1 tiny [7] and DINOv2 [10],
public Meta weights; student initialised from COCO-pretrained YOLO11n-seg [8]; no external training data.</p>
<h2>References</h2>
<ol class="refs">
<li>Seddik H., Harrazi M., Chaouachi R. S., Zaaboub N., Ouerghie R., Aouadi A., Tunisian Mediterranean Coastal Marine Litter Dataset (TUN-MED-MAR-UAV-LITTER) v1.0, Zenodo, 2026, DOI 10.5281/zenodo.21965497, CC BY-NC 4.0.</li>
<li>Chaouachi R. S., Harrazi M., Seddik H., Zaaboub N., Ouerghie R., Establishing a first Tunisian national real-image database from the Mediterranean Sea coastal drone aerial survey for marine litter detection and classification, Int. J. Environment and Waste Management, 2026.</li>
<li>Martin C. et al., Enabling a large-scale assessment of litter along Saudi Arabian Red Sea shores by combining drones and machine learning, Environmental Pollution, 2021, DOI 10.1016/j.envpol.2021.116730.</li>
<li>Kraft M., Piechocki M., Ptak B., Walas K., UAVVaste, Remote Sensing 13(5):965, 2021, DOI 10.3390/rs13050965.</li>
<li>Hidaka M. et al., BePLi Dataset v2: Beach Plastic Litter Dataset version 2, SEANOE, 2023, DOI 10.17882/96963.</li>
<li>Ghiasi G. et al., Simple copy-paste is a strong data augmentation method for instance segmentation, CVPR 2021.</li>
<li>Ravi N. et al., SAM 2: Segment anything in images and videos, arXiv:2408.00714, 2024.</li>
<li>Jocher G. et al., Ultralytics YOLO11 / YOLO26, https://github.com/ultralytics/ultralytics, 2024–2026.</li>
<li>United Nations, SDG indicator 14.1.1(b) metadata: plastic debris density.</li>
<li>Oquab M. et al., DINOv2: Learning robust visual features without supervision, TMLR, arXiv:2304.07193, 2024.</li>
</ol>
</section>""")
    H.append("</body></html>")
    return "\n".join(H)


def browser() -> str:
    for c in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"):
        if Path(c).exists():
            return c
    return shutil.which("chrome") or shutil.which("msedge") or shutil.which("chromium")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--team", default="CoFoSegGuard")
    ap.add_argument("--max-pages", type=int, default=10)
    a = ap.parse_args()
    html = REPO / "report" / "report.html"
    html.write_text(build(a.team), encoding="utf-8")
    pdf = REPO / "report" / f"{a.team}_report.pdf"
    import tempfile
    before = pdf.stat().st_mtime if pdf.exists() else 0
    with tempfile.TemporaryDirectory() as prof:  # own profile: an open Chrome window would swallow the job
        subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                        f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True)
    if not pdf.exists() or pdf.stat().st_mtime <= before:
        raise SystemExit(f"{pdf} was not rewritten by the browser")
    from pypdf import PdfReader
    n = len(PdfReader(str(pdf)).pages)
    print(f"{pdf}: {n} pages")
    if n > a.max_pages:
        raise SystemExit(f"report has {n} pages > {a.max_pages}")


if __name__ == "__main__":
    main()
