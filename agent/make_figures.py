"""Report figures for the P6 agent → figures/agent_*.png + figures/agent_CAPTIONS.md.

    python agent/make_figures.py          # real data: results/, tables/p3_ablation.csv, agent/logs/
    python agent/make_figures.py --demo   # fixture data pushed through the real agent.py (fake training command)

Real mode draws only the figures whose inputs exist. The workflow figure is drawn from
agent/n8n_workflow.json (a rendering, not an n8n screenshot).
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import pareto  # noqa: E402

AGENT = Path(__file__).resolve().parent
REPO = AGENT.parent
FAKE_RUN = AGENT / "tests" / "fake_run.py"


# ---------- renderers ----------
def render_workflow(workflow_json, out_png):
    wf = json.loads(Path(workflow_json).read_text(encoding="utf-8"))
    nodes = {n["name"]: n for n in wf["nodes"] if not n["type"].endswith("stickyNote")}
    sticky = [n for n in wf["nodes"] if n["type"].endswith("stickyNote")]
    w, h = 230, 120  # node box size in n8n canvas units
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=150)
    for name, n in nodes.items():
        x, y = n["position"]
        kind = n["type"].split(".")[-1]
        trigger = kind.endswith("Trigger")
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=4,rounding_size=18",
                                    fc="#e8f1ff" if trigger else "#fff4e0",
                                    ec="#3b6fd8" if trigger else "#d9822b", lw=1.5))
        ax.text(x + w / 2, y + 30, name, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x + w / 2, y + 55, kind, ha="center", va="center", fontsize=7, color="#555")
        cmd = n["parameters"].get("command", "")
        if cmd:
            cmd = cmd.split("&&")[-1].strip().replace(".venv\\Scripts\\python ", "python ")
            ax.text(x + w / 2, y + 88, "\n".join(textwrap.wrap(cmd, 34)), ha="center", va="center",
                    fontsize=6.5, family="monospace")
    for src, outs in wf["connections"].items():
        sx, sy = nodes[src]["position"]
        for branch in outs["main"]:
            for link in branch:
                tx, ty = nodes[link["node"]]["position"]
                ax.add_patch(FancyArrowPatch((sx + w + 6, sy + h / 2), (tx - 6, ty + h / 2),
                                             arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#333"))
    for s in sticky:
        x, y = s["position"]
        text = s["parameters"]["content"].replace("## ", "")
        ax.text(x, y, "\n".join(textwrap.fill(line, 120) for line in text.splitlines()),
                fontsize=7.5, va="top", family="monospace",
                bbox=dict(boxstyle="round,pad=0.6", fc="#fffbe6", ec="#d4b106"))
    xs = [n["position"][0] for n in wf["nodes"]]
    ys = [n["position"][1] for n in wf["nodes"]]
    ax.set_xlim(min(xs) - 40, max(xs) + w + 40)
    ax.set_ylim(max(ys) + h + 40, min(ys) - 40)  # n8n canvas: y grows downwards
    ax.axis("off")
    ax.set_title("n8n workflow (rendered from agent/n8n_workflow.json, not an n8n screenshot)", fontsize=10)
    return _save(fig, out_png)


def _fmt(value):
    if value in ("", None):
        return "—"
    try:
        f = float(value)
    except ValueError:
        return value
    return f"{f:.4g}" if abs(f) < 1e5 else f"{f:.3e}"


def render_table(csv_path, out_png, title):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = [h.replace("_vs_", "\nvs ").replace("_", " ") for h in rows[0]]  # keep columns narrow
    body = [[_fmt(v) for v in r] for r in rows[1:]]
    fig, ax = plt.subplots(figsize=(max(6, 1.15 * len(header)), 0.9 + 0.38 * (len(body) + 1)), dpi=150)
    ax.axis("off")
    table = ax.table(cellText=body or [["—"] * len(header)], colLabels=header, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.4)
    for (r, _), cell in table.get_celld().items():
        if r == 0:
            cell.set_height(cell.get_height() * 1.8)
            cell.set_facecolor("#dfe8f5")
            cell.set_text_props(weight="bold")
    ax.set_title(title, fontsize=10)
    return _save(fig, out_png)


def render_console(text, out_png, title):
    lines = text.rstrip().splitlines() or [""]
    fig = plt.figure(figsize=(11, 0.6 + 0.2 * len(lines)), dpi=150)
    fig.patch.set_facecolor("#1e1e1e")
    fig.text(0.01, 0.98, f"$ {title}\n" + "\n".join(lines), va="top", ha="left",
             family="monospace", fontsize=8, color="#d4d4d4")
    return _save(fig, out_png, facecolor=fig.get_facecolor())


def console_from_jsonl(log_path):
    lines = []
    for raw in Path(log_path).read_text(encoding="utf-8").splitlines():
        if raw.strip():
            r = json.loads(raw)
            lines.append(f"[agent] {r['exp']} seed {r['seed']}: {r['status']} "
                         f"(exit {r.get('exit_code')}, {r.get('seconds')} s)")
    return "\n".join(lines)


def _save(fig, out_png, **kw):
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", **kw)
    plt.close(fig)
    return out_png


# ---------- figure sets ----------
WORKFLOW_CAPTION = ("P6 agent workflow: manual or 30-min trigger → run the ablation × seed queue "
                    "(agent.py) → rebuild the ablation table → rebuild the Pareto front. "
                    "Rendered from agent/n8n_workflow.json, not an n8n screenshot.")


def demo(figs):
    """Fixture runs through the real agent.py with a fake training command and fixture phone CSVs."""
    made = []
    cmd_line = "python agent/make_figures.py --demo"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        res = tmp / "results"
        res.mkdir()
        (tmp / "queue.yaml").write_text(
            "rows:\n  - exp: R0_baseline\n    seeds: [0, 1, 2]\n  - exp: R1_nadir\n    seeds: [0, 1, 2]\n")
        (res / "bench_phone.csv").write_text(
            "exp,variant,p50_ms,p95_ms,fps\nR0_baseline,fp16,90,110,11.1\nR0_baseline,int8,55,68,18.2\n"
            "R1_nadir,fp16,92,112,10.9\nR1_nadir,int8,56,69,17.9\n")
        (res / "energy_phone.csv").write_text(
            "exp,variant,J_per_img,fps_per_W\nR0_baseline,fp16,0.40,2.5\nR0_baseline,int8,0.26,3.8\n"
            "R1_nadir,fp16,0.41,2.4\nR1_nadir,int8,0.27,3.7\n")
        abl = tmp / "p3_ablation.csv"
        run_cmd = f'"{{python}}" "{FAKE_RUN.as_posix()}" --exp {{exp}} --seed {{seed}} --out "{res.as_posix()}"'
        proc = subprocess.run(
            [sys.executable, str(AGENT / "agent.py"), "--queue", str(tmp / "queue.yaml"), "--results", str(res),
             "--cmd", run_cmd, "--log", str(tmp / "logs" / "agent_log.jsonl"), "--ablation-out", str(abl),
             "--pareto-csv", str(tmp / "pareto.csv"), "--pareto-png", str(figs / "agent_pareto.png")],
            capture_output=True, text=True, cwd=REPO, check=True)
        console = proc.stdout
        for p in (str(tmp), tmp.as_posix()):
            console = console.replace(p, "<demo>")
        console = console.replace(str(REPO) + "\\", "").replace(REPO.as_posix() + "/", "")

        made.append({"file": "agent_workflow_diagram.png", "path": render_workflow(AGENT / "n8n_workflow.json",
                     figs / "agent_workflow_diagram.png"), "caption": WORKFLOW_CAPTION, "command": cmd_line})
        made.append({"file": "agent_run_log.png",
                     "path": render_console(console, figs / "agent_run_log.png", "python agent/agent.py (demo queue)"),
                     "caption": "Console of agent.py working through a 2-row × 3-seed queue, then rebuilding the "
                                "ablation table and Pareto front. FIXTURE data: fake training command "
                                "(agent/tests/fake_run.py), no real training run.",
                     "command": cmd_line})
        made.append({"file": "agent_ablation_table.png",
                     "path": render_table(abl, figs / "agent_ablation_table.png",
                                          "Ablation table built by make_ablation.py (fixture data)"),
                     "caption": "Ablation table as written by make_ablation.py (mean, std ddof=1, 95 % CI, Δ, Welch p). "
                                "FIXTURE data from the fake training command, not real results.",
                     "command": cmd_line})
        made.append({"file": "agent_pareto.png", "path": figs / "agent_pareto.png",
                     "caption": "Accuracy vs phone p50 latency, colour = J/image, Pareto points circled. "
                                "FIXTURE data: fake accuracies and made-up phone latency/energy CSVs.",
                     "command": cmd_line})
    return made


def real(figs, results, ablation, log):
    cmd_line = "python agent/make_figures.py"
    made = [{"file": "agent_workflow_diagram.png",
             "path": render_workflow(AGENT / "n8n_workflow.json", figs / "agent_workflow_diagram.png"),
             "caption": WORKFLOW_CAPTION, "command": cmd_line}]
    if Path(log).exists():
        made.append({"file": "agent_run_log.png",
                     "path": render_console(console_from_jsonl(log), figs / "agent_run_log.png",
                                            "python agent/agent.py"),
                     "caption": f"Run log of the agent (one line per queued run), from {Path(log).name}.",
                     "command": cmd_line})
    else:
        print(f"skip agent_run_log.png: no {log}")
    if Path(ablation).exists():
        made.append({"file": "agent_ablation_table.png",
                     "path": render_table(ablation, figs / "agent_ablation_table.png",
                                          "Ablation table (tables/p3_ablation.csv)"),
                     "caption": "Ablation table built by make_ablation.py from the run JSONs "
                                "(mean, std ddof=1, 95 % CI, Δ, Welch p).",
                     "command": cmd_line})
    else:
        print(f"skip agent_ablation_table.png: no {ablation}")
    try:
        pareto.main(["--results", str(results), "--out-csv", str(Path(results) / "pareto.csv"),
                     "--out-png", str(figs / "agent_pareto.png")])
        made.append({"file": "agent_pareto.png", "path": figs / "agent_pareto.png",
                     "caption": "Accuracy vs phone p50 latency, colour = J/image, Pareto points circled "
                                "(run JSONs + phone CSVs).", "command": cmd_line})
    except SystemExit as e:
        print(f"skip agent_pareto.png: {e}")
    return made


def n8n_canvas(figs, screenshot, cmd_line):
    """Copy Wali's real n8n canvas screenshot into figures/ when it exists."""
    if not Path(screenshot).exists():
        print(f"skip agent_n8n_canvas.png: no {screenshot}")
        return []
    out = Path(figs) / "agent_n8n_canvas.png"
    shutil.copyfile(screenshot, out)
    return [{"file": out.name, "path": out,
             "caption": "Screenshot of the P6 agent workflow in the n8n editor (n8n 3.4.4 in Docker), imported "
                        "from agent/n8n_workflow.json; copied from agent/workflow_diagram.png.",
             "command": cmd_line}]


def write_captions(made, figs):
    lines = ["# Agent figures (P6)", "",
             "Generated by `agent/make_figures.py`. Re-run the command to regenerate.", ""]
    lines += [f"- `{m['file']}`: {m['caption']} Command: `{m['command']}`" for m in made]
    (Path(figs) / "agent_CAPTIONS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--demo", action="store_true", help="fixture data through the real agent.py")
    ap.add_argument("--figures", default=str(REPO / "figures"))
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--ablation", default=str(REPO / "tables" / "p3_ablation.csv"))
    ap.add_argument("--log", default=str(AGENT / "logs" / "agent_log.jsonl"))
    ap.add_argument("--screenshot", default=str(AGENT / "workflow_diagram.png"),
                    help="n8n canvas screenshot (manual step), copied to figures/agent_n8n_canvas.png")
    a = ap.parse_args(argv)
    figs = Path(a.figures)
    figs.mkdir(parents=True, exist_ok=True)
    made = demo(figs) if a.demo else real(figs, a.results, a.ablation, a.log)
    cmd_line = "python agent/make_figures.py" + (" --demo" if a.demo else "")
    made = n8n_canvas(figs, a.screenshot, cmd_line) + made
    write_captions(made, figs)
    for m in made:
        print(f"wrote {m['path']}")
    return made


if __name__ == "__main__":
    main()
