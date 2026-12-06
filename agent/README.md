# agent/

**Owner:** Wali (M3) · P6 AI agent (task M3.11, `WINNING_PLAN.md` §2.7)

The agent works through the queue of ablation rows × seeds, logs every run, then rebuilds the ablation table and the accuracy–latency–energy Pareto front.

```
agent/queue.yaml ──► agent.py ──► python train/run_exp.py --exp <row> --seed <s>   (one per run, skipped if its JSON exists)
                         │            └─► results/<exp>_s<seed>.json
                         ├─► make_ablation.py ──► tables/p3_ablation.csv
                         └─► pareto.py ──► results/pareto.csv + figures/pareto.png
                                 ▲ results/bench_phone.csv + results/energy_phone.csv (deploy/)
```

| File | What it does |
|---|---|
| `agent.py` | Python runner (fallback for n8n, and what n8n calls). Writes `agent/logs/agent_log.jsonl` (one line per run: exp, seed, cmd, start, end, seconds, exit code, status, params, git hash) and `agent/logs/<exp>_s<seed>.log` (stdout + stderr). |
| `queue.yaml` | The run queue (§5 M2.8). Row order = order of rows in the ablation table. |
| `make_ablation.py` | Per row: n, seeds, mean, sample std (ddof = 1), 95 % CI (t(0.975, n−1): 4.303 for n = 3, 2.776 for n = 5), Δ vs previous row, Δ vs baseline, Welch t-test p vs baseline. |
| `pareto.py` | Mean accuracy per row joined with phone latency/energy; non-dominated points marked with Appendix A `pareto_mask` (max accuracy, min p50 latency, min J/image). |
| `n8n_workflow.json` | Importable n8n workflow: Manual / every-30-min trigger → run queue → ablation → Pareto. |
| `tests/` | pytest suite (fake training command, synthetic JSON and CSV fixtures). |

## Run it

Set up once (Python 3.11 or 3.12; from the repo root):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r agent\requirements.txt
.venv\Scripts\python -m pytest agent\tests -q
```

Commands:

```powershell
.venv\Scripts\python agent\agent.py                      # whole queue, then ablation + Pareto
.venv\Scripts\python agent\agent.py --no-post            # runs only
.venv\Scripts\python agent\make_ablation.py              # table only
.venv\Scripts\python agent\pareto.py                     # Pareto only (needs the phone CSVs)
```

Useful flags:
- `agent.py --cmd "..."` replaces the run command. `{exp}`, `{seed}` and `{python}` are filled for each run. Use forward slashes or quotes for paths. Example for a Kaggle wrapper: `--cmd "bash train/kaggle_run.sh {exp} {seed}"`.
- `make_ablation.py --metric metrics.miou`: any dotted path inside the run JSON. `--baseline R0_baseline`, `--order R0_baseline,R1_nadir,...`.
- `pareto.py --bench FILE --energy FILE` if the phone CSVs live elsewhere.

Behaviour:
- **Skips** a run whose `results/<exp>_s<seed>.json` already exists. Re-run the agent at any time and it continues where it stopped.
- A **failed run** (exit code ≠ 0, or no JSON written) is logged and the queue continues. The exit code is 1 if any run failed.
- **Only one agent at a time:** `agent/logs/agent.lock` holds the PID. If the agent was killed, delete the stale lock.
- **No phone numbers yet:** `agent.py` prints "Pareto skipped" and still builds the ablation table. `pareto.py` run on its own exits with a message and writes nothing.
- A run JSON missing the metric (a crashed run) is left out of the table, with a warning.

## Report figures

`python agent/make_figures.py` redraws `figures/agent_*.png` and `figures/agent_CAPTIONS.md` from real data (run log, `tables/p3_ablation.csv`, run JSONs + phone CSVs). It only draws the figures whose inputs exist.
`--demo` pushes fixture data through the real `agent.py` instead, and every caption then says so. The committed figures are the demo set until real runs exist. `agent_workflow_diagram.png` is drawn from the workflow JSON. The real n8n screenshot is `agent/workflow_diagram.png` (taken in n8n 3.4.4 running in Docker, step 4 below), and the script copies it to `figures/agent_n8n_canvas.png`.

## Contract for Ayoub: `results/<exp>_s<seed>.json`

The agent calls `python train/run_exp.py --exp <exp> --seed <seed>` from the repo root and expects exit code 0 and this file. Only `metrics.mask_map50_95` is required for the table. Every other field is optional and is logged if present.

```jsonc
{
  "exp": "R1_nadir",                 // optional, else taken from the file name
  "seed": 0,                         // optional, else taken from the file name
  "params": {"epochs": 60, "imgsz": 640, "batch": 16, "...": "..."},   // logged by the agent ("config" accepted too)
  "versions": {"ultralytics": "8.4.x", "torch": "...", "python": "..."},
  "git_hash": "89186a6",
  "gpu": "Tesla T4", "wall_time_s": 4321.0,
  "metrics": {                       // default split for the table = this block (test or val, your choice: state which in the report)
    "mask_map50_95": 0.853,          // REQUIRED, fraction or percent, but be consistent
    "mask_map50": 0.95,
    "box_map50_95": 0.88,
    "miou": 0.81,
    "per_class_ap": {"Plastic": 0.9, "...": 0.0}
  },
  "val": {"mask_map50_95": 0.86},    // optional; table on val: --metric val.mask_map50_95
  "params_count": 2900000, "gflops": 10.4
}
```

## Contract for the phone CSVs (deploy/)

`pareto.py` joins on an **`exp`** column (the queue row name, e.g. `R3_distill`) in both files, plus `variant` (e.g. `fp16`, `int8`) when both files have one. One row per exported model.

| File | Columns used |
|---|---|
| `results/bench_phone.csv` | `exp`, `variant` (opt.), `p50_ms`, `p95_ms`, `fps` |
| `results/energy_phone.csv` | `exp`, `variant` (opt.), `J_per_img`, `fps_per_W` |

Pareto axes: accuracy = mean `metrics.mask_map50_95` over seeds (max), latency = `p50_ms` (min), energy = `J_per_img` (min). Only rows with all three numbers are plotted.

## n8n (P6 diagram)

1. Start n8n. `npx n8n` fails on Node 26: a native dependency has no prebuilt binary. Docker works:
   `docker run -d --name greenathon-n8n -p 5678:5678 -e NODES_EXCLUDE="[]" -v greenathon_n8n_data:/home/node/.n8n -v "<repo>/agent:/repo/agent:ro" docker.n8n.io/n8nio/n8n` (in Git Bash prefix `MSYS_NO_PATHCONV=1`).
   With Node 20/22, `npx n8n` also works, then open http://localhost:5678 and create the local owner account.
   If the **Execute Command** node is missing (recent n8n versions disable it by default), stop n8n and start it again with the node allowed. This was not checked against the current n8n release, so look in the n8n docs if it does not work:
   ```powershell
   $env:NODES_EXCLUDE = "[]"; npx n8n
   ```
2. The workflow's commands run `cd /d "%GREENATHON_REPO%"` (Windows `cmd`). Set the variable **in the same terminal before** `npx n8n`:
   ```powershell
   $env:GREENATHON_REPO = "D:\Projects 2026\Greenathone 1.0"
   ```
   That folder needs the `.venv` from "Run it" above.
3. Workflows → **Import from File** → `agent/n8n_workflow.json`. Click **Execute workflow** once (Manual start) and check that the three command nodes turn green.
4. Screenshot the canvas (sticky note + six nodes, readable at A4 width) → save as `agent/workflow_diagram.png`. That screenshot is the P6 deliverable, together with the JSON.
5. To keep runs going all night, **activate** the workflow. The "Every 30 min" trigger restarts the agent. The lock file stops a second copy, and finished runs are skipped.
6. If n8n cannot run commands by the 00:30 cut line: run `agent.py` directly. Keep n8n only for the diagram and one demo run.
