# P6 AI agent (M3.11) Implementation Plan

> Executed natively in one session (TDD per task). Plan lives in `agent/` because this work may only touch `agent/`.

**Goal:** an agent that runs the (ablation row × seed) queue, then rebuilds `tables/p3_ablation.csv` and the accuracy–latency–energy Pareto (`results/pareto.csv`, `figures/pareto.png`).

**Architecture:** three small CLI scripts (`make_ablation.py`, `pareto.py`, `agent.py`) with pure, tested functions; n8n only calls them through Execute Command nodes.

**Tech Stack:** Python 3.12 venv, numpy, scipy (t-distribution, Welch), matplotlib (Agg), PyYAML, pytest.

**Spec:** `WINNING_PLAN.md` §2.7, §5 M2.8/M2.10/M3.11, Appendix A (`pareto_mask`).

## Global Constraints
- Write only under `agent/`, plus `tables/p3_ablation.csv`, `results/pareto.csv`, `figures/pareto.png`.
- Stats: sample std ddof=1; 95 % CI = mean ± t(0.975, n−1)·std/√n (4.303 for n=3, 2.776 for n=5); Welch t-test vs baseline.
- Pareto: maximise accuracy, minimise latency and energy; reuse Appendix A `pareto_mask` verbatim.
- `train/run_exp.py` is Ayoub's: never created here; tests inject a fake command.

## Review Focus
1. A run JSON with missing `metrics` or a missing metric key → skipped with a warning, never a crash.
2. A row with one seed (n=1) → std/CI/p empty, mean still written.
3. Phone CSVs missing → `pareto.py` exits with a clear message, no half-written files.
4. A failing run in the queue → logged with its exit code; the queue continues; the agent still rebuilds tables.
5. Re-running the agent → runs whose JSON exists are skipped (idempotent, resumable after a crash).

### Task 1: `agent/make_ablation.py`
- Produces: `load_runs(results_dir: Path) -> list[dict]` (reads `*_s*.json`, ignores other files); `ci95(values) -> (mean, std, half_width)`; `build_ablation(runs, metric="mask_map50_95", baseline=None, order=None) -> list[dict]`; `write_csv(rows, path)`; CLI `--results results --out tables/p3_ablation.csv --metric mask_map50_95 --baseline R0_baseline --order R0,R1,...`.
- Columns: `exp, n, seeds, mean, std, ci95_low, ci95_high, delta_vs_prev, delta_vs_baseline, p_welch_vs_baseline`.
- Tests: t=4.303 at n=3 and 2.776 at n=5; ddof=1; Welch p matches `scipy.stats.ttest_ind(equal_var=False)`; n=1 row; missing-metric run skipped; order respected; baseline default = first row.

### Task 2: `agent/pareto.py`
- Consumes: `load_runs` from Task 1.
- Produces: `pareto_mask(acc, lat, en)` (Appendix A); `join(acc_by_exp, bench_rows, energy_rows) -> list[dict]` keyed on `exp` (plus `variant` when both CSVs have it); CLI writing `results/pareto.csv` (`exp, variant, acc, p50_ms, p95_ms, fps, J_per_img, fps_per_W, pareto`) and `figures/pareto.png`.
- Tests: Appendix A case `[T,F,F,T]`; join drops exps without board numbers; CSV + PNG written from fixtures; missing CSV → `SystemExit` with message.

### Task 3: `agent/agent.py`
- Consumes: Tasks 1–2 CLIs (`main(argv)`).
- Produces: `load_queue(path) -> list[(exp, seed)]` from `agent/queue.yaml` (`rows: [{exp, seeds}]`); `run_queue(queue, results_dir, cmd_template, log_path)`; CLI `--queue --results --cmd "python train/run_exp.py --exp {exp} --seed {seed}" --skip-pareto`.
- Log: JSON lines in `agent/logs/agent_log.jsonl` (`exp, seed, cmd, start, end, seconds, exit_code, status`).
- Tests: fake command writes the JSON → status `ok`; existing JSON → `skipped`; failing command → `failed` and queue continues; then ablation CSV exists.

### Task 4: `agent/n8n_workflow.json` + `agent/README.md`
- Manual + Schedule trigger → Execute Command `agent.py --skip-post` → `make_ablation.py` → `pareto.py`. Test: JSON parses and every connection names an existing node.
- README: how to run, result-JSON contract for Ayoub, phone-CSV contract for deploy, n8n import/screenshot steps.
