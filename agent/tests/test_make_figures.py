from pathlib import Path

import make_figures as mf

WF = Path(__file__).resolve().parents[1] / "n8n_workflow.json"


def _is_png(path):
    return Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_render_workflow_draws_png(tmp_path):
    out = mf.render_workflow(WF, tmp_path / "wf.png")
    assert _is_png(out)


def test_render_table_draws_png(tmp_path):
    csv_path = tmp_path / "t.csv"
    csv_path.write_text("exp,n,mean,std\nR0,3,0.81,0.01\nR1,1,0.85,\n")
    assert _is_png(mf.render_table(csv_path, tmp_path / "t.png", title="Ablation"))


def test_render_console_draws_png(tmp_path):
    assert _is_png(mf.render_console("[agent] R0 seed 0: ok\nwrote x", tmp_path / "c.png", title="agent.py"))


def test_console_from_jsonl_matches_agent_print_format(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text('{"exp": "R0", "seed": 1, "status": "ok", "exit_code": 0, "seconds": 2.5}\n')
    assert mf.console_from_jsonl(log) == "[agent] R0 seed 1: ok (exit 0, 2.5 s)"


def test_demo_runs_real_agent_and_writes_figures_and_captions(tmp_path):
    figs = tmp_path / "figures"
    made = mf.main(["--demo", "--figures", str(figs)])
    names = sorted(p.name for p in figs.glob("agent_*.png"))
    assert names == ["agent_ablation_table.png", "agent_pareto.png", "agent_run_log.png",
                     "agent_workflow_diagram.png"]
    assert all(_is_png(p) for p in figs.glob("agent_*.png"))
    captions = (figs / "agent_CAPTIONS.md").read_text(encoding="utf-8")
    for name in names:
        assert name in captions
    assert captions.lower().count("fixture") >= 3  # demo data is labelled as such
    assert "make_figures.py --demo" in captions
    assert len(made) == 4


def test_real_mode_skips_figures_without_inputs(tmp_path):
    figs = tmp_path / "figures"
    made = mf.main(["--figures", str(figs), "--results", str(tmp_path / "none"),
                    "--ablation", str(tmp_path / "none.csv"), "--log", str(tmp_path / "none.jsonl")])
    assert [m["file"] for m in made] == ["agent_workflow_diagram.png"]
