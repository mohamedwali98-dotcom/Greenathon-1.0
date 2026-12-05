from make_figures import FIGURES, main


def test_make_figures_writes_every_png(tmp_path):
    out = tmp_path / "figs"
    main(["--synthetic", "6", "--cols", "3", "--out", str(out)])
    names = sorted(p.name for p in out.glob("sim_*.png"))
    assert names == sorted(FIGURES)
    for p in out.glob("sim_*.png"):
        assert p.stat().st_size > 10_000, p.name
