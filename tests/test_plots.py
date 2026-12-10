from wardrl import topology, plots


def test_three_plots_render(cfg, tmp_path):
    t = topology.build(cfg)
    out = tmp_path / "plots"
    out.mkdir()
    p1 = plots.topdown(t, cfg, out / "top.png")
    p2 = plots.elevation(t, cfg, out / "elev.png")
    p3 = plots.highlight_example(t, cfg, out / "highlight.png")
    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 5000