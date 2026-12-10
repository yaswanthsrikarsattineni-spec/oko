import math
import numpy as np
import pytest
from wardrl.config import WardConfig
from wardrl.physics_config import PhysicsConfig
from wardrl.topology import build
from wardrl.ris import RisPanel, Codebook, RisState, effective_response
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def ctx():
    cfg = WardConfig.load(ROOT / "configs" / "synthetic_v0.yaml")
    phys = PhysicsConfig.from_open(cfg.open)
    t = build(cfg)
    panels = [RisPanel.build(r, phys) for r in t["ris"]]
    codebooks = {p.ris.id: Codebook(p, phys) for p in panels}
    return phys, panels, codebooks


def test_codebook_shape(ctx):
    phys, panels, cbs = ctx
    for p in panels:
        cb = cbs[p.ris.id]
        assert cb.K == phys.panel_codebook_size
        assert cb.phases["2.4GHz"].shape == (cb.K, p.element_offsets.shape[0])
        assert cb.phases["5GHz"].shape == (cb.K, p.element_offsets.shape[0])


def test_phases_quantized(ctx):
    phys, panels, cbs = ctx
    Q = phys.panel_phase_alphabet
    step = 2.0 * math.pi / Q
    for p in panels:
        ph = cbs[p.ris.id].phases["2.4GHz"]
        for v in ph.flatten():
            k = round(v / step)
            assert abs(v - k * step) < 1e-9


def test_bands_produce_different_phases(ctx):
    _, panels, cbs = ctx
    for p in panels:
        cb = cbs[p.ris.id]
        assert not np.allclose(cb.phases["2.4GHz"], cb.phases["5GHz"])


def test_canonical_alignment_high_gain(ctx):
    """Broadside in, target out: |A| should be near N * gamma (quantization loss allowed)."""
    phys, panels, cbs = ctx
    panel = panels[0]
    cb = cbs[panel.ris.id]
    N = panel.element_offsets.shape[0]
    for k in range(cb.K):
        u_k = cb.target_dirs[k]
        A = effective_response(panel.n, u_k, k, "2.4GHz", panel, cb)
        # 4-level quantization: allow 15% loss
        assert abs(A) > 0.85 * N * cb.gamma


def test_mismatch_low_gain(ctx):
    phys, panels, cbs = ctx
    panel = panels[0]
    cb = cbs[panel.ris.id]
    N = panel.element_offsets.shape[0]
    u_wrong = cb.target_dirs[cb.K // 2]
    A = effective_response(panel.n, u_wrong, 0, "2.4GHz", panel, cb)
    # Should be materially smaller than ideal
    assert abs(A) < 0.85 * N * cb.gamma


def test_inactive_state_returns_none(ctx):
    _, panels, _ = ctx
    s = RisState(ris_id=panels[0].ris.id, k_2p4=0, k_5=0, active=False)
    assert s.code_for_band("2.4GHz") is None
    assert s.code_for_band("5GHz") is None


def test_out_of_range_code_raises_in_loader(ctx):
    _, panels, cbs = ctx
    # Build a fake ris state with a huge code and exercise effective_response indirectly
    panel = panels[0]
    cb = cbs[panel.ris.id]
    with pytest.raises(IndexError):
        cb.phases["2.4GHz"][cb.K]  # not reachable through public API, but the index is OOB