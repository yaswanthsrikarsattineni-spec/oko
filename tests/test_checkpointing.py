import random
from pathlib import Path
import numpy as np
import pytest
import torch

from wardrl.checkpointing import (
    atomic_save, atomic_load, capture_rng, restore_rng, sha256_file,
)


def _payload(value=1.0):
    return {
        "metadata": {"format_version": 1, "config_hash": "abc", "profile_name": "t"},
        "model": {"w": torch.tensor([value, 2.0, 3.0])},
        "progress": {"update_i": 7, "step_count": 1234, "cumulative_reward": -5.5},
    }


def test_roundtrip(tmp_path):
    p = tmp_path / "ckpt.pt"
    info = atomic_save(_payload(1.0), p)
    assert Path(info["path"]).exists()
    assert info["sha256"] == sha256_file(p)
    loaded = atomic_load(p)
    assert loaded["metadata"]["config_hash"] == "abc"
    assert torch.allclose(loaded["model"]["w"], torch.tensor([1.0, 2.0, 3.0]))
    assert loaded["progress"]["update_i"] == 7


def test_sidecar_created(tmp_path):
    p = tmp_path / "ckpt.pt"
    atomic_save(_payload(), p)
    sidecar = p.with_suffix(".pt.sha256")
    assert sidecar.exists()
    assert len(sidecar.read_text().strip()) == 64


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        atomic_load(tmp_path / "nope.pt")


def test_missing_sidecar(tmp_path):
    p = tmp_path / "ckpt.pt"
    atomic_save(_payload(), p)
    p.with_suffix(".pt.sha256").unlink()
    with pytest.raises(FileNotFoundError, match="sidecar"):
        atomic_load(p)


def test_corrupted_file(tmp_path):
    p = tmp_path / "ckpt.pt"
    atomic_save(_payload(), p)
    with open(p, "ab") as f:
        f.write(b"garbage")
    with pytest.raises(ValueError, match="checksum mismatch"):
        atomic_load(p)


def test_rng_capture_restore():
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    state = capture_rng()
    a = random.random(); b = float(np.random.rand()); c = float(torch.rand(1))
    restore_rng(state)
    a2 = random.random(); b2 = float(np.random.rand()); c2 = float(torch.rand(1))
    assert a == a2 and b == b2 and c == c2