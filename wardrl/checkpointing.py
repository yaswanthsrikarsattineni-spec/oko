"""Atomic checkpoint save/load with checksum sidecar, plus RNG capture/restore.

Save: write to `.tmp`, fsync, sha256, rename (atomic on POSIX), write `.sha256`.
Load: verify sidecar, then torch.load.
"""
from __future__ import annotations
import hashlib
import os
import platform
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def capture_rng() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def make_metadata(config_hash: str, profile_name: str, extra: Optional[dict] = None) -> dict:
    return {
        "format_version": 1,
        "config_hash": config_hash,
        "profile_name": profile_name,
        "code_fingerprint": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        **(extra or {}),
    }


def atomic_save(payload: dict, path: Path) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    digest = sha256_file(tmp)
    os.replace(tmp, path)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    sidecar.write_text(digest + "\n")
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}


def atomic_load(path: Path, expected_sha256: Optional[str] = None) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint missing: {path}")
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not sidecar.exists():
        raise FileNotFoundError(f"checksum sidecar missing: {sidecar}")
    expected = sidecar.read_text().strip()
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"checksum mismatch: sidecar={expected[:16]}… actual={actual[:16]}…")
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"checksum mismatch vs caller expectation: {expected_sha256[:16]}…")
    return torch.load(path, map_location="cpu", weights_only=False)