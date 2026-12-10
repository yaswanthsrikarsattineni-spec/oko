from __future__ import annotations
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any
import pandas as pd


class Ledger:
    """Append-only per-run record store. One Parquet per record type."""

    def __init__(self, out_dir: Path, run_id: str):
        self.dir = Path(out_dir) / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self._buffers: dict[str, list] = {}

    def append(self, kind: str, record: Any) -> None:
        self._buffers.setdefault(kind, []).append(asdict(record) if hasattr(record, "__dataclass_fields__") else record)

    def flush(self) -> dict[str, Path]:
        paths = {}
        for kind, rows in self._buffers.items():
            if not rows:
                continue
            df = pd.DataFrame(rows)
            p = self.dir / f"{kind}.parquet"
            df.to_parquet(p, index=False)
            paths[kind] = p
        meta = {
            "run_id": self.run_id,
            "files": {k: str(v.name) for k, v in paths.items()},
            "counts": {k: len(self._buffers[k]) for k in paths},
        }
        (self.dir / "manifest.json").write_text(json.dumps(meta, indent=2))
        return paths