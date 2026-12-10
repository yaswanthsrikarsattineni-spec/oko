"""Per-run metric logger: updates.csv, steps.jsonl, run_summary.json."""
from __future__ import annotations
import csv
import json
import time
from pathlib import Path

import torch


def gpu_memory_mb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    return 0.0


class RunLogger:
    UPDATE_FIELDS = [
        "update", "wall_s", "cumulative_reward",
        "alerts_total", "alerts_served", "alerts_missed",
        "staleness_mean_us", "gpu_memory_mb",
    ]

    def __init__(self, run_dir: Path):
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = run_dir
        self.updates_csv = run_dir / "updates.csv"
        self.steps_jsonl = run_dir / "steps.jsonl"
        self.summary_path = run_dir / "run_summary.json"

        self._updates_file = open(self.updates_csv, "w", newline="")
        self._updates_writer = csv.DictWriter(self._updates_file, fieldnames=self.UPDATE_FIELDS)
        self._updates_writer.writeheader()
        self._steps_file = open(self.steps_jsonl, "w")

        self._updates_written = 0
        self._start_time = time.time()
        self._summary: dict = {}

    def log_update(self, metrics: dict) -> None:
        row = {k: metrics.get(k, "") for k in self.UPDATE_FIELDS}
        self._updates_writer.writerow(row)
        self._updates_file.flush()
        self._updates_written += 1

    def log_step(self, metrics: dict) -> None:
        self._steps_file.write(json.dumps(metrics, default=float) + "\n")

    def set_summary(self, key: str, value) -> None:
        self._summary[key] = value

    def close(self) -> dict:
        self._updates_file.close()
        self._steps_file.close()
        summary = {
            "run_dir": str(self.run_dir),
            "wall_seconds": round(time.time() - self._start_time, 2),
            "updates_logged": self._updates_written,
            **self._summary,
        }
        self.summary_path.write_text(json.dumps(summary, indent=2, default=float))
        return summary