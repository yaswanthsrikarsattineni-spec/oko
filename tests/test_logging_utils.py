import json
from pathlib import Path

from wardrl.logging_utils import RunLogger, gpu_memory_mb


def test_logger_creates_files(tmp_path):
    logger = RunLogger(tmp_path / "run")
    logger.close()
    assert (tmp_path / "run" / "updates.csv").exists()
    assert (tmp_path / "run" / "steps.jsonl").exists()
    assert (tmp_path / "run" / "run_summary.json").exists()


def test_header_matches_declared_fields(tmp_path):
    """Header must equal UPDATE_FIELDS exactly, in order."""
    logger = RunLogger(tmp_path / "run")
    logger.close()
    first_line = (tmp_path / "run" / "updates.csv").read_text().splitlines()[0]
    assert first_line == ",".join(RunLogger.UPDATE_FIELDS), (
        f"header mismatch:\n  expected: {','.join(RunLogger.UPDATE_FIELDS)}\n"
        f"  actual  : {first_line}"
    )


def test_log_update_writes_row(tmp_path):
    """Every logged field must appear in the written row at the correct column.

    wall_s is present in UPDATE_FIELDS but not in the dict below; the logger
    writes "" for missing keys, so the row is '0,,-1.0,3,2,1,500.0,100.0'.
    """
    logger = RunLogger(tmp_path / "run")
    logger.log_update({
        "update": 0, "cumulative_reward": -1.0, "alerts_total": 3,
        "alerts_served": 2, "alerts_missed": 1, "staleness_mean_us": 500.0,
        "gpu_memory_mb": 100.0,
    })
    logger.close()
    lines = (tmp_path / "run" / "updates.csv").read_text().splitlines()
    assert len(lines) == 2
    header = lines[0].split(",")
    row = lines[1].split(",")
    assert len(header) == len(row) == len(RunLogger.UPDATE_FIELDS)
    assert row[header.index("update")] == "0"
    assert row[header.index("cumulative_reward")] == "-1.0"
    assert row[header.index("alerts_total")] == "3"
    assert row[header.index("alerts_served")] == "2"
    assert row[header.index("alerts_missed")] == "1"
    assert row[header.index("staleness_mean_us")] == "500.0"
    assert row[header.index("gpu_memory_mb")] == "100.0"
    assert row[header.index("wall_s")] == ""  # missing key written as empty string


def test_log_step_writes_line(tmp_path):
    logger = RunLogger(tmp_path / "run")
    logger.log_step({"step": 0, "reward": -1.0})
    logger.log_step({"step": 1, "reward": -0.5})
    logger.close()
    lines = (tmp_path / "run" / "steps.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["step"] == 0
    assert json.loads(lines[1])["reward"] == -0.5


def test_summary_written(tmp_path):
    logger = RunLogger(tmp_path / "run")
    logger.set_summary("seed", 10)
    logger.set_summary("profile", "test")
    summary = logger.close()
    assert summary["seed"] == 10
    assert summary["profile"] == "test"
    on_disk = json.loads((tmp_path / "run" / "run_summary.json").read_text())
    assert on_disk["seed"] == 10


def test_gpu_memory_mb_nonneg():
    assert gpu_memory_mb() >= 0.0