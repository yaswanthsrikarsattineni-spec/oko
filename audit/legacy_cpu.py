"""Run from the repository root with PYTHONPATH=. .venv/bin/python audit/legacy_cpu.py."""
import hashlib
import json
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

from wardrl.baselines import heuristic_deadline_age, max_grant
from wardrl.config import WardConfig
from wardrl.env import WardEnv
from wardrl.evaluate import run_hand_policy

root = Path.cwd()
out = Path(tempfile.mkdtemp(prefix="audit0-", dir=root / "outputs"))
cfg = WardConfig.load("configs/synthetic_v0_stress.yaml")
downloads = Path.home() / "Downloads"
archive = downloads / "PROJECT-main.zip"
design = downloads / "Ward_Network_System_Design.pdf"
with ZipFile(archive) as z:
    files = [n for n in z.namelist() if not n.endswith("/")]
    differences = [n for n in files if z.read(n) != Path(n.split("/", 1)[1]).read_bytes()]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

with (out / "legacy_sha256.txt").open("w") as inventory:
    for path in sorted(Path("outputs").rglob("*")):
        if path.is_file() and not path.parts[1].startswith("audit0-"):
            print(digest(path), path, file=inventory)

def four(obs, masks, env):
    return {a: (2, 2, 0, 2) for a in env.agents}

patients = set(range(25, 31))
runs = [asdict(run_hand_policy(cfg, policy, name, [200, 201, 202], 2, patients))
        for name, policy in [("four", four), ("eight", max_grant), ("heuristic", heuristic_deadline_age)]]
env = WardEnv(cfg, patient_whitelist=patients)
workload = {}
for seed in [200000, 200001, 201000, 201001, 202000, 202001]:
    env.reset(seed)
    workload[seed] = dict(ap=dict(Counter(env.pid_to_ap[p] for _, p, _, _ in env.event_schedule)),
                          preblocked=sum(b for _, _, _, b in env.event_schedule),
                          by_onset=dict(Counter(t for t, _, _, _ in env.event_schedule)))
env.reset(42)
pid = 8
sid = env.pid_to_streams[pid][0]
env.event_schedule = [(100000, pid, sid, False)]
env.batteries[pid].level_j = 0
actions = {a: (2, 0, 0, 0) for a in env.agents}
while env.time_us < 300000:
    env.step(actions)
assert env.alerts_received == 0 and env.tracks[pid].queue_alerts[0][2] == 300000
env.batteries[pid].level_j = 0.001
env.step(actions)
assert (env.time_us, env.alerts_received, env.alerts_missed) == (350000, 1, 0)
result = dict(revision=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
              zip_sha256=digest(archive), design_sha256=digest(design), archive_files=len(files),
              differences=differences, workload=workload, policies=runs,
              late=dict(epoch_end_us=env.time_us, received=env.alerts_received, missed=env.alerts_missed))
(out / "observations.json").write_text(json.dumps(result, indent=2))
print(out)
for r in runs:
    print(r["policy_name"], r["mean_miss_rate"], r["mean_staleness_us"], r["mean_energy_spent_j"])
print(len(files), differences, [(k,v["ap"],v["preblocked"]) for k,v in workload.items()])
