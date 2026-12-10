"""Run or replot the full-topology patient-8 development fixture."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from ..config import WardConfig
from ..scenarios import make_all
from ..types import EventRef
from .sim import Action, IntegratedWard


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = json.loads((out / "ledger.json").read_text())
    meta = json.loads((out / "run.json").read_text())
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    stem = "patient08_alert_and_storage"
    figure, (ax, bx) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
    figure.suptitle(f"Patient 8 · AP2 · {out.name}")
    stages = ["local_detection","ap_decode","server_receipt","grant"]
    for i, stage in enumerate(stages):
        times = [r["time_us"]/1000 for r in rows if r["kind"]==stage and r.get("pid")==8]
        ax.scatter(times, [i]*len(times), label=stage)
    ax.set_yticks(range(4), ["Detection","AP decode","Server receipt","Follow-up grant"])
    ax.set_ylabel("Protocol stage")
    battery = [r for r in rows if r["kind"] in ("storage","expenditure") and r["pid"]==8]
    bx.step([r["time_us"]/1000 for r in battery],
            [(r["after_j"]-.2)*1e6 for r in battery], where="post", label="Gateway 8")
    bx.set(xlabel="Simulation time (ms)", ylabel="Stored energy change (µJ)", xlim=(0,200))
    bx.legend()
    entries = []
    for ext in ("png","pdf"):
        path = plots / f"{stem}.{ext}"
        figure.savefig(path, dpi=300)
        assert path.stat().st_size
        if ext == "png":
            with Image.open(path) as img:
                img.load()
                assert min(img.info["dpi"]) >= 299.99
        else:
            subprocess.run(["pdftoppm","-scale-to","32","-singlefile",str(path)],stdout=subprocess.DEVNULL,check=True)
        entries.append(dict(file=path.name, command=f"python -m wardrl.research.fixture --replot {out}",
                            source="../ledger.json", config_hash=meta["config_hash"], seed=meta["seed"],
                            arm="development, no peer reports, both panels enabled", uncertainty="none"))
    plt.close(figure)
    with (plots / "manifest.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    with (plots / "manifest.csv").open() as f:
        assert {r["file"] for r in csv.DictReader(f)} == {p.name for p in plots.glob(stem+".*")}


def run():
    root = Path("outputs")
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="integrated-p08-",dir=root))
    cfg = WardConfig.load("configs/synthetic_v0_stress.yaml")
    b, = make_all()[5].blockages
    seed = 42
    event = EventRef(1,8,30,100000,300000)
    params = dict(profile=cfg.hash(), seed=seed, event=vars(event), blocker=vars(b),
                  initial_patient8_j=.2, epochs=4, charge_fraction=.5, panel_code=0)
    meta = dict(status="running", seed=seed, fixture=params,
                config_hash=hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest(),
                sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in Path(__file__).parent.glob("*.py")})
    save(out/"run.json",meta)
    try:
        sim = IntegratedWard(cfg,[event],[b],seed,initial_j={8:.2})
        for _ in range(params["epochs"]):
            actions = {ap:Action(tuple(p for p,r in reports.items() if r["alert"]),.5,0)
                       for ap,reports in sim.observe().items()}
            sim.step(actions)
        save(out/"ledger.json",sim.ledger)
        save(out/"summary.json",sim.outcomes.summary(sim.engine.now_us,sim.t))
        paths = {}
        for band in ("5GHz","2.4GHz"):
            watts = sim.phys.eirp_linear_w(band,"gw" if band=="5GHz" else "ap")
            if band=="2.4GHz":
                watts *= .5
            fields = sim.radio.paths(2,8,band,sim.codes)
            paths[band] = dict(fields=[[h.real,h.imag] for h in fields],
                               powers_w=[watts*abs(h)**2 for h in fields],
                               coherent_total_w=watts*abs(sum(fields))**2)
        save(out/"patient08_paths.json",paths)
        plot(out)
    except Exception:
        meta["status"]="failed"
        raise
    else:
        meta["status"]="passed"
    finally:
        save(out/"run.json",meta)
        print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--replot",type=Path)
    args = parser.parse_args()
    if args.replot:
        plot(args.replot)
    else:
        run()
