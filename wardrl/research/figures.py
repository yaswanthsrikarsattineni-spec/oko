"""Rebuild the run's figure from its numerical results and verify both formats."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def render(out,kind):
    if kind=="smoke":
        source="report.json"
        report=json.loads((out/source).read_text())
        rows=report["runs"]
        labels=[f"{r['arm']}/{r['architecture'][:3]}/{r['update']}" for r in rows]
        values=[r["error"] for r in rows]
        ylabel="Maximum |log-probability difference|"
        seeds=";".join(str(r["seed"]) for r in rows)
        arms="A B C D"
        conf=report["config_hash"]
    else:
        source={"development":"ris.csv","workload":"events.csv","rotating":"events.csv"}[kind]
        rows=list(csv.DictReader((out/source).open()))
        key="arm" if kind=="workload" else "mode"
        labels=list(dict.fromkeys(r[key] for r in rows))
        values=[100*sum(r.get("ontime",r.get("on_time"))=="True" for r in rows if r[key]==k)/
                sum(r[key]==k for r in rows) for k in labels]
        ylabel="First alerts received by deadline (%)"
        seeds=f"{min(int(r['seed']) for r in rows)}..{max(int(r['seed']) for r in rows)}"
        arms=" ".join(labels)
        conf=(out/"design.json").read_bytes() if (out/"design.json").exists() else Path("configs/study_candidate.json").read_bytes()
        conf=hashlib.sha256(conf+Path("configs/synthetic_v0_stress.yaml").read_bytes()).hexdigest()
    dest=out/"plots"
    dest.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    ax.bar(labels,values)
    ax.set(title=out.name,xlabel="Arm / architecture / update" if kind=="smoke" else "Runtime configuration",
           ylabel=ylabel)
    if kind=="smoke":
        ax.axhline(1e-5,label="Replay tolerance",color="black",linestyle="--")
        ax.legend()
        ax.tick_params(axis="x",labelrotation=40)
    else:
        ax.set_ylim(0,100)
    entries=[]
    for ext in ("png","pdf"):
        path=dest/f"{kind}_comparison.{ext}"
        fig.savefig(path,dpi=300)
        assert path.stat().st_size
        if ext=="png":
            with Image.open(path) as img:
                img.load()
                assert min(img.info["dpi"])>=299.99
        else:
            subprocess.run(["pdftoppm","-scale-to","16","-singlefile",str(path)],stdout=subprocess.DEVNULL,check=True)
        entries.append(dict(file=path.name,command=f"python -m wardrl.research.figures {kind} {out}",source="../"+source,
                            config_hash=conf,seed=seeds,arm=arms,uncertainty="no error bars; descriptive"))
    plt.close(fig)
    with (dest/"manifest.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)
    with (dest/"manifest.csv").open() as f:
        assert {r["file"] for r in csv.DictReader(f)}=={p.name for p in dest.glob(f"{kind}_comparison.*")}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=("smoke","development","workload","rotating"))
    p.add_argument("directory",type=Path)
    args=p.parse_args()
    render(args.directory,args.kind)
