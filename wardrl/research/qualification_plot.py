"""Render the qualification report from saved measurements."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def plot(out):
    data=json.loads((out/"report.json").read_text())
    dest=out/"plots"
    dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout="constrained")
    fig.suptitle(f"CPU development controls · {out.name}")
    arms=list("ABCD")
    conflict=data["tables"]["conflict"]["arms"]
    axes[0].bar(arms,[conflict[a]["metrics"]["control_overlap_pairs"] for a in arms])
    axes[0].set(xlabel="Experimental arm",ylabel="Overlapping grant pairs (count)")
    sweep=data["sweep"]
    for ax,key,scale,unit in [(axes[1],"rx_w",1e9,"5 GHz received power (nW)"),
                              (axes[2],"incident_w",1e6,"2.4 GHz incident RF (µW)")]:
        ax.plot(range(16),[r[key]*scale for r in sweep[3:]],"o-",label="Both panels on")
        ax.axhline(sweep[0][key]*scale,color="black",linestyle="--",label="Direct only")
        ax.set(xlabel="RIS1 code (RIS2 fixed at 0)",ylabel=unit)
        ax.legend(fontsize=8)
    entries=[]
    for ext in ("png","pdf"):
        path=dest/f"coordination_and_ris_controls.{ext}"
        fig.savefig(path,dpi=300)
        assert path.stat().st_size
        if ext=="pdf":
            subprocess.run(["pdftoppm","-scale-to","32","-singlefile",str(path)],stdout=subprocess.DEVNULL,check=True)
        else:
            with Image.open(path) as img:
                img.load()
                assert min(img.info["dpi"])>=299.99
        entries.append(dict(file=path.name,source="../report.json",arm="A B C D and RIS controls",
                            config_hash=data["config_hash"],seed=data["seed"],uncertainty="single deterministic fixture",
                            command=f"python -m wardrl.research.qualification_plot {out}"))
    plt.close(fig)
    manifest=dest/"manifest.csv"
    with manifest.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    with manifest.open() as f:
        assert set(r["file"] for r in csv.DictReader(f))=={p.name for p in dest.glob("coordination_and_ris_controls.*")}


if __name__=="__main__":
    plot(Path(sys.argv[1]))
