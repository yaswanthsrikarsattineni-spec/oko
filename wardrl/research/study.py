"""Common research training, resumed-update and device-smoke entry point."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from ..checkpointing import atomic_load, atomic_save
from ..config import WardConfig
from ..learning import MAPPOConfig, Rollout
from ..topology import build, writer_rotation
from .arms import ARMS, Runtime, NO_DEADLINE
from .fixture import save
from .recurrent import RecurrentPPO
from .sim import Action
from .workload import study_sim

DIMS=(10,4,3,4,16)
PLAN=Path("configs/study_candidate.json")


def observe(sim,runtime):
    output={}
    for ap, reports in sim.observe().items():
        obs=[]
        for pid in sim.t["association"][ap]:
            r=reports.get(pid,{})
            obs.extend((float(bool(r)),float(r.get("alert",False)),min(r.get("age_us",0)/200000,2.)))
        for other in sorted(set(runtime.inbox)-{ap}):
            msg=next((m for m in runtime.inbox[ap] if m.sender==other),None)
            obs.extend([float(bool(msg and msg.bitmap & (1<<i))) for i in range(8)])
            obs.extend((float(msg is not None),min(msg.slack_us/200000,2.) if msg else 0.))
        # Plans are executed one epoch later.
        obs.extend([float(w==ap) for w in writer_rotation(sim.epoch+1).values()])
        output[f"ap{ap}"]=np.array(obs,dtype=np.float32)
    return output


def collect(trainer,cfg,arm,seed,epochs,split="train",greedy=False):
    coord,ris=ARMS[arm]
    sim=study_sim(cfg,build(cfg),split,seed,ris)
    runtime=Runtime(sim,coord)
    roll=Rollout()
    trainer.reset_hiddens()
    for i in range(epochs):
        obs=observe(sim,runtime)
        masks={}
        for ap in range(1,4):
            heads={h:np.ones(n,dtype=bool) for h,n in enumerate(DIMS)}
            if not ris or ap not in writer_rotation(i+1).values():
                heads[4][1:]=False
            masks[f"ap{ap}"]=heads
        tensor_masks={a:{h:torch.as_tensor(m,device=trainer.device)[None,:] for h,m in d.items()}
                      for a,d in masks.items()}
        if greedy:
            actions={}
            for a,actor in trainer.actors.items():
                with torch.no_grad():
                    logits,h=actor(torch.as_tensor(obs[a],device=trainer.device)[None,:],
                                   trainer.hiddens[a],tensor_masks[a])
                trainer.hiddens[a]=h
                actions[a]=tuple(int(x.argmax()) for x in logits)
            lp={}
        else:
            actions,lp=trainer.act(obs,tensor_masks)
        plans={}
        for ap in range(1,4):
            index,quota,ru,power,code=actions[f"ap{ap}"]
            group=sim.t["association"][ap]
            count=(1,2,4,8)[quota]
            order=(group[index:]+group[:index])[:count]
            # Critical follow-up may reserve additional slots for the same patient.
            pid=group[index]
            if sim.reports[ap].get(pid,{}).get("alert") and count>=2:
                order[1]=pid
            units=tuple((p,0,(1,2,4)[ru] if p==pid else 1) for p in set(order))
            ages=[r["age_us"] for r in sim.observe()[ap].values() if r["alert"]]
            plans[ap]=(Action(tuple(order),(0,.25,.5,1.)[power],code,units),
                       max(0,10000-max(ages)) if ages else NO_DEADLINE)
        v=trainer.value(obs)
        runtime.step(None,plans=plans)
        summary=sim.outcomes.summary(sim.engine.now_us,sim.t)
        successes=sum(e["on_time"] for e in summary["events"])
        # Potential differences telescope to unique delivery and integrated freshness.
        score=successes-summary["routine_mean_aoi_us"]*sim.engine.now_us/(epochs*sim.epoch_us*500000)
        reward=score-(previous if i else 0.)
        previous=score
        roll.obs.append(obs)
        roll.masks.append(masks)
        roll.actions.append(actions)
        roll.log_probs.append(lp)
        roll.values.append(v)
        roll.rewards.append(reward)
        roll.dones.append(i+1==epochs)
    return roll,sim


def fingerprint(modules):
    h=hashlib.sha256()
    for module in modules.values():
        for p in module.parameters():
            h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run(args):
    plan=json.loads(PLAN.read_text())
    cfg=WardConfig.load(plan["ward_profile"])
    root=Path(tempfile.mkdtemp(prefix=f"study-{args.device}-",dir="outputs"))
    print(root,flush=True)
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path("wardrl").rglob("*.py")}
    config_hash=hashlib.sha256((PLAN.read_text()+cfg.hash()+json.dumps(sources,sort_keys=True)).encode()).hexdigest()
    report=dict(device=str(device),hardware=torch.cuda.get_device_name() if device.type=="cuda" else "CPU",
                torch=torch.__version__,revision=revision,source_hashes=sources,config_hash=config_hash,
                mode=args.mode,runs=[])
    save(root/"report.json",report)
    arms = ARMS if args.arm=="all" else (args.arm,)
    paths = [(arm,"shared") for arm in arms]
    if args.mode=="smoke":
        paths.extend([(next(iter(arms)),name) for name in ("separate","independent")])
    for arm,architecture in paths:
        model=MAPPOConfig(obs_dim=52,action_dims=DIMS,shared_actor=architecture=="shared",
                          independent=architecture=="independent")
        trainer=RecurrentPPO(model,args.device,args.seed)
        total=2 if args.mode=="smoke" else plan["updates"]
        for update in range(total):
            episode_seed=args.seed*1000+update
            torch.manual_seed(episode_seed)
            roll,sim=collect(trainer,cfg,arm,episode_seed,plan["epoch_count"])
            err=trainer.replay_error(roll,plan["chunk"])
            if err>1e-5:
                raise RuntimeError(f"recurrent likelihood mismatch {err}")
            before=[fingerprint(m) for m in (trainer.actors,trainer.critics)]
            losses=trainer.update(roll,plan["chunk"],plan["ppo_epochs"])
            after=[fingerprint(m) for m in (trainer.actors,trainer.critics)]
            if any(x==y for x,y in zip(before,after)):
                raise RuntimeError("unchanged actor or critic")
            record=dict(arm=arm,architecture=architecture,update=update,seed=episode_seed,error=err,losses=losses,
                        actor_changed=True,critic_changed=True,resumed=update==1 and args.mode=="smoke")
            if args.mode=="smoke" or update+1==total:
                ckpt=root/f"{arm}-{architecture}-{update}.pt"
                receipt=atomic_save(dict(model=trainer.state_dict(),update=update,arm=arm,
                                         config_hash=config_hash, architecture=asdict(model)),ckpt)
                fresh=RecurrentPPO(model,args.device,args.seed)
                fresh.load_state_dict(atomic_load(ckpt)["model"])
                if after!=[fingerprint(m) for m in (fresh.actors,fresh.critics)]:
                    raise RuntimeError("checkpoint mismatch")
                trainer=fresh
                record["checkpoint"]=receipt
            report["runs"].append(record)
            save(root/"report.json",report)
    if args.mode=="smoke":
        from .figures import render
        render(root,"smoke")
    report["status"]="passed"
    save(root/"report.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("smoke","train"),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    p.add_argument("--arm",choices=("all",*ARMS),default="all")
    p.add_argument("--seed",type=int,default=5100)
    run(p.parse_args())
