from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import yaml

from .config import WardConfig, LOCKED, PLACEMENT, assert_locked
from . import topology, plots
from .physics_config import PhysicsConfig
from .ris import RisPanel, Codebook, RisState
from .channel import (
    Blocker, direct_link, effective_channel, received_power_w,
    noise_power_w, snr_linear, capacity_bps,
)


def _physics(cfg):
    return PhysicsConfig.from_open(cfg.open)


def _build_ris(cfg, phys):
    t = topology.build(cfg)
    panels = [RisPanel.build(r, phys) for r in t["ris"]]
    codebooks = {p.ris.id: Codebook(p, phys) for p in panels}
    states = {p.ris.id: RisState(p.ris.id, k_2p4=0, k_5=0, active=True) for p in panels}
    return t, panels, codebooks, states


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_validate(args):
    cfg = WardConfig.load(args.config)
    phys = _physics(cfg)
    t = topology.build(cfg)
    print(f"profile     : {cfg.profile_name}")
    print(f"config hash : {cfg.hash()}")
    print(f"patients    : {len(t['patients'])}")
    print(f"APs         : {len(t['aps'])}")
    print(f"RIS panels  : {len(t['ris'])}")
    for ap in t["aps"]:
        print(f"  AP{ap.id} gateways = {len(t['association'][ap.id])}")
    for epoch in range(3):
        print(f"  epoch {epoch} writer map = {topology.writer_rotation(epoch)}")
    print(f"codebook K  : {phys.panel_codebook_size}  Q={phys.panel_phase_alphabet}")
    print(f"battery cap : {phys.battery_capacity_j} J   cold_start {phys.battery_cold_start_j} J")
    return 0


def cmd_plot(args):
    cfg = WardConfig.load(args.config)
    t = topology.build(cfg)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    plots.topdown(t, cfg, out / "ward_topdown.png")
    plots.elevation(t, cfg, out / "ward_elevation.png")
    plots.highlight_example(t, cfg, out / "highlight_patient8.png")
    print(f"wrote plots under {out}")
    for name in ("ward_topdown.png", "ward_elevation.png", "highlight_patient8.png"):
        p = out / name
        print(f"  {name}: {p.stat().st_size} bytes")
    return 0


def cmd_hash(args):
    cfg = WardConfig.load(args.config)
    print(cfg.hash())
    return 0


def cmd_baseline(_args):
    print(json.dumps({"locked": LOCKED, "placement": PLACEMENT}, indent=2))
    return 0


def cmd_link(args):
    cfg = WardConfig.load(args.config)
    phys = _physics(cfg)
    t = topology.build(cfg)
    ap = next(a for a in t["aps"] if a.id == args.ap_id)
    gw = next(p for p in t["patients"] if p.id == args.patient_id)
    tx = np.array(ap.position, dtype=float)
    rx = np.array(gw.gateway, dtype=float)
    blockers = []
    if args.blocker:
        blockers.append(Blocker(lo=(9.8, 3.5, 0.0), hi=(10.2, 3.8, 2.5)))
    band = "2.4GHz" if args.band in ("2.4", "2.4GHz") else "5GHz"
    eirp_w = (10.0 ** ((args.eirp_dbm - 30.0) / 10.0)
              if args.eirp_dbm is not None
              else phys.eirp_linear_w(band, source="gw" if band == "5GHz" and args.uplink else "ap"))
    h_dir = direct_link(tx, rx, band, phys, blockers)
    p_rx = received_power_w(eirp_w, h_dir)
    n_w = noise_power_w(phys.bandwidth_hz(band), phys.noise_figure_db)
    snr = snr_linear(p_rx, n_w)
    d = float(np.linalg.norm(rx - tx))
    print(f"profile       : {cfg.profile_name}")
    print(f"config hash   : {cfg.hash()}")
    print(f"band          : {band}")
    print(f"AP{ap.id} -> P{gw.id}  distance = {d:.4f} m")
    print(f"blockers      : {len(blockers)}")
    print(f"EIRP          : {10.0 * np.log10(eirp_w) + 30.0:.2f} dBm")
    print(f"|h_direct|^2  : {abs(h_dir)**2:.6e}  ({10.0*np.log10(abs(h_dir)**2):.2f} dB)")
    print(f"P_rx          : {10.0*np.log10(p_rx) + 30.0:.2f} dBm")
    print(f"N             : {10.0*np.log10(n_w) + 30.0:.2f} dBm")
    print(f"SNR           : {10.0*np.log10(snr):.2f} dB")
    print(f"capacity      : {capacity_bps(snr, phys.bandwidth_hz(band))/1e6:.3f} Mbps")
    return 0


def cmd_ris(args):
    cfg = WardConfig.load(args.config)
    phys = _physics(cfg)
    t, panels, codebooks, states = _build_ris(cfg, phys)
    for p in panels:
        cb = codebooks[p.ris.id]
        print(f"RIS{p.ris.id} n={p.n} t1={p.t1} t2={p.t2} N_elem={p.element_offsets.shape[0]}")
        print(f"   |phases 2.4GHz code0| first 4 = {cb.phases['2.4GHz'][0,:4]}")
        print(f"   |phases 5GHz   code0| first 4 = {cb.phases['5GHz'][0,:4]}")
    return 0


def cmd_smoke(args):
    from .scenarios import make_all
    from .ward_sim import WardSim

    cfg = WardConfig.load(args.config)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    results = []
    for sc in make_all():
        sim = WardSim(cfg, sc, out_dir=out)
        result = sim.run()
        results.append(result)

        alert_transmissions = [t for t in result.transmissions if t.msg_type == "alert"]
        decoded = [t for t in alert_transmissions if t.decoded]
        alert_receipts = [r for r in result.receipts if r.msg_type == "alert"]
        delivered_alerts = [r for r in alert_receipts if not r.duplicate]
        alert_dups = [r for r in alert_receipts if r.duplicate]
        routine_receipts = [r for r in result.receipts if r.msg_type == "routine"]
        routine_dups = [r for r in routine_receipts if r.duplicate]

        events = sc.events
        ontime = 0
        for (onset_us, pid, sid, deadline_us) in events:
            matches = [r for r in delivered_alerts
                       if r.gateway_id == pid and sid in r.stream_ids
                       and r.server_arrival_us <= onset_us + deadline_us]
            if matches:
                ontime += 1
        n_events = len(events) if events else 0

        print(f"scenario={sc.name:34s} events={n_events:2d} ontime={ontime:2d} "
              f"delivered={len(delivered_alerts):2d} "
              f"alert_dup={len(alert_dups):2d} routine_dup={len(routine_dups):2d} "
              f"alerts_tx={len(alert_transmissions):2d} decoded={len(decoded):2d}")

    print(f"\nWrote {len(results)} runs under {out}")
    return 0


def cmd_smoke_gpu(args):
    from .gpu_smoke import run_smoke

    cfg = WardConfig.load(args.config)
    out = Path(args.out).expanduser().resolve()
    try:
        report = run_smoke(cfg, out, seed=args.seed, device_str=args.device)
    except Exception as e:
        print(f"GPU SMOKE FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print("GPU SMOKE PASSED")
    print(f"  device        : {report['device']}  ({report['gpu_identity']}, {report['gpu_memory_gib']} GiB)")
    print(f"  seed          : {report['seed']}")
    print(f"  config hash   : {report['config_hash']}")
    print(f"  updates       : {report['update_count']}")
    print(f"  wall seconds  : {report['wall_clock_seconds']}")
    print(f"  checkpoint    : {report['checkpoint_path']}")
    print(f"  report        : {out / 'smoke_report.json'}")
    return 0


def cmd_train(args):
    from .train import TrainProfile, run_profile, run_full
    from .readiness import preview, ReadinessError

    cfg = WardConfig.load(args.config)
    splits_path = Path(args.splits).expanduser().resolve()
    splits = yaml.safe_load(splits_path.read_text())
    if args.profile not in splits["profiles"]:
        print(f"ERROR: profile {args.profile!r} not in {splits_path}", file=sys.stderr)
        return 1
    prof_cfg = splits["profiles"][args.profile]
    receipt_path = Path(args.receipt)

    if args.seed is not None and args.seeds is not None:
        print("ERROR: --seed and --seeds are mutually exclusive", file=sys.stderr)
        return 1
    if args.resume is not None and args.seed is None:
        print("ERROR: --resume requires --seed", file=sys.stderr)
        return 1

    if args.seed is not None:
        seeds = [args.seed]
    elif args.seeds is not None:
        seeds = [int(s) for s in args.seeds.split(",")]
    else:
        seeds = list(splits["seeds"]["train"])

    full_profile = TrainProfile(
        name=prof_cfg["name"],
        rollout_steps=prof_cfg["rollout_steps"],
        updates=prof_cfg["updates"],
        minibatch_size=prof_cfg["minibatch_size"],
        ppo_epochs=prof_cfg["ppo_epochs"],
        seed=seeds[0],
        out_dir=Path(args.out),
        save_every=prof_cfg.get("save_every", 10),
        patient_whitelist=set(splits["splits"][prof_cfg["split_key"]]),
    )
    smoke_profile = TrainProfile(
        name="gpu_smoke", rollout_steps=64, updates=2, minibatch_size=16, ppo_epochs=2,
        seed=0, out_dir=Path("outputs/smoke_gpu_stress"), save_every=1, patient_whitelist=None,
    )

    try:
        plan = preview(cfg, receipt_path, full_profile, smoke_profile, splits, Path(args.out))
    except ReadinessError as e:
        print(f"TRAIN READINESS FAILED: {e}", file=sys.stderr)
        return 1

    print("TRAIN READINESS: PASSED")
    print(json.dumps(plan, indent=2))

    if not args.execute:
        print("\n(dry-run only; pass --execute to launch training)")
        return 0

    receipt_sha_before = _sha256_file(receipt_path)
    config_hash_before = cfg.hash()
    print(f"\nLAUNCHING TRAINING")
    print(f"  seeds: {seeds}")
    print(f"  receipt sha256: {receipt_sha_before[:16]}…")

    try:
        if args.resume is not None:
            result = run_profile(
                cfg, full_profile, device=args.device,
                max_wall_seconds=prof_cfg["wall_clock_budget_s"],
                resume_from=Path(args.resume),
            )
            print(json.dumps(result, indent=2))
        else:
            summary = run_full(
                cfg, prof_cfg, splits, device=args.device,
                out_root=Path(args.out),
                max_wall_seconds=prof_cfg["wall_clock_budget_s"],
                seeds=seeds,
            )
            print(json.dumps(summary, indent=2))
    except Exception as e:
        print(f"TRAINING FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    if _sha256_file(receipt_path) != receipt_sha_before:
        print("POST-RUN: receipt changed during training", file=sys.stderr); return 1
    if cfg.hash() != config_hash_before:
        print("POST-RUN: config hash drifted during training", file=sys.stderr); return 1
    print("\nPOST-RUN CHECK: receipt and config unchanged. Run recorded.")
    return 0


def cmd_evaluate(args):
    from .evaluate import (
        run_hand_policy, run_checkpoint, write_comparison,
    )
    from .baselines import heuristic_deadline_age, max_grant, make_random

    cfg = WardConfig.load(args.config)
    splits = yaml.safe_load(Path(args.splits).read_text())
    eval_cfg = splits.get("eval", {})
    seeds = eval_cfg.get("seeds", [200, 201, 202])
    patients = set(eval_cfg.get("patients", [25, 26, 27, 28, 29, 30]))
    eps = int(eval_cfg.get("episodes_per_seed", 2))

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"config      : {cfg.profile_name}  hash={cfg.hash()[:16]}…")
    print(f"seeds       : {seeds}")
    print(f"patients    : {sorted(patients)}")
    print(f"episodes/seed: {eps}")
    print(f"out         : {out_dir}")

    results = []
    for pname in (args.policy or []):
        if pname == "heuristic":
            fn = heuristic_deadline_age
        elif pname == "max_grant":
            fn = max_grant
        elif pname == "random":
            fn = make_random(0)
        else:
            print(f"unknown policy {pname!r}", file=sys.stderr); return 1
        r = run_hand_policy(cfg, fn, pname, seeds, eps, patients)
        print(f"  {pname:12s}  miss={r.mean_miss_rate*100:5.2f}%  "
              f"stale={r.mean_staleness_us/1000:6.1f}ms  n={r.n_episodes}")
        results.append(r)

    for ckpt in (args.ckpt or []):
        ckpt = Path(ckpt).expanduser().resolve()
        if not ckpt.exists():
            print(f"checkpoint not found: {ckpt}", file=sys.stderr); return 1
        label = f"ckpt:{ckpt.parent.name[:30]}"
        r = run_checkpoint(cfg, ckpt, label, seeds, eps, patients, device=args.device)
        print(f"  {label:32s}  miss={r.mean_miss_rate*100:5.2f}%  "
              f"stale={r.mean_staleness_us/1000:6.1f}ms  n={r.n_episodes}")
        results.append(r)

    for ckpt_dir in (args.ckpt_dir or []):
        ckpt_dir = Path(ckpt_dir).expanduser().resolve()
        pattern = args.ckpt_glob or "full_v1_seed*/ckpt_update_00500.pt"
        for ckpt in sorted(ckpt_dir.glob(pattern)):
            label = f"ckpt:{ckpt.parent.name[:30]}"
            r = run_checkpoint(cfg, ckpt, label, seeds, eps, patients, device=args.device)
            print(f"  {label:32s}  miss={r.mean_miss_rate*100:5.2f}%  "
                  f"stale={r.mean_staleness_us/1000:6.1f}ms  n={r.n_episodes}")
            results.append(r)

    if not results:
        print("ERROR: no policies to evaluate", file=sys.stderr); return 1

    write_comparison(results, out_dir, extra_meta={
        "config_hash": cfg.hash(),
        "seeds": seeds,
        "patients": sorted(patients),
        "episodes_per_seed": eps,
    })
    print(f"\nwrote comparison.json, episodes.json, comparison.png → {out_dir}")
    return 0


def main():
    assert_locked()
    ap = argparse.ArgumentParser(prog="wardrl")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("validate"); p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("plot"); p.add_argument("--config", required=True); p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_plot)

    p = sub.add_parser("hash"); p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_hash)

    p = sub.add_parser("dump-baseline"); p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("link"); p.add_argument("--config", required=True)
    p.add_argument("--ap-id", type=int, required=True); p.add_argument("--patient-id", type=int, required=True)
    p.add_argument("--band", choices=("2.4", "2.4GHz", "5", "5GHz"), default="5")
    p.add_argument("--eirp-dbm", type=float, default=None); p.add_argument("--uplink", action="store_true")
    p.add_argument("--blocker", action="store_true"); p.set_defaults(func=cmd_link)

    p = sub.add_parser("ris"); p.add_argument("--config", required=True); p.set_defaults(func=cmd_ris)

    p = sub.add_parser("smoke"); p.add_argument("--config", required=True); p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("smoke-gpu"); p.add_argument("--config", required=True); p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--device", type=str, default="cuda")
    p.set_defaults(func=cmd_smoke_gpu)

    p = sub.add_parser("train")
    p.add_argument("--config", required=True)
    p.add_argument("--splits", default="configs/splits.yaml")
    p.add_argument("--profile", required=True)
    p.add_argument("--receipt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="Run hand baselines and/or checkpoints on held-out patients")
    p.add_argument("--config", required=True)
    p.add_argument("--splits", default="configs/splits.yaml")
    p.add_argument("--policy", action="append", choices=("heuristic", "max_grant", "random"))
    p.add_argument("--ckpt", action="append", help="path to a single checkpoint")
    p.add_argument("--ckpt-dir", action="append", help="dir to glob checkpoints under")
    p.add_argument("--ckpt-glob", default=None,
                   help="glob within --ckpt-dir (default: full_v1_seed*/ckpt_update_00500.pt)")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=cmd_evaluate)

    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()