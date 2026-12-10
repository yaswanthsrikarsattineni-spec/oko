"""Three-agent ward environment.

Stage 7.0 adds per-episode energy accounting (spent, harvested) to the info
dict. No behavioural change; no config change; smoke receipt unaffected.
"""
from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .config import WardConfig
from .physics_config import PhysicsConfig
from .topology import build
from .ris import RisPanel, Codebook, RisState
from .channel import Blocker, direct_link, received_power_w, noise_power_w, snr_linear
from .energy import BatteryParams, BatteryState


OBS_DIM = 89
ACTION_DIMS = (4, 4, 16, 3)
ACTION_MASK_LEN = sum(ACTION_DIMS)
N_AGENTS = 3
EPOCH_US = 50_000
N_EPOCHS = 200
STALENESS_BUDGET_US = 500_000
ROUTINE_PROB = 0.4
N_STREAMS = 120


def _one_hot(v: int, n: int) -> list[float]:
    out = [0.0] * n
    if 0 <= v < n:
        out[v] = 1.0
    return out


@dataclass
class GatewayReport:
    battery_j: float
    queue_size_alerts: int
    queue_size_routine: int
    priority: int
    valid: bool


@dataclass
class GatewayTrack:
    queue_alerts: list = field(default_factory=list)
    queue_routine: list = field(default_factory=list)
    last_priority: int = 0
    age_of_oldest_alert_us: int = 0
    last_delivered_age_us: int = 0
    last_snr_lin: float = 0.0
    valid: bool = False
    reported: Optional[GatewayReport] = None
    reported_pending: Optional[GatewayReport] = None


class WardEnv:
    def __init__(self, cfg: WardConfig, seed: int = 0,
                 patient_whitelist: Optional[set[int]] = None):
        self.cfg = cfg
        self.seed = seed
        self.patient_whitelist = patient_whitelist
        self.phys = PhysicsConfig.from_open(cfg.open)
        self.t = build(cfg)

        self.panels = [RisPanel.build(r, self.phys) for r in self.t["ris"]]
        self.codebooks = {p.ris.id: Codebook(p, self.phys) for p in self.panels}

        self.ap_to_pid = {ap.id: [p.id for p in self.t["patients"] if p.ap_id == ap.id]
                          for ap in self.t["aps"]}
        self.pid_to_ap = {p.id: p.ap_id for p in self.t["patients"]}
        self.pid_to_gw = {p.id: p.gateway for p in self.t["patients"]}
        self.pid_to_streams = {p.id: p.streams for p in self.t["patients"]}

        o = cfg.open
        self._events_per_episode = int(o.get("env_events_per_episode", 12))
        self._burst_size = int(o.get("env_burst_size", 1))
        self._burst_localize = bool(o.get("env_burst_localize", False))
        self._alert_deadline_us = int(o.get("env_alert_deadline_us", 500_000))
        self._blocked_fraction = float(o.get("env_blocked_event_fraction", 0.0))
        opts = o.get("env_grant_options", [1, 2, 4, 8])
        if isinstance(opts, str):
            opts = [int(x) for x in opts.split(",")]
        self._grant_options = [int(x) for x in opts]
        self._alpha_staleness_per_s = float(o.get("env_alpha_staleness_per_second", 1.0))
        self._lyapunov_scale = float(o.get("env_lyapunov_scale", 0.1))
        self._lyapunov_delta = float(o.get("env_lyapunov_delta", 0.1))
        self._lyapunov_z_max = float(o.get("env_lyapunov_z_max", 10.0))

        if len(self._grant_options) != 4:
            raise ValueError(f"env_grant_options must have 4 entries, got {self._grant_options}")
        if self._burst_size < 1:
            raise ValueError(f"env_burst_size must be >= 1, got {self._burst_size}")
        if self._burst_size > 0 and self._events_per_episode % self._burst_size != 0:
            raise ValueError("env_events_per_episode must be divisible by env_burst_size")

        self.max_steps = N_EPOCHS

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.np_rng = np.random.default_rng(self.seed)
        self.epoch = 0
        self.time_us = 0

        self.battery_params = BatteryParams(
            capacity_j=self.phys.battery_capacity_j,
            cold_start_j=self.phys.battery_cold_start_j,
            leakage_w=self.phys.battery_leakage_w,
        )
        self.batteries: dict[int, BatteryState] = {
            pid: BatteryState(level_j=self.phys.battery_capacity_j, params=self.battery_params)
            for pid in range(1, 31)
        }
        self.tracks: dict[int, GatewayTrack] = {pid: GatewayTrack() for pid in range(1, 31)}
        self.stream_last_delivered_us: dict[int, int] = {sid: -1 for sid in range(1, 121)}
        self.alerts_total = 0
        self.alerts_received = 0
        self.alerts_missed = 0
        self.routine_generated = 0
        self.lyapunov_z = [0.0] * N_STREAMS
        self.energy_spent_j = 0.0
        self.energy_harvested_j = 0.0

        self.ris_states = {pid: RisState(pid, k_2p4=0, k_5=0, active=True) for pid in (1, 2)}

        allowed_patients = (sorted(self.patient_whitelist)
                            if self.patient_whitelist is not None
                            else list(range(1, 31)))
        if not allowed_patients:
            raise ValueError("patient_whitelist is empty")

        self.event_schedule = []
        n_bursts = self._events_per_episode // self._burst_size
        for _ in range(n_bursts):
            onset = self.rng.randint(2, N_EPOCHS - 20) * EPOCH_US
            if self._burst_size == 1:
                pid = self.rng.choice(allowed_patients)
                sid = self.pid_to_streams[pid][0]
                blocked = self.rng.random() < self._blocked_fraction
                self.event_schedule.append((onset, pid, sid, blocked))
            else:
                if self._burst_localize:
                    ap_choice = self.rng.choice([1, 2, 3])
                    ap_patients = [p for p in allowed_patients if self.pid_to_ap[p] == ap_choice]
                    if not ap_patients:
                        continue
                    chosen = (self.rng.sample(ap_patients, self._burst_size)
                              if len(ap_patients) >= self._burst_size
                              else [self.rng.choice(ap_patients) for _ in range(self._burst_size)])
                else:
                    chosen = [self.rng.choice(allowed_patients) for _ in range(self._burst_size)]
                for pid in chosen:
                    sid = self.pid_to_streams[pid][0]
                    blocked = self.rng.random() < self._blocked_fraction
                    self.event_schedule.append((onset, pid, sid, blocked))
        self.event_schedule.sort()
        self._next_msg_id = 0

        for pid in range(1, 31):
            init = GatewayReport(
                battery_j=self.batteries[pid].level_j,
                queue_size_alerts=0, queue_size_routine=0,
                priority=0, valid=False,
            )
            self.tracks[pid].reported = init
            self.tracks[pid].reported_pending = init

        self._staleness_at_epoch_start = self._mean_staleness()
        return self._observe(), {a: {"action_mask": self._action_mask(a)} for a in self.agents}

    @property
    def agents(self) -> list[str]:
        return ["ap1", "ap2", "ap3"]

    @property
    def agent_to_ap(self) -> dict[str, int]:
        return {"ap1": 1, "ap2": 2, "ap3": 3}

    @property
    def obs_dim(self) -> int:
        return OBS_DIM

    @property
    def action_dims(self):
        return ACTION_DIMS

    @property
    def action_mask_len(self) -> int:
        return ACTION_MASK_LEN

    def step(self, actions: dict):
        for pid in range(1, 31):
            tr = self.tracks[pid]
            if tr.reported_pending is not None:
                tr.reported = tr.reported_pending

        writers = self._writer_map()
        for agent_name, ap_id in self.agent_to_ap.items():
            _, _, ris_code, _ = actions[agent_name]
            for ris_id, writer_ap in writers.items():
                if writer_ap == ap_id:
                    self.ris_states[ris_id].k_2p4 = ris_code
                    self.ris_states[ris_id].k_5 = ris_code

        for pid in range(1, 31):
            if self.rng.random() < ROUTINE_PROB:
                self._next_msg_id += 1
                self.tracks[pid].queue_routine.append((self._next_msg_id, self.time_us))
                self.routine_generated += 1

        while self.event_schedule and self.event_schedule[0][0] <= self.time_us + EPOCH_US:
            onset, pid, sid, blocked = self.event_schedule.pop(0)
            self.alerts_total += 1
            self._next_msg_id += 1
            self.tracks[pid].queue_alerts.append(
                (self._next_msg_id, onset, onset + self._alert_deadline_us, sid, blocked)
            )

        alerts_this_epoch = 0
        for agent_name, ap_id in self.agent_to_ap.items():
            ru_t, power_bin, _, priority = actions[agent_name]
            grants_per_epoch = self._grant_options[ru_t]
            charge_j = self._charge_joules(power_bin)
            for pid in self.ap_to_pid[ap_id]:
                b = self.batteries[pid]
                old = b.level_j
                b.level_j = min(b.params.capacity_j, old + charge_j)
                self.energy_harvested_j += (b.level_j - old)

            candidates = []
            for pid in self.ap_to_pid[ap_id]:
                track = self.tracks[pid]
                for qa in track.queue_alerts:
                    candidates.append((0, pid, qa))
                if priority >= 1:
                    for qr in track.queue_routine:
                        candidates.append((1, pid, qr))
            candidates.sort(key=lambda c: (c[0], c[2][1]))

            served = 0
            for kind, pid, entry in candidates:
                if served >= grants_per_epoch:
                    break
                ok = self._attempt_service(ap_id, pid, kind, entry)
                served += 1
                if kind == 0 and ok:
                    alerts_this_epoch += 1

        for pid in range(1, 31):
            tr = self.tracks[pid]
            new_q = []
            for (msg_id, gen, deadline, sid, blocked) in tr.queue_alerts:
                if self.time_us + EPOCH_US > deadline:
                    self.alerts_missed += 1
                else:
                    new_q.append((msg_id, gen, deadline, sid, blocked))
            tr.queue_alerts = new_q

        self.time_us += EPOCH_US
        self.epoch += 1

        for pid in range(1, 31):
            tr = self.tracks[pid]
            tr.reported_pending = GatewayReport(
                battery_j=self.batteries[pid].level_j,
                queue_size_alerts=len(tr.queue_alerts),
                queue_size_routine=len(tr.queue_routine),
                priority=tr.last_priority,
                valid=tr.valid,
            )

        staleness_now = self._mean_staleness()
        staleness_delta_us = max(0.0, staleness_now - self._staleness_at_epoch_start)
        self._staleness_at_epoch_start = staleness_now
        staleness_delta_s = staleness_delta_us / 1e6

        lyapunov_penalty = 0.0
        for sid in range(1, 121):
            last = self.stream_last_delivered_us[sid]
            age_us = (self.time_us - last) if last >= 0 else self.time_us
            v = 1.0 if age_us > STALENESS_BUDGET_US else 0.0
            idx = sid - 1
            self.lyapunov_z[idx] = max(
                0.0, min(self._lyapunov_z_max,
                         self.lyapunov_z[idx] + v - self._lyapunov_delta))
            lyapunov_penalty += self.lyapunov_z[idx] * (v - self._lyapunov_delta)
        lyapunov_penalty /= N_STREAMS

        reward = (float(alerts_this_epoch)
                  - self._alpha_staleness_per_s * staleness_delta_s
                  - self._lyapunov_scale * lyapunov_penalty)
        assert math.isfinite(reward), f"non-finite reward: {reward}"

        done = self.epoch >= self.max_steps
        rewards = {a: reward for a in self.agents}
        terminations = {a: done for a in self.agents}
        truncations = {a: False for a in self.agents}
        info = {
            a: {
                "action_mask": self._action_mask(a),
                "alerts_delivered_this_epoch": alerts_this_epoch,
                "alerts_total": self.alerts_total,
                "alerts_missed": self.alerts_missed,
                "staleness_mean_us": staleness_now,
                "lyapunov_penalty": lyapunov_penalty,
                "lyapunov_mean_z": sum(self.lyapunov_z) / N_STREAMS,
                "energy_spent_j": self.energy_spent_j,
                "energy_harvested_j": self.energy_harvested_j,
            }
            for a in self.agents
        }
        return self._observe(), rewards, terminations, truncations, info

    def _observe(self) -> dict:
        writers = self._writer_map()
        out = {}
        for agent_name, ap_id in self.agent_to_ap.items():
            feats = []
            for pid in self.ap_to_pid[ap_id]:
                track = self.tracks[pid]
                r = track.reported
                cap = max(self.batteries[pid].params.capacity_j, 1e-9)
                if r is None:
                    feats.extend([0.0] * 8)
                else:
                    feats.extend([
                        r.battery_j / cap,
                        min(r.queue_size_alerts + r.queue_size_routine, 20) / 20.0,
                        min(r.queue_size_alerts, 5) / 5.0,
                        min(r.queue_size_routine, 20) / 20.0,
                        r.priority / 2.0,
                        min(track.age_of_oldest_alert_us, 500_000) / 500_000.0,
                        min(track.last_delivered_age_us, 500_000) / 500_000.0,
                        1.0 if r.valid else 0.0,
                    ])
            feats.extend([
                self.epoch / self.max_steps,
                *_one_hot(writers[1] - 1, 3),
                *_one_hot(writers[2] - 1, 3),
                0.0,
                0.0,
            ])
            assert len(feats) == OBS_DIM, f"{agent_name} obs len {len(feats)} != {OBS_DIM}"
            out[agent_name] = np.asarray(feats, dtype=np.float32)
        return out

    def _action_mask(self, agent_name: str) -> np.ndarray:
        ap_id = self.agent_to_ap[agent_name]
        writers = self._writer_map()
        m_ru = [True] * 4
        m_pw = [True] * 4
        owns_panel = any(w == ap_id for w in writers.values())
        m_ris = [True] * 16 if owns_panel else [True] + [False] * 15
        m_pri = [True] * 3
        return np.asarray(m_ru + m_pw + m_ris + m_pri, dtype=bool)

    def _writer_map(self) -> dict[int, int]:
        k = self.epoch % 3
        return {1: k + 1, 2: ((k + 1) % 3) + 1}

    def _charge_joules(self, power_bin: int) -> float:
        base = 0.005
        return base * [0.0, 0.25, 0.5, 1.0][power_bin]

    def _attempt_service(self, ap_id: int, pid: int, kind: int, entry: tuple) -> bool:
        track = self.tracks[pid]
        b = self.batteries[pid]
        gw_pos = np.array(self.pid_to_gw[pid], dtype=float)
        ap_pos = np.array(next(a.position for a in self.t["aps"] if a.id == ap_id), dtype=float)
        band = "5GHz"
        eirp = self.phys.eirp_linear_w(band, source="gw")
        h = direct_link(ap_pos, gw_pos, band, self.phys, [])
        p_rx = received_power_w(eirp, h)
        n_w = noise_power_w(self.phys.bandwidth_hz(band), self.phys.noise_figure_db)
        snr = snr_linear(p_rx, n_w)

        if kind == 0:
            msg_id, gen, deadline, sid, blocked = entry
        else:
            msg_id, gen = entry
            blocked = False

        payload_bits = 512 if kind == 1 else 256
        cost = 1e-9 * payload_bits
        if b.level_j < cost:
            return False
        b.level_j = max(0.0, b.level_j - cost)
        self.energy_spent_j += cost

        if blocked:
            if kind == 0:
                self.alerts_missed += 1
                track.queue_alerts = [x for x in track.queue_alerts if x[0] != msg_id]
            else:
                track.queue_routine = [x for x in track.queue_routine if x[0] != msg_id]
            return False

        track.last_snr_lin = snr
        track.valid = True

        if kind == 0:
            track.queue_alerts = [x for x in track.queue_alerts if x[0] != msg_id]
            self.alerts_received += 1
            self.stream_last_delivered_us[sid] = self.time_us + EPOCH_US
        else:
            track.queue_routine = [x for x in track.queue_routine if x[0] != msg_id]
            for sid in self.pid_to_streams[pid]:
                self.stream_last_delivered_us[sid] = self.time_us + EPOCH_US

        track.last_priority = 0 if kind == 1 else 1
        return True

    def _mean_staleness(self) -> float:
        now = self.time_us + EPOCH_US
        ages = []
        for sid in range(1, 121):
            last = self.stream_last_delivered_us[sid]
            if last < 0:
                ages.append(min(now, 2_000_000))
            else:
                ages.append(now - last)
        return sum(ages) / len(ages)

    def _mutate_unobservable_truth(self) -> None:
        self.alerts_total = 9999
        self.alerts_missed = 777
        self.event_schedule.clear()

    def _mutate_delayed_truth(self) -> None:
        for pid in self.batteries:
            self.batteries[pid].level_j = 0.1234
            self.tracks[pid].last_priority = 2

    def _pending_events_count(self) -> int:
        return len(self.event_schedule)