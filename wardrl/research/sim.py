"""Integrated development simulator. Time is integer microseconds, energy is joules."""
import hashlib
from collections import defaultdict, deque
from dataclasses import dataclass

from ..channel import bpsk_packet_success, noise_power_w
from ..detector import SyntheticDetector
from ..event_engine import EventEngine
from ..physics_config import PhysicsConfig
from ..rectenna import RectennaParams
from ..server import Server
from ..topology import build, writer_rotation
from ..types import Message, MsgType
from .metrics import Outcomes
from .radio import Radio


@dataclass(frozen=True)
class Action:
    # One patient per time slot; zero leaves that slot idle.
    slots: tuple = ()
    charge_fraction: float = 0.
    panel_code: int = 0
    # (patient, first 5 MHz unit, number of contiguous units)
    units: tuple = ()


class IntegratedWard:
    epoch_us = 50_000
    slot_count = 8
    data_us = 512
    sense_j = 2e-6
    listen_w = .015

    def __init__(self, cfg, events=(), blockers=(), seed=0, enabled=(True, True),
                 initial_j=None, ap_noise_w=None, coexistence=False):
        self.t = build(cfg)
        self.cfg = cfg
        self.phys = PhysicsConfig.from_open(cfg.open)
        self.radio = Radio(self.t, self.phys, blockers)
        self.rectenna = RectennaParams.from_physics(self.phys)
        self.engine = EventEngine()
        self.server = Server(self.engine, "research", use_capture_time=True)
        self.ap_noise_w = dict(ap_noise_w or {})
        self.coexistence = coexistence
        self._pending_tx = {}
        self.units = {}
        self.seed = seed
        self.enabled = tuple(enabled)
        self.codes = tuple(0 if active else None for active in enabled)
        self.detector = SyntheticDetector()
        self.patients = {p.id: p for p in self.t["patients"]}
        self.energy = dict.fromkeys(self.patients, self.phys.battery_capacity_j)
        self.energy.update(initial_j or {})
        if set(self.energy) != set(self.patients) or not all(
                0 <= v <= self.phys.battery_capacity_j for v in self.energy.values()):
            raise ValueError("invalid initial battery")
        self.ledger = []
        self.reports = {ap: {} for ap in self.t["association"]}
        self.alerts = defaultdict(deque)
        self.samples = {}
        self.followup_until = {}
        self.attempts = defaultdict(int)
        self.epoch = 0
        self.accounted_us = 0
        self.seq = 0
        self.outcomes = Outcomes(events)
        if len(self.outcomes.events) != len(events):
            raise ValueError("duplicate event ID")
        for e in events:
            if e.stream_id not in self.patients[e.patient_id].streams or e.deadline_us < e.onset_us:
                raise ValueError("invalid event")
            self.engine.schedule(e.onset_us, self._capture, e.patient_id, e)
        self.engine.schedule(0, self._routine)
        self._charging = dict.fromkeys(self.patients, 0.)

    def log(self, kind, **fields):
        self.ledger.append(dict(time_us=self.engine.now_us, kind=kind, **fields))

    def observe(self):
        return {ap: {pid: dict(report, age_us=self.engine.now_us-report["capture_us"])
                     for pid, report in reports.items()} for ap, reports in self.reports.items()}

    def _settle(self):
        now = self.engine.now_us
        dt = (now - self.accounted_us) / 1e6
        if not dt:
            return
        for pid, dc in self._charging.items():
            before = self.energy[pid]
            generated = dc * dt
            leakage = min(before + generated, self.phys.battery_leakage_w * dt)
            overflow = max(0., before + generated - leakage - self.phys.battery_capacity_j)
            self.energy[pid] = before + generated - leakage - overflow
            self.log("storage", pid=pid, start_us=self.accounted_us, before_j=before,
                     dc_j=generated, leakage_j=leakage, overflow_j=overflow, after_j=self.energy[pid])
        self.accounted_us = now

    def _spend(self, pid, cost, operation):
        self._settle()
        before = self.energy[pid]
        ok = before >= max(cost, self.phys.battery_cold_start_j)
        if ok:
            self.energy[pid] -= cost
        self.log("expenditure", pid=pid, operation=operation, outage=not ok,
                 before_j=before, spent_j=cost if ok else 0., after_j=self.energy[pid])
        return ok

    def _capture(self, pid, event=None):
        if not self._spend(pid, self.sense_j, "sense"):
            return
        now = self.engine.now_us
        self.seq += 1
        detection = self.detector.observe(now, event is not None, self.seq)
        streams = (event.stream_id,) if detection else self.patients[pid].streams
        msg = Message("research", pid, self.seq, streams,
                      MsgType.ALERT if detection else MsgType.ROUTINE, now, now,
                      256 if detection else 512, event.event_id if detection else None)
        if detection:
            self.alerts[pid].append(msg)
            self.followup_until[pid] = now + 100000
            self.log("local_detection", pid=pid, event=event.event_id, message_id=msg.message_id)
        else:
            self.samples[pid] = msg

    def _routine(self):
        for pid in self.patients:
            self._capture(pid)
        period = round(self.cfg.open["routine_sample_interval_ms"] * 1000)
        self.engine.schedule(self.engine.now_us + period, self._routine)

    def _charge(self, actions, duration_us):
        self._settle()
        band = "2.4GHz"
        powers = {ap: a.charge_fraction * self.phys.eirp_linear_w(band)
                  for ap, a in actions.items()}
        for ap, power in powers.items():
            self.log("charging_tx", ap=ap, watts=power, joules=power*duration_us/1e6)
        for pid in self.patients:
            incident = {ap: self.radio.power(ap, pid, band, self.codes, watts)
                        for ap, watts in powers.items() if watts}
            total = sum(incident.values())
            self._charging[pid] = self.rectenna.dc_power_w(total)
            self.log("rectenna", pid=pid, incident_w=total, from_ap_w=incident,
                     dc_w=self._charging[pid])

    def step(self, actions):
        start = self.engine.now_us
        if set(actions) != set(self.t["association"]):
            raise ValueError("one action per AP required")
        for ap, action in actions.items():
            if len(action.slots) > self.slot_count or any(
                    pid and pid not in self.t["association"][ap] for pid in action.slots):
                raise ValueError("invalid serving grant")
            if not 0 <= action.charge_fraction <= 1 or not 0 <= action.panel_code < self.phys.panel_codebook_size:
                raise ValueError("invalid power or panel action")
            if any(pid not in self.t["association"][ap] or width not in (1,2,4)
                   or lo < 0 or lo+width > 4 for pid,lo,width in action.units):
                raise ValueError("invalid patient RU")
        self.units = {pid:(lo,width) for action in actions.values() for pid,lo,width in action.units}
        writers = writer_rotation(self.epoch)
        target = tuple(actions[writers[i]].panel_code if self.enabled[i-1] else None
                       for i in (1, 2))
        changed = [i for i in range(2) if target[i] != self.codes[i]]
        self.log("panels", writers=writers, codes=target)
        if changed:
            # Illustrative controller: 1 µJ and 50 µs mute per physical switch.
            for i in changed:
                self.log("panel_switch", panel=i+1, writer=writers[i+1], joules=1e-6, delay_us=50)
            self.codes = tuple(None if i in changed else k for i,k in enumerate(target))
            self._charge(actions, 50)
            self.engine.schedule(start+50, self._finish_switch, target, actions)
        else:
            self._charge(actions, self.epoch_us)
        # Ten preassigned, grant-free first-alert opportunities, reused across APs.
        for i in range(10):
            group = [pids[i] for pids in self.t["association"].values()]
            self.engine.schedule(start + 100 + i * 600, self._announce, group)
        for i in range(self.slot_count):
            group = [a.slots[i] for a in actions.values() if i < len(a.slots) and a.slots[i]]
            if group:
                offset = (100 + i*600 - int(self.cfg.open["trigger_airtime_us"])
                          if self.coexistence else 7000 + i*1000)
                self.engine.schedule(start + offset, self._control, group)
        self.engine.run_until(start + self.epoch_us)
        self._settle()
        self.epoch += 1
        return self.observe()

    def _finish_switch(self, codes, actions):
        self.codes = codes
        self._charge(actions, self.epoch_us-50)

    def _decode(self, pid, group, down, bits, duration, purpose):
        ap = self.patients[pid].ap_id
        band = "5GHz"
        power = self.phys.eirp_linear_w(band, "ap" if down else "gw")
        desired = self.radio.power(ap, pid, band, self.codes, power)
        lo,width = self._allocation(pid, purpose)
        def overlap(q):
            qlo,qwidth = self._allocation(q,self._pending_purposes.get(q,purpose) if not down else purpose)
            return max(0,min(lo+width,qlo+qwidth)-max(lo,qlo))/4
        desired *= width/4
        interference = sum(overlap(q)*self.radio.power(self.patients[q].ap_id if down else ap,
                                            pid if down else q, band, self.codes, power)
                           for q in group if q != pid)
        if not down:
            interference += self.ap_noise_w.get(ap, 0.)*width/4
        # Constant-PSD repetition-coded BPSK with spectral-overlap interference. Eb/N0 scales by bandwidth/rate.
        bw = self.phys.bandwidth_hz(band)*width/4
        sinr = desired / (interference + noise_power_w(bw, self.phys.noise_figure_db))
        prob = bpsk_packet_success(sinr * bw * duration / (bits * 1e6), bits)
        key = f"{self.seed}/{self.engine.now_us}/{pid}/{purpose}".encode()
        draw = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
        ok = draw < prob
        self.log("radio", pid=pid, ap=ap, purpose=purpose, rx_w=desired,
                 interference_w=interference, sinr=sinr, success_probability=prob,
                 draw=draw, decoded=ok, airtime_us=duration, bits=bits, bandwidth_hz=bw, first_unit=lo)
        return ok

    def _allocation(self, pid, purpose):
        return self.units.get(pid,(0,4)) if purpose=="scheduled" else (0,4)

    def _control(self, group):
        duration = int(self.cfg.open["trigger_airtime_us"])
        ready = []
        for pid in group:
            ap = self.patients[pid].ap_id
            self.log("grant", ap=ap, pid=pid, priority=pid in self.reports[ap] and
                     self.reports[ap][pid]["alert"], control_us=duration, allocated_bandwidth_hz=self.phys.bandwidth_hz("5GHz")*self._allocation(pid,"scheduled")[1]/4,
                     ap_tx_j=self.phys.eirp_linear_w("5GHz")*duration/1e6)
            if self._spend(pid, self.listen_w*duration/1e6, "listen") and self._decode(
                    pid, group, True, 64, duration, "control"):
                ready.append(pid)
        self.engine.schedule(self.engine.now_us + duration, self._scheduled, ready)

    def _scheduled(self, group):
        # Synthetic on-demand follow-up sample in the 100 ms after local detection.
        for pid in group:
            if self.coexistence and pid not in self.samples and self.engine.now_us < self.followup_until.get(pid,0):
                self._capture(pid)
        self._uplink({pid: self.samples[pid] for pid in group if pid in self.samples}, "scheduled")

    def _announce(self, group):
        self._uplink({pid: self.alerts[pid][0] for pid in group if self.alerts[pid]}, "announcement")

    def _uplink(self, messages, purpose):
        if not messages:
            return
        if not self._pending_tx:
            self.engine.schedule(self.engine.now_us,self._transmit_batch,priority=1)
        for pid,msg in messages.items():
            # A local urgent announcement supersedes a simultaneous routine grant.
            if pid not in self._pending_tx or purpose=="announcement":
                self._pending_tx[pid] = (msg,purpose)

    def _transmit_batch(self):
        pending,self._pending_tx = self._pending_tx,{}
        messages = {p:m for p,(m,_) in pending.items()}
        self._pending_purposes = {p:k for p,(_,k) in pending.items()}
        tx = self.phys.eirp_linear_w("5GHz", "gw")
        active = [p for p in messages if self._spend(p, tx*self.data_us/1e6*self._allocation(p,self._pending_purposes[p])[1]/4, "uplink")]
        decoded = []
        for pid in active:
            msg = messages[pid]
            self.attempts[msg.message_id] += 1
            ok = self._decode(pid, active, False, msg.payload_bits, self.data_us, self._pending_purposes[pid])
            self.log("attempt", pid=pid, message_id=msg.message_id, capture_us=msg.capture_time_us,
                     attempt=self.attempts[msg.message_id], decoded=ok)
            self.engine.schedule(self.engine.now_us + self.data_us, self._complete, msg, ok)
            if ok:
                decoded.append(msg)
        if decoded:
            self.engine.schedule(self.engine.now_us + self.data_us, self._ack, decoded)

    def _complete(self, msg, ok):
        pid = msg.gateway_id
        ap = self.patients[pid].ap_id
        if ok:
            self.reports[ap][pid] = dict(capture_us=msg.capture_time_us, decode_us=self.engine.now_us,
                                         alert=msg.msg_type == MsgType.ALERT)
            self.log("ap_decode", ap=ap, pid=pid, message_id=msg.message_id,
                     report_age_us=self.engine.now_us-msg.capture_time_us)
            self.engine.schedule(self.engine.now_us + int(self.cfg.open["backhaul_delay_us"]),
                                 self._receive, msg)
        elif self.attempts[msg.message_id] > int(self.cfg.open["mac_max_retries"]):
            self._retire(msg)

    def _ack(self, messages):
        duration = int(self.cfg.open["ack_airtime_us"])
        group = [m.gateway_id for m in messages]
        for msg in messages:
            pid = msg.gateway_id
            self.log("ack_tx", pid=pid, ap=self.patients[pid].ap_id,
                     ap_tx_j=self.phys.eirp_linear_w("5GHz")*duration/1e6)
            ok = self._spend(pid, self.listen_w*duration/1e6, "ack_listen") and self._decode(
                pid, group, True, 32, duration, "ack")
            if ok or self.attempts[msg.message_id] > int(self.cfg.open["mac_max_retries"]):
                self.engine.schedule(self.engine.now_us + duration, self._retire, msg)

    def _retire(self, msg):
        pid = msg.gateway_id
        if msg.msg_type == MsgType.ALERT:
            self.alerts[pid].popleft()
        elif self.samples.get(pid) == msg:
            del self.samples[pid]

    def _receive(self, msg):
        receipt = self.server.intake(msg)
        self.outcomes.receive(msg, receipt)
        self.log("server_receipt", pid=msg.gateway_id, message_id=msg.message_id,
                 duplicate=receipt.duplicate, capture_us=msg.capture_time_us, event=msg.candidate_id)
