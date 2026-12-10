from __future__ import annotations
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np

from .config import WardConfig, LOCKED, PLACEMENT
from .physics_config import PhysicsConfig
from .topology import build
from .ris import RisPanel, Codebook, RisState
from .channel import Blocker, direct_link, received_power_w, noise_power_w, snr_linear
from .energy import BatteryParams, BatteryState
from .event_engine import EventEngine
from .detector import SyntheticDetector
from .server import Server
from .backhaul import Backhaul
from .gateway import Gateway, GatewayConfig
from .mac import Mac, MacConfig
from .heuristic import priority_of
from .ledger import Ledger
from .types import Message, MsgType, GrantRecord, TransmissionRecord, ReceiptRecord
from .scenarios import Scenario


@dataclass
class RunResult:
    run_id: str
    scenario_name: str
    events: list
    receipts: list
    transmissions: list
    grants: list
    server_freshness_us: dict
    observation_log: list
    mac_loss_prob: float


class WardSim:
    def __init__(self, cfg: WardConfig, scenario: Scenario, out_dir: Optional[Path] = None,
                 run_id: Optional[str] = None):
        self.cfg = cfg
        self.scenario = scenario
        self.phys = PhysicsConfig.from_open(cfg.open)
        self.t = build(cfg)
        self.run_id = run_id or f"{scenario.name}_seed{scenario.seed}"
        self.engine = EventEngine()
        self.ledger = Ledger(out_dir, self.run_id) if out_dir else None

        self.rng = random.Random(scenario.seed)
        self.mac_rng = random.Random(scenario.seed * 7919)

        self.panels = [RisPanel.build(r, self.phys) for r in self.t["ris"]]
        self.codebooks = {p.ris.id: Codebook(p, self.phys) for p in self.panels}
        self.ris_states = {
            p.ris.id: RisState(p.ris.id,
                                k_2p4=scenario.ris_codes[p.ris.id][0],
                                k_5=scenario.ris_codes[p.ris.id][1],
                                active=True)
            for p in self.panels
        }

        self.server = Server(self.engine, self.run_id, receipt_delay_us=500)
        self.backhaul = Backhaul(delay_us=1000, loss_prob=scenario.backhaul_loss_prob)
        self.backhaul.set_seed(scenario.seed * 31 + 7)

        self.mac_cfg = MacConfig()
        self.mac = Mac(self.engine, self.mac_cfg, seed=scenario.seed)
        self.mac_loss_prob = scenario.mac_loss_prob

        self.gateways: dict[int, Gateway] = {}
        battery_params = BatteryParams(
            capacity_j=self.phys.battery_capacity_j,
            cold_start_j=self.phys.battery_cold_start_j,
            leakage_w=self.phys.battery_leakage_w,
        )
        gw_cfg = GatewayConfig()
        for p in self.t["patients"]:
            init_e = 0.0 if p.id in scenario.depleted_gateways else self.phys.battery_capacity_j
            battery = BatteryState(level_j=init_e, params=battery_params)
            self.gateways[p.id] = Gateway(
                gw_id=p.id, ap_id=p.ap_id, stream_ids=p.streams,
                battery=battery, cfg=gw_cfg,
                detector=SyntheticDetector(), run_id=self.run_id,
            )

        self.observation_log: list = []
        self._ap_known_events: dict[int, set] = {1: set(), 2: set(), 3: set()}

        self.server.set_receipt_callback(self._on_server_receipt)

        self.transmissions: list = []
        self.grants: list = []
        self._routine_interval_us = gw_cfg.routine_sample_interval_us
        self._forced_mac_loss = set(scenario.force_mac_loss_gateways)
        self._force_ack_loss_first_alert = set(scenario.force_ack_loss_first_alert_attempt)
        self._ack_loss_consumed: set[int] = set()

    def run(self) -> RunResult:
        for (onset_us, pid, sid, deadline_us) in self.scenario.events:
            self.engine.schedule(onset_us, self._handle_event, pid, sid, onset_us, deadline_us, priority=5)
        for gw_id, _gw in self.gateways.items():
            self.engine.schedule(0, self._schedule_routine, gw_id, priority=0)
        self.engine.schedule(0, self._state_tick, priority=0)

        self.engine.run_until(self.scenario.duration_us)

        if self.ledger:
            self.ledger.flush()

        return RunResult(
            run_id=self.run_id,
            scenario_name=self.scenario.name,
            events=self.scenario.events,
            receipts=self.server.receipt_log,
            transmissions=self.transmissions,
            grants=self.grants,
            server_freshness_us={sid: self.server.freshness_us(sid, self.scenario.duration_us)
                                 for sid in range(1, 121)},
            observation_log=list(self.observation_log),
            mac_loss_prob=self.mac_loss_prob,
        )

    def _schedule_routine(self, gw_id: int) -> None:
        gw = self.gateways[gw_id]
        msg = gw.make_routine(self.engine.now_us)
        if msg is not None:
            self._try_send(gw, msg, attempt=1)
        next_t = self.engine.now_us + self._routine_interval_us
        if next_t < self.scenario.duration_us:
            self.engine.schedule(next_t, self._schedule_routine, gw_id)

    def _state_tick(self) -> None:
        for gw in self.gateways.values():
            gw.tick_state(self.engine.now_us)
        next_t = self.engine.now_us + 10_000
        if next_t < self.scenario.duration_us:
            self.engine.schedule(next_t, self._state_tick)

    def _handle_event(self, pid: int, sid: int, onset_us: int, deadline_us: int) -> None:
        gw = self.gateways[pid]
        msg = gw.make_alert_from_event(onset_us, sid)
        if msg is None:
            return
        self._try_send(gw, msg, attempt=1)

    def _try_send(self, gw: Gateway, msg: Message, attempt: int = 1) -> None:
        prio = priority_of(msg)
        self.mac.request(prio, self._execute_grant, gw.id, msg, attempt)

    def _execute_grant(self, gw_id: int, msg: Message, attempt: int) -> None:
        gw = self.gateways[gw_id]
        ap_id = gw.ap_id

        ap_pos = next(a for a in self.t["aps"] if a.id == ap_id).position
        gw_pos = next(p for p in self.t["patients"] if p.id == gw_id).gateway

        blockers = self.scenario.blockages
        tx = np.array(ap_pos, dtype=float)
        rx = np.array(gw_pos, dtype=float)
        band = "5GHz"
        eirp_w = self.phys.eirp_linear_w(band, source="gw")

        h = direct_link(tx, rx, band, self.phys, blockers)
        p_rx = received_power_w(eirp_w, h)
        n_w = noise_power_w(self.phys.bandwidth_hz(band), self.phys.noise_figure_db)
        snr = snr_linear(p_rx, n_w)

        uplink_airtime = self.mac.uplink_airtime_us(msg.payload_bits, snr, self.phys.bandwidth_hz(band))
        trigger_us = self.mac_cfg.trigger_airtime_us
        ack_us = self.mac_cfg.ack_airtime_us
        total = trigger_us + uplink_airtime + ack_us
        start, end = self.mac.reserve(total)

        uplink_start = start + trigger_us
        uplink_end = uplink_start + uplink_airtime
        ack_end = uplink_end + ack_us

        self.grants.append(GrantRecord(
            run_id=self.run_id, ap_id=ap_id, gateway_id=gw_id,
            message_id=msg.message_id, grant_time_us=start,
            uplink_start_us=uplink_start, uplink_end_us=uplink_end, ack_end_us=ack_end,
        ))

        if not gw.note_transmission_attempt(msg.payload_bits):
            self._record_tx(ap_id, gw_id, msg, start, uplink_end, decoded=False,
                            ack_ok=False, attempt=attempt, reason="no_energy")
            return

        forced = gw_id in self._forced_mac_loss
        random_drop = self.mac_rng.random() < self.mac_loss_prob
        decoded = not (forced or random_drop)

        if not decoded:
            self._record_tx(ap_id, gw_id, msg, start, uplink_end, decoded=False,
                            ack_ok=False, attempt=attempt, reason="lost")
            if attempt < self.mac_cfg.max_retries:
                retry_at = self.engine.now_us + self.mac.backoff_for_attempt(attempt)
                self.engine.schedule(retry_at, self._try_send, gw, msg, attempt + 1, priority=5)
            return

        # decoded → AP observes
        self._ap_observe(ap_id, gw_id, msg)

        # ACK loss: only the first ALERT attempt for a selected gateway,
        # consumed at most once per gateway.
        ack_lost = (
            msg.msg_type == MsgType.ALERT
            and gw_id in self._force_ack_loss_first_alert
            and attempt == 1
            and gw_id not in self._ack_loss_consumed
        )
        if ack_lost:
            self._ack_loss_consumed.add(gw_id)
        ack_ok = not ack_lost

        self._record_tx(ap_id, gw_id, msg, start, uplink_end, decoded=True,
                        ack_ok=ack_ok, attempt=attempt,
                        reason="ok" if ack_ok else "ack_lost")

        if ack_ok:
            self.engine.schedule(ack_end + 1, self._on_ack, gw_id, msg.message_id, priority=0)
        else:
            if attempt < self.mac_cfg.max_retries:
                retry_at = self.engine.now_us + self.mac.backoff_for_attempt(attempt)
                self.engine.schedule(retry_at, self._try_send, gw, msg, attempt + 1, priority=5)

        # Forward decoded bits to server regardless of ACK (AP already received them).
        if self.backhaul.deliver_or_drop():
            arrive_at = ack_end + self.backhaul.delay_us
            self.engine.schedule(arrive_at, self._arrive_at_server, msg, priority=0)

    def _on_ack(self, gw_id: int, message_id: int) -> None:
        self.gateways[gw_id].on_ack(message_id)

    def _arrive_at_server(self, msg: Message) -> None:
        self.server.intake(msg)

    def _on_server_receipt(self, rec: ReceiptRecord) -> None:
        if self.ledger:
            self.ledger.append("receipts", rec)

    def _record_tx(self, ap_id, gw_id, msg, start, end, decoded, ack_ok, attempt, reason):
        rec = TransmissionRecord(
            run_id=self.run_id, ap_id=ap_id, gateway_id=gw_id,
            message_id=msg.message_id, msg_type=msg.msg_type.value,
            tx_start_us=start, tx_end_us=end,
            decoded=decoded, ack_ok=ack_ok, attempt=attempt, reason=reason,
        )
        self.transmissions.append(rec)
        if self.ledger:
            self.ledger.append("transmissions", rec)

    def _ap_observe(self, ap_id: int, gw_id: int, msg: Message) -> None:
        entry = (gw_id, msg.msg_type.value, msg.message_id, msg.candidate_id)
        self.observation_log.append((self.engine.now_us, ap_id, entry))
        if msg.candidate_id is not None:
            self._ap_known_events[ap_id].add((gw_id, msg.candidate_id))