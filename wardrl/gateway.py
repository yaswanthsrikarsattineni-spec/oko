from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Optional, Callable
from .types import Message, MsgType, GwState
from .detector import SyntheticDetector, Detection
from .energy import BatteryState, BatteryParams, step as battery_step


@dataclass
class GatewayConfig:
    routine_payload_bits: int = 512
    alert_payload_bits: int = 256
    routine_sample_interval_us: int = 100_000
    escalation_dwell_us: int = 500_000
    recovery_dwell_us: int = 1_000_000
    sense_energy_j: float = 1e-6
    detect_energy_j: float = 1e-6
    tx_energy_per_bit_j: float = 1e-9


class Gateway:
    def __init__(
        self,
        gw_id: int,
        ap_id: int,
        stream_ids: tuple,
        battery: BatteryState,
        cfg: GatewayConfig,
        detector: SyntheticDetector,
        run_id: str,
    ):
        self.id = gw_id
        self.ap_id = ap_id
        self.stream_ids = stream_ids
        self.battery = battery
        self.cfg = cfg
        self.detector = detector
        self.run_id = run_id
        self.state: GwState = GwState.ROUTINE
        self.state_since_us: int = 0
        self.queue: list[Message] = []
        self._next_msg_id = 0
        self.alerts_sent: int = 0
        self.routine_sent: int = 0

    def next_message_id(self) -> int:
        self._next_msg_id += 1
        return self._next_msg_id

    def make_routine(self, t_us: int) -> Optional[Message]:
        if not self._can_spend(self.cfg.sense_energy_j + self.cfg.detect_energy_j):
            return None
        self._spend(self.cfg.sense_energy_j)
        self._spend(self.cfg.detect_energy_j)
        msg = Message(
            run_id=self.run_id,
            gateway_id=self.id,
            message_id=self.next_message_id(),
            stream_ids=tuple(self.stream_ids),
            msg_type=MsgType.ROUTINE,
            generation_time_us=t_us,
            capture_time_us=t_us,
            payload_bits=self.cfg.routine_payload_bits,
        )
        self.queue.append(msg)
        self.routine_sent += 1
        return msg

    def make_alert_from_event(self, t_us: int, stream_id: int) -> Optional[Message]:
        det = self.detector.observe(t_us, is_event=True, sample_id=stream_id)
        if det is None:
            return None
        self._enter_escalated(t_us)
        msg = Message(
            run_id=self.run_id,
            gateway_id=self.id,
            message_id=self.next_message_id(),
            stream_ids=(stream_id,),
            msg_type=MsgType.ALERT,
            generation_time_us=t_us,
            capture_time_us=t_us,
            payload_bits=self.cfg.alert_payload_bits,
            candidate_id=det.candidate_id,
            detection_time_us=det.detection_time_us,
        )
        self.queue.append(msg)
        self.alerts_sent += 1
        return msg

    def next_pending(self) -> Optional[Message]:
        if not self.queue:
            return None
        self.queue.sort(key=lambda m: (0 if m.msg_type == MsgType.ALERT else 1,
                                       m.generation_time_us,
                                       m.message_id))
        return self.queue[0]

    def on_ack(self, message_id: int) -> None:
        self.queue = [m for m in self.queue if m.message_id != message_id]

    def note_transmission_attempt(self, payload_bits: int) -> bool:
        cost = self.cfg.tx_energy_per_bit_j * payload_bits
        if not self._can_spend(cost):
            return False
        self._spend(cost)
        return True

    def tick_state(self, t_us: int) -> None:
        if self.state == GwState.ESCALATED and t_us - self.state_since_us >= self.cfg.escalation_dwell_us:
            self.state = GwState.RECOVERY
            self.state_since_us = t_us
        elif self.state == GwState.RECOVERY and t_us - self.state_since_us >= self.cfg.recovery_dwell_us:
            self.state = GwState.ROUTINE
            self.state_since_us = t_us

    def _enter_escalated(self, t_us: int) -> None:
        self.state = GwState.ESCALATED
        self.state_since_us = t_us

    def _can_spend(self, joules: float) -> bool:
        return self.battery.level_j >= joules

    def _spend(self, joules: float) -> None:
        self.battery.level_j = max(0.0, self.battery.level_j - joules)