from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class MsgType(str, Enum):
    ROUTINE = "routine"
    ALERT = "alert"


class GwState(str, Enum):
    ROUTINE = "routine"
    ESCALATED = "escalated"
    RECOVERY = "recovery"


@dataclass(frozen=True)
class Message:
    run_id: str
    gateway_id: int
    message_id: int
    stream_ids: tuple
    msg_type: MsgType
    generation_time_us: int
    capture_time_us: int
    payload_bits: int
    candidate_id: Optional[int] = None
    detection_time_us: Optional[int] = None
    attempt: int = 0


@dataclass
class GrantRecord:
    run_id: str
    ap_id: int
    gateway_id: int
    message_id: int
    grant_time_us: int
    uplink_start_us: int
    uplink_end_us: int
    ack_end_us: int


@dataclass
class TransmissionRecord:
    run_id: str
    ap_id: int
    gateway_id: int
    message_id: int
    msg_type: str
    tx_start_us: int
    tx_end_us: int
    decoded: bool
    ack_ok: bool
    attempt: int
    reason: str = ""


@dataclass
class ReceiptRecord:
    run_id: str
    gateway_id: int
    message_id: int
    msg_type: str
    generation_time_us: int
    server_arrival_us: int
    duplicate: bool
    stream_ids: tuple


@dataclass(frozen=True)
class EventRef:
    event_id: int
    patient_id: int
    stream_id: int
    onset_us: int
    deadline_us: int