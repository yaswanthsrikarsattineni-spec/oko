from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Optional
from .types import Message, ReceiptRecord, MsgType
from .event_engine import EventEngine


@dataclass
class StreamState:
    last_generation_us: int = -1
    last_arrival_us: int = -1


class Server:
    """Hospital intake with idempotent dedup and per-stream freshness.

    Dedup key: (run_id, gateway_id, message_id). Repeated arrivals return
    duplicate=True and do not refresh freshness.
    """

    def __init__(self, engine: EventEngine, run_id: str, receipt_delay_us: int = 1000,
                 use_capture_time: bool = False):
        self.use_capture_time = use_capture_time
        self.engine = engine
        self.run_id = run_id
        self.receipt_delay_us = receipt_delay_us
        self._seen: set = set()
        self.streams: dict[int, StreamState] = {sid: StreamState() for sid in range(1, 121)}
        self.receipt_log: list = []
        self._on_receipt: Optional[Callable[[ReceiptRecord], None]] = None

    def set_receipt_callback(self, cb: Callable[[ReceiptRecord], None]) -> None:
        self._on_receipt = cb

    def intake(self, msg: Message) -> ReceiptRecord:
        key = (msg.run_id, msg.gateway_id, msg.message_id)
        duplicate = key in self._seen
        arrival = self.engine.now_us
        if not duplicate:
            self._seen.add(key)
            sample_time = msg.capture_time_us if self.use_capture_time else msg.generation_time_us
            for sid in msg.stream_ids:
                st = self.streams[sid]
                if sample_time > st.last_generation_us:
                    st.last_generation_us = sample_time
                    st.last_arrival_us = arrival
        rec = ReceiptRecord(
            run_id=msg.run_id,
            gateway_id=msg.gateway_id,
            message_id=msg.message_id,
            msg_type=msg.msg_type.value,
            generation_time_us=msg.generation_time_us,
            server_arrival_us=arrival,
            duplicate=duplicate,
            stream_ids=tuple(msg.stream_ids),
        )
        self.receipt_log.append(rec)
        if self._on_receipt is not None:
            self.engine.schedule(
                arrival + self.receipt_delay_us,
                self._on_receipt, rec,
                priority=0,
            )
        return rec

    def freshness_us(self, stream_id: int, now_us: int) -> int:
        st = self.streams[stream_id]
        if st.last_generation_us < 0:
            return now_us
        return now_us - st.last_generation_us