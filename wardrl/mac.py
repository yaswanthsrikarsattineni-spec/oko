from __future__ import annotations
import random
from dataclasses import dataclass
from typing import Optional, Callable
from .event_engine import EventEngine


@dataclass
class MacConfig:
    trigger_airtime_us: int = 50
    ack_airtime_us: int = 20
    max_retries: int = 3
    backoff_base_us: int = 200
    backoff_growth: int = 2
    channel_decodable_snr_db: float = 3.0


class Mac:
    """Simplified single-channel grant scheduler.

    One grant at a time across all APs. Highest-priority request wins; ties
    FIFO. Retries reuse the same message id and are logged. Real CSMA/CA and
    ns-3 cross-check land in Stage 4/5.
    """

    def __init__(self, engine: EventEngine, cfg: MacConfig, seed: int = 0):
        self.engine = engine
        self.cfg = cfg
        self.busy_until_us = 0
        self.pending: list = []  # (priority, seq, callback, args)
        self._seq = 0
        self._rng = random.Random(seed)

    def reserve(self, total_airtime_us: int) -> tuple[int, int]:
        start = max(self.engine.now_us, self.busy_until_us)
        end = start + total_airtime_us
        self.busy_until_us = end
        return start, end

    def request(self, priority: int, callback: Callable, *args) -> None:
        self._seq += 1
        self.pending.append((int(priority), self._seq, callback, args))
        self._try_dispatch()

    def _try_dispatch(self) -> None:
        if not self.pending:
            return
        ready_at = max(self.engine.now_us, self.busy_until_us)
        self.engine.schedule(ready_at, self._do_dispatch, priority=-10)

    def _do_dispatch(self) -> None:
        if not self.pending:
            return
        if self.engine.now_us < self.busy_until_us:
            self.engine.schedule(self.busy_until_us, self._try_dispatch, priority=-10)
            return
        self.pending.sort(key=lambda x: (-x[0], x[1]))
        priority, seq, callback, args = self.pending.pop(0)
        callback(*args)

    def backoff_for_attempt(self, attempt: int) -> int:
        return self.cfg.backoff_base_us * (self.cfg.backoff_growth ** max(0, attempt - 1))

    def uplink_airtime_us(self, payload_bits: int, snr_lin: float, bandwidth_hz: float) -> int:
        if snr_lin <= 0:
            return 10 ** 9
        import math
        bits_per_second = bandwidth_hz * math.log2(1.0 + snr_lin)
        if bits_per_second <= 0:
            return 10 ** 9
        return max(1, int(math.ceil(payload_bits * 1e6 / bits_per_second)))