from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class Detection:
    candidate_id: int
    detection_time_us: int
    confidence: float


class SyntheticDetector:
    """Fires only on samples marked is_event=True. Zero latency, confidence 1.

    Replacement by an ML detector preserves this interface; `observe` returns
    a Detection or None. This detector sees only what a real detector sees:
    the current sample, no labels, no future.
    """

    def __init__(self):
        self._next_id = 0

    def observe(self, t_us: int, is_event: bool, sample_id: int) -> Optional[Detection]:
        if not is_event:
            return None
        self._next_id += 1
        return Detection(
            candidate_id=self._next_id,
            detection_time_us=t_us,
            confidence=1.0,
        )