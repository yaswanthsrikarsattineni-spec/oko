from __future__ import annotations
import random
from dataclasses import dataclass


@dataclass
class Backhaul:
    """Wired link between each AP and the hospital server."""
    delay_us: int = 1000
    loss_prob: float = 0.0
    _rng: random.Random = None

    def __post_init__(self):
        if self._rng is None:
            self._rng = random.Random()

    def set_seed(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def deliver_or_drop(self) -> bool:
        return self._rng.random() >= self.loss_prob