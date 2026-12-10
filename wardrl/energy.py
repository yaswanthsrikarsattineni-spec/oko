"""Battery ledger with cold-start, leakage, overflow, and causality."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class BatteryParams:
    capacity_j: float
    cold_start_j: float
    leakage_w: float


@dataclass
class BatteryState:
    level_j: float
    params: BatteryParams

    def is_active(self) -> bool:
        return self.level_j >= self.params.cold_start_j


@dataclass
class BatteryOutcome:
    new_level_j: float
    harvested_j: float
    spent_j: float
    leaked_j: float
    overflow: bool
    outage: bool
    inactive_after: bool


def step(state: BatteryState, harvested_j: float, spent_j: float, dt_s: float) -> BatteryOutcome:
    """Advance one interval.

    - Enforces causality: spent_j > level_j is an outage; no state change.
    - Overflow: capped at capacity and logged.
    - Leakage: leakage_w * dt_s, floored at 0.
    """
    if harvested_j < 0 or spent_j < 0 or dt_s < 0:
        raise ValueError("harvested, spent, and dt must be non-negative")

    cap = state.params.capacity_j
    leak_power = state.params.leakage_w
    leaked = leak_power * dt_s

    if spent_j > state.level_j:
        return BatteryOutcome(
            new_level_j=state.level_j,
            harvested_j=0.0,
            spent_j=0.0,
            leaked_j=0.0,
            overflow=False,
            outage=True,
            inactive_after=not state.is_active(),
        )

    after_spend = state.level_j - spent_j
    after_charge = after_spend + harvested_j
    overflow = after_charge > cap
    capped = min(cap, after_charge)
    final = max(0.0, capped - leaked)

    return BatteryOutcome(
        new_level_j=final,
        harvested_j=harvested_j,
        spent_j=spent_j,
        leaked_j=leaked,
        overflow=overflow,
        outage=False,
        inactive_after=final < state.params.cold_start_j,
    )