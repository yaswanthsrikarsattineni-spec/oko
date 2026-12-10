from __future__ import annotations
from dataclasses import dataclass, field
from .types import EventRef
from .channel import Blocker


@dataclass
class Scenario:
    name: str
    duration_us: int
    events: list[tuple[int, int, int, int]]  # (onset_us, patient_id, stream_id, deadline_us)
    blockages: list[Blocker] = field(default_factory=list)
    depleted_gateways: set[int] = field(default_factory=set)
    force_mac_loss_gateways: set[int] = field(default_factory=set)
    force_ack_loss_first_alert_attempt: set[int] = field(default_factory=set)
    backhaul_loss_prob: float = 0.0
    mac_loss_prob: float = 0.0
    ris_codes: dict[int, tuple] = field(default_factory=lambda: {1: (0, 0), 2: (0, 0)})
    seed: int = 0


def make_all() -> list[Scenario]:
    return [
        Scenario(
            name="on_time_alert",
            duration_us=200_000,
            events=[(1_000, 5, 20, 100_000)],
        ),
        Scenario(
            name="genuine_miss",
            duration_us=200_000,
            events=[(1_000, 5, 20, 100_000)],
            force_mac_loss_gateways={5},
        ),
        Scenario(
            name="two_simultaneous_alerts",
            duration_us=200_000,
            events=[(1_000, 3, 10, 150_000), (1_000, 8, 30, 150_000)],
        ),
        Scenario(
            name="routine_third_ap",
            duration_us=300_000,
            events=[(1_000, 3, 10, 150_000)],
        ),
        Scenario(
            name="depleted_gateway",
            duration_us=200_000,
            events=[(1_000, 5, 20, 100_000)],
            depleted_gateways={5},
        ),
        Scenario(
            name="blocked_link",
            duration_us=200_000,
            events=[(1_000, 8, 30, 100_000)],
            blockages=[Blocker(lo=(9.8, 3.5, 0.0), hi=(10.2, 3.8, 2.5))],
            force_mac_loss_gateways={8},
        ),
        Scenario(
            name="lost_ack_duplicate",
            duration_us=300_000,
            events=[(1_000, 5, 20, 200_000)],
            force_ack_loss_first_alert_attempt={5},
        ),
        Scenario(
            name="before_notification_invariance",
            duration_us=200_000,
            events=[(50_000, 5, 20, 150_000)],
        ),
    ]


def hidden_event_variant() -> Scenario:
    """Same trace as before_notification_invariance but without the event flag."""
    return Scenario(
        name="before_notification_hidden",
        duration_us=200_000,
        events=[],
    )