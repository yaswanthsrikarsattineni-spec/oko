from __future__ import annotations
from .types import Message, MsgType


def priority_of(msg: Message) -> int:
    """Higher number = higher scheduling priority.

    Alerts before routines; older messages before newer at equal type.
    Deadline-awareness lands in Stage 4 when deadlines are attached to events.
    """
    return 100 if msg.msg_type == MsgType.ALERT else 0


def age_of(msg: Message, now_us: int) -> int:
    return now_us - msg.generation_time_us