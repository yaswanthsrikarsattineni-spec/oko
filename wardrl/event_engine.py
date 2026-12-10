from __future__ import annotations
import heapq


class _Event:
    __slots__ = ("t_us", "priority", "seq", "callback", "args", "cancelled")

    def __init__(self, t_us, priority, seq, callback, args):
        self.t_us = t_us
        self.priority = priority
        self.seq = seq
        self.callback = callback
        self.args = args
        self.cancelled = False

    def __lt__(self, other):
        return (self.t_us, self.priority, self.seq) < (other.t_us, other.priority, other.seq)

    def cancel(self):
        self.cancelled = True


class EventEngine:
    """Deterministic event loop with integer microsecond timestamps.

    Ordering: (t_us asc, priority asc, seq asc). Same-time operations are
    executed in a stable, reproducible order per the spec's Section 11 ordering.
    """

    def __init__(self):
        self._heap = []
        self.now_us = 0
        self._seq = 0

    def schedule(self, t_us, callback, *args, priority=0):
        if t_us < self.now_us:
            raise ValueError(f"schedule in past: t={t_us} < now={self.now_us}")
        ev = _Event(int(t_us), int(priority), self._seq, callback, args)
        self._seq += 1
        heapq.heappush(self._heap, ev)
        return ev

    def run_until(self, t_end_us):
        if t_end_us < self.now_us:
            raise ValueError(f"run_until backwards: {t_end_us} < {self.now_us}")
        while self._heap and self._heap[0].t_us <= t_end_us:
            ev = heapq.heappop(self._heap)
            if ev.cancelled:
                continue
            self.now_us = ev.t_us
            ev.callback(*ev.args)
        self.now_us = t_end_us

    def pending(self):
        return sum(1 for e in self._heap if not e.cancelled)