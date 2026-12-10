"""Score unique receipts and integrate capture-based age in integer microseconds."""
from dataclasses import asdict
from ..types import MsgType


class AgeIntegral:
    def __init__(self):
        self.capture = dict.fromkeys(range(1, 121), 0)
        self.last = self.capture.copy()
        self.area2 = self.capture.copy()

    def record(self, msg, t):
        for sid in msg.stream_ids:
            if msg.capture_time_us > self.capture[sid]:
                self.area2[sid] += self._tail(sid, t)
                self.last[sid] = t
                self.capture[sid] = msg.capture_time_us

    def _tail(self, sid, t):
        return (t - self.last[sid]) * (t + self.last[sid] - 2 * self.capture[sid])

    def means(self, t, topology):
        ages = {sid: (area + self._tail(sid, t)) / (2 * t)
                for sid, area in self.area2.items()}
        patients = {p.id: sum(ages[s] for s in p.streams) / len(p.streams)
                    for p in topology["patients"]}
        return ages, patients


class Outcomes:
    def __init__(self, events):
        self.events = {e.event_id: e for e in events}
        self.first = {}
        self.all_samples = AgeIntegral()
        self.routine = AgeIntegral()

    def receive(self, msg, receipt):
        if receipt.duplicate:
            return
        t = receipt.server_arrival_us
        self.all_samples.record(msg, t)
        if msg.msg_type == MsgType.ALERT:
            self.first.setdefault(msg.candidate_id, t)
        else:
            self.routine.record(msg, t)

    def summary(self, t, topology):
        ages, patients = self.all_samples.means(t, topology)
        routine_ages, routine_patients = self.routine.means(t, topology)
        events = []
        for key, event in self.events.items():
            if event.onset_us > t:
                continue
            arrival = self.first.get(key)
            events.append(dict(**asdict(event), first_receipt_us=arrival,
                               on_time=arrival is not None and arrival <= event.deadline_us,
                               censored=arrival is None and event.deadline_us > t))
        return dict(events=events, routine_stream_mean_aoi_us=routine_ages,
                    routine_mean_aoi_us=sum(routine_ages.values()) / len(routine_ages),
                    worst_patient_routine_mean_aoi_us=max(routine_patients.values()),
                    stream_mean_aoi_us=ages, patient_mean_aoi_us=patients,
                    mean_aoi_us=sum(ages.values()) / len(ages),
                    worst_patient_mean_aoi_us=max(patients.values()))
