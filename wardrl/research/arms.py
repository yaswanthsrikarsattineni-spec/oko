"""Runtime information and physical panel switches for the matched development arms."""
from dataclasses import dataclass, replace

from .sim import Action

ARMS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}
NO_DEADLINE = 2**32 - 1
REPORT_BYTES = 16
DELAY_US = 1000
ALERT_BUDGET_US = 200000


@dataclass(frozen=True)
class Intent:
    sender: int
    timestamp_us: int
    bitmap: int
    slack_us: int


def scripted_action(policy, ap, patients, reports, epoch, disjoint=False):
    urgent = sorted((p for p in reports if reports[p]["alert"]),
                    key=lambda p: (reports[p]["capture_us"], p))
    slack = max(0, ALERT_BUDGET_US - reports[urgent[0]]["age_us"]) if urgent else NO_DEADLINE
    if policy == "followup":
        slots = ((0,) * (ap-1 if disjoint else 0) + (urgent[0],)) if urgent else ()
    else:
        budgets = {"four": 4, "eight": 8, "deadline": 2}
        n = budgets[policy]
        if policy == "deadline" and urgent:
            n = 8 if slack < 100000 else 4
        offset = epoch * n % len(patients)
        order = patients[offset:] + patients[:offset]
        slots = tuple((urgent + [p for p in order if p not in urgent])[:n])
    return Action(slots, .5, 0), slack


def resolve(action, local, inbox, count):
    # Only higher-priority advertised occupancy can displace a local slot.
    occupied = 0
    for msg in inbox:
        if (msg.slack_us, msg.sender) < (local.slack_us, local.sender):
            occupied |= msg.bitmap
    slots = list(action.slots) + [0] * (count-len(action.slots))
    for i, pid in enumerate(action.slots):
        if pid and occupied & (1 << i):
            spare = next((j for j,p in enumerate(slots) if not p and not occupied & (1<<j)), None)
            if spare is not None:
                slots[i], slots[spare] = 0, pid
    while slots and not slots[-1]:
        slots.pop()
    return replace(action, slots=tuple(slots))


class Runtime:
    """Announce at epoch boundary k, apply plans at k+1; epoch zero is a warmup."""
    def __init__(self, sim, coordination):
        self.sim = sim
        self.coordination = coordination
        self.pending = {}
        self.inbox = {ap: [] for ap in sim.t["association"]}

    def _deliver(self, dst, msg):
        self.inbox[dst].append(msg)
        self.sim.log("intent_received", dst=dst, **vars(msg))

    def step(self, policy, disjoint=False, plans=None, receive_masks=None):
        sim = self.sim
        obs = sim.observe()
        actions = {}
        for ap, patients in sim.t["association"].items():
            inbox = self.inbox[ap]
            if ap in self.pending:
                prior, local = self.pending[ap]
                applicable = [m for m in inbox if m.timestamp_us == local.timestamp_us]
                actions[ap] = resolve(prior, local, applicable, sim.slot_count)
                sim.log("decision", ap=ap, intended=prior.slots, actual=actions[ap].slots,
                        peer_senders=[m.sender for m in applicable])
            else:
                actions[ap] = Action(charge_fraction=.5)
            inbox.clear()
            plan, slack = (plans[ap] if plans is not None else
                           scripted_action(policy, ap, patients, obs[ap], sim.epoch, disjoint))
            mask = sum(1 << i for i,p in enumerate(plan.slots) if p)
            mask |= (receive_masks or {}).get(ap,0)
            msg = Intent(ap, sim.engine.now_us, mask, slack)
            self.pending[ap] = plan, msg
            if self.coordination:
                for dst in self.inbox:
                    if dst != ap:
                        sim.log("intent_sent", dst=dst, bytes=REPORT_BYTES, **vars(msg))
                        sim.engine.schedule(msg.timestamp_us+DELAY_US, self._deliver, dst, msg)
        sim.step(actions)
