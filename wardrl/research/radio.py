"""Reciprocal narrowband propagation with quantized dual-band panel states."""
from functools import lru_cache

import numpy as np

from ..channel import direct_link, received_power_w
from ..geometry import front_side
from ..ris import RisPanel, Codebook


class Radio:
    def __init__(self, topology, physics, blockers):
        self.physics = physics
        self.blockers = tuple(blockers)
        self.panels = [RisPanel.build(r, physics) for r in topology["ris"]]
        self.books = [Codebook(p, physics) for p in self.panels]
        self.aps = {a.id: np.array(a.position) for a in topology["aps"]}
        self.gateways = {p.id: np.array(p.gateway) for p in topology["patients"]}
        # Cache per instance so completed simulations can be garbage collected.
        self.paths = lru_cache(maxsize=8192)(self._paths)

    def _paths(self, ap, pid, band, codes):
        tx, rx = self.aps[ap], self.gateways[pid]
        direct = direct_link(tx, rx, band, self.physics, self.blockers)
        reflected = []
        for panel, book, code in zip(self.panels, self.books, codes, strict=True):
            if code is None or not all(front_side(x, panel.centre, panel.n) for x in (tx, rx)):
                reflected.append(0j)
                continue
            # Each leg uses its own length, phase and AABB intersections.
            # Apply the endpoint receiver gain only once across the two legs.
            gain = 10 ** (self.physics.gw_antenna_gain_db / 20)
            field = 0j
            for offset, phase in zip(panel.element_offsets, book.phases[band][code]):
                point = panel.centre + offset
                leg1 = direct_link(tx, point, band, self.physics, self.blockers)
                leg2 = direct_link(point, rx, band, self.physics, self.blockers)
                field += leg1 * leg2 * book.gamma * np.exp(1j * phase) / gain
            reflected.append(field)
        return (direct, *reflected)

    def power(self, ap, pid, band, codes, watts):
        fields = self.paths(ap, pid, band, codes)
        return received_power_w(watts, sum(fields))
