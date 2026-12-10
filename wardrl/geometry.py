from __future__ import annotations

Vec3 = tuple


def segment_hits_aabb(p0: Vec3, p1: Vec3, lo: Vec3, hi: Vec3, eps: float = 1e-9) -> bool:
    """Closed AABB test by the slab method, inclusive in [0,1] along the segment."""
    d = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    tmin, tmax = 0.0, 1.0
    for ax in range(3):
        if abs(d[ax]) < eps:
            if p0[ax] < lo[ax] - eps or p0[ax] > hi[ax] + eps:
                return False
        else:
            t1 = (lo[ax] - p0[ax]) / d[ax]
            t2 = (hi[ax] - p0[ax]) / d[ax]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax + eps:
                return False
    return tmax >= -eps and tmin <= 1.0 + eps


def panel_corners(centre: Vec3, normal: Vec3, width: float, height: float) -> list:
    """Four corners of a vertical panel whose face plane contains 'normal' direction.
    The panel plane here is x-z; the normal lies in the x-y plane."""
    nx, ny, nz = normal
    if abs(nz) > 1e-9:
        raise ValueError("vertical panel expected (nz == 0)")
    tx, ty = -ny, nx
    hw, hh = width / 2.0, height / 2.0
    out = []
    for sx in (-hw, +hw):
        for sz in (-hh, +hh):
            out.append((centre[0] + sx * tx, centre[1] + sx * ty, centre[2] + sz))
    return out


def front_side(point: Vec3, centre: Vec3, normal: Vec3, eps: float = 1e-9) -> bool:
    """True if point is on the front (positive-normal) side of the panel plane."""
    v = (point[0] - centre[0], point[1] - centre[1], point[2] - centre[2])
    return v[0] * normal[0] + v[1] * normal[1] + v[2] * normal[2] > eps