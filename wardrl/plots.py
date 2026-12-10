from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from .config import LOCKED, PLACEMENT


def _ward_outline(ax):
    L, W = LOCKED["ward_L_m"], LOCKED["ward_W_m"]
    ax.add_patch(Rectangle((0, 0), L, W, fill=False, lw=2, ec="black"))
    ax.set_xlim(-0.5, L + 0.5)
    ax.set_ylim(-0.5, W + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, lw=0.3, alpha=0.4)


def _draw_beds(ax, t):
    fx = PLACEMENT["bed_footprint_x_m"]
    fy = PLACEMENT["bed_footprint_y_m"]
    for p in t["patients"]:
        ax.add_patch(Rectangle((p.bed_x - fx / 2, p.bed_y - fy / 2), fx, fy,
                                fill=True, fc="#eeeeee", ec="#888888", lw=0.5))
        ax.plot(p.gateway[0], p.gateway[1], "o", ms=4, color="#0060aa", zorder=3)
        ax.annotate(str(p.id), (p.bed_x, p.bed_y - fy / 2 - 0.15),
                    ha="center", va="top", fontsize=6, color="#333333")


def _draw_aps(ax, t):
    for ap in t["aps"]:
        x, y, _z = ap.position
        ax.plot(x, y, "^", ms=12, color="#c04000", zorder=4)
        ax.annotate(f"AP{ap.id}", (x, y + 0.4), ha="center", va="bottom",
                    fontsize=9, weight="bold", color="#c04000")


def _draw_ris(ax, t):
    for r in t["ris"]:
        x, y, _z = r.centre
        ax.plot([x - r.width / 2, x + r.width / 2], [y, y],
                lw=6, color="#400080", solid_capstyle="butt", zorder=4)
        nx, ny, _nz = r.normal
        ly = y + ny * 0.6
        ax.annotate(f"RIS{r.id}", (x, ly), ha="center", va="center",
                    fontsize=8, weight="bold", color="#400080", zorder=5)
        ax.annotate("", xy=(x + nx * 0.8, y + ny * 0.8), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color="#400080", lw=1.5), zorder=4)


def topdown(t, cfg, path):
    fig, ax = plt.subplots(figsize=(11, 6))
    _ward_outline(ax)
    _draw_beds(ax, t)
    _draw_aps(ax, t)
    _draw_ris(ax, t)
    ax.set_title(
        f"Ward top-down (to scale, nominal simulation layout)\n"
        f"profile={cfg.profile_name}  hash={cfg.hash()[:12]}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(str(path).rsplit(".", 1)[0] + ".pdf")
    plt.close(fig)
    return path


def elevation(t, cfg, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    W, H = LOCKED["ward_W_m"], LOCKED["ward_H_m"]
    ax.add_patch(Rectangle((0, 0), W, H, fill=False, lw=2, ec="black"))
    ax.set_xlim(-0.5, W + 0.5)
    ax.set_ylim(-0.2, H + 0.2)
    ax.set_aspect("equal")
    ax.set_xlabel("y (m)")
    ax.set_ylabel("z (m)")
    ax.grid(True, lw=0.3, alpha=0.4)
    for ap in t["aps"]:
        _x, y, z = ap.position
        ax.plot(y, z, "^", ms=12, color="#c04000", zorder=4)
        ax.annotate(f"AP{ap.id}", (y + 0.2, z + 0.1), fontsize=8, color="#c04000")
    for r in t["ris"]:
        _x, y, z = r.centre
        ax.plot([y, y], [z - r.height / 2, z + r.height / 2],
                lw=6, color="#400080", solid_capstyle="butt", zorder=4)
        ax.annotate(f"RIS{r.id}", (y + r.normal[1] * 0.7, z),
                    fontsize=8, weight="bold", color="#400080", ha="center", va="center", zorder=5)
        ax.annotate("", xy=(y + r.normal[1] * 0.8, z), xytext=(y, z),
                    arrowprops=dict(arrowstyle="->", color="#400080", lw=1.5), zorder=4)
    for p in t["patients"]:
        ax.plot(p.gateway[1], p.gateway[2], "o", ms=3, color="#0060aa")
    ax.set_title(
        f"Ward elevation (to scale, mounting heights)\n"
        f"profile={cfg.profile_name}  hash={cfg.hash()[:12]}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(str(path).rsplit(".", 1)[0] + ".pdf")
    plt.close(fig)
    return path


def highlight_example(t, cfg, path):
    fig, ax = plt.subplots(figsize=(11, 6))
    _ward_outline(ax)
    _draw_beds(ax, t)
    _draw_aps(ax, t)
    _draw_ris(ax, t)

    p8 = next(p for p in t["patients"] if p.id == 8)
    ap2 = next(a for a in t["aps"] if a.id == 2)
    ris1 = next(r for r in t["ris"] if r.id == 1)
    A = (ap2.position[0], ap2.position[1])
    G = (p8.gateway[0], p8.gateway[1])
    R = (ris1.centre[0], ris1.centre[1])

    # 2.4 GHz charging: AP2 -> G direct, AP2 -> RIS1 -> G reflected
    ax.annotate("", xy=G, xytext=A, arrowprops=dict(arrowstyle="-|>", color="orange", lw=2))
    ax.annotate("", xy=R, xytext=A,
                arrowprops=dict(arrowstyle="-|>", color="orange", lw=2, linestyle="dashed"))
    ax.annotate("", xy=G, xytext=R,
                arrowprops=dict(arrowstyle="-|>", color="orange", lw=2, linestyle="dashed"))
    # 5 GHz uplink: G -> AP2 direct, G -> RIS1 -> AP2 reflected
    ax.annotate("", xy=A, xytext=G, arrowprops=dict(arrowstyle="-|>", color="blue", lw=2))
    ax.annotate("", xy=R, xytext=G,
                arrowprops=dict(arrowstyle="-|>", color="blue", lw=2, linestyle="dashed"))
    ax.annotate("", xy=A, xytext=R,
                arrowprops=dict(arrowstyle="-|>", color="blue", lw=2, linestyle="dashed"))

    mid = ((A[0] + G[0]) / 2, (A[1] + G[1]) / 2)
    ax.plot(mid[0], mid[1], "x", ms=16, mew=3, color="red", zorder=6)
    ax.annotate("blocker fixture", (mid[0] + 0.4, mid[1] + 0.3),
                fontsize=8, color="red", zorder=6)
    ax.annotate("P8", (p8.bed_x, p8.bed_y + 1.4), ha="center", fontsize=9, weight="bold")

    handles = [
        Line2D([0], [0], color="orange", lw=2, label="2.4 GHz charging (direct)"),
        Line2D([0], [0], color="orange", lw=2, linestyle="dashed", label="2.4 GHz charging (reflected)"),
        Line2D([0], [0], color="blue", lw=2, label="5 GHz uplink (direct)"),
        Line2D([0], [0], color="blue", lw=2, linestyle="dashed", label="5 GHz uplink (reflected)"),
        Line2D([0], [0], marker="x", color="red", lw=0, markersize=10,
               label="blocker fixture on direct 5 GHz leg"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.92)
    ax.set_title(
        f"Highlighted example: P8 / AP2 / RIS1 (direct + reflected charging and uplink)\n"
        f"profile={cfg.profile_name}  hash={cfg.hash()[:12]}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(str(path).rsplit(".", 1)[0] + ".pdf")
    plt.close(fig)
    return path