#!/usr/bin/env python3
"""The README's THÖR summary chart: collisions on the 197 crossings that do
not start in contact, with 95 % Wilson intervals; people as recorded (top)
and stepping aside for the robot (bottom, `--react`).

Numbers from results/thor_crossing_16_without_start_contact.txt (one
crossing each), results/thor_crossing_16_go2_variants.jsonl (the Go2: three
laser-noise seeds, pooled, so 591 crossings),
results/thor_crossing_16_react_tracked_outcomes.jsonl and
results/thor_crossing_16_react_nav2_outcomes.jsonl, leaving out
results/thor_crossing_16_start_in_contact.jsonl. Real Nav2 replays the
recording and was not run with people who step aside.

    python3 scripts/thor_chart.py docs/media/thor_collisions
writes docs/media/thor_collisions_light.png and _dark.png.
"""

import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# (label, group, collided, crossings)
ROWS = [
    ("Real Nav2, MPPI", "costmap", 91, 197),
    ("Nav2-style (costmap, A*, DWA)", "costmap", 76, 197),
    ("Real Nav2, DWB", "costmap", 54, 197),
    ("Our planner, people as still obstacles", "costmap", 51, 197),
    ("Go2 in MuJoCo, own laser", "go2", 63, 591),
    ("Go2, planned for its 0.3 s response", "go2", 52, 591),
    ("Point robot, own laser and tracker", "forecast", 3, 197),
    ("Point robot, motion-capture forecast", "forecast", 1, 197),
]

REACT_ROWS = [
    ("Nav2-style (costmap, A*, DWA)", "costmap", 33, 197),
    ("Our planner, people as still obstacles", "costmap", 35, 197),
    ("Go2 in MuJoCo, own laser", "go2", 31, 591),
    ("Point robot, own laser and tracker", "forecast", 0, 197),
    ("Point robot, motion-capture forecast", "forecast", 0, 197),
]

GROUPS = {
    "costmap": "People where they stand (costmap)",
    "go2": "Forecast, legged body",
    "forecast": "Forecast, point robot",
}

THEMES = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e5e5e5",
        "series": {"forecast": "#257de0", "costmap": "#f47230", "go2": "#00b894"},
    },
    "dark": {
        "surface": "#191919",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#333333",
        "series": {"forecast": "#338ced", "costmap": "#e76624", "go2": "#00a888"},
    },
}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def bars(ax, rows, t):
    ys = list(range(len(rows)))[::-1]
    for y, (_, group, k, n) in zip(ys, rows):
        p = 100 * k / n
        lo, hi = (100 * v for v in wilson(k, n))
        ax.barh(y, p, height=0.62, color=t["series"][group], edgecolor=t["surface"], linewidth=2)
        ax.plot([lo, hi], [y, y], color=t["text"], linewidth=1.2, alpha=0.55)
        ax.text(hi + 1.0, y, f"{p:.1f} %", va="center", ha="left", color=t["text"], fontsize=10.5)
    ax.set_facecolor(t["surface"])
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], color=t["text"])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 60)
    ax.tick_params(axis="x", colors=t["muted"])
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def draw(theme, path):
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(9, 7.4), dpi=200, sharex=True,
        gridspec_kw={"height_ratios": [len(ROWS), len(REACT_ROWS)], },
    )
    fig.patch.set_facecolor(t["surface"])
    bars(top, ROWS, t)
    bars(bottom, REACT_ROWS, t)
    bottom.set_xlabel("crossings with a collision (%), 95 % interval", color=t["muted"])
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=t["series"][g]) for g in ("costmap", "go2", "forecast")
    ]
    leg = top.legend(
        handles, [GROUPS[g] for g in ("costmap", "go2", "forecast")],
        loc="lower right", frameon=False, fontsize=10,
    )
    for txt in leg.get_texts():
        txt.set_color(t["text"])
    fig.suptitle(
        "Planning on a forecast collides far less than planning on where people stand",
        x=0.01, y=0.985, ha="left", color=t["text"], fontsize=12.5, fontweight="bold",
    )
    fig.text(
        0.01, 0.945,
        "THÖR: 197 crossings of a room through recorded people, robot 1 m/s",
        ha="left", color=t["muted"], fontsize=10,
    )
    fig.subplots_adjust(left=0.34, right=0.97, top=0.87, bottom=0.08, hspace=0.25)
    for ax, title in ((top, "People as recorded"), (bottom, "People who step aside for the robot")):
        box = ax.get_position()
        fig.text(
            0.01, box.y1 + 0.008, title, ha="left", va="bottom",
            color=t["text"], fontsize=11, fontweight="bold",
        )
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "docs/media/thor_collisions"
    for theme in THEMES:
        draw(theme, f"{base}_{theme}.png")
