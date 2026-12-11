#!/usr/bin/env python3
"""THÖR crossings that start in contact: someone's recorded centre within
0.5 m of the robot's start at the crossing's first instant, so every robot
collides however it moves. Writes them as JSON lines {"run", "index",
"distance_m"}, for `nav2_compare.py --exclude`.

    python3 scripts/thor_start_contact.py thor_crossings.json data/thor \\
        > results/thor_crossing_16_start_in_contact.jsonl

`thor_crossings.json` is `thor_crossing --export`'s file.
"""

import json
import math
import os
import sys

COLLIDE_M = 0.5
FRAME_DT = 0.4


def load_tracks(path):
    tracks = {}
    for line in open(path).read().splitlines()[1:]:
        f = line.split(",")
        tracks.setdefault(int(f[1]), []).append((float(f[0]), float(f[3]), float(f[4])))
    for tr in tracks.values():
        tr.sort()
    return tracks


def position(track, t):
    """As `Run::position` in examples/support/thor.rs."""
    if not track or t < track[0][0] or t > track[-1][0]:
        return None
    for a, b in zip(track, track[1:]):
        if a[0] <= t <= b[0]:
            if b[0] - a[0] > 1.5 * FRAME_DT:
                return None
            u = 0.0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
            return (a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u)
    return (track[-1][1], track[-1][2])


def main():
    export, data = sys.argv[1:3]
    crossings = json.load(open(export))["crossings"]
    tracks = {}
    for c in crossings:
        if c["run"] not in tracks:
            tracks[c["run"]] = load_tracks(os.path.join(data, f"{c['run']}.csv"))
        near = min(
            (math.dist(p, c["start"]) for p in (position(t, c["t0"]) for t in tracks[c["run"]].values()) if p),
            default=math.inf,
        )
        if near < COLLIDE_M:
            print(json.dumps({"run": c["run"], "index": c["index"], "distance_m": round(near, 3)}))


if __name__ == "__main__":
    main()
