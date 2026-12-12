"""The brain's plans on CrowdBot_v2's lidar, scored against where the
reference people really were: `crowdbot_replay.py --goals` without ROS, so
that the brain's own perception can be swapped for the reference people.

    python3 scripts/crowdbot_plans.py run DATA SEQ OUT.jsonl [--brain PATH] [--people ref] [-- BRAIN FLAGS]
    python3 scripts/crowdbot_plans.py compare NAME=A.jsonl,B.jsonl ...

`run`: every frame (10 a second) goes to `nav_brain` as the cloud's points
in a height band (as `crowdbot_perception.py --points`). Every 2 s a goal:
where Qolo was once it had driven 10 m further. Every 0.4 s a plan, from
where Qolo is (the lidar was only there), 3 s of it. A plan conflicts where
it comes within 0.5 m of a reference person (a robot of 0.25 m among people
of 0.25 m) where they really were; the same is scored for a straight line
to the goal at 1 m/s and for Qolo's own path. With `--people ref` the brain
plans around the reference people (velocity over their last 0.5 s) instead
of its own tracks. For a plan's first conflict, each row also says whether
the brain had a track within 0.5 m of that person when it planned
(`tracked`), and how long the brain took to answer (`ms`).

`compare`: over the runs named (each a list of files, e.g. both sequences),
how often each conflicts within 1 and 3 s (plans starting in contact left
out), paired exact McNemar tests between consecutive runs and of each run
against the straight line, and the first-second conflicts by `tracked`.

The people made room for Qolo, not for the plan: a plan off Qolo's path
meets people who never saw it, so this scores how a plan meets the
crowd's next seconds, not a run.
"""

import argparse
import json
import math
import os
import subprocess
import time
from math import comb

import numpy as np

from crowdbot_perception import HZ, RANGE, at, band, load, reference, static_map

GOAL_EVERY_S = 2.0
GOAL_M = 10.0
REPLAN_S = 0.4
CONFLICT_M = 0.5
STEPS = 31  # 3 s at 0.1 s


def run(args):
    ts, pos, yaw, xvel, tracks = load(args.data, args.seq)
    step = max(1, round(1.0 / HZ / np.median(np.diff(ts))))
    frames = [f for f in range(0, len(ts), step) if os.path.exists(f"{args.data}/lidars/{args.seq}/{f:05d}.npy")]
    clouds = {f: band(args.data, args.seq, f, (-0.1, 1.4), xyz=True) for f in frames}
    m, _ = static_map(frames, pos, yaw, {f: p[:, :2] for f, p in clouds.items()})
    ref = reference(tracks, ts)
    ref_frame = {f: [(int(r[7]), r[0], r[1]) for r in a] for f, a in tracks.items()}
    ref_f = np.array(sorted(ref_frame))
    walked = np.r_[0, np.cumsum(np.hypot(*np.diff(pos, axis=0).T))]

    def people_at(t):
        i = int(np.searchsorted(ts[ref_f], t))
        for j in (i - 1, i):
            if 0 <= j < len(ref_f) and abs(ts[ref_f[j]] - t) <= 0.06:
                return ref_frame[ref_f[j]]
        return None

    def conflict(t0, path):
        """(first conflict s after t0, -1 when at the start, None if none;
        the person's id; the plan step)."""
        for k, q in enumerate(path):
            people = people_at(t0 + 0.1 * k)
            if not people:
                continue
            d = [math.hypot(x - q[0], y - q[1]) for _, x, y in people]
            j = int(np.argmin(d))
            if d[j] < CONFLICT_M:
                return (-1.0 if k == 0 else round(0.1 * k, 1)), people[j][0], k
        return None, None, None

    brain = subprocess.Popen([args.brain, *args.brain_args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def send(o):
        brain.stdin.write(json.dumps(o) + "\n")
        brain.stdin.flush()

    send({"map": m})
    goal_t, goal, last_plan, rows = 2.0, None, -math.inf, []
    for f in frames:
        t = float(ts[f])
        if t >= goal_t - 1e-6:
            i = int(np.searchsorted(ts, goal_t))
            j = int(np.searchsorted(walked, walked[i] + GOAL_M))
            if j < len(pos):
                goal = pos[j].copy()
                send({"goal": goal.tolist()})
            goal_t += GOAL_EVERY_S
        c, s = math.cos(yaw[f]), math.sin(yaw[f])
        p = clouds[f]
        d = p[:, :2] - pos[f]
        keep = np.hypot(*d.T) < RANGE
        d, z = d[keep], p[keep, 2]
        local = np.unique(np.round(np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], z] / 0.05).astype(int), axis=0)
        want = goal is not None and t >= 2.0 and t - last_plan >= REPLAN_S - 1e-6
        frame = {
            "t": t,
            "x": float(pos[f, 0]),
            "y": float(pos[f, 1]),
            "yaw": float(yaw[f]),
            "vx": float(xvel[f] * c),
            "vy": float(xvel[f] * s),
            "points": (local * 0.05).round(3).tolist(),
            "plan": want,
        }
        if want and args.people == "ref":
            people = []
            for pid, x, y in ref_frame.get(f, []):
                if math.hypot(x - pos[f, 0], y - pos[f, 1]) > RANGE:
                    continue
                before = at(ref[pid], t - 0.5, 0.08)
                v = (np.array([x, y]) - before) / 0.5 if before is not None else np.zeros(2)
                people.append([float(x), float(y), float(v[0]), float(v[1])])
            frame["people"] = people
        wall = time.perf_counter()
        send(frame)
        reply = json.loads(brain.stdout.readline())
        ms = round(1000 * (time.perf_counter() - wall), 1)
        if not want:
            continue
        last_plan = t
        plan = [(q[1], q[2]) for q in reply.get("plan", [])]
        dist = float(np.hypot(*(goal - pos[f])))
        along = np.minimum(np.arange(STEPS) * 0.1, dist)
        straight = pos[f] + np.outer(along, (goal - pos[f]) / max(dist, 1e-9))
        qolo = pos[[int(np.argmin(np.abs(ts - (t + 0.1 * k)))) for k in range(STEPS)]]
        row = {
            "t": round(t, 2),
            "plan": len(plan),
            "error": reply.get("plan_error"),
            "ms": ms,
            "plan_ms": round(reply.get("plan_ms", 0.0), 1),
            "tracks": len(reply.get("tracks", [])),
            "goal_m": round(float(np.hypot(*(goal - pos[f]))), 1),
        }
        row["brain"], pid, _ = conflict(t, plan) if plan else (None, None, None)
        row["straight"] = conflict(t, straight)[0]
        row["qolo"] = conflict(t, qolo)[0]
        if pid is not None and row["brain"] > 0:
            xy = at(ref[pid], t, 0.06)
            mine = np.array([q[:2] for q in reply.get("tracks", [])]).reshape(-1, 2)
            row["tracked"] = bool(xy is not None and len(mine) and np.hypot(*(mine - xy).T).min() < CONFLICT_M)
        rows.append(row)
    brain.stdin.close()
    brain.wait()
    with open(args.out, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"{args.seq}: {len(rows)} plans asked, {sum(1 for r in rows if r['plan'])} made")


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def compare(args):
    runs = {}
    for spec in args.runs:
        name, files = spec.split("=", 1)
        runs[name] = {(i, r["t"]): r for i, f in enumerate(files.split(",")) for r in map(json.loads, open(f))}

    def scored(r):
        return r["plan"] and -1.0 not in (r["brain"], r["straight"], r["qolo"])

    def hit(r, who, h):
        return r[who] is not None and r[who] <= h

    names = list(runs)
    for h in (1.0, 3.0):
        print(f"within {CONFLICT_M} m of a reference person within {h:.0f} s:")
        for name in names:
            rows = [r for r in runs[name].values() if scored(r)]
            n = len(rows)
            rate = {w: sum(hit(r, w, h) for r in rows) for w in ("brain", "straight", "qolo")}
            b = sum(hit(r, "brain", h) and not hit(r, "straight", h) for r in rows)
            c = sum(hit(r, "straight", h) and not hit(r, "brain", h) for r in rows)
            print(
                f"  {name:10s} plan {rate['brain']:3d}/{n} {rate['brain'] / n:6.1%}  straight {rate['straight'] / n:6.1%}"
                f"  Qolo {rate['qolo'] / n:5.1%}  (plan against straight: {b} vs {c}, p = {mcnemar(b, c):.2g})"
            )
        for a, b_ in zip(names, names[1:]):
            keys = [k for k in runs[a].keys() & runs[b_].keys() if scored(runs[a][k]) and scored(runs[b_][k])]
            x = sum(hit(runs[a][k], "brain", h) and not hit(runs[b_][k], "brain", h) for k in keys)
            y = sum(hit(runs[b_][k], "brain", h) and not hit(runs[a][k], "brain", h) for k in keys)
            print(f"  paired on {len(keys)} plans: only {a} {x}, only {b_} {y}, p = {mcnemar(x, y):.2g}")
    for name in names:
        first = [r for r in runs[name].values() if scored(r) and hit(r, "brain", 1.0)]
        print(f"{name}: of {len(first)} plans conflicting within 1 s, the brain tracked that person in {sum(r.get('tracked', False) for r in first)}")
        ms = np.array([r["ms"] for r in runs[name].values()])
        failed = [r for r in runs[name].values() if not r["plan"]]
        print(
            f"  answer with a plan: median {np.median(ms):.0f} ms, 95th {np.percentile(ms, 95):.0f} ms, "
            f"{np.mean(ms > 1000 * REPLAN_S):.0%} over {REPLAN_S} s; {len(failed)} without a plan"
            + (f" ({failed[0]['error']})" if failed else "")
        )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("data")
    r.add_argument("seq")
    r.add_argument("out")
    r.add_argument("--brain", default="target/release/examples/nav_brain")
    r.add_argument("--people", choices=["ref"], help="plan around the reference people instead of the brain's tracks")
    r.add_argument("brain_args", nargs="*", help="after --: nav_brain's flags")
    c = sub.add_parser("compare")
    c.add_argument("runs", nargs="+", help="NAME=file,file ...")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else compare(args)


if __name__ == "__main__":
    main()
