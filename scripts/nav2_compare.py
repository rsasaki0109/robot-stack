"""Pair real Nav2 runs (scripts/nav2_thor.py) with the Rust benchmark's
per-crossing outcomes (thor_crossing --outcomes) on the same crossings.

    python3 scripts/nav2_compare.py outcomes.jsonl mppi=real_mppi.jsonl dwb=real_dwb.jsonl

The first argument may list several outcome files, comma-separated. A
name with a "-" in it (e.g. go2-mujoco=go2.jsonl) is its label as given;
others are labelled nav2-NAME. `--exclude FILE` leaves out the crossings
listed in FILE (JSON lines with "run" and "index"), e.g. those that start
in contact (`scripts/thor_start_contact.py`).
"""

import json
import math
import sys


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar(b, c):
    """Exact two-sided sign test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def main():
    args = sys.argv[1:]
    exclude = set()
    if "--exclude" in args:
        i = args.index("--exclude")
        exclude = {(r["run"], r["index"]) for r in map(json.loads, open(args[i + 1]))}
        del args[i : i + 2]
    by = {}
    for path in args[0].split(","):
        for line in open(path):
            r = json.loads(line)
            by.setdefault(r["method"], {})[(r["run"], r["index"])] = r
    for arg in args[1:]:
        name, path = arg.split("=", 1)
        by[name if "-" in name else "nav2-" + name] = {(r["run"], r["index"]): r for r in map(json.loads, open(path))}
    keys = set.intersection(*(set(v) for v in by.values())) - exclude
    print(f"{len(keys)} crossings in common" + (f", {len(exclude)} left out" if exclude else ""))
    print(f"  {'method':<18} {'collisions':>10} {'95% CI':>14} {'reached':>8} {'mean time':>10} {'mean min clear':>15}")
    for m, rows in by.items():
        rs = [rows[k] for k in keys]
        n = len(rs)
        hit = sum(r["collided"] for r in rs)
        lo, hi = wilson(hit, n)
        reached = sum(r["reached"] for r in rs)
        time = sum(r["time_s"] for r in rs) / n
        clear = sum(min(r["min_clear_m"], 5.0) for r in rs) / n
        print(
            f"  {m:<18} {100 * hit / n:>9.1f}% {100 * lo:>5.1f}-{100 * hi:>5.1f} % "
            f"{100 * reached / n:>7.0f}% {time:>9.1f}s {clear:>14.2f}m"
        )
    names = list(by)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            oa = sum(by[a][k]["collided"] and not by[b][k]["collided"] for k in keys)
            ob = sum(by[b][k]["collided"] and not by[a][k]["collided"] for k in keys)
            print(f"== paired: only {a} collided {oa}, only {b} collided {ob}, exact McNemar p = {mcnemar(oa, ob):.4g}")


if __name__ == "__main__":
    main()
