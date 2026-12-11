#!/usr/bin/env python3
"""Summarize Go2 runs: one line per variant (collisions, contact, falls,
reached, mean time of those that reached) from JSON lines that carry a
"variant" field, and paired counts between two variants.

    python3 scripts/go2/summary.py results/thor_crossing_16_go2_variants.jsonl [A B] [--exclude FILE]

`--exclude FILE` leaves out the crossings in FILE (JSON lines with "run" and
"index"), e.g. those that start in contact (`scripts/thor_start_contact.py`).
"""

import json
import math
import sys
from collections import defaultdict


def mcnemar(b, c):
    """Two-sided exact McNemar p."""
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
    rows = defaultdict(list)
    for line in open(args[0]):
        r = json.loads(line)
        if (r["run"], r["index"]) not in exclude:
            rows[r["variant"]].append(r)
    print(f"{'variant':24s} {'n':>4s} {'collisions':>11s} {'contact':>8s} {'falls':>6s} "
          f"{'reached':>8s} {'time':>6s}")
    for v, rs in rows.items():
        n = len(rs)
        pct = lambda k: 100.0 * sum(r[k] for r in rs) / n  # noqa: E731
        t = [r["time_s"] for r in rs if r["reached"]]
        print(f"{v:24s} {n:4d} {pct('collided'):10.1f}% {pct('contact'):7.1f}% {pct('fell'):5.1f}% "
              f"{pct('reached'):7.1f}% {sum(t) / len(t):5.1f}s")
    if len(args) >= 3:
        a, b = args[1], args[2]
        key = lambda r: (r["run"], r["index"], r.get("seed", 0))  # noqa: E731
        ra = {key(r): r for r in rows[a]}
        rb = {key(r): r for r in rows[b]}
        common = ra.keys() & rb.keys()
        only_a = sum(ra[k]["collided"] and not rb[k]["collided"] for k in common)
        only_b = sum(rb[k]["collided"] and not ra[k]["collided"] for k in common)
        print(f"paired ({len(common)}): only {a} collided {only_a}, only {b} collided {only_b}, "
              f"exact McNemar p = {mcnemar(only_a, only_b):.3g}")


if __name__ == "__main__":
    main()
