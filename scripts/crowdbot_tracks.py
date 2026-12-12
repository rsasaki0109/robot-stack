"""CrowdBot_v2's pedestrian tracks as THÖR-style 2D tracks at 2.5 Hz.

CrowdBot_v2 (Zenodo record 17694140, CC BY 4.0) records the Qolo robot
driving through Lausanne's markets; its `alg_res/tracks/` hold the people
around it as a 3D detector fused with a 2D one and tracked (AB3DMOT) saw
them, in the odometry frame. They are a detector's output, not hand labels:
tracks break and change hands in a crowd, and a pole may be a person.

This writes, per sequence, what `examples/crowdbot_crossing.rs` replays:

- OUT/SEQ.csv: t_s,id,name,x_m,y_m every 0.4 s from the sequence's start
  (a track's position interpolated between frames at most 0.3 s apart);
- OUT/SEQ_qolo.csv: t_s,x_m,y_m, where Qolo itself was.

    python3 scripts/crowdbot_tracks.py DATA OUT [SEQ ...] [--stitch]

With `--stitch`, a track that ends is joined to one that starts within
STITCH_GAP_S after it, within STITCH_M of where it was heading (the
nearest such pair first, each track joined at most once each way), the gap
between them filled in a straight line: in a crowd, the tracker loses
people behind others and finds them again under a new id.

DATA is the unzipped `processed_*` folder (its `alg_res/tracks/` and
`source_data/` are enough); with no SEQ, every sequence with tracks.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

DT = 0.4
MAX_GAP_S = 0.3
STITCH_GAP_S = 1.0
STITCH_M = 0.5


def stitch(seen):
    """Join broken tracks (see the module's docstring); returns the new
    {id: [(t, x, y)]} and how many joins."""
    tracks = {i: np.array(sorted(o)) for i, o in seen.items()}

    def heading(o):
        tail = o[o[:, 0] >= o[-1, 0] - 0.5]
        if len(tail) < 2 or tail[-1, 0] <= tail[0, 0]:
            return np.zeros(2)
        return (tail[-1, 1:] - tail[0, 1:]) / (tail[-1, 0] - tail[0, 0])

    starts = sorted((o[0, 0], i) for i, o in tracks.items())
    pairs = []
    for a, oa in tracks.items():
        te, pe, ve = oa[-1, 0], oa[-1, 1:], heading(oa)
        for ts, b in starts:
            gap = ts - te
            if gap <= 0:
                continue
            if gap > STITCH_GAP_S:
                break
            d = np.linalg.norm(tracks[b][0, 1:] - (pe + ve * gap))
            if d <= STITCH_M:
                pairs.append((d, a, b))
    nxt, prev = {}, {}
    for d, a, b in sorted(pairs):
        if a not in nxt and b not in prev:
            nxt[a], prev[b] = b, a
    out = {}
    for i in tracks:
        if i in prev:
            continue
        chain, k = [tracks[i]], i
        while k in nxt:
            k2 = nxt[k]
            a, b = chain[-1][-1], tracks[k2][0]
            fill = [(t, *(a[1:] + (b[1:] - a[1:]) * (t - a[0]) / (b[0] - a[0])))
                    for t in np.arange(a[0] + 0.1, b[0] - 1e-6, 0.1)]
            if fill:
                chain.append(np.array(fill))
            chain.append(tracks[k2])
            k = k2
        out[i] = [tuple(r) for r in np.concatenate(chain)]
    return out, len(nxt)


def convert(data: Path, out: Path, seq: str, join: bool = False):
    ts = np.load(data / f"source_data/timestamp/{seq}_stamped.npy", allow_pickle=True).item()["timestamp"]
    ts = ts - ts[0]
    tf = np.load(data / f"source_data/tf_qolo/{seq}_tfqolo_sampled.npy", allow_pickle=True).item()
    tracks = np.load(data / f"alg_res/tracks/{seq}.npy", allow_pickle=True).item()
    grid = np.arange(0.0, ts[-1] + 1e-9, DT)
    seen = defaultdict(list)
    for f, rows in tracks.items():
        for r in rows:
            seen[int(r[7])].append((ts[f], r[0], r[1]))
    joins = 0
    if join:
        seen, joins = stitch(seen)
    lines = ["t_s,id,name,x_m,y_m"]
    for pid, obs in sorted(seen.items()):
        obs = np.array(sorted(obs))
        t = obs[:, 0]
        for g in grid[(grid >= t[0]) & (grid <= t[-1])]:
            i = min(max(int(np.searchsorted(t, g, side="right")), 1), len(t) - 1)
            a, b = obs[i - 1], obs[i]
            if b[0] - a[0] > MAX_GAP_S:
                continue
            w = 0.0 if b[0] <= a[0] else min(max((g - a[0]) / (b[0] - a[0]), 0.0), 1.0)
            x, y = a[1:] + w * (b[1:] - a[1:])
            lines.append(f"{g:.1f},{pid},person,{x:.3f},{y:.3f}")
    (out / f"{seq}.csv").write_text("\n".join(lines) + "\n")
    pos = tf["position"][:, :2]
    qolo = ["t_s,x_m,y_m"] + [
        f"{g:.1f},{np.interp(g, ts, pos[:, 0]):.3f},{np.interp(g, ts, pos[:, 1]):.3f}" for g in grid
    ]
    (out / f"{seq}_qolo.csv").write_text("\n".join(qolo) + "\n")
    print(f"{seq}: {ts[-1]:.1f} s, {len(seen)} tracks ({joins} joins), {len(lines) - 1} positions")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    join = "--stitch" in sys.argv
    argv = [a for a in sys.argv[1:] if a != "--stitch"]
    data, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    seqs = argv[2:] or sorted(
        p.stem for p in (data / "alg_res/tracks").glob("*.npy") if not p.stem.endswith("_merged")
    )
    for seq in seqs:
        convert(data, out, seq, join)


if __name__ == "__main__":
    main()
