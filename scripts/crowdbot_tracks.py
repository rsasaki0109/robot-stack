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

    python3 scripts/crowdbot_tracks.py DATA OUT [SEQ ...]

DATA is the unzipped `processed_*` folder (its `alg_res/tracks/` and
`source_data/` are enough); with no SEQ, every sequence with tracks.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

DT = 0.4
MAX_GAP_S = 0.3


def convert(data: Path, out: Path, seq: str):
    ts = np.load(data / f"source_data/timestamp/{seq}_stamped.npy", allow_pickle=True).item()["timestamp"]
    ts = ts - ts[0]
    tf = np.load(data / f"source_data/tf_qolo/{seq}_tfqolo_sampled.npy", allow_pickle=True).item()
    tracks = np.load(data / f"alg_res/tracks/{seq}.npy", allow_pickle=True).item()
    grid = np.arange(0.0, ts[-1] + 1e-9, DT)
    seen = defaultdict(list)
    for f, rows in tracks.items():
        for r in rows:
            seen[int(r[7])].append((ts[f], r[0], r[1]))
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
    print(f"{seq}: {ts[-1]:.1f} s, {len(seen)} tracks, {len(lines) - 1} positions")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    seqs = sys.argv[3:] or sorted(
        p.stem for p in (data / "alg_res/tracks").glob("*.npy") if not p.stem.endswith("_merged")
    )
    for seq in seqs:
        convert(data, out, seq)


if __name__ == "__main__":
    main()
