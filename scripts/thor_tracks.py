"""Fetch THÖR people tracks and reduce them to 2D tracks at 2.5 Hz.

THÖR (Rudenko et al., "THÖR: Human-Robot Navigation Data Collection and
Accurate Motion Trajectories Dataset", RA-L 2020; CC BY 4.0) recorded
people walking between goal points in a lab at Örebro University with a
motion-capture system (Qualisys, 100 Hz), with and without a mobile robot
in the room. Each person wore a helmet with markers; this script takes the
mean of a helmet's visible markers every 0.4 s, in metres.

    python3 scripts/thor_tracks.py data/thor            # every run
    python3 scripts/thor_tracks.py data/thor Exp_2_run_1 # one run

Writes data/thor/<run>.csv: t_s,id,name,x_m,y_m (the robot's own marker,
"Velodyne", is included with its name, for reference).
"""

import sys
import urllib.request
from pathlib import Path

import numpy as np

RECORD = "https://zenodo.org/api/records/3382145/files/{}.tsv/content"
RUNS = [f"Exp_{e}_run_{r}" for e in (1, 2, 3) for r in (1, 2, 3, 4)] + ["Exp_2_run_5"]


def reduce(tsv: Path, out: Path):
    names = None
    with open(tsv) as f:
        for line in f:
            if line.startswith("MARKER_NAMES"):
                names = line.rstrip("\n").split("\t")[1:]
            if line.startswith("Frame"):
                break
        data = np.loadtxt(f, delimiter="\t", usecols=range(2, 2 + 3 * len(names)))[::40]
    t = np.arange(len(data)) * 0.4
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(n.split(" - ")[0], []).append(i)
    with open(out, "w") as o:
        o.write("t_s,id,name,x_m,y_m\n")
        for gi, (g, idx) in enumerate(groups.items()):
            x = data[:, [3 * i for i in idx]]
            y = data[:, [3 * i + 1 for i in idx]]
            valid = (x != 0) | (y != 0)
            n = valid.sum(1)
            for k in np.nonzero(n)[0]:
                mx = (x[k] * valid[k]).sum() / n[k] / 1000
                my = (y[k] * valid[k]).sum() / n[k] / 1000
                o.write(f"{t[k]:.1f},{gi},{g},{mx:.3f},{my:.3f}\n")


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/thor")
    runs = sys.argv[2:] or RUNS
    out.mkdir(parents=True, exist_ok=True)
    for run in runs:
        tsv = out / f"{run}.tsv"
        if not tsv.exists():
            with urllib.request.urlopen(RECORD.format(run), timeout=600) as r:
                tsv.write_bytes(r.read())
        reduce(tsv, out / f"{run}.csv")
        print(out / f"{run}.csv")


if __name__ == "__main__":
    main()
