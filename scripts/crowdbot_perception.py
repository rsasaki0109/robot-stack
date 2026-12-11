"""The brain's perception on real lidar among real crowds (CrowdBot_v2).

CrowdBot_v2 (Zenodo, CC BY 4.0) records the Qolo robot driving through
Lausanne's markets with two Velodyne VLP-16s, with pedestrian tracks from a
3D detector (Person-MinkUNet) fused with a 2D one and tracked (AB3DMOT).
Those tracks are the reference here; they are a strong detector's output,
not hand labels.

What runs is what a Go2 would run (`go2.launch.py`): each frame's cloud cut
to a height band and binned to 360 beams out to 8 m, as
`pointcloud_to_laserscan` does, then `nav_brain` (detector, tracker) on
that scan, the robot's pose and a map of what does not move. The map is made
from the sequence itself: 0.1 m cells the scan hit in at least STATIC_FRAC
of the frames it reached them (stalls, walls; people standing still a long
while too).

Per frame (10 a second, after the first 2 s), within 7 m of the robot:
- recall: reference people with one of the brain's tracks within 0.5 m,
  of all and of those the scan sees at all (2 beams ending within 0.35 m;
  in a crowd most are behind others);
- precision: tracks with a reference person within 0.5 m;
- velocity error of matched pairs (reference velocity over +-0.5 s);
- where a matched person is 1 s and 2 s later, against the brain's
  constant-velocity guess, the same standing still when faster than
  1.5 m/s (`nav_brain --max-person-speed 1.5`), standing still, and the
  reference's own constant-velocity guess.

    python3 scripts/crowdbot_perception.py DATA SEQ [--brain PATH] [--zband LO,HI]

DATA is the unzipped `processed_*` folder (its `lidars/`, `alg_res/tracks/`
and `source_data/` are enough), SEQ a sequence name in it.
"""

import argparse
import json
import math
import os
import subprocess
from collections import defaultdict

import numpy as np

BEAMS = 360
RANGE = 8.0
CELL = 0.1
STATIC_FRAC = 0.85
MATCH_M = 0.5
EVAL_R = 7.0
HZ = 10


def load(data, seq):
    tf = np.load(f"{data}/source_data/tf_qolo/{seq}_tfqolo_sampled.npy", allow_pickle=True).item()
    ts = np.load(f"{data}/source_data/timestamp/{seq}_stamped.npy", allow_pickle=True).item()["timestamp"]
    q = tf["orientation"]
    yaw = np.arctan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
    tracks = np.load(f"{data}/alg_res/tracks/{seq}.npy", allow_pickle=True).item()
    return ts - ts[0], tf["position"][:, :2], yaw, tf["x_vel"], tracks


def band(data, seq, f, zband, xyz=False):
    """The frame's points in the height band (odom frame, x y [z])."""
    p = np.load(f"{data}/lidars/{seq}/{f:05d}.npy")
    p = p[(p[:, 2] >= zband[0]) & (p[:, 2] <= zband[1])]
    return p if xyz else p[:, :2]


def scan(pts, pos, yaw):
    """The band as 360 beams in the robot frame (nearest point per beam)."""
    d = pts - pos
    r = np.hypot(d[:, 0], d[:, 1])
    a = np.arctan2(d[:, 1], d[:, 0]) - yaw
    keep = (r > 0.05) & (r < RANGE)
    k = (((a[keep] + math.pi) % (2 * math.pi)) / (2 * math.pi) * BEAMS).astype(int) % BEAMS
    ranges = np.full(BEAMS, np.inf)
    np.minimum.at(ranges, k, r[keep])
    return ranges


def static_map(frames, pos, yaw, clouds):
    """Cells hit in at least STATIC_FRAC of the frames whose scan reached
    them (hit, or a beam went past): background hidden behind people for a
    while is still background."""
    per_frame = [np.unique(np.floor(clouds[f] / CELL).astype(int), axis=0) for f in frames]
    cells = np.unique(np.concatenate(per_frame), axis=0)
    centre = (cells + 0.5) * CELL
    hits = np.zeros(len(cells), dtype=int)
    seen = np.zeros(len(cells), dtype=int)
    for f in frames:
        ranges = scan(clouds[f], pos[f], yaw[f])
        d = centre - pos[f]
        r = np.hypot(d[:, 0], d[:, 1])
        a = np.arctan2(d[:, 1], d[:, 0]) - yaw[f]
        k = (((a + math.pi) % (2 * math.pi)) / (2 * math.pi) * BEAMS).astype(int) % BEAMS
        reached = (r < RANGE) & (ranges[k] >= r - 2 * CELL)
        hit = reached & (np.abs(ranges[k] - r) <= 2 * CELL)
        seen += reached
        hits += hit
    s = cells[(hits >= 5) & (hits >= STATIC_FRAC * seen)]
    static = s
    lo = s.min(axis=0) - 2
    w, h = s.max(axis=0) - lo + 3
    data = np.zeros((h, w), dtype=int)
    data[s[:, 1] - lo[1], s[:, 0] - lo[0]] = 100
    return {
        "resolution": CELL,
        "origin": [float(lo[0] * CELL), float(lo[1] * CELL)],
        "width": int(w),
        "height": int(h),
        "data": data.ravel().tolist(),
    }, len(static)


def reference(tracks, ts):
    """id -> sorted (t, x, y), and per frame [(id, x, y)]."""
    by_id = defaultdict(list)
    for f, a in tracks.items():
        for r in a:
            by_id[int(r[7])].append((ts[f], r[0], r[1]))
    for v in by_id.values():
        v.sort()
    return {k: np.array(v) for k, v in by_id.items()}


def at(track, t, tol=0.06):
    """The reference position at t, or None."""
    i = np.searchsorted(track[:, 0], t)
    for j in (i - 1, i):
        if 0 <= j < len(track) and abs(track[j, 0] - t) <= tol:
            return track[j, 1:]
    return None


def ref_vel(track, t):
    a, b = at(track, t - 0.5, 0.08), at(track, t + 0.5, 0.08)
    if a is None or b is None:
        return None
    return (b - a) / 1.0


def picture(m, pos, yaw, ranges, refs, tracks, t, half=6.0, px=80):
    """One frame around the robot: static map (grey), the scan (dots),
    reference people (green rings), the brain's tracks (orange, with where
    they will be in 1 s; grey when faster than 1.5 m/s), the robot (blue)."""
    from PIL import Image, ImageDraw

    size = int(2 * half * px)
    im = Image.new("RGB", (size, size), (250, 250, 247))
    d = ImageDraw.Draw(im)

    def xy(x, y):
        return ((x - pos[0] + half) * px, (half - (y - pos[1])) * px)

    grid = np.array(m["data"]).reshape(m["height"], m["width"])
    for j, i in np.argwhere(grid > 0):
        x0, y0 = xy(m["origin"][0] + i * CELL, m["origin"][1] + (j + 1) * CELL)
        if -px < x0 < size and -px < y0 < size:
            d.rectangle([x0, y0, x0 + CELL * px, y0 + CELL * px], fill=(190, 190, 185))
    for k, r in enumerate(ranges):
        if math.isfinite(r):
            a = yaw - math.pi + (k + 0.5) * 2 * math.pi / BEAMS
            x, y = xy(pos[0] + r * math.cos(a), pos[1] + r * math.sin(a))
            d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(90, 90, 90))
    for _, rx, ry in refs:
        x, y = xy(rx, ry)
        d.ellipse([x - 0.25 * px, y - 0.25 * px, x + 0.25 * px, y + 0.25 * px], outline=(40, 150, 70), width=3)
    for tx, ty, vx, vy in tracks:
        x, y = xy(tx, ty)
        colour, width = ((230, 120, 20), 4) if math.hypot(vx, vy) <= 1.5 else ((160, 160, 160), 2)
        d.line([x, y, *xy(tx + vx, ty + vy)], fill=colour, width=width)
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=colour)
    x, y = xy(*pos)
    d.ellipse([x - 0.35 * px, y - 0.35 * px, x + 0.35 * px, y + 0.35 * px], fill=(40, 90, 200))
    d.line([x, y, x + 0.6 * px * math.cos(yaw), y - 0.6 * px * math.sin(yaw)], fill=(255, 255, 255), width=4)
    d.rectangle([0, 0, size, 96], fill=(250, 250, 247))
    d.text((16, 10), f"real lidar, t = {t:4.1f} s    green: reference people", fill=(30, 30, 30), font_size=32)
    d.text((16, 52), "orange: the brain's tracks, 1 s ahead    grey: > 1.5 m/s", fill=(30, 30, 30), font_size=32)
    return im.resize((480, 480), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("seq")
    ap.add_argument("--brain", default="target/release/examples/nav_brain")
    ap.add_argument("--brain-args", default="", help="the brain's flags, e.g. '--gate 0.5 --accel 0.3 --confirm 3'")
    ap.add_argument("--zband", default="-0.1,0.7", help="height band of the cloud (m, odom z)")
    ap.add_argument("--no-map", action="store_true", help="no static map: everything seen may be a person")
    ap.add_argument(
        "--points",
        action="store_true",
        help="give the brain the band's points (a 3D lidar's detector) instead of a 2D scan",
    )
    ap.add_argument("--gif", help="also draw what the brain sees to this GIF")
    ap.add_argument("--gif-span", default="20,32", help="from,to (s) of the GIF")
    args = ap.parse_args()
    zband = [float(v) for v in args.zband.split(",")]
    ts, pos, yaw, xvel, tracks = load(args.data, args.seq)
    step = max(1, round(1.0 / HZ / np.median(np.diff(ts))))
    # The few frames the dataset has no cloud for are skipped.
    frames = [f for f in range(0, len(ts), step) if os.path.exists(f"{args.data}/lidars/{args.seq}/{f:05d}.npy")]
    clouds3 = {f: band(args.data, args.seq, f, zband, xyz=True) for f in frames}
    clouds = {f: p[:, :2] for f, p in clouds3.items()}
    m, n_static = static_map(frames, pos, yaw, clouds)
    if args.no_map:
        m["data"] = [0] * len(m["data"])
    ref = reference(tracks, ts)
    ref_frame = {f: [(int(r[7]), r[0], r[1]) for r in a] for f, a in tracks.items()}

    gif_from, gif_to = (float(v) for v in args.gif_span.split(","))
    pictures = []
    brain = subprocess.Popen([args.brain, *args.brain_args.split()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    brain.stdin.write(json.dumps({"map": m}) + "\n")
    stats = defaultdict(list)
    for f in frames:
        c, s = math.cos(yaw[f]), math.sin(yaw[f])
        ranges = scan(clouds[f], pos[f], yaw[f])
        line = {
            "t": float(ts[f]),
            "x": float(pos[f, 0]),
            "y": float(pos[f, 1]),
            "yaw": float(yaw[f]),
            "vx": float(xvel[f] * c),
            "vy": float(xvel[f] * s),
            "angle_min": -math.pi,
            "angle_increment": 2 * math.pi / BEAMS,
            "range_max": RANGE,
            "ranges": [float(r) if math.isfinite(r) else None for r in ranges],
            "plan": False,
        }
        if args.points:
            # The band's points within range, in the robot's frame (height
            # as recorded), one per 5 cm cell.
            p3 = clouds3[f]
            d = p3[:, :2] - pos[f]
            keep = np.hypot(d[:, 0], d[:, 1]) < RANGE
            d, z = d[keep], p3[keep, 2]
            local = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], z]
            local = np.unique(np.round(local / 0.05).astype(int), axis=0) * 0.05
            for k in ("angle_min", "angle_increment", "range_max", "ranges"):
                del line[k]
            line["points"] = local.round(3).tolist()
        brain.stdin.write(json.dumps(line) + "\n")
        brain.stdin.flush()
        out = json.loads(brain.stdout.readline())
        if args.gif and gif_from <= ts[f] <= gif_to:
            pictures.append(picture(m, pos[f], yaw[f], ranges, ref_frame.get(f, []), out["tracks"], ts[f]))
        if ts[f] < 2.0:
            continue
        mine = [tr for tr in out["tracks"] if math.hypot(tr[0] - pos[f, 0], tr[1] - pos[f, 1]) < EVAL_R]
        theirs = [r for r in ref_frame.get(f, []) if math.hypot(r[1] - pos[f, 0], r[2] - pos[f, 1]) < EVAL_R]
        # Greedy nearest matching within MATCH_M.
        pairs = sorted(
            (math.hypot(a[0] - b[1], a[1] - b[2]), i, j)
            for i, a in enumerate(mine)
            for j, b in enumerate(theirs)
        )
        used_i, used_j, matched = set(), set(), []
        for d, i, j in pairs:
            if d <= MATCH_M and i not in used_i and j not in used_j:
                used_i.add(i)
                used_j.add(j)
                matched.append((mine[i], theirs[j]))
        # Visible to the scan: at least 2 of its beams end within 0.35 m.
        ok = np.isfinite(ranges)
        ang = yaw[f] - math.pi + (np.arange(BEAMS)[ok] + 0.5) * 2 * math.pi / BEAMS
        ex = pos[f, 0] + ranges[ok] * np.cos(ang)
        ey = pos[f, 1] + ranges[ok] * np.sin(ang)
        vis = {j for j, r in enumerate(theirs) if (np.hypot(ex - r[1], ey - r[2]) < 0.35).sum() >= 2}
        stats["visible"].append(len(vis))
        stats["matched_visible"].append(len(vis & used_j))
        stats["ref"].append(len(theirs))
        stats["mine"].append(len(mine))
        stats["matched"].append(len(matched))
        for tr, (pid, rx, ry) in matched:
            track = ref[pid]
            v = ref_vel(track, ts[f])
            if v is not None:
                ev = math.hypot(tr[2] - v[0], tr[3] - v[1])
                stats["vel_err"].append(ev)
                if math.hypot(*v) > 0.3:
                    stats["vel_err_moving"].append(ev)
            for tau in (1.0, 2.0):
                fut = at(track, ts[f] + tau)
                if fut is None:
                    continue
                cv = np.array([tr[0] + tr[2] * tau, tr[1] + tr[3] * tau])
                stats[f"cv_{tau:.0f}s"].append(float(np.hypot(*(cv - fut))))
                stats[f"still_{tau:.0f}s"].append(float(np.hypot(tr[0] - fut[0], tr[1] - fut[1])))
                # Faster than people walk: standing still, not that fast.
                sp = math.hypot(tr[2], tr[3])
                k = 1.0 if sp <= 1.5 else 0.0
                cap = np.array([tr[0] + k * tr[2] * tau, tr[1] + k * tr[3] * tau])
                stats[f"cap_{tau:.0f}s"].append(float(np.hypot(*(cap - fut))))
                if v is not None:
                    rcv = np.array([rx + v[0] * tau, ry + v[1] * tau])
                    stats[f"refcv_{tau:.0f}s"].append(float(np.hypot(*(rcv - fut))))
    brain.stdin.close()
    brain.wait()
    if args.gif:
        pictures[0].save(args.gif, save_all=True, append_images=pictures[1:], duration=1000 // HZ, loop=0)

    ref_n, mine_n, match_n = sum(stats["ref"]), sum(stats["mine"]), sum(stats["matched"])
    print(f"{args.seq}: {len(frames)} frames at {HZ} Hz, {ts[-1]:.0f} s, robot drove "
          f"{np.hypot(*np.diff(pos, axis=0).T).sum():.0f} m; static map {n_static} cells of {CELL} m"
          + (" (not used)" if args.no_map else ""))
    print(f"within {EVAL_R:.0f} m, per frame: {ref_n / len(stats['ref']):.1f} reference people, "
          f"{mine_n / len(stats['mine']):.1f} tracks")
    vis_n = sum(stats["visible"])
    print(f"recall {match_n / ref_n:.1%}  precision {match_n / max(mine_n, 1):.1%}  (match within {MATCH_M} m)")
    print(f"seen by the scan at all: {vis_n / ref_n:.1%} of reference people; recall among them "
          f"{sum(stats['matched_visible']) / max(vis_n, 1):.1%}")

    def med(k, unit="m"):
        v = stats[k]
        return f"median {np.median(v):.2f} {unit}, 90th {np.percentile(v, 90):.2f} {unit} (n {len(v)})" if v else "-"

    print(f"velocity error: all {med('vel_err', 'm/s')}")
    print(f"velocity error: moving (> 0.3 m/s) {med('vel_err_moving', 'm/s')}")
    for tau in ("1s", "2s"):
        print(f"where they are {tau} later: brain's constant velocity {med('cv_' + tau)}")
        print(f"   the same, but standing still when faster than 1.5 m/s {med('cap_' + tau)}")
        print(f"   standing still {med('still_' + tau)}; reference's constant velocity {med('refcv_' + tau)}")


if __name__ == "__main__":
    main()
