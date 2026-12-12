"""Find the robot again on the map when its localisation has slipped.

A shove the wheels do not feel (someone walking into the robot) moves it
without the odometry knowing; AMCL can lose it then, and with it the map:
walls are no longer where the laser sees them. `Relocaliser` scores a scan
against the map (the share of its returns within `tol_m` of a wall) and,
when that share is low, searches the poses round the current one
(`window_m`, `window_rad`) for the one that fits best. `brain_node.py`
(`relocalise:=true`) hands such a pose to AMCL as `/initialpose`.

Pure numpy, no ROS: `python3 relocalise.py DUMP.tracks` checks it on a
`tb3_compare.py` dump (TB3_DUMP=1) against Nav2's TB3 map.
"""

import math

import numpy as np


class Relocaliser:
    def __init__(self, occupied, resolution, origin, tol_m=0.08, cap_m=0.5):
        """`occupied`: bool array [row = y, column = x], cell (0, 0) at
        `origin` (x, y)."""
        self.res = resolution
        self.origin = np.asarray(origin, dtype=float)
        self.tol, self.cap = tol_m, cap_m
        # Distance (m) to the nearest occupied cell, up to `cap_m`
        # (chamfer: repeated 8-neighbour relaxation).
        d = np.where(occupied, 0.0, np.inf)
        steps = int(math.ceil(cap_m / resolution)) + 1
        diag = resolution * math.sqrt(2.0)
        for _ in range(steps):
            p = np.pad(d, 1, constant_values=np.inf)
            d = np.minimum.reduce([
                d,
                p[:-2, 1:-1] + resolution, p[2:, 1:-1] + resolution,
                p[1:-1, :-2] + resolution, p[1:-1, 2:] + resolution,
                p[:-2, :-2] + diag, p[:-2, 2:] + diag, p[2:, :-2] + diag, p[2:, 2:] + diag,
            ])
        self.dist = np.minimum(d, cap_m)

    def distances(self, xy):
        """Distance to the nearest wall of each map point (N, 2)."""
        ij = np.floor((xy - self.origin) / self.res).astype(int)
        h, w = self.dist.shape
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
        out = np.full(len(xy), self.cap)
        out[ok] = self.dist[ij[ok, 1], ij[ok, 0]]
        return out

    @staticmethod
    def to_map(points, pose):
        """Points (N, 2) in the robot's frame to the map, at pose (x, y, yaw)."""
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return points @ np.array([[c, s], [-s, c]]) + np.array(pose[:2])

    def fit(self, points, pose):
        """Share of the points within `tol_m` of a wall, at `pose`."""
        return float(np.mean(self.distances(self.to_map(points, pose)) < self.tol))

    def search(self, points, pose, window_m=0.5, window_rad=0.35):
        """The pose near `pose` the points fit best, and its fit: coarse
        then fine, scoring by the mean distance to a wall (capped)."""
        best = (math.inf, tuple(pose))
        for step_m, step_rad, wm, wr in ((0.05, 0.035, window_m, window_rad), (0.01, 0.007, 0.05, 0.035)):
            cx, cy, cyaw = best[1]
            offs = np.arange(-wm, wm + 1e-9, step_m)
            dx, dy = np.meshgrid(offs, offs, indexing="ij")
            shifts = np.stack([dx.ravel(), dy.ravel()], 1)
            for yaw in np.arange(cyaw - wr, cyaw + wr + 1e-9, step_rad):
                base = self.to_map(points, (cx, cy, yaw))
                # (poses, points, 2) -> mean capped distance per pose.
                cost = np.minimum(
                    self.distances((base[None, :, :] + shifts[:, None, :]).reshape(-1, 2)).reshape(len(shifts), -1),
                    2 * self.tol,
                ).mean(1)
                k = int(np.argmin(cost))
                if cost[k] < best[0]:
                    best = (float(cost[k]), (cx + shifts[k, 0], cy + shifts[k, 1], float(yaw)))
        return best[1], self.fit(points, best[1])

    def search_wide(self, points, pose, window_m=1.0, keep=4):
        """`search` for when the heading may be anywhere (wheels spinning
        while someone holds the robot turn the odometry's heading round):
        every heading at 5 deg, positions within `window_m` at 0.1 m, on a
        sixth of the points; the best `keep` then refined by `search`."""
        sub = points[:: max(1, len(points) // 60)]
        offs = np.arange(-window_m, window_m + 1e-9, 0.1)
        dx, dy = np.meshgrid(offs, offs, indexing="ij")
        shifts = np.stack([dx.ravel(), dy.ravel()], 1)
        scored = []
        for yaw in np.arange(0.0, 2 * math.pi, math.radians(5.0)):
            base = self.to_map(sub, (pose[0], pose[1], yaw))
            cost = np.minimum(
                self.distances((base[None, :, :] + shifts[:, None, :]).reshape(-1, 2)).reshape(len(shifts), -1),
                2 * self.tol,
            ).mean(1)
            for k in np.argsort(cost)[:keep]:
                scored.append((float(cost[k]), (pose[0] + shifts[k, 0], pose[1] + shifts[k, 1], float(yaw))))
        scored.sort(key=lambda c: c[0])
        best = (tuple(pose), 0.0)
        for _, start in scored[:keep]:
            found, fit = self.search(points, start, 0.1, 0.1)
            if fit > best[1]:
                best = (found, fit)
        return best


def scan_points(ranges, angle_min, angle_increment, laser_xy=(0.0, 0.0), max_points=180, range_max=3.5,
                laser_yaw=0.0):
    """A scan's returns (up to `max_points`, evenly) in the robot's frame,
    the laser at `laser_xy` in it, turned `laser_yaw` from the robot's way."""
    pts = [
        (laser_xy[0] + r * math.cos(laser_yaw + angle_min + i * angle_increment),
         laser_xy[1] + r * math.sin(laser_yaw + angle_min + i * angle_increment))
        for i, r in enumerate(ranges)
        if r is not None and math.isfinite(r) and 0.05 < r < range_max
    ]
    if len(pts) > max_points:
        pts = pts[:: int(math.ceil(len(pts) / max_points))]
    return np.array(pts, dtype=float).reshape(-1, 2)


def from_pgm(path, occupied_thresh=0.65, resolution=0.05, origin=(-10.0, -10.0)):
    with open(path, "rb") as f:
        f.readline()
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h = map(int, line.split())
        f.readline()
        img = np.frombuffer(f.read(), dtype=np.uint8).reshape(h, w)[::-1]
    return Relocaliser(img < (1 - occupied_thresh) * 255, resolution, origin)


def main(argv):
    import json

    rel = from_pgm("/opt/ros/jazzy/share/nav2_bringup/maps/tb3_sandbox.pgm")
    t0, n = None, 0
    for line in open(argv[1]):
        d = json.loads(line)
        if "scan_t" not in d or not d.get("robot"):
            continue
        t0 = d["scan_t"] if t0 is None else t0
        n += 1
        if n % 20:
            continue
        pts = scan_points(d["r"], d["a0"], d["da"], (-0.064, 0.0))
        pose = d["robot"]
        before = rel.fit(pts, pose)
        found, after = rel.search(pts, pose) if before < 0.6 else (pose, before)
        shift = math.hypot(found[0] - pose[0], found[1] - pose[1])
        print(f"{d['scan_t'] - t0:6.1f} fit {before:.2f} -> {after:.2f}  moved {shift:.2f} m"
              f" {math.degrees(found[2] - pose[2]):+.1f} deg")


if __name__ == "__main__":
    import sys

    main(sys.argv)
