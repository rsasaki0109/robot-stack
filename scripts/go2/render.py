#!/usr/bin/env python3
"""A Go2 crossing recorded by `go2_thor.py --frames DIR` as a GIF: the
MuJoCo scene from above at an angle, with what the brain had: its laser's
detections (yellow), each track's next 3 s (red), and its plan (orange).

    MUJOCO_GL=egl python3 scripts/go2/render.py DIR/Exp_3_run_3_3.json \\
        thor_crossings.json mujoco_menagerie/unitree_go2 out.gif
"""

import json
import os
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import go2_thor  # noqa: E402

W, H = 640, 400
YELLOW = (0.95, 0.8, 0.1, 1.0)
RED = (0.9, 0.15, 0.1, 0.9)
ORANGE = (1.0, 0.55, 0.1, 0.9)
GREEN = (0.15, 0.65, 0.3, 1.0)


def add(scene, kind, size, pos, rgba, mat=None):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, kind, np.array(size, dtype=float), np.array(pos, dtype=float),
                        np.eye(3).ravel() if mat is None else mat, np.array(rgba, dtype=np.float32))
    scene.ngeom += 1


def line(scene, a, b, width, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                        np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.array(a, dtype=float),
                         np.array(b, dtype=float))
    scene.ngeom += 1


def main():
    rec_path, export, menagerie, out = sys.argv[1:5]
    rec = json.load(open(rec_path))
    c, res, log = rec["crossing"], rec["result"], rec["log"]
    data = json.load(open(export))
    path = os.path.join(menagerie, f"_render_{os.getpid()}.xml")
    with open(path, "w") as f:
        f.write(go2_thor.scene(menagerie, data["experiments"][c["exp"]], data["cell_m"]))
    try:
        m = mujoco.MjModel.from_xml_path(path)
    finally:
        os.remove(path)
    # The room's size, not the parked people's (1 km away), sets the clip
    # planes.
    m.stat.extent = 10.0
    m.vis.map.znear = 0.01
    m.vis.map.zfar = 5.0
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    sx, sy = c["start"]
    gx, gy = c["goal"]
    cam.lookat[:] = [(sx + gx) / 2, (sy + gy) / 2, 0.0]
    cam.distance = 8.0
    cam.elevation = -58
    cam.azimuth = 90 + np.degrees(np.arctan2(gy - sy, gx - sx))
    opt = mujoco.MjvOption()
    opt.geomgroup[4] = 1  # walls and people
    font = ImageFont.load_default()
    frames = []
    hit_at = None
    for e in log:
        d.qpos[:] = e["q"]
        for k, p in enumerate(e["people"]):
            d.mocap_pos[k] = [p[0], p[1], 0.0]
        mujoco.mj_forward(m, d)
        r.update_scene(d, cam, opt)
        s = r.scene
        add(s, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.4, 0.01, 0], [gx, gy, 0.01], GREEN)
        for p in e["det"]:
            add(s, mujoco.mjtGeom.mjGEOM_SPHERE, [0.09, 0, 0], [p[0], p[1], 1.9], YELLOW)
        for x, y, vx, vy in e["tracks"]:
            line(s, [x, y, 0.05], [x + 3 * vx, y + 3 * vy, 0.05], 0.03, RED)
        pts = [p[1:] for p in e["plan"]]
        for a, b in zip(pts, pts[1:]):
            line(s, [a[0], a[1], 0.04], [b[0], b[1], 0.04], 0.025, ORANGE)
        img = Image.fromarray(r.render())
        x, y = e["q"][0], e["q"][1]
        close = any(np.hypot(p[0] - x, p[1] - y) < 0.5 for p in e["people"])
        if close and hit_at is None:
            hit_at = e["t"]
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, W, 44], fill=(18, 20, 26))
        dr.text((10, 6), "UNITREE GO2 IN MUJOCO, THOR LAB, REAL PEOPLE (MOTION CAPTURE REPLAY)", fill=(200, 200, 200), font=font)
        dr.text((10, 24), "SEES ONLY ITS LASER: YELLOW DETECTIONS, RED TRACKS 3 S AHEAD, ORANGE PLAN", fill=(240, 200, 60), font=font)
        if hit_at is not None:
            status, col = f"CONTACT AT {hit_at:.1f} S", (230, 40, 30)
        elif e is log[-1] and res["reached"]:
            status, col = f"NO CONTACT, THERE {res['time_s']:.1f} S", (40, 170, 80)
        else:
            status, col = f"{e['t']:.1f} S", (255, 255, 255)
        dr.rectangle([0, H - 30, W, H], fill=(18, 20, 26))
        dr.text((10, H - 22), status, fill=col, font=font)
        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))
    frames += [frames[-1]] * 15
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    print("wrote", out, len(frames), "frames")


if __name__ == "__main__":
    main()
