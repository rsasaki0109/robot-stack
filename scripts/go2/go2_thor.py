#!/usr/bin/env python3
"""A Unitree Go2 in MuJoCo crossing THÖR among the recorded people, on its
own laser: the body here, the brain in Rust (`examples/go2_brain.rs`).

- **World:** the THÖR room's walls (the 0.4 m cells nobody walked, as 1 m
  boxes) and every recorded person as a capsule (0.25 m radius, 1.7 m
  tall) moved along their track (`data/thor/<run>.csv`, interpolated as
  `examples/support/thor.rs` does). The people are kinematic: they push
  whatever is in their way and do not react.
- **Robot:** the MuJoCo Menagerie Go2 (torque-driven joints), walked by
  `trot.py`: a trot whose foot placement follows a commanded body
  velocity, leg IK and joint PD at 500 Hz.
- **Laser:** 360 beams in the world frame at 10 Hz from 0.5 m above the
  ground on the robot (`mj_multiRay` against walls and people only), up to
  8 m, with 2 cm of noise.
- **Loop:** every scan goes to the brain with the robot's position; every
  0.4 s the brain answers with a plan (3 s of positions). The body follows
  it: velocity feed-forward from the plan, position feedback, turning to
  face the way it walks.
- **Scored:** as in `thor_crossing`, a collision is a recorded person's
  centre within 0.5 m of the robot's (base) centre; also reported: any
  physical contact between a person and the robot, and falls.

    cargo build --release --example go2_brain --features navigation,perception
    cargo run --release --example thor_crossing --features navigation -- \\
        data/thor 16 --export thor_crossings.json
    git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
    pip install mujoco numpy
    python3 scripts/go2/go2_thor.py thor_crossings.json data/thor \\
        mujoco_menagerie/unitree_go2 out.jsonl [RUN INDEX] [--frames DIR] [--shard K/N]

Variants (environment): GO2_REACT=1 people step aside (`react.py`);
GO2_SHIELD=1 a safety layer on the tracks (GO2_SHIELD_M, GO2_SHIELD_H);
GO2_IDEAL=TAU a point with no legs reaching the commanded velocity in TAU s;
GO2_SEED laser noise; GO2_PLAN_EVERY scans per plan; GO2_KP, GO2_VY, GO2_TAU
the follower; GO2_READY=1 trot in place before setting off; GO2_RADIUS and
GO2_BRAIN_ARGS (`--speed`, `--lead`) the brain.
"""

import json
import math
import os
import subprocess
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import react  # noqa: E402
import trot  # noqa: E402

BRAIN = os.environ.get(
    "GO2_BRAIN",
    os.path.join(os.path.dirname(__file__), "../../target/release/examples/go2_brain"),
)
PED_R = 0.25
COLLIDE_M = 0.5
GOAL_TOL = 0.4
MAX_S = 40.0
BEAMS = 360
RANGE = 8.0
LASER_Z = 0.5
NOISE = 0.02
SCAN_DT = 0.1
PLAN_EVERY = int(os.environ.get("GO2_PLAN_EVERY", "4"))
# Trot in place while it looks before setting off, rather than stand.
READY = os.environ.get("GO2_READY", "0") == "1"
# Follow the plan this far ahead, for the trot's delay in reaching a speed.
TAU = float(os.environ.get("GO2_TAU", "0"))
SEED = int(os.environ.get("GO2_SEED", "0"))
# People step aside for the robot (`react.py`, as `thor_crossing --react`).
REACT = os.environ.get("GO2_REACT", "0") == "1"
REACT_DT = 0.05
# A safety layer under the plan: from the brain's tracks, at the body's
# rate, keep the commanded velocity clear of where people go next.
SHIELD = os.environ.get("GO2_SHIELD", "0") == "1"
SHIELD_H = float(os.environ.get("GO2_SHIELD_H", "1.0"))  # s ahead
SHIELD_M = float(os.environ.get("GO2_SHIELD_M", "0.15"))  # m beyond 0.5
# No legs (to tell what the body costs): a point that reaches the
# commanded velocity with this time constant (s); 0 is instantly, as the
# point robot of thor_crossing.
IDEAL = os.environ.get("GO2_IDEAL")
KP = float(os.environ.get("GO2_KP", "1.0"))
VY_MAX = float(os.environ.get("GO2_VY", "0.4"))
FRAME_DT = 0.4  # THÖR track spacing
MAX_PEOPLE = 16
DEBUG = bool(os.environ.get("GO2_DEBUG"))


def load_tracks(path):
    tracks = {}
    for line in open(path).read().splitlines()[1:]:
        f = line.split(",")
        tracks.setdefault(int(f[1]), []).append((float(f[0]), float(f[3]), float(f[4])))
    for tr in tracks.values():
        tr.sort()
    return tracks


def position(track, t):
    """As `Run::position`: linear between samples, absent outside the track
    or across a gap of more than 1.5 frames."""
    if not track or t < track[0][0] or t > track[-1][0]:
        return None
    lo, hi = 0, len(track) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if track[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    a, b = track[lo], track[hi]
    if b[0] - a[0] > 1.5 * FRAME_DT:
        return None
    u = 0.0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
    return (a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u)


def scene(menagerie, grid, cell):
    ox, oy = grid["origin"]
    nx, ny = grid["nx"], grid["ny"]
    occ = grid["occupied"]

    def wall(x, y):
        return not (0 <= x < nx and 0 <= y < ny) or occ[y * nx + x] == 1

    boxes = []
    for y in range(ny):
        for x in range(nx):
            # Only the walls next to free space.
            if wall(x, y) and any(
                not wall(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            ):
                cx, cy = ox + (x + 0.5) * cell, oy + (y + 0.5) * cell
                boxes.append(
                    f'<geom type="box" size="{cell / 2} {cell / 2} 0.5" pos="{cx} {cy} 0.5" '
                    f'group="4" rgba="0.45 0.46 0.5 1"/>'
                )
    people = "\n".join(
        f'<body name="p{i}" mocap="true" pos="{1000 + 3 * i} 1000 0">'
        f'<geom type="capsule" size="{PED_R} 0.6" pos="0 0 0.85" group="4" rgba="0.25 0.45 0.8 1"/>'
        f"</body>"
        for i in range(MAX_PEOPLE)
    )
    return f"""<mujoco model="go2 thor">
  <include file="go2.xml"/>
  <visual><headlight diffuse="0.35 0.35 0.35" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global offwidth="960" offheight="540"/></visual>
  <asset>
    <texture type="2d" name="floor" builtin="checker" rgb1="0.72 0.71 0.68" rgb2="0.66 0.65 0.62"
      width="300" height="300"/>
    <material name="floor" texture="floor" texuniform="true" texrepeat="2.5 2.5"/>
  </asset>
  <worldbody>
    <light pos="0 0 6" dir="0.3 0.2 -1" directional="true" diffuse="0.5 0.5 0.5"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="floor"/>
    {chr(10).join(boxes)}
    {people}
  </worldbody>
</mujoco>"""


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def plan_at(plan, t):
    """Position on the plan at t (clamped to its ends)."""
    if t <= plan[0][0]:
        return np.array(plan[0][1:])
    for a, b in zip(plan, plan[1:]):
        if a[0] <= t <= b[0]:
            u = (t - a[0]) / max(b[0] - a[0], 1e-9)
            return np.array(a[1:]) + (np.array(b[1:]) - np.array(a[1:])) * u
    return np.array(plan[-1][1:])


_DIRS = np.stack([np.cos(np.arange(16) * math.pi / 8), np.sin(np.arange(16) * math.pi / 8)], 1)
_S = np.linspace(0.0, SHIELD_H, 11)


def shield(vw, xy, tracks, age):
    """The velocity closest to `vw` that keeps the robot `SHIELD_M` clear
    of every track (constant velocity) over the next `SHIELD_H` s; or the
    clearest. `tracks` are [x, y, vx, vy] from `age` s ago."""
    if not tracks:
        return vw
    tr = np.asarray(tracks, dtype=float)
    cands = np.concatenate([vw[None] * np.array([[1.0], [0.5], [0.0]]),
                            _DIRS * 0.4, _DIRS * 0.8])
    # people: (T, S, 2); robot: (C, S, 2)
    ppl = tr[:, None, :2] + tr[:, None, 2:] * (age + _S)[None, :, None]
    rob = xy[None, None, :] + cands[:, None, :] * _S[None, :, None]
    dist = np.linalg.norm(rob[:, None] - ppl[None], axis=-1).min(axis=(1, 2))
    clear = dist - COLLIDE_M
    if clear[0] >= SHIELD_M:
        return vw
    score = np.minimum(clear, SHIELD_M) * 10.0 - np.linalg.norm(cands - vw, axis=1)
    return cands[int(np.argmax(score))]


def crossing(c, grid, cell, tracks, menagerie, frames_dir=None):
    # Next to go2.xml, so its meshes are found.
    path = os.path.join(menagerie, f"_thor_{os.getpid()}.xml")
    with open(path, "w") as f:
        f.write(scene(menagerie, grid, cell))
    try:
        m = mujoco.MjModel.from_xml_path(path)
    finally:
        os.remove(path)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    robot_bodies = {m.body(n).id for n in ["base"]} | {
        b for b in range(m.nbody) if m.body_rootid[b] == m.body("base").id
    }
    person_geoms = {int(m.body(f"p{i}").geomadr[0]) for i in range(MAX_PEOPLE)}
    sx, sy = c["start"]
    gx, gy = c["goal"]
    yaw0 = math.atan2(gy - sy, gx - sx)
    d.qpos[0:2] = [sx, sy]
    d.qpos[3:7] = [math.cos(yaw0 / 2), 0, 0, math.sin(yaw0 / 2)]
    mujoco.mj_forward(m, d)

    brain = subprocess.Popen(
        [BRAIN, DATA, c["run"], str(c["index"]), "--radius", os.environ.get("GO2_RADIUS", "0.35")]
        + os.environ.get("GO2_BRAIN_ARGS", "").split(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    head = json.loads(brain.stdout.readline())
    assert abs(head["t0"] - c["t0"]) < 1e-6, (head, c["t0"])

    gait = trot.Trot()
    dt = m.opt.timestep
    ids = sorted(tracks)
    rng = np.random.default_rng(c["index"] * 1000 + sum(c["run"].encode()) + 7919 * SEED)
    # Walls and people only (group 4), not the robot.
    geomgroup = np.array([0, 0, 0, 0, 1, 0], dtype=np.uint8)
    angles = -math.pi + 2 * math.pi * np.arange(BEAMS) / BEAMS
    vec = np.stack([np.cos(angles), np.sin(angles), np.zeros(BEAMS)], axis=1).ravel()
    geomid = np.zeros(BEAMS, dtype=np.int32)
    dist = np.zeros(BEAMS)

    # Where everyone is: as recorded, or pushed aside (from t0 on).
    shifted = None

    def where(pid, t):
        if shifted is not None:
            return shifted.get(pid)
        return position(tracks[pid], t)

    def place_people(t):
        slots = 0
        for pid in ids:
            p = where(pid, t)
            if p is not None and slots < MAX_PEOPLE:
                d.mocap_pos[slots] = [p[0], p[1], 0.0]
                slots += 1
        for k in range(slots, MAX_PEOPLE):
            d.mocap_pos[k] = [1000 + 3 * k, 1000, 0]

    def present(t):
        return [p for p in (where(pid, t) for pid in ids) if p is not None]

    def scan_and_think(t, want_plan):
        pnt = np.array([d.qpos[0], d.qpos[1], LASER_Z])
        mujoco.mj_multiRay(m, d, pnt, vec, geomgroup, 1, -1, geomid, dist, None, BEAMS, RANGE)
        r = np.where(dist < 0, RANGE, dist) + rng.normal(0, NOISE, BEAMS)
        r = np.clip(r, 0.0, RANGE)
        msg = {"t": t, "x": float(d.qpos[0]), "y": float(d.qpos[1]),
               "vx": float(d.qvel[0]), "vy": float(d.qvel[1]),
               "yaw": yaw_of(d.qpos[3:7]),
               "ranges": [round(float(x), 3) for x in r], "plan": want_plan}
        brain.stdin.write(json.dumps(msg) + "\n")
        brain.stdin.flush()
        return json.loads(brain.stdout.readline())

    t0 = c["t0"]
    t = t0 - 1.0
    steps_per_scan = int(round(SCAN_DT / dt))
    # Looking for 1 s, standing, before it sets off; people pass through it
    # then (the crossing starts at t0, as in thor_crossing).
    pg = sorted(person_geoms)
    contype, conaff = m.geom_contype[pg].copy(), m.geom_conaffinity[pg].copy()
    m.geom_contype[pg] = 0
    m.geom_conaffinity[pg] = 0
    for k in range(10):
        place_people(t)
        for _ in range(steps_per_scan):
            trot.step(m, d, gait, (0, 0, 0), READY and k >= 5)
        scan_and_think(t, False)
        t += SCAN_DT
    m.geom_contype[pg] = contype
    m.geom_conaffinity[pg] = conaff
    t = t0
    offsets = react.Offsets() if REACT else None
    react_every = int(round(REACT_DT / dt))
    if offsets is not None:
        shifted = offsets.step(tracks, position, (d.qpos[0], d.qpos[1]), t, REACT_DT)
    n_step = 0
    plan = []
    min_clear = math.inf
    first_hit = None
    contact = False
    fell = False
    reached = False
    scan_k = 0
    log = []
    while t < t0 + MAX_S:
        x, y = d.qpos[0], d.qpos[1]
        if math.hypot(gx - x, gy - y) <= GOAL_TOL:
            reached = True
            break
        reply = scan_and_think(t, scan_k % PLAN_EVERY == 0)
        t_scan = t
        if "plan" in reply:
            plan = reply["plan"]
        scan_k += 1
        for _ in range(steps_per_scan):
            if offsets is not None and n_step % react_every == 0 and n_step > 0:
                shifted = offsets.step(tracks, position, (d.qpos[0], d.qpos[1]), t, REACT_DT)
            n_step += 1
            place_people(t)
            x, y, yaw = d.qpos[0], d.qpos[1], yaw_of(d.qpos[3:7])
            if plan:
                pd = plan_at(plan, t + TAU)
                ff = (plan_at(plan, t + TAU + 0.1) - pd) / 0.1
                vw = ff + KP * (pd - np.array([x, y]))
            else:
                ff = vw = np.zeros(2)
            speed = np.linalg.norm(vw)
            if speed > 1.0:
                vw = vw / speed
            if SHIELD:
                vw = shield(vw, np.array([x, y]), reply.get("tracks", []), t - t_scan)
            c_, s_ = math.cos(yaw), math.sin(yaw)
            vx, vy = c_ * vw[0] + s_ * vw[1], -s_ * vw[0] + c_ * vw[1]
            # What the trot was tested to follow.
            vx, vy = max(-0.3, min(1.0, vx)), max(-VY_MAX, min(VY_MAX, vy))
            # Face where the plan is in 1 s when that is some way off; the
            # plan's own steps turn every 0.1 s, and the Go2 walks sideways
            # and back as well as forward.
            ahead = plan_at(plan, t + 1.0) - np.array([x, y]) if plan else np.zeros(2)
            if np.linalg.norm(ahead) > 0.5:
                want = math.atan2(ahead[1], ahead[0])
                err = (want - yaw + math.pi) % (2 * math.pi) - math.pi
                wz = max(-1.0, min(1.0, 1.5 * err))
            else:
                wz = 0.0
            if IDEAL is None:
                trot.step(m, d, gait, (vx, vy, wz), True)
            else:
                lag = float(IDEAL)
                u = 1.0 if lag <= 0 else min(1.0, dt / lag)
                d.qvel[0:2] += (vw - d.qvel[0:2]) * u
                d.qpos[0:2] += d.qvel[0:2] * dt
                mujoco.mj_kinematics(m, d)
            t += dt
            for p in present(t):
                # Clearance as in thor_crossing: centres closer than 0.5 m collide.
                min_clear = min(min_clear, math.hypot(p[0] - d.qpos[0], p[1] - d.qpos[1]) - COLLIDE_M)
            if min_clear <= 0.0 and first_hit is None:
                first_hit = t - t0
            for i in range(d.ncon if IDEAL is None else 0):
                g1, g2 = d.contact[i].geom1, d.contact[i].geom2
                for a, b in ((g1, g2), (g2, g1)):
                    if a in person_geoms and m.geom_bodyid[b] in robot_bodies:
                        contact = True
            if d.qpos[2] < 0.15 and not fell:
                fell = True
                if DEBUG:
                    others = {m.geom(d.contact[i].geom1 if m.geom_bodyid[d.contact[i].geom2] in robot_bodies
                                     else d.contact[i].geom2).name or "box"
                              for i in range(d.ncon)}
                    print(f"FELL at {t - t0:.2f}: contacts with {others}", file=sys.stderr)
            if DEBUG and abs((t - t0) % 0.5) < dt / 2:
                print(f"t {t - t0:5.2f} z {d.qpos[2]:.3f} at {x:+.2f} {y:+.2f} yaw {yaw:+.2f} "
                      f"cmd {vx:+.2f} {vy:+.2f} {wz:+.2f} ff {ff.round(2)} "
                      f"plan {[[round(v, 2) for v in p] for p in plan[:1] + plan[-1:]]}", file=sys.stderr)
        if frames_dir is not None:
            log.append({"t": round(t - t0, 2), "q": d.qpos.tolist(), "people": d.mocap_pos[:, :2].tolist(),
                        "plan": plan, "safe": reply.get("safe"), "det": reply.get("det", []), "tracks": reply.get("tracks", [])})
        if fell:
            break
    brain.stdin.close()
    brain.wait()
    res = {
        "run": c["run"], "index": c["index"], "collided": min_clear <= 0.0, "contact": contact,
        "fell": fell, "reached": reached, "time_s": round(t - t0, 2) if reached else MAX_S,
        "min_clear_m": round(min_clear, 3),
        "first_collision_s": None if first_hit is None else round(first_hit, 2),
    }
    if frames_dir is not None:
        os.makedirs(frames_dir, exist_ok=True)
        json.dump({"crossing": c, "result": res, "log": log},
                  open(os.path.join(frames_dir, f"{c['run']}_{c['index']}.json"), "w"))
    return res


def main():
    global DATA
    args = [a for a in sys.argv[1:]]
    frames_dir = None
    if "--frames" in args:
        i = args.index("--frames")
        frames_dir = args[i + 1]
        del args[i : i + 2]
    export, DATA, menagerie, out_path = args[:4]
    shard = None
    if "--shard" in args:
        i = args.index("--shard")
        shard = tuple(int(v) for v in args[i + 1].split("/"))
        del args[i : i + 2]
    only = (args[4], int(args[5])) if len(args) >= 6 else None
    data = json.load(open(export))
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["run"], r["index"]))
    tracks_by_run = {}
    with open(out_path, "a") as out:
        for k, c in enumerate(data["crossings"]):
            if shard and k % shard[1] != shard[0]:
                continue
            key = (c["run"], c["index"])
            if key in done or (only and key != only):
                continue
            if c["run"] not in tracks_by_run:
                tracks_by_run[c["run"]] = load_tracks(os.path.join(DATA, f"{c['run']}.csv"))
            r = crossing(c, data["experiments"][c["exp"]], data["cell_m"], tracks_by_run[c["run"]],
                         menagerie, frames_dir)
            out.write(json.dumps(r) + "\n")
            out.flush()
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
