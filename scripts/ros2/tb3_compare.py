#!/usr/bin/env python3
"""Nav2 and `brain_node.py` on Nav2's own TurtleBot3 Gazebo simulation,
under the same conditions.

Each run starts Gazebo (headless) with the TB3 sandbox world, the waffle,
Nav2's map, map_server and AMCL from `nav2_bringup`, and either

- `nav2`: Nav2 itself, `tb3_simulation_launch.py headless:=True
  use_rviz:=False` with its default parameters (MPPI, `vx_max` 0.5 m/s,
  velocity smoother, collision monitor), or
- `brain`: `tb3_brain.launch.py` (the same sim and localization, the brain
  in place of Nav2's navigation, at most 0.5 m/s and 1.9 rad/s as MPPI);

then, through Nav2's `BasicNavigator`, sets AMCL's initial pose where the
robot is spawned and sends the same goals one after another with
`goToPose`. Per goal it measures: the result, the sim time taken, the path
length (the robot's pose in the map, by TF) and the nearest the laser saw
anything (m, a measure of clearance).

There are no people in this world: this is the static baseline, where Nav2
is on home ground.

    python3.12 scripts/ros2/tb3_compare.py nav2 OUT.jsonl
    python3.12 scripts/ros2/tb3_compare.py brain OUT.jsonl --brain target/release/examples/nav_brain \\
        [--brain-args "--radius 0.25 --speed 0.5 --cell 0.1 --gate 0.5 --accel 0.3 --confirm 3 --wall-margin 0.15"]
    python3.12 scripts/ros2/tb3_compare.py report nav2=A.jsonl brain=B.jsonl
"""

import json
import math
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROS2 = ["/usr/bin/python3.12", "/opt/ros/jazzy/bin/ros2"]
START = (-2.0, -0.5)
GOALS = [(1.8, 0.5, 0.0), (0.5, 1.8, 1.57), (-0.5, -1.8, -1.57), (-1.8, 0.5, 3.14), (0.55, -0.55, 0.0)]


def walls():
    """The occupied cells of Nav2's TB3 map, as their centres (m)."""
    import numpy as np
    import yaml
    from PIL import Image

    d = os.path.join("/opt/ros/jazzy/share/nav2_bringup/maps")
    meta = yaml.safe_load(open(os.path.join(d, "tb3_sandbox.yaml")))
    im = np.array(Image.open(os.path.join(d, meta["image"])))[::-1]
    res, origin = meta["resolution"], meta["origin"]
    ij = np.argwhere(im < 100)
    return np.stack([ij[:, 1] * res + origin[0] + res / 2, ij[:, 0] * res + origin[1] + res / 2], 1), res


def wall_distance(trace):
    """The nearest the robot's centre came to the map's walls (m, to a
    cell's edge): clearance by ground the laser does not see the same way
    from every heading."""
    import numpy as np

    if not trace:
        return math.nan
    cells, res = WALLS if WALLS else walls()
    pts = np.array(trace[::5] + [trace[-1]])
    d = np.min(np.hypot(pts[:, None, 0] - cells[None, :, 0], pts[:, None, 1] - cells[None, :, 1]), 1)
    return float(d.min() - res / 2)


WALLS = None


def drive(mode, out):
    import rclpy
    import tf2_ros
    from geometry_msgs.msg import PoseStamped
    from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
    from rclpy.time import Time
    from geometry_msgs.msg import PoseArray
    from sensor_msgs.msg import LaserScan

    rclpy.init()
    nav = BasicNavigator()
    tf = tf2_ros.Buffer()
    tf2_ros.TransformListener(tf, nav)
    near = {"m": math.inf}

    def on_scan(msg):
        r = [(x, k) for k, x in enumerate(msg.ranges) if math.isfinite(x) and x > msg.range_min]
        if r and min(r)[0] < near["m"]:
            near["m"], k = min(r)
            # Where the robot was, and which way (in its frame) the return was.
            p = where_yaw()
            near["at"] = None if p is None else [round(p[0], 2), round(p[1], 2), round(p[2], 2),
                                                 round(msg.angle_min + k * msg.angle_increment, 2)]

    nav.create_subscription(LaserScan, "/scan", on_scan, 10)
    people = {"frames": 0, "seen": []}  # the brain's tracks (none in this world)

    def on_people(msg):
        people["frames"] += 1
        people["seen"] += [(round(p.position.x, 1), round(p.position.y, 1)) for p in msg.poses]

    nav.create_subscription(PoseArray, "/people", on_people, 10)

    def pose(x, y, yaw):
        p = PoseStamped()
        p.header.frame_id = "map"
        p.header.stamp = nav.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return p

    def where():
        try:
            t = tf.lookup_transform("map", "base_footprint", Time()).transform.translation
            return t.x, t.y
        except Exception:  # noqa: BLE001 (no TF yet)
            return None

    def where_yaw():
        try:
            tr = tf.lookup_transform("map", "base_footprint", Time()).transform
            q = tr.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            return tr.translation.x, tr.translation.y, yaw
        except Exception:  # noqa: BLE001 (no TF yet)
            return None

    def sim_now():
        return nav.get_clock().now().nanoseconds * 1e-9

    nav.setInitialPose(pose(*START, 0.0))
    nav.waitUntilNav2Active(navigator="bt_navigator" if mode == "nav2" else "space_time_brain", localizer="amcl")
    t0 = time.time()
    while time.time() - t0 < 5.0:
        rclpy.spin_once(nav, timeout_sec=0.05)
    rows = []
    for gx, gy, gyaw in GOALS:
        near["m"], near["at"] = math.inf, None
        people["frames"], people["seen"] = 0, []
        t_start, last, length = sim_now(), where(), 0.0
        trace = []
        nav.goToPose(pose(gx, gy, gyaw))
        w0 = time.time()
        while not nav.isTaskComplete():
            rclpy.spin_once(nav, timeout_sec=0.05)
            p = where()
            if p is not None and last is not None:
                length += math.hypot(p[0] - last[0], p[1] - last[1])
            last = p if p is not None else last
            if p is not None:
                trace.append(p)
            if time.time() - w0 > 240.0:
                nav.cancelTask()
        result = nav.getResult()
        p = where() or (math.nan, math.nan)
        row = {
            "mode": mode, "goal": [gx, gy, gyaw], "result": str(result).split(".")[-1],
            "time_s": round(sim_now() - t_start, 2), "length_m": round(length, 2),
            "off_m": round(math.hypot(p[0] - gx, p[1] - gy), 3), "nearest_m": round(near["m"], 3),
            "nearest_at": near.get("at"),
            "wall_m": round(wall_distance(trace), 3),
            "wall_s": round(time.time() - w0, 1),
        }
        if mode != "nav2":
            # Where the brain saw "people" (there are none): the 5 commonest 0.1 m cells.
            counts = {}
            for c in people["seen"]:
                counts[c] = counts.get(c, 0) + 1
            row["tracks_a_frame"] = round(len(people["seen"]) / max(people["frames"], 1), 2)
            row["track_cells"] = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
        rows.append(row)
        print(json.dumps(row), flush=True)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
    nav.destroy_node()
    rclpy.shutdown()


def run(mode, out, brain, brain_args=None, launch_args=None):
    if mode == "nav2":
        cmd = ROS2 + ["launch", "nav2_bringup", "tb3_simulation_launch.py", "headless:=True", "use_rviz:=False"]
    else:
        cmd = ROS2 + ["launch", os.path.join(HERE, "tb3_brain.launch.py"), f"brain:={brain}"]
        if brain_args:
            cmd.append(f"brain_args:={brain_args}")
        cmd += launch_args or []
    # Gazebo's bridge dies at start now and then (and then nothing moves):
    # a run with no goal done in its first 4 minutes starts over, up to 3 times.
    for attempt in range(3):
        log = open(out + ".log", "w")
        sim = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        open(out, "w").close()
        child = subprocess.Popen([sys.executable, __file__, "_drive", mode, out], start_new_session=True)
        t0 = time.time()
        try:
            while child.poll() is None:
                time.sleep(2.0)
                if (time.time() - t0 > 240.0 and os.path.getsize(out) == 0) or time.time() - t0 > 1800.0:
                    break
            if child.poll() is not None:
                return child.returncode
            print(f"no goal done in time (attempt {attempt + 1}): starting over", flush=True)
        finally:
            for proc in (child, sim):
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGINT)
                    try:
                        proc.wait(20)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
            # Gazebo outlives a launch's SIGINT at times: anything left of this run.
            subprocess.run(["pkill", "-f", "gz sim -r -s /tmp/nav2_"], check=False)
    return 1


def report(specs):
    """Per goal, then each run's totals; NAME=A.jsonl,B.jsonl,... are runs
    of one setting, summed up as their mean and range."""
    print(f"{'':16}{'goal':>16}  {'result':>9}  {'time s':>7}  {'path m':>7}  {'off m':>6}  {'laser m':>7}  {'wall m':>6}")
    for spec in specs:
        name, paths = spec.split("=", 1)
        totals = []
        for k, path in enumerate(paths.split(",")):
            rows = [json.loads(line) for line in open(path) if line.strip()]
            if not rows:
                continue
            for r in rows if k == 0 else []:
                g = f"({r['goal'][0]:+.2f},{r['goal'][1]:+.2f})"
                print(f"{name:16}{g:>16}  {r['result']:>9}  {r['time_s']:7.1f}  {r['length_m']:7.2f}  {r['off_m']:6.2f}"
                      f"  {r['nearest_m']:7.2f}  {r.get('wall_m', math.nan):6.2f}")
            ok = sum(r["result"] == "SUCCEEDED" for r in rows)
            t = (ok, len(rows), sum(r["time_s"] for r in rows), sum(r["length_m"] for r in rows),
                 min(r["nearest_m"] for r in rows), min(r.get("wall_m", math.nan) for r in rows))
            totals.append(t)
            print(f"{name:16}{'run ' + str(k + 1):>16}  {f'{t[0]}/{t[1]}':>9}  {t[2]:7.1f}  {t[3]:7.2f}  {'':6}  {t[4]:7.2f}  {t[5]:6.2f}")
        if len(totals) > 1:
            def span(i):
                v = [t[i] for t in totals]
                return f"{sum(v) / len(v):.2f} ({min(v):.2f}-{max(v):.2f})"
            print(f"{name:16}{'mean (range)':>16}  {sum(t[0] for t in totals)}/{sum(t[1] for t in totals)}"
                  f"  time {span(2)}  path {span(3)}  laser {span(4)}  wall {span(5)}")


def main():
    args = sys.argv[1:]
    if args[0] == "_drive":
        drive(args[1], args[2])
    elif args[0] == "report":
        report(args[1:])
    else:
        brain = args[args.index("--brain") + 1] if "--brain" in args else "target/release/examples/nav_brain"
        brain_args = args[args.index("--brain-args") + 1] if "--brain-args" in args else None
        launch_args = [a for a in args[2:] if ":=" in a]  # e.g. lookahead_s:=0.2
        sys.exit(run(args[0], args[1], os.path.abspath(brain), brain_args, launch_args))


if __name__ == "__main__":
    main()
