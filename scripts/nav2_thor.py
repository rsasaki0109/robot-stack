#!/usr/bin/env python3
"""The THÖR crossings with the real Nav2 (ROS 2 Jazzy) driving.

A small simulator stands in for the robot and the world: it owns the clock
(/clock), drives a differential-drive base from /cmd_vel, publishes its
odometry and TF (map -> odom -> base_link), the walls as /map, and a 2D
laser (/scan, 360 beams, 0.05-8 m) ray-cast against the walls and the
recorded people (discs of 0.25 m), and the true people on `/sim/people`
(PoseArray, map frame, stamped as the laser), to score a detector by. Nav2's own bringup (bt_navigator,
planner, controller, costmaps, behaviours, velocity smoother, collision
monitor) gets one NavigateToPose goal per crossing. The people are the
recorded ones and do not react, as in `examples/thor_crossing.rs`; a
collision is any moment closer than 0.5 m.

    cargo run --release --example thor_crossing --features navigation -- \
        data/thor 16 --export thor_crossings.json
    ros2 launch nav2_bringup navigation_launch.py use_sim_time:=True \
        params_file:=nav2_thor_params.yaml &
    python3 scripts/nav2_thor.py thor_crossings.json results.jsonl

`NAV2_HOLONOMIC=1` lets the base also move sideways (`linear.y`);
`NAV2_UNITREE=1` speaks a Go2's interface (sport requests, sportmodestate);
`NAV2_CLOUD=1` gives the laser as a point cloud on `utlidar/cloud`
(`NAV2_CLOUD=3d`: people and walls 1.2 m tall);
`NAV2_NO_MAP=1` leaves `/map` and `map` -> `odom` to a SLAM node;
`NAV2_WATCH=1` lets the people walk the second before the start while the
robot waits (the export's "before"); `NAV2_INITIALPOSE=1` tells a
localising SLAM node each crossing's start on `/initialpose`;
`NAV2_MAP_OUT=PATH` maps the empty room instead of running the crossings
(pose graph at PATH, map at PATH.yaml). Anything that answers
NavigateToPose can drive in place of Nav2, e.g. `scripts/ros2/brain_node.py`.
"""

import json
import os
import math
import sys
import threading
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Time
from geometry_msgs.msg import (
    Pose,
    PoseArray,
    PoseStamped,
    PoseWithCovarianceStamped,
    TransformStamped,
    Twist,
    TwistStamped,
)
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

DT = 0.05  # simulation step (s)
ROBOT_R = 0.25
PED_R = 0.25
GOAL_TOL = 0.4
MAX_S = 40.0
BEAMS = 360
RANGE_MAX = 8.0
TRACE_DIR = os.environ.get("NAV2_TRACE_DIR")  # one robot trace per crossing
RTF = float(__import__("os").environ.get("NAV2_RTF", "1.0"))  # real-time factor
# NAV2_HOLONOMIC=1: the base also moves sideways (/cmd_vel linear.y), as a
# legged robot does; otherwise a differential drive.
HOLONOMIC = os.environ.get("NAV2_HOLONOMIC") == "1"
# NAV2_UNITREE=1: the base speaks the Unitree Go2's ROS 2 interface instead
# of /cmd_vel, /odom and TF odom -> base_link: sport API requests in
# (/api/sport/request, Move and StopMove), unitree_go/SportModeState out
# (sportmodestate), and it walks sideways too. Needs Unitree's unitree_api
# and unitree_go messages; scripts/ros2/go2_sport_bridge.py bridges.
UNITREE = os.environ.get("NAV2_UNITREE") == "1"
if UNITREE:
    from unitree_api.msg import Request as SportRequest
    from unitree_go.msg import SportModeState

    HOLONOMIC = True
# NAV2_CLOUD=1: the laser comes out as a point cloud on utlidar/cloud (frame
# utlidar_lidar), as a Go2's lidar's does, not as /scan; NAV2_CLOUD=3d: the
# same with people and walls 1.2 m tall (points from -0.1 to 1.1 m), for a
# detector that looks for bodies standing up.
CLOUD = os.environ.get("NAV2_CLOUD") in ("1", "3d")
CLOUD_Z = (-0.1, 0.3, 0.7, 1.1) if os.environ.get("NAV2_CLOUD") == "3d" else (-0.1, 0.0, 0.1)
# NAV2_NO_MAP=1: no /map and no map -> odom, for a SLAM node to make them.
NO_MAP = os.environ.get("NAV2_NO_MAP") == "1"
# NAV2_INITIALPOSE=1: after placing the robot at a crossing's start, tell a
# localising SLAM node where it is (/initialpose), as one would in RViz.
INITIALPOSE = os.environ.get("NAV2_INITIALPOSE") == "1"
# NAV2_MAP_OUT=PATH: instead of the crossings, walk the empty room through
# their starts and goals (the first NAV2_MAP_GOALS, 8), then have
# slam_toolbox save its pose graph to PATH (for localization mode).
MAP_OUT = os.environ.get("NAV2_MAP_OUT")


def stamp(t):
    s = Time()
    ns = int(round(t * 1e9))
    s.sec, s.nanosec = divmod(ns, 1_000_000_000)
    return s


class Sim(Node):
    def __init__(self):
        super().__init__("thor_sim")
        self.t = 1000.0
        self.pose = [0.0, 0.0, 0.0]
        self.cmd = (0.0, 0.0)
        self.side = 0.0
        self.lock = threading.Lock()
        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        # Where the people really are, to score a tracker against.
        self.truth_pub = self.create_publisher(PoseArray, "/sim/people", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", 10)
        self.cloud_pub = self.create_publisher(PointCloud2, "utlidar/cloud", 10)
        latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.map_pub = self.create_publisher(OccupancyGrid, "/map", latched)
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        if UNITREE:
            self.state_pub = self.create_publisher(SportModeState, "sportmodestate", 10)
            self.create_subscription(SportRequest, "/api/sport/request", self.on_sport, 10)
        else:
            self.create_subscription(Twist, "/cmd_vel", self.on_twist, 10)
        self.create_subscription(TwistStamped, "/cmd_vel_stamped", self.on_twist_stamped, 10)
        # Nav2's global path, for drawing (NAV2_TRACE_DIR).
        self.plan = []
        self.create_subscription(Path, "/plan", self.on_plan, 10)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.initialpose_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.clear = [
            self.create_client(ClearEntireCostmap, "/global_costmap/clear_entirely_global_costmap"),
            self.create_client(ClearEntireCostmap, "/local_costmap/clear_entirely_local_costmap"),
        ]
        fixed = []
        links = [("base_link", "base_scan"), ("base_link", "base_footprint"), ("base_link", "utlidar_lidar")]
        if not NO_MAP:
            links.append(("map", "odom"))
        for parent, child in links:
            tf = TransformStamped()
            tf.header.frame_id = parent
            tf.child_frame_id = child
            tf.transform.rotation.w = 1.0
            fixed.append(tf)
        self.static_tf.sendTransform(fixed)
        self.walls = None

    def on_twist(self, msg):
        with self.lock:
            self.cmd = (msg.linear.x, msg.angular.z)
            self.side = msg.linear.y if HOLONOMIC else 0.0

    def on_sport(self, msg):
        api = msg.header.identity.api_id
        with self.lock:
            if api == 1008:  # Move
                p = json.loads(msg.parameter)
                self.cmd = (p["x"], p["z"])
                self.side = p["y"]
            elif api == 1003:  # StopMove
                self.cmd = (0.0, 0.0)
                self.side = 0.0

    def initial_pose(self):
        x, y, yaw = self.pose
        p = PoseWithCovarianceStamped()
        p.header.frame_id = "map"
        p.header.stamp = stamp(self.t)
        p.pose.pose.position.x, p.pose.pose.position.y = float(x), float(y)
        p.pose.pose.orientation.z = math.sin(yaw / 2)
        p.pose.pose.orientation.w = math.cos(yaw / 2)
        p.pose.covariance[0] = p.pose.covariance[7] = 0.01
        p.pose.covariance[35] = 0.01
        self.initialpose_pub.publish(p)

    def go(self, gx, gy, people=()):
        """Send a NavigateToPose goal and walk until within GOAL_TOL or
        MAX_S; True when reached."""
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = stamp(self.t)
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(gx), float(gy)
        goal.pose.pose.orientation.w = 1.0
        fut = self.nav.send_goal_async(goal)
        while not fut.done():
            self.step(list(people))
        t0 = self.t
        while self.t - t0 < MAX_S:
            if math.hypot(gx - self.pose[0], gy - self.pose[1]) <= GOAL_TOL:
                return True
            self.step(list(people))
        fut.result().cancel_goal_async()
        return False

    def on_plan(self, msg):
        pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        with self.lock:
            self.plan = pts

    def on_twist_stamped(self, msg):
        self.on_twist(msg.twist)

    def set_map(self, exp):
        cell = 0.4
        nx, ny = exp["nx"], exp["ny"]
        occ = np.array(exp["occupied"], dtype=bool).reshape(ny, nx)
        self.walls = (np.array(exp["origin"], dtype=float), cell, occ)
        m = OccupancyGrid()
        m.header.frame_id = "map"
        m.header.stamp = stamp(self.t)
        m.info.resolution = cell
        m.info.width = nx
        m.info.height = ny
        m.info.origin.position.x = float(exp["origin"][0])
        m.info.origin.position.y = float(exp["origin"][1])
        m.info.origin.orientation.w = 1.0
        m.data = [100 if o else 0 for o in occ.flatten()]
        if not NO_MAP:
            self.map_pub.publish(m)

    def scan(self, people):
        """Ranges from the robot over BEAMS directions, against the walls
        (stepped at 2 cm) and the people (exact ray-disc)."""
        x, y, yaw = self.pose
        angles = yaw + np.linspace(-math.pi, math.pi, BEAMS, endpoint=False)
        d = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        ranges = np.full(BEAMS, RANGE_MAX)
        origin, cell, occ = self.walls
        steps = np.arange(0.02, RANGE_MAX, 0.02)
        px = x + d[:, :1] * steps[None, :]
        py = y + d[:, 1:] * steps[None, :]
        ix = np.floor((px - origin[0]) / cell).astype(int)
        iy = np.floor((py - origin[1]) / cell).astype(int)
        inside = (ix >= 0) & (iy >= 0) & (ix < occ.shape[1]) & (iy < occ.shape[0])
        hit = ~inside
        hit[inside] = occ[iy[inside], ix[inside]]
        # A beam that meets no wall reads RANGE_MAX (no return), not its
        # last step.
        ranges = np.where(hit.any(axis=1), steps[hit.argmax(axis=1)], RANGE_MAX)
        for p in people:
            c = np.array(p) - np.array([x, y])
            b = d @ c
            disc = b * b - (c @ c - PED_R * PED_R)
            ok = (disc >= 0) & (b > 0)
            r = b - np.sqrt(np.where(ok, disc, 0.0))
            ranges = np.where(ok & (r > 0.05), np.minimum(ranges, r), ranges)
        return ranges

    def publish(self, people):
        t = self.t
        c = Clock()
        c.clock = stamp(t)
        self.clock_pub.publish(c)
        truth = PoseArray()
        truth.header.frame_id = "map"
        truth.header.stamp = stamp(t)
        for p in people:
            q = Pose()
            q.position.x, q.position.y = float(p[0]), float(p[1])
            truth.poses.append(q)
        self.truth_pub.publish(truth)
        x, y, yaw = self.pose
        tf = TransformStamped()
        tf.header.stamp = stamp(t)
        tf.header.frame_id = "odom"
        tf.child_frame_id = "base_link"
        tf.transform.translation.x = float(x)
        tf.transform.translation.y = float(y)
        tf.transform.rotation.z = math.sin(yaw / 2)
        tf.transform.rotation.w = math.cos(yaw / 2)
        with self.lock:
            v, w = self.cmd
            u = self.side
        if UNITREE:
            st = SportModeState()
            st.position = [float(x), float(y), 0.3]
            st.velocity = [
                float(v * math.cos(yaw) - u * math.sin(yaw)),
                float(v * math.sin(yaw) + u * math.cos(yaw)),
                0.0,
            ]
            st.yaw_speed = float(w)
            st.imu_state.rpy = [0.0, 0.0, float(yaw)]
            self.state_pub.publish(st)
        else:
            self.tf.sendTransform(tf)
            o = Odometry()
            o.header.stamp = stamp(t)
            o.header.frame_id = "odom"
            o.child_frame_id = "base_link"
            o.pose.pose.position.x = float(x)
            o.pose.pose.position.y = float(y)
            o.pose.pose.orientation = tf.transform.rotation
            o.twist.twist.linear.x = float(v)
            o.twist.twist.linear.y = float(u)
            o.twist.twist.angular.z = float(w)
            self.odom_pub.publish(o)
        if self.walls is not None:
            s = LaserScan()
            s.header.stamp = stamp(t)
            s.header.frame_id = "base_scan"
            s.angle_min = -math.pi
            s.angle_max = math.pi - 2 * math.pi / BEAMS
            s.angle_increment = 2 * math.pi / BEAMS
            s.range_min = 0.05
            s.range_max = RANGE_MAX
            ranges = self.scan(people)
            if CLOUD:
                self.cloud_pub.publish(self.cloud(ranges, t))
            else:
                s.ranges = [float(r) for r in ranges]
                self.scan_pub.publish(s)

    def cloud(self, ranges, t):
        """The scan's hits as points 0.1 m above and below the laser's plane
        (a lidar sees bodies at several heights), in utlidar_lidar."""
        a = np.linspace(-math.pi, math.pi, BEAMS, endpoint=False)
        hit = ranges < RANGE_MAX - 1e-6
        r, a = ranges[hit], a[hit]
        pts = [np.stack([r * np.cos(a), r * np.sin(a), np.full_like(r, z)], axis=1) for z in CLOUD_Z]
        pts = np.concatenate(pts).astype(np.float32)
        c = PointCloud2()
        c.header.stamp = stamp(t)
        c.header.frame_id = "utlidar_lidar"
        c.height, c.width = 1, len(pts)
        c.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
        c.is_bigendian, c.point_step, c.row_step, c.is_dense = False, 12, 12 * len(pts), True
        c.data = pts.tobytes()
        return c

    def step(self, people):
        """Publish the world at t, wait (RTF), then move the robot by the
        latest command over DT."""
        self.publish(people)
        time.sleep(DT / RTF)
        with self.lock:
            v, w = self.cmd
            u = self.side
        x, y, yaw = self.pose
        self.pose = [
            x + (v * math.cos(yaw) - u * math.sin(yaw)) * DT,
            y + (v * math.sin(yaw) + u * math.cos(yaw)) * DT,
            yaw + w * DT,
        ]
        self.t += DT


def map_room(sim, data):
    """Walk the empty room through the crossings' starts and goals, then
    save slam_toolbox's pose graph to MAP_OUT and its map to MAP_OUT.pgm and
    MAP_OUT.yaml (for map_server)."""
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from slam_toolbox.srv import SerializePoseGraph

    last = []
    sim.create_subscription(
        OccupancyGrid,
        "/map",
        last.append,
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )

    n = int(os.environ.get("NAV2_MAP_GOALS", "8"))
    for c in data["crossings"][:n]:
        for gx, gy in (c["goal"], c["start"]):
            ok = sim.go(gx, gy)
            print(json.dumps({"to": [gx, gy], "reached": ok}), flush=True)
    cl = sim.create_client(SerializePoseGraph, "/slam_toolbox/serialize_map")
    while not cl.wait_for_service(timeout_sec=0.0):
        sim.step([])
    req = SerializePoseGraph.Request()
    req.filename = MAP_OUT
    fut = cl.call_async(req)
    while not fut.done():
        sim.step([])
    print(json.dumps({"saved": MAP_OUT, "result": fut.result().result}), flush=True)
    while not last:
        sim.step([])
    save_pgm(last[-1], MAP_OUT)


def save_pgm(m, path):
    """An OccupancyGrid as map_server's trinary pgm + yaml."""
    w, h = m.info.width, m.info.height
    px = bytearray()
    for row in range(h - 1, -1, -1):
        for v in m.data[row * w : (row + 1) * w]:
            px.append(205 if v < 0 else (0 if v >= 65 else 254 if v <= 25 else 205))
    with open(path + ".pgm", "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (w, h) + bytes(px))
    o = m.info.origin.position
    with open(path + ".yaml", "w") as f:
        f.write(
            f"image: {os.path.basename(path)}.pgm\nmode: trinary\n"
            f"resolution: {m.info.resolution}\norigin: [{o.x}, {o.y}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n"
        )
    print(json.dumps({"saved": path + ".yaml", "size": [w, h]}), flush=True)


def main():
    data = json.load(open(sys.argv[1]))
    out = open(sys.argv[2], "a")
    done = set()
    try:
        for line in open(sys.argv[2]):
            r = json.loads(line)
            done.add((r["run"], r["index"]))
    except FileNotFoundError:
        pass
    rclpy.init()
    sim = Sim()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(sim)
    threading.Thread(target=ex.spin, daemon=True).start()
    first = data["crossings"][0]
    # Start where the first crossing starts (a SLAM map starts there too).
    sim.pose = [float(first["start"][0]), float(first["start"][1]), 0.0]
    sim.set_map(data["experiments"][first["exp"]])
    # Let Nav2 come up on the clock.
    while not sim.nav.wait_for_server(timeout_sec=0.0):
        sim.step([])
    for _ in range(40):
        sim.step([])
    if MAP_OUT:
        map_room(sim, data)
        rclpy.shutdown()
        return
    exp_now = first["exp"]
    for c in data["crossings"]:
        if (c["run"], c["index"]) in done:
            continue
        if c["exp"] != exp_now:
            sim.set_map(data["experiments"][c["exp"]])
            exp_now = c["exp"]
        sx, sy = map(float, c["start"])
        gx, gy = map(float, c["goal"])
        sim.pose = [sx, sy, math.atan2(gy - sy, gx - sx)]
        with sim.lock:
            sim.cmd = (0.0, 0.0)
            sim.side = 0.0
        frames = c["people"]
        # Settle: the people as at the start, costmaps cleared.
        for cl in sim.clear:
            cl.call_async(ClearEntireCostmap.Request())
        # NAV2_WATCH=1: the people walk the second before the start (the
        # export's "before"), as the Rust benchmark's tracked robot sees
        # them; otherwise they stand at their first place.
        before = c.get("before") if os.environ.get("NAV2_WATCH") == "1" else None
        for k in range(20):
            if INITIALPOSE and k % 5 == 0:
                sim.initial_pose()
            sim.step(before[k // 2] if before else frames[0])
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = stamp(sim.t)
        goal.pose.pose.position.x = gx
        goal.pose.pose.position.y = gy
        yaw = math.atan2(gy - sy, gx - sx)
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        fut = sim.nav.send_goal_async(goal)
        while not fut.done():
            sim.step(frames[0])
        handle = fut.result()
        result_fut = handle.get_result_async() if handle.accepted else None
        t0 = sim.t
        min_clear = math.inf
        reached = False
        status = None
        stopped_s = 0.0
        first_move_s = None
        trace = []
        with sim.lock:
            sim.plan = []
        while sim.t - t0 < MAX_S:
            k = min(int(round((sim.t - t0) / 0.1)), len(frames) - 1)
            people = frames[k]
            x, y, _ = sim.pose
            for p in people:
                min_clear = min(min_clear, math.hypot(p[0] - x, p[1] - y) - ROBOT_R - PED_R)
            if math.hypot(gx - x, gy - y) <= GOAL_TOL:
                reached = True
                break
            if result_fut is not None and result_fut.done():
                status = result_fut.result().status
                if status != GoalStatus.STATUS_SUCCEEDED:
                    break
            with sim.lock:
                v, w = sim.cmd
                plan = sim.plan
            if TRACE_DIR and len(trace) <= (sim.t - t0) / 0.1 + 1e-6:
                trace.append(
                    {
                        "t": round(sim.t - t0, 3),
                        "x": round(x, 3),
                        "y": round(y, 3),
                        "plan": [[round(a, 2), round(b, 2)] for a, b in plan[::4]],
                    }
                )
            if abs(v) < 0.02 and abs(w) < 0.05:
                stopped_s += DT
            elif first_move_s is None:
                first_move_s = sim.t - t0
            sim.step(people)
        elapsed = sim.t - t0
        if result_fut is not None and not result_fut.done():
            handle.cancel_goal_async()
        with sim.lock:
            sim.cmd = (0.0, 0.0)
        for _ in range(10):
            sim.step([])
        r = {
            "run": c["run"],
            "index": c["index"],
            "collided": min_clear <= 0.0,
            "reached": reached,
            "time_s": round(elapsed if reached else MAX_S, 2),
            "min_clear_m": round(min_clear, 3),
            "accepted": bool(handle.accepted),
            "status": status,
            "stopped_s": round(stopped_s, 2),
            "first_move_s": None if first_move_s is None else round(first_move_s, 2),
        }
        if TRACE_DIR:
            x, y, _ = sim.pose
            trace.append({"t": round(elapsed, 3), "x": round(x, 3), "y": round(y, 3), "plan": []})
            name = os.path.join(TRACE_DIR, f"{c['run']}_{c['index']}.json")
            json.dump({**r, "trace": trace}, open(name, "w"))
        out.write(json.dumps(r) + "\n")
        out.flush()
        print(json.dumps(r), flush=True)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
