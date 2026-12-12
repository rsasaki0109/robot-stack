"""CrowdBot_v2's real lidar, replayed as a Go2 would give it, into the
ROS 2 launch; the brain's `/people` scored against the reference tracks.

The replay speaks a Go2's interface, so `go2.launch.py` runs unchanged:
- `utlidar/cloud` (PointCloud2 in `utlidar_lidar`, fixed to `base_link`):
  each frame's points within 8 m of the robot, heights as recorded;
- `sportmodestate` (unitree_go/SportModeState): Qolo's recorded pose and
  velocity (without Unitree's messages: `/odom` and TF `odom` ->
  `base_link` instead, for `brain_node.py` on its own);
- `/map` and TF `map` -> `odom`: what does not move, made from the sequence
  as `crowdbot_perception.py` makes it;
- `/clock`: the recording's time (start the launch with
  `use_sim_time:=true`).

`/people` (brain_node.py's tracks) is scored as `crowdbot_perception.py`
scores the brain run directly: per frame after the first 2 s, within 7 m,
recall and precision with a greedy match within 0.5 m. Frames the brain
skipped (it answers on the latest cloud) are not scored.

With `--goals`, every 2 s a goal on `/goal_pose`: where Qolo was once it
had driven 10 m further, as in `examples/crowdbot_crossing.rs`. The robot
stays on Qolo's recorded path (the lidar was there), so each plan the
brain makes on `/plan` (3 s, a pose every 0.1 s) is scored, not driven:
does it come within 0.5 m of a reference person (a robot of 0.25 m among
people of 0.25 m) where they really were 1 s or 3 s later? The same for a
straight line to the goal at 1 m/s, and for Qolo's own path. Plans that
start in contact are left out. The people made room for Qolo, not for the
plan, as in the crossings' replay as recorded: this scores how the plan
meets the crowd's next seconds, not a run.

    ros2 launch scripts/ros2/go2.launch.py use_sim_time:=true slam:=false points:=true \\
        cloud_min_z:=-0.1 brain_args:="--radius 0.35 --gate 0.5 --accel 0.3 --confirm 3"
    python3 scripts/ros2/crowdbot_replay.py DATA SEQ [--rate 1.0]

DATA is the unzipped `processed_*` folder, SEQ a sequence in it (see
`crowdbot_perception.py`).
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, TransformStamped
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from crowdbot_perception import EVAL_R, HZ, MATCH_M, RANGE, band, load, static_map  # noqa: E402

try:
    from unitree_go.msg import SportModeState
except ImportError:  # no Unitree messages: /odom and TF instead
    SportModeState = None

# Sim time of the first frame (a zero stamp reads as "latest" in TF).
T0 = 1.0
# Goals: every GOAL_EVERY_S, Qolo's position GOAL_M further along its path.
GOAL_EVERY_S = 2.0
GOAL_M = 10.0
# A plan conflicts where it comes closer than this to a reference person.
CONFLICT_M = 0.5


def stamp(t):
    from builtin_interfaces.msg import Time

    return Time(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)) % 1_000_000_000)


def key(st):
    return st.sec * 1_000_000_000 + st.nanosec


class Replay(Node):
    def __init__(self, args):
        super().__init__("crowdbot_replay")
        self.args = args
        self.ts, self.pos, self.yaw, self.xvel, tracks = load(args.data, args.seq)
        zband = [float(v) for v in args.zband.split(",")]
        step = max(1, round(1.0 / HZ / np.median(np.diff(self.ts))))
        self.frames = [
            f for f in range(0, len(self.ts), step) if os.path.exists(f"{args.data}/lidars/{args.seq}/{f:05d}.npy")
        ]
        self.clouds = {f: band(args.data, args.seq, f, zband, xyz=True) for f in self.frames}
        self.map, n_static = static_map(self.frames, self.pos, self.yaw, {f: p[:, :2] for f, p in self.clouds.items()})
        self.refs = {f: [(r[0], r[1]) for r in a] for f, a in tracks.items()}
        self.ref_f = np.array(sorted(self.refs))
        self.goals = self.make_goals() if args.goals else []
        self.goal_at = []  # (t, goal) as published
        self.plans = []
        self.get_logger().info(f"{args.seq}: {len(self.frames)} frames, static map {n_static} cells")
        self.by_stamp = {}
        self.stats = dict(frames=0, ref=0, mine=0, matched=0)

        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.cloud_pub = self.create_publisher(PointCloud2, "utlidar/cloud", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(OccupancyGrid, "/map", latched)
        if SportModeState is not None:
            self.state_pub = self.create_publisher(SportModeState, "sportmodestate", 10)
        else:
            self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
            self.tf = TransformBroadcaster(self)
        self.create_subscription(PoseArray, "/people", self.on_people, 50)
        if args.goals:
            self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 10)
            self.create_subscription(Path, "/plan", self.on_plan, 50)
        fixed = []
        for parent, child in (("map", "odom"), ("base_link", "utlidar_lidar")):
            tf = TransformStamped()
            tf.header.frame_id, tf.child_frame_id = parent, child
            tf.transform.rotation.w = 1.0
            fixed.append(tf)
        StaticTransformBroadcaster(self).sendTransform(fixed)

    def make_goals(self):
        """(t, goal): every GOAL_EVERY_S from 2 s, Qolo's position GOAL_M
        further along its path, while the path goes that far."""
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.pos, axis=0).T))]
        goals, t = [], 2.0
        while True:
            i = int(np.searchsorted(self.ts, t))
            if i >= len(self.ts):
                return goals
            j = int(np.searchsorted(s, s[i] + GOAL_M))
            if j >= len(s):
                return goals
            goals.append((float(self.ts[i]), self.pos[j].copy()))
            t += GOAL_EVERY_S

    def publish_goal(self, t, goal):
        g = PoseStamped()
        g.header.frame_id = "map"
        g.header.stamp = stamp(T0 + t)
        g.pose.position.x, g.pose.position.y = float(goal[0]), float(goal[1])
        g.pose.orientation.w = 1.0
        self.goal_pub.publish(g)
        self.goal_at.append((t, goal))

    def people_at(self, t):
        """The reference people at t (the nearest frame within 0.06 s)."""
        i = int(np.searchsorted(self.ts[self.ref_f], t))
        for j in (i - 1, i):
            if 0 <= j < len(self.ref_f) and abs(self.ts[self.ref_f[j]] - t) <= 0.06:
                return np.array(self.refs[self.ref_f[j]]).reshape(-1, 2)
        return None

    def conflict(self, t0, path):
        """The first time (s after t0) the path, a point every 0.1 s, comes
        within CONFLICT_M of a reference person; None if it does not; -1 if
        it starts so."""
        for k, q in enumerate(path):
            people = self.people_at(t0 + 0.1 * k)
            if people is None or not len(people):
                continue
            if np.hypot(*(people - q).T).min() < CONFLICT_M:
                return -1.0 if k == 0 else round(0.1 * k, 1)
        return None

    def on_plan(self, msg):
        f = self.by_stamp.get(key(msg.header.stamp))
        if f is None or not self.goal_at:
            return
        t0 = float(self.ts[f])
        goals = [g for t, g in self.goal_at if t <= t0 + 1e-6]
        if not goals:
            return
        goal = goals[-1]
        plan = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses]).reshape(-1, 2)
        n = 31
        start = self.pos[f]
        d = goal - start
        dist = float(np.hypot(*d))
        along = np.minimum(np.arange(n) * 0.1 * 1.0, dist)
        straight = start + np.outer(along, d / max(dist, 1e-9))
        idx = [int(np.argmin(np.abs(self.ts - (t0 + 0.1 * k)))) for k in range(n)]
        qolo = self.pos[idx]
        self.plans.append(
            {
                "t": round(t0, 2),
                "plan": len(plan),
                "brain": self.conflict(t0, plan) if len(plan) else None,
                "straight": self.conflict(t0, straight),
                "qolo": self.conflict(t0, qolo),
            }
        )

    def publish_map(self, t):
        m = OccupancyGrid()
        m.header.frame_id = "map"
        m.header.stamp = stamp(t)
        m.info.resolution = float(self.map["resolution"])
        m.info.width, m.info.height = self.map["width"], self.map["height"]
        m.info.origin.position.x, m.info.origin.position.y = (float(v) for v in self.map["origin"])
        m.info.origin.orientation.w = 1.0
        m.data = self.map["data"]
        self.map_pub.publish(m)

    def publish_frame(self, f):
        t = T0 + float(self.ts[f])
        x, y = (float(v) for v in self.pos[f])
        yaw = float(self.yaw[f])
        c, s = math.cos(yaw), math.sin(yaw)
        clock = Clock()
        clock.clock = stamp(t)
        self.clock_pub.publish(clock)
        v = float(self.xvel[f])
        if SportModeState is not None:
            st = SportModeState()
            st.position = [x, y, 0.3]
            st.velocity = [v * c, v * s, 0.0]
            st.imu_state.rpy = [0.0, 0.0, yaw]
            self.state_pub.publish(st)
        else:
            tf = TransformStamped()
            tf.header.stamp = stamp(t)
            tf.header.frame_id, tf.child_frame_id = "odom", "base_link"
            tf.transform.translation.x, tf.transform.translation.y = x, y
            tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            self.tf.sendTransform(tf)
            o = Odometry()
            o.header = tf.header
            o.child_frame_id = "base_link"
            o.pose.pose.position.x, o.pose.pose.position.y = x, y
            o.pose.pose.orientation = tf.transform.rotation
            o.twist.twist.linear.x = v
            self.odom_pub.publish(o)
        # The points within range, in the robot's frame, heights as recorded.
        p = self.clouds[f]
        d = p[:, :2] - self.pos[f]
        keep = np.hypot(d[:, 0], d[:, 1]) < RANGE
        d, z = d[keep], p[keep, 2]
        pts = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], z].astype(np.float32)
        cloud = PointCloud2()
        cloud.header.stamp = stamp(t)
        cloud.header.frame_id = "utlidar_lidar"
        cloud.height, cloud.width = 1, len(pts)
        cloud.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
        cloud.is_bigendian, cloud.point_step, cloud.row_step, cloud.is_dense = False, 12, 12 * len(pts), True
        cloud.data = pts.tobytes()
        self.by_stamp[key(cloud.header.stamp)] = f
        self.cloud_pub.publish(cloud)

    def on_people(self, msg):
        f = self.by_stamp.get(key(msg.header.stamp))
        if f is None or self.ts[f] < 2.0:
            return
        r = self.pos[f]
        mine = [(p.position.x, p.position.y) for p in msg.poses]
        mine = [a for a in mine if math.hypot(a[0] - r[0], a[1] - r[1]) < EVAL_R]
        theirs = [b for b in self.refs.get(f, []) if math.hypot(b[0] - r[0], b[1] - r[1]) < EVAL_R]
        pairs = sorted(
            (math.hypot(a[0] - b[0], a[1] - b[1]), i, j) for i, a in enumerate(mine) for j, b in enumerate(theirs)
        )
        used_i, used_j = set(), set()
        for dist, i, j in pairs:
            if dist <= MATCH_M and i not in used_i and j not in used_j:
                used_i.add(i)
                used_j.add(j)
        st = self.stats
        st["frames"] += 1
        st["ref"] += len(theirs)
        st["mine"] += len(mine)
        st["matched"] += len(used_i)

    def report_plans(self):
        P = self.plans
        made = [p for p in P if p["plan"]]
        ok = [p for p in made if p["qolo"] != -1.0 and p["straight"] != -1.0 and p["brain"] != -1.0]
        print(
            f"plans: {len(P)} asked, {len(made)} made, {len(made) - len(ok)} starting within "
            f"{CONFLICT_M} m of someone left out; of {len(ok)}, within {CONFLICT_M} m of a person where they really were:"
        )
        for who in ("brain", "straight", "qolo"):
            c1 = sum(1 for p in ok if p[who] is not None and p[who] <= 1.0)
            c3 = sum(1 for p in ok if p[who] is not None)
            print(f"  {who:9s} within 1 s {c1 / max(len(ok), 1):6.1%}   within 3 s {c3 / max(len(ok), 1):6.1%}")
        if self.args.out:
            with open(self.args.out, "w") as fh:
                for p in P:
                    fh.write(json.dumps(p) + "\n")

    def report(self):
        if self.args.goals:
            self.report_plans()
        st = self.stats
        scored = len([f for f in self.frames if self.ts[f] >= 2.0])
        print(f"{self.args.seq}: {st['frames']} of {scored} frames answered and scored (rate {self.args.rate})")
        if st["frames"]:
            print(
                f"within {EVAL_R:.0f} m, per frame: {st['ref'] / st['frames']:.1f} reference people, "
                f"{st['mine'] / st['frames']:.1f} tracks"
            )
            print(
                f"recall {st['matched'] / max(st['ref'], 1):.1%}  precision {st['matched'] / max(st['mine'], 1):.1%}"
                f"  (match within {MATCH_M} m)",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("seq")
    ap.add_argument("--rate", type=float, default=1.0, help="replay speed (1: as recorded)")
    ap.add_argument("--zband", default="-0.1,1.4", help="heights kept from the cloud (m, odom z)")
    ap.add_argument("--goals", action="store_true", help="goals every 2 s; score the brain's plans")
    ap.add_argument("--out", help="with --goals: each plan's outcome to this JSONL")
    ap.add_argument("--wait", type=float, default=8.0, help="seconds to let the launch come up first")
    args = ap.parse_args()
    rclpy.init()
    node = Replay(args)
    # Let the launch come up, with the clock and the map already there.
    end = time.monotonic() + args.wait
    while time.monotonic() < end:
        node.clock_pub.publish(Clock(clock=stamp(T0)))
        node.publish_map(T0)
        rclpy.spin_once(node, timeout_sec=0.2)
    start = time.monotonic()
    goals = list(node.goals)
    for f in node.frames:
        due = start + float(node.ts[f]) / args.rate
        while time.monotonic() < due:
            rclpy.spin_once(node, timeout_sec=0.005)
        while goals and goals[0][0] <= node.ts[f] + 1e-6:
            node.publish_goal(*goals.pop(0))
        node.publish_frame(f)
    end = time.monotonic() + 2.0
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.report()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
