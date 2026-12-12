#!/usr/bin/env python3
"""A ROS 2 node that drives a robot with the space-time brain
(`examples/nav_brain.rs`) in place of Nav2.

It answers Nav2's own `NavigateToPose` action (and `/goal_pose`), so what
sends goals to Nav2 can send them here. In: `/map` (OccupancyGrid), `/scan`
(LaserScan), `/odom` (for the velocity; without it, from how the TF pose
moves) and TF `map` -> `base_link` (for the pose, at the time each scan
was taken: a scan that arrives late is still placed where it was seen).
Out: `/cmd_vel` (Twist), `/plan` (Path, the next 3 s) and `/people`
(PoseArray in `map_frame`: the people the brain tracks, each facing the way
it walks).

Every scan (at most 10 a second) goes to the brain, which tracks the people
in it; or, with `points:=true`, every point cloud on `cloud` (a 3D
lidar's), moved into `base_frame`, cut to `cloud_min_z`..`cloud_max_z` (m)
and thinned to `cloud_cell` (m), as points: the brain then finds people as
clusters of points standing up (see `nav_brain`'s "points"); every
`replan_s` the brain also plans, in space and time, around
where those people will be. Between plans the node follows the plan: the
plan's velocity plus `kp` times how far the robot is off it, as a
differential drive (turn toward that velocity, go as much of it as the
heading allows) or, with `holonomic:=true` (a legged robot such as the
Go2), straight in the body frame.

    cargo build --release --example nav_brain --features navigation,perception
    python3 scripts/ros2/brain_node.py --ros-args -p use_sim_time:=true \\
        -p brain:=target/release/examples/nav_brain -p brain_args:="--limits 1,0,0,1.5"

Parameters: `brain`, `brain_args`, `replan_s` (0.4), `kp` (1.0),
`holonomic` (false), `max_speed` (1.0), `max_turn` (1.5), `goal_tolerance`
(0.25), `pre_turn` (true: a differential drive that waits turns to face
where the plan goes next), `lookahead_s` (0.5: a differential drive steers
for where the plan will be this much later), `map_frame` (map), `base_frame` (base_link),
`points` (false: use /scan), `cloud` (utlidar/cloud), `cloud_min_z` /
`cloud_max_z` (-0.2 / 1.4), `cloud_cell` (0.05).
"""

import json
import math
import shlex
import subprocess
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Brain(Node):
    def __init__(self):
        super().__init__("space_time_brain")
        p = self.declare_parameter
        self.brain_path = p("brain", "target/release/examples/nav_brain").value
        self.brain_args = p("brain_args", "").value
        self.replan_s = p("replan_s", 0.4).value
        self.kp = p("kp", 1.0).value
        self.holonomic = p("holonomic", False).value
        self.max_speed = p("max_speed", 1.0).value
        self.max_turn = p("max_turn", 1.5).value
        self.goal_tol = p("goal_tolerance", 0.25).value
        self.pre_turn = p("pre_turn", True).value
        self.lookahead_s = p("lookahead_s", 0.5).value
        self.map_frame = p("map_frame", "map").value
        self.base_frame = p("base_frame", "base_link").value
        cloud = p("cloud", "utlidar/cloud").value
        self.cloud_topic = cloud if p("points", False).value else ""
        self.cloud_z = (p("cloud_min_z", -0.2).value, p("cloud_max_z", 1.4).value)
        self.cloud_cell = p("cloud_cell", 0.05).value

        self.proc = subprocess.Popen(
            [self.brain_path, *shlex.split(self.brain_args)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.lock = threading.Lock()
        self.scan = None  # latest LaserScan
        self.twist = (0.0, 0.0)  # body-frame linear velocity from /odom
        self.odom_at = None  # clock time (s) of the last /odom
        self.goal = None
        self.plan = []  # [[t, x, y]]
        self.sent_goal = None
        self.map_msg = None
        self.map_sent = False
        self.lags = []
        self.seen = []  # people tracked, per frame
        self.last_plan_error = None  # why the last plan failed, if it did

        group = ReentrantCallbackGroup()
        latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(OccupancyGrid, "/map", self.on_map, latched, callback_group=group)
        # Best effort, as laser drivers and pointcloud_to_laserscan publish.
        if self.cloud_topic:
            self.create_subscription(
                PointCloud2, self.cloud_topic, self.on_scan, qos_profile_sensor_data, callback_group=group
            )
        else:
            self.create_subscription(
                LaserScan, "/scan", self.on_scan, qos_profile_sensor_data, callback_group=group
            )
        self.create_subscription(Odometry, "/odom", self.on_odom, 10, callback_group=group)
        self.create_subscription(PoseStamped, "/goal_pose", self.on_goal_pose, 10, callback_group=group)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.path_pub = self.create_publisher(Path, "/plan", 10)
        self.people_pub = self.create_publisher(PoseArray, "/people", 10)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.create_timer(0.05, self.control, callback_group=group)
        ActionServer(
            self,
            NavigateToPose,
            "navigate_to_pose",
            execute_callback=self.navigate,
            goal_callback=lambda _: GoalResponse.ACCEPT,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=group,
        )
        threading.Thread(target=self.think, daemon=True).start()

    # --- inputs ---------------------------------------------------------

    def on_map(self, msg):
        with self.lock:
            self.map_msg = msg
            self.map_sent = False

    def on_scan(self, msg):
        with self.lock:
            self.scan = msg

    def points(self, cloud):
        """The cloud in `base_frame`, in the height band, one point per
        `cloud_cell` cell; None without its transform."""
        try:
            tf = self.tf.lookup_transform(self.base_frame, cloud.header.frame_id, Time())
        except Exception:  # noqa: BLE001 (no TF yet)
            return None
        xyz = point_cloud2.read_points_numpy(cloud, field_names=("x", "y", "z"), skip_nans=True)
        q, o = tf.transform.rotation, tf.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        pts = xyz.astype(np.float64) @ rot.T + np.array([o.x, o.y, o.z])
        pts = pts[(pts[:, 2] >= self.cloud_z[0]) & (pts[:, 2] <= self.cloud_z[1])]
        _, keep = np.unique(np.floor(pts / self.cloud_cell).astype(np.int64), axis=0, return_index=True)
        return np.round(pts[np.sort(keep)], 3).tolist()

    def on_odom(self, msg):
        with self.lock:
            self.twist = (msg.twist.twist.linear.x, msg.twist.twist.linear.y)
            self.odom_at = self.get_clock().now().nanoseconds * 1e-9

    def on_goal_pose(self, msg):
        self.set_goal((msg.pose.position.x, msg.pose.position.y))

    def set_goal(self, goal):
        with self.lock:
            self.goal = goal
            self.plan = []

    def pose(self, stamp=None):
        """The robot in `map_frame`: at `stamp` (where the scan was taken)
        if the TF has it, else the latest."""
        tf = None
        if stamp is not None:
            try:
                tf = self.tf.lookup_transform(self.map_frame, self.base_frame, Time.from_msg(stamp))
            except Exception:  # noqa: BLE001 (not in the buffer: the latest instead)
                pass
        if tf is None:
            try:
                tf = self.tf.lookup_transform(self.map_frame, self.base_frame, Time())
            except Exception:  # noqa: BLE001 (no TF yet)
                return None
        q = tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return tf.transform.translation.x, tf.transform.translation.y, yaw

    # --- the brain --------------------------------------------------------

    def send(self, obj):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def think(self):
        """Feed the brain scans (at most 10 a second), asking for a plan
        every `replan_s`."""
        last_scan = -math.inf
        last_plan = -math.inf
        last_pose, last_scan_prev = None, None
        while rclpy.ok():
            with self.lock:
                scan, goal, m = self.scan, self.goal, self.map_msg
                map_due = m is not None and not self.map_sent
                if map_due:
                    self.map_sent = True
            if map_due:
                info = m.info
                self.send(
                    {
                        "map": {
                            "resolution": info.resolution,
                            "origin": [info.origin.position.x, info.origin.position.y],
                            "width": info.width,
                            "height": info.height,
                            "data": list(m.data),
                        }
                    }
                )
            if goal != self.sent_goal:
                self.send({"goal": None if goal is None else list(goal)})
                self.sent_goal = goal
                last_plan = -math.inf
            pose = None if scan is None else self.pose(scan.header.stamp)
            if pose is None:
                time.sleep(0.01)
                continue
            t = scan.header.stamp.sec + scan.header.stamp.nanosec * 1e-9
            if t - last_scan < 0.1 - 1e-6:
                time.sleep(0.005)
                continue
            last_scan = t
            x, y, yaw = pose
            with self.lock:
                bx, by = self.twist
                odom_at = self.odom_at
            c, s = math.cos(yaw), math.sin(yaw)
            vx, vy = bx * c - by * s, bx * s + by * c
            if odom_at is None or t - odom_at > 0.5:
                # No /odom: the velocity from how the pose moved since the
                # last scan sent.
                vx, vy = (0.0, 0.0) if last_pose is None else (
                    (x - last_pose[0]) / (t - last_scan_prev),
                    (y - last_pose[1]) / (t - last_scan_prev),
                )
                # A jump in the pose (relocalised) is not a velocity.
                if math.hypot(vx, vy) > 2.0 * self.max_speed:
                    vx, vy = 0.0, 0.0
            last_pose, last_scan_prev = (x, y), t
            want_plan = goal is not None and t - last_plan >= self.replan_s - 1e-6
            frame = {"t": t, "x": x, "y": y, "yaw": yaw, "vx": vx, "vy": vy, "plan": want_plan}
            if self.cloud_topic:
                pts = self.points(scan)
                if pts is None:
                    continue
                frame["points"] = pts
            else:
                frame.update(
                    {
                        "angle_min": scan.angle_min,
                        "angle_increment": scan.angle_increment,
                        "range_max": scan.range_max,
                        "ranges": [r if math.isfinite(r) else None for r in scan.ranges],
                    }
                )
            self.send(frame)
            reply = json.loads(self.proc.stdout.readline())
            # How old the scan is once the brain has answered (s).
            lag = self.get_clock().now().nanoseconds * 1e-9 - t
            self.lags.append(lag)
            self.seen.append(len(reply.get("tracks", [])))
            if "plan" in reply:
                # Say why planning failed, once until it changes.
                if "plan_error" in reply and reply["plan_error"] != self.last_plan_error:
                    self.get_logger().warn(f"no plan: {reply['plan_error']}")
                self.last_plan_error = reply.get("plan_error")
            self.publish_people(reply.get("tracks", []), scan.header.stamp)
            if len(self.lags) == 200:
                self.lags.sort()
                self.get_logger().info(
                    f"scan to answer: median {self.lags[100]:.3f} s, 95th {self.lags[190]:.3f} s;"
                    f" people tracked: {sum(self.seen) / len(self.seen):.1f} a frame"
                )
                self.lags, self.seen = [], []
            if want_plan:
                last_plan = t
                with self.lock:
                    if self.goal == goal:
                        self.plan = reply.get("plan", [])
                self.publish_path(reply.get("plan", []), scan.header.stamp)

    def publish_people(self, tracks, stamp):
        msg = PoseArray()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = stamp
        for x, y, vx, vy, *_ in tracks:
            p = Pose()
            p.position.x, p.position.y = float(x), float(y)
            yaw = math.atan2(vy, vx)
            p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            msg.poses.append(p)
        self.people_pub.publish(msg)

    def publish_path(self, plan, stamp):
        path = Path()
        path.header.frame_id = self.map_frame
        path.header.stamp = stamp
        for _, x, y in plan:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.path_pub.publish(path)

    # --- following the plan ----------------------------------------------

    @staticmethod
    def at(plan, t):
        if t <= plan[0][0]:
            return plan[0][1], plan[0][2]
        for a, b in zip(plan, plan[1:]):
            if t <= b[0]:
                u = (t - a[0]) / max(b[0] - a[0], 1e-9)
                return a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2])
        return plan[-1][1], plan[-1][2]

    @staticmethod
    def heading_ahead(plan, t, x, y):
        """The direction to the first point of the plan, from `t` on, more
        than 0.3 m from (x, y); None if it stays within that."""
        for tt, px, py in plan:
            if tt >= t and math.hypot(px - x, py - y) > 0.3:
                return math.atan2(py - y, px - x)
        return None

    def control(self):
        cmd = Twist()
        with self.lock:
            plan, goal = self.plan, self.goal
        pose = self.pose()
        if plan and goal is not None and pose is not None:
            t = self.get_clock().now().nanoseconds * 1e-9
            x, y, yaw = pose
            px, py = self.at(plan, t)
            nx, ny = self.at(plan, t + 0.2)
            vx = (nx - px) / 0.2 + self.kp * (px - x)
            vy = (ny - py) / 0.2 + self.kp * (py - y)
            speed = math.hypot(vx, vy)
            if speed > self.max_speed:
                vx, vy, speed = vx / speed * self.max_speed, vy / speed * self.max_speed, self.max_speed
            if speed > 0.05:
                err = wrap(math.atan2(vy, vx) - yaw)
                turn = max(-self.max_turn, min(self.max_turn, 2.0 * err))
                if self.holonomic:
                    c, s = math.cos(yaw), math.sin(yaw)
                    cmd.linear.x = c * vx + s * vy
                    cmd.linear.y = -s * vx + c * vy
                else:
                    if self.lookahead_s > 0.0:
                        # Steer for where the plan will be a little ahead,
                        # to start each turn before the plan does.
                        lx, ly = self.at(plan, t + self.lookahead_s)
                        if math.hypot(lx - x, ly - y) > 0.1:
                            err = wrap(math.atan2(ly - y, lx - x) - yaw)
                            turn = max(-self.max_turn, min(self.max_turn, 2.0 * err))
                    cmd.linear.x = speed * max(math.cos(err), 0.0)
                cmd.angular.z = turn
            elif self.pre_turn and not self.holonomic:
                # Waiting: face where the plan goes next, so as to set off,
                # or dodge, without turning first.
                ahead = self.heading_ahead(plan, t, x, y)
                if ahead is not None:
                    err = wrap(ahead - yaw)
                    cmd.angular.z = max(-self.max_turn, min(self.max_turn, 2.0 * err))
        self.cmd_pub.publish(cmd)

    # --- NavigateToPose --------------------------------------------------

    def navigate(self, handle):
        g = handle.request.pose.pose.position
        goal = (g.x, g.y)
        self.set_goal(goal)
        feedback = NavigateToPose.Feedback()
        result = NavigateToPose.Result()
        while rclpy.ok():
            if handle.is_cancel_requested:
                self.set_goal(None)
                handle.canceled()
                return result
            with self.lock:
                if self.goal != goal:  # a newer goal took over
                    handle.abort()
                    return result
            pose = self.pose()
            if pose is not None:
                d = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
                feedback.distance_remaining = float(d)
                handle.publish_feedback(feedback)
                if d <= self.goal_tol:
                    self.set_goal(None)
                    handle.succeed()
                    return result
            time.sleep(0.02)
        return result


def main():
    rclpy.init()
    node = Brain()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    finally:
        node.proc.terminate()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
