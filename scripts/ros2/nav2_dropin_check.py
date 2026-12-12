#!/usr/bin/env python3
"""Drive `brain_node.py` the way Nav2 is driven, and check it answers as
Nav2 does.

Starts the THÖR simulator of `scripts/nav2_thor.py` (an empty room: the
interface is under test here, not the crowd), `brain_node.py` with
`autostart:=false`, Nav2's own `lifecycle_manager` (managing the brain and
Nav2's `waypoint_follower`) and then, through Nav2's unmodified
`nav2_simple_commander.BasicNavigator`:

1. waits until the lifecycle manager has the brain active
   (`waitUntilNav2Active`);
2. `goToPose` with a heading: SUCCEEDED, there and facing that way, with
   Nav2's feedback;
3. a goal given in `base_link`, moved into the map by TF;
4. `cancelTask` half way: CANCELED, and the robot stops;
5. `goThroughPoses`: passes each pose;
6. `followWaypoints`, through Nav2's own waypoint_follower (which sends
   NavigateToPose goals): SUCCEEDED, no waypoint missed;
7. a goal inside a wall: FAILED, with ComputePathToPose's GOAL_OCCUPIED;
8. the lifecycle manager pauses the navigation: a goal is rejected; it
   resumes it: a goal succeeds.

    python3.12 scripts/ros2/nav2_dropin_check.py THOR_EXPORT.json \\
        target/release/examples/nav_brain [OUT.txt]

THOR_EXPORT.json is a `thor_crossing --export` file (its first room is
used). Prints, and with OUT writes, one line per check.
"""

import functools
import math
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROS2 = ["/usr/bin/python3.12", "/opt/ros/jazzy/bin/ros2"]


def run_sim(export):
    """The simulator, stepping an empty room until killed."""
    import json

    sys.path.insert(0, os.path.dirname(HERE))
    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    import nav2_thor

    data = json.load(open(export))
    first = data["crossings"][0]
    rclpy.init()
    sim = nav2_thor.Sim()
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(sim)
    threading.Thread(target=ex.spin, daemon=True).start()
    sim.pose = [float(first["start"][0]), float(first["start"][1]), 0.0]
    sim.set_map(data["experiments"][first["exp"]])
    while rclpy.ok():
        sim.step([])


def main():
    export, brain = sys.argv[1], os.path.abspath(sys.argv[2])
    out_path = sys.argv[3] if len(sys.argv) > 3 else None
    if os.environ.get("DROPIN_ROLE") == "sim":
        run_sim(export)
        return
    env = dict(os.environ, DROPIN_ROLE="sim")
    # Each in its own process group, so that stopping it also stops what
    # `ros2 run` started.
    popen = functools.partial(subprocess.Popen, start_new_session=True)
    procs = [
        popen([sys.executable, __file__, export, brain], env=env),
        popen(
            [sys.executable, os.path.join(HERE, "brain_node.py"), "--ros-args",
             "-p", "use_sim_time:=true", "-p", f"brain:={brain}",
             "-p", "brain_args:=--limits 1,0,0,1.5", "-p", "autostart:=false"]
        ),
        popen(
            ROS2 + ["run", "nav2_waypoint_follower", "waypoint_follower", "--ros-args",
                    "-p", "use_sim_time:=true"]
        ),
        popen(
            ROS2 + ["run", "nav2_lifecycle_manager", "lifecycle_manager", "--ros-args",
                    "-r", "__node:=lifecycle_manager_navigation",
                    "-p", "use_sim_time:=true", "-p", "autostart:=true", "-p", "bond_timeout:=0.0",
                    "-p", "node_names:=['space_time_brain', 'waypoint_follower']"]
        ),
    ]
    lines = []
    try:
        checks(lines)
    finally:
        for p in procs:
            os.killpg(p.pid, signal.SIGTERM)
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if out_path:
        open(out_path, "w").write(text)
    sys.exit(0 if all(line.startswith("PASS") for line in lines if line[:4] in ("PASS", "FAIL")) else 1)


def checks(lines):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from lifecycle_msgs.srv import GetState
    from nav2_msgs.action import ComputePathToPose
    from nav2_msgs.srv import ManageLifecycleNodes
    from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
    from nav_msgs.msg import Odometry

    rclpy.init()
    nav = BasicNavigator()
    odom = {}

    def on_odom(msg):
        p = msg.pose.pose
        odom["x"], odom["y"] = p.position.x, p.position.y
        q = p.orientation
        odom["yaw"] = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        odom["v"] = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        odom["w"] = msg.twist.twist.angular.z
        for k in watch:
            watch[k] = min(watch[k], math.hypot(odom["x"] - k[0], odom["y"] - k[1]))

    watch = {}  # (x, y) -> nearest the robot came
    nav.create_subscription(Odometry, "/odom", on_odom, 10)

    def check(name, ok, detail=""):
        lines.append(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
        print(lines[-1], flush=True)

    def pose(x, y, yaw=0.0, frame="map"):
        p = PoseStamped()
        p.header.frame_id = frame
        p.header.stamp = nav.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return p

    def wait_task(limit_s=90.0):
        feedback = []
        t0 = time.time()
        while not nav.isTaskComplete():
            fb = nav.getFeedback()
            if fb is not None:
                feedback.append(fb)
            if time.time() - t0 > limit_s:
                nav.cancelTask()
                break
            rclpy.spin_once(nav, timeout_sec=0.05)
        return nav.getResult(), feedback

    def spin_for(s):
        t0 = time.time()
        while time.time() - t0 < s:
            rclpy.spin_once(nav, timeout_sec=0.05)

    def wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    # 1. The lifecycle manager brings the brain up.
    t0 = time.time()
    nav.waitUntilNav2Active(navigator="space_time_brain", localizer="robot_localization")
    state = nav.create_client(GetState, "space_time_brain/get_state")
    fut = state.call_async(GetState.Request())
    rclpy.spin_until_future_complete(nav, fut)
    check("lifecycle manager activates the brain (waitUntilNav2Active)",
          fut.result().current_state.label == "active", f"{time.time() - t0:.0f} s")
    spin_for(3.0)

    # 2. goToPose with a heading.
    gx, gy, gyaw = 2.0, 1.0, math.pi / 2
    nav.goToPose(pose(gx, gy, gyaw))
    result, fb = wait_task()
    d = math.hypot(odom["x"] - gx, odom["y"] - gy)
    e = abs(wrap(odom["yaw"] - gyaw))
    check("goToPose: SUCCEEDED", result == TaskResult.SUCCEEDED, str(result))
    check("goToPose: at the goal, facing its heading", d <= 0.25 and e <= 0.3, f"{d:.2f} m, {math.degrees(e):.0f} deg off")
    dist = [f.distance_remaining for f in fb]
    nav_t = [f.navigation_time.sec + f.navigation_time.nanosec * 1e-9 for f in fb]
    eta = [f.estimated_time_remaining.sec + f.estimated_time_remaining.nanosec * 1e-9 for f in fb]
    ok = len(fb) > 10 and dist[0] > dist[-1] and nav_t[-1] > nav_t[0] and max(eta) > 0 and fb[-1].current_pose.header.frame_id == "map"
    check("goToPose: feedback (pose, time, time left, distance left)", ok,
          f"{len(fb)} messages; distance {dist[0]:.1f} -> {dist[-1]:.1f} m, time left at first {eta[0]:.1f} s, took {nav_t[-1]:.1f} s" if fb else "none")

    # 3. A goal in base_link: 1.5 m ahead of the robot.
    sx, sy, syaw = odom["x"], odom["y"], odom["yaw"]
    tx, ty = sx + 1.5 * math.cos(syaw), sy + 1.5 * math.sin(syaw)
    nav.goToPose(pose(1.5, 0.0, 0.0, frame="base_link"))
    result, _ = wait_task()
    d = math.hypot(odom["x"] - tx, odom["y"] - ty)
    check("goal in base_link reached where TF puts it in the map", result == TaskResult.SUCCEEDED and d <= 0.3,
          f"{result}, {d:.2f} m from ({tx:.1f}, {ty:.1f})")

    # 4. Cancel half way.
    nav.goToPose(pose(-2.0, -3.0, 0.0))
    spin_for(3.0)
    moving = odom["v"]
    nav.cancelTask()
    result, _ = wait_task(10.0)
    spin_for(1.5)
    check("cancelTask: CANCELED and the robot stops", result == TaskResult.CANCELED and moving > 0.1 and odom["v"] < 0.05 and abs(odom["w"]) < 0.05,
          f"{result}; {moving:.2f} m/s before, {odom['v']:.2f} m/s after")

    # 5. goThroughPoses.
    pts = [(0.0, -2.0), (2.5, -1.0), (1.0, 2.0)]
    watch.clear()
    watch.update({p: math.inf for p in pts})
    nav.goThroughPoses([pose(x, y, 0.0) for x, y in pts])
    result, fb = wait_task(120.0)
    near = [watch[p] for p in pts]
    # (getFeedback can still hold the last task's NavigateToPose feedback)
    remaining = sorted({f.number_of_poses_remaining for f in fb if hasattr(f, "number_of_poses_remaining")}, reverse=True)
    check("goThroughPoses: SUCCEEDED, passing each pose", result == TaskResult.SUCCEEDED and max(near[:-1]) <= 0.5 and near[-1] <= 0.25,
          f"{result}; nearest {', '.join(f'{n:.2f}' for n in near)} m; poses remaining {remaining}")

    # 6. followWaypoints through Nav2's waypoint_follower.
    pts = [(-1.5, 0.5), (0.5, -1.5), (3.0, 2.0)]
    watch.clear()
    watch.update({p: math.inf for p in pts})
    nav.followWaypoints([pose(x, y, 0.0) for x, y in pts])
    result, _ = wait_task(150.0)
    missed = list(nav.result_future.result().result.missed_waypoints)
    near = [watch[p] for p in pts]
    check("followWaypoints (Nav2's waypoint_follower): SUCCEEDED, none missed",
          result == TaskResult.SUCCEEDED and not missed and max(near) <= 0.3,
          f"{result}; missed {len(missed)}; nearest {', '.join(f'{n:.2f}' for n in near)} m")

    # 7. A goal inside a wall.
    t0 = time.time()
    nav.goToPose(pose(-6.0, -7.0, 0.0))
    result, _ = wait_task(60.0)
    r = nav.result_future.result().result
    check("goal inside a wall: FAILED with GOAL_OCCUPIED",
          result == TaskResult.FAILED and r.error_code == ComputePathToPose.Result.GOAL_OCCUPIED,
          f"{result}, error {r.error_code} '{r.error_msg}', after {time.time() - t0:.0f} s")

    # 8. Pause and resume through the lifecycle manager.
    manage = nav.create_client(ManageLifecycleNodes, "lifecycle_manager_navigation/manage_nodes")
    manage.wait_for_service(timeout_sec=10.0)

    def command(c):
        req = ManageLifecycleNodes.Request()
        req.command = c
        f = manage.call_async(req)
        rclpy.spin_until_future_complete(nav, f, timeout_sec=30.0)
        return f.result() is not None and f.result().success

    paused = command(ManageLifecycleNodes.Request.PAUSE)
    accepted = nav.goToPose(pose(0.0, 0.0, 0.0))
    if accepted:
        wait_task(30.0)
    check("paused by the lifecycle manager: goals rejected", paused and not accepted, f"pause {paused}, accepted {accepted}")
    resumed = command(ManageLifecycleNodes.Request.RESUME)
    spin_for(3.0)
    nav.goToPose(pose(0.0, 0.0, 0.0))
    result, _ = wait_task()
    check("resumed: a goal succeeds", resumed and result == TaskResult.SUCCEEDED, f"resume {resumed}, {result}")
    rclpy.shutdown()


if __name__ == "__main__":
    main()
