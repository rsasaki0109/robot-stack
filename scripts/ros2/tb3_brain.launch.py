"""Nav2's TurtleBot3 Gazebo simulation, with `brain_node.py` in place of
Nav2's navigation.

The same world, robot, bridge, map, map_server and AMCL as Nav2's
`tb3_simulation_launch.py headless:=True` (`nav2_bringup`), but instead of
Nav2's planner, controller, behaviours and BT navigator the brain serves
`navigate_to_pose` and the rest; the lifecycle manager of Nav2's
localization brings up map_server and AMCL as there.

    ros2 launch scripts/ros2/tb3_brain.launch.py \\
        brain:=target/release/examples/nav_brain brain_args:="--radius 0.25 --speed 0.5 --cell 0.1 --gate 0.5 --accel 0.3 --confirm 3 --wall-margin 0.15"

`collision_monitor:=true` puts Nav2's collision monitor between the brain
and the base, as Nav2's bringup has it. It is off by default: with the
brain it froze the robot for good, 0.13-0.2 m from a wall or pillar
(once anything is inside the footprint, its "approach" zone stops every
motion, backing away too), and in the walking people's way
(`results/tb3_people_compare.txt`).
"""

import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))
# Nav2's collision monitor as `nav2_params.yaml` has it for the TB3 (an
# "approach" zone: slow or stop 1.2 s before the footprint would meet a
# laser return), with the footprint given as a circle, since there is no
# local costmap to publish it. Nav2 publishes a 0.22 m circle (its
# robot_radius); 0.2 m is the waffle's own half-diagonal. A square of
# half-side 0.22 reaches 0.31 m at the corners and froze the robot
# turning in place 0.2 m from a wall.
MONITOR = """collision_monitor:
  ros__parameters:
    use_sim_time: true
    base_frame_id: base_footprint
    odom_frame_id: odom
    cmd_vel_in_topic: cmd_vel_smoothed
    cmd_vel_out_topic: cmd_vel
    state_topic: collision_monitor_state
    transform_tolerance: 0.2
    source_timeout: 1.0
    base_shift_correction: true
    stop_pub_timeout: 2.0
    polygons: [FootprintApproach]
    FootprintApproach:
      type: circle
      action_type: approach
      radius: 0.2
      time_before_collision: 1.2
      simulation_time_step: 0.1
      min_points: 6
      visualize: false
      enabled: true
    observation_sources: [scan]
    scan:
      type: scan
      topic: scan
      min_height: 0.15
      max_height: 2.0
      enabled: true
"""


def generate_launch_description():
    bringup = get_package_share_directory("nav2_bringup")
    sim = get_package_share_directory("nav2_minimal_tb3_sim")
    world_sdf = tempfile.mktemp(prefix="nav2_", suffix=".sdf")
    with open(os.path.join(sim, "urdf", "turtlebot3_waffle.urdf")) as f:
        robot_description = f.read()
    arg = LaunchConfiguration
    monitor_yaml = tempfile.mktemp(prefix="tb3_monitor_", suffix=".yaml")
    with open(monitor_yaml, "w") as f:
        f.write(MONITOR)
    monitor = IfCondition(arg("collision_monitor"))
    return LaunchDescription(
        [
            DeclareLaunchArgument("brain", default_value="target/release/examples/nav_brain"),
            DeclareLaunchArgument("brain_args", default_value="--radius 0.25 --speed 0.5 --cell 0.1 --gate 0.5 --accel 0.3 --confirm 3 --wall-margin 0.15"),
            DeclareLaunchArgument("max_speed", default_value="0.5"),
            DeclareLaunchArgument("max_turn", default_value="1.9"),
            DeclareLaunchArgument("lookahead_s", default_value="0.8"),
            DeclareLaunchArgument("relocalise", default_value="false"),
            # As Nav2's TB3 bringup: Nav2's collision monitor between the
            # brain's velocity and the robot.
            DeclareLaunchArgument("collision_monitor", default_value="false"),
            Node(
                package="nav2_collision_monitor", executable="collision_monitor", output="screen",
                parameters=[monitor_yaml], condition=monitor,
            ),
            Node(
                package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_monitor",
                output="screen", condition=monitor,
                parameters=[{"use_sim_time": True, "autostart": True, "node_names": ["collision_monitor"]}],
            ),
            ExecuteProcess(cmd=["xacro", "-o", world_sdf, "headless:=True", os.path.join(sim, "worlds", "tb3_sandbox.sdf.xacro")]),
            RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=lambda _: os.path.exists(world_sdf) and os.remove(world_sdf))])),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(sim, "launch", "spawn_tb3.launch.py")),
                launch_arguments={"use_sim_time": "True", "robot_name": "turtlebot3_waffle",
                                  "robot_sdf": os.path.join(sim, "urdf", "gz_waffle.sdf.xacro")}.items(),
            ),
            # After the spawn include, which sets GZ_SIM_RESOURCE_PATH (as Nav2's).
            ExecuteProcess(cmd=["gz", "sim", "-r", "-s", world_sdf], output="screen"),
            Node(
                package="robot_state_publisher", executable="robot_state_publisher", output="screen",
                parameters=[{"use_sim_time": True, "robot_description": robot_description}],
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(bringup, "launch", "localization_launch.py")),
                launch_arguments={"map": os.path.join(bringup, "maps", "tb3_sandbox.yaml"), "use_sim_time": "True",
                                  "params_file": os.path.join(bringup, "params", "nav2_params.yaml")}.items(),
            ),
            ExecuteProcess(
                cmd=[
                    "/usr/bin/python3.12", os.path.join(HERE, "brain_node.py"), "--ros-args",
                    "-p", "use_sim_time:=true", "-p", ["brain:=", arg("brain")], "-p", ["brain_args:=", arg("brain_args")],
                    "-p", "base_frame:=base_footprint", "-p", ["max_speed:=", arg("max_speed")],
                    "-p", ["max_turn:=", arg("max_turn")], "-p", ["lookahead_s:=", arg("lookahead_s")],
                    "-p", ["relocalise:=", arg("relocalise")],
                    "-p", ["cmd_vel_topic:=", PythonExpression(["'cmd_vel_smoothed' if '", arg("collision_monitor"), "'.lower() == 'true' else '/cmd_vel'"])],
                ],
                output="screen",
            ),
        ]
    )
