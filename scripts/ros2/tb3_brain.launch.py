"""Nav2's TurtleBot3 Gazebo simulation, with `brain_node.py` in place of
Nav2's navigation.

The same world, robot, bridge, map, map_server and AMCL as Nav2's
`tb3_simulation_launch.py headless:=True` (`nav2_bringup`), but instead of
Nav2's planner, controller, behaviours and BT navigator the brain serves
`navigate_to_pose` and the rest; the lifecycle manager of Nav2's
localization brings up map_server and AMCL as there.

    ros2 launch scripts/ros2/tb3_brain.launch.py \\
        brain:=target/release/examples/nav_brain brain_args:="--radius 0.25 --speed 0.5 --cell 0.1 --gate 0.5 --accel 0.3 --confirm 3 --wall-margin 0.15"
"""

import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))


def generate_launch_description():
    bringup = get_package_share_directory("nav2_bringup")
    sim = get_package_share_directory("nav2_minimal_tb3_sim")
    world_sdf = tempfile.mktemp(prefix="nav2_", suffix=".sdf")
    with open(os.path.join(sim, "urdf", "turtlebot3_waffle.urdf")) as f:
        robot_description = f.read()
    arg = LaunchConfiguration
    return LaunchDescription(
        [
            DeclareLaunchArgument("brain", default_value="target/release/examples/nav_brain"),
            DeclareLaunchArgument("brain_args", default_value="--radius 0.25 --speed 0.5 --cell 0.1 --gate 0.5 --accel 0.3 --confirm 3 --wall-margin 0.15"),
            DeclareLaunchArgument("max_speed", default_value="0.5"),
            DeclareLaunchArgument("max_turn", default_value="1.9"),
            DeclareLaunchArgument("lookahead_s", default_value="0.8"),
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
                ],
                output="screen",
            ),
        ]
    )
