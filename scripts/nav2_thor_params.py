#!/usr/bin/env python3
"""Nav2's own bringup parameters (nav2_bringup/params/nav2_params.yaml) for
the THÖR crossings: the robot's radius (0.25 m) and top speed (1 m/s), a
local costmap large enough for 1 m/s (6 x 6 m, laser to 5 m), and the
controller: MPPI (Jazzy's default) or DWB (Nav2's own DWB example).

    python3 scripts/nav2_thor_params.py mppi out.yaml
"""

import sys

import yaml

SRC = "/opt/ros/jazzy/share/nav2_bringup/params/nav2_params.yaml"
DWB_SRC = "/opt/ros/jazzy/share/nav2_bringup/params/nav2_multirobot_params_all.yaml"

controller = sys.argv[1]
p = yaml.safe_load(open(SRC))
for cm in ("local_costmap", "global_costmap"):
    c = p[cm][cm]["ros__parameters"]
    c["robot_radius"] = 0.25
    c["use_sim_time"] = True
    for layer in ("obstacle_layer", "voxel_layer"):
        if layer in c and "scan" in c[layer]:
            c[layer]["scan"]["obstacle_max_range"] = 5.0
            c[layer]["scan"]["raytrace_max_range"] = 6.0
lc = p["local_costmap"]["local_costmap"]["ros__parameters"]
lc["width"] = 6
lc["height"] = 6
cs = p["controller_server"]["ros__parameters"]
if controller == "mppi":
    cs["FollowPath"]["vx_max"] = 1.0
elif controller == "dwb":
    # DWB as Nav2's own DWB example configures it, at 1 m/s.
    dwb = yaml.safe_load(open(DWB_SRC))["controller_server"]["ros__parameters"]["FollowPath"]
    dwb.update(
        {"max_vel_x": 1.0, "max_speed_xy": 1.0, "acc_lim_x": 2.5, "decel_lim_x": -2.5}
    )
    cs["FollowPath"] = dwb
else:
    sys.exit(f"unknown controller {controller}")
vs = p["velocity_smoother"]["ros__parameters"]
vs["max_velocity"] = [1.0, 0.0, 2.0]
vs["min_velocity"] = [-0.5, 0.0, -2.0]
for node in p.values():
    if isinstance(node, dict) and "ros__parameters" in node:
        node["ros__parameters"]["use_sim_time"] = True
yaml.safe_dump(p, open(sys.argv[2], "w"), sort_keys=False)
print("wrote", sys.argv[2])
