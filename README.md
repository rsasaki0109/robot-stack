# robot-stack

One entry point to the `robot-*` crates, pinned to versions that are built and
tested together.

```toml
[dependencies]
robot_stack = { git = "https://github.com/rsasaki0109/robot-stack" }
# or everything:
# robot_stack = { git = "https://github.com/rsasaki0109/robot-stack", features = ["full"] }
```

```rust
use robot_stack::{foresight, navigation, manipulation};
```

## Components

| module | feature | crate | repository | what it does |
|---|---|---|---|---|
| `foresight` | always | `robot_foresight` | [robot-foresight](https://github.com/rsasaki0109/robot-foresight) | forecasts of future world states; a pipeline where learned and classical algorithms are interchangeable; tracking |
| `navigation` | default | `robot_navigation` | [robot-navigation](https://github.com/rsasaki0109/robot-navigation) | 3D space-time navigation over a forecast; a full classical 2D stack in `planar` |
| `manipulation` | default | `robot_manipulation` | [robot-manipulation](https://github.com/rsasaki0109/robot-manipulation) | forecast-aware arm motion (path-velocity decomposition) and grasp planning |
| `locomotion` | default | `robot_locomotion` | [robot-locomotion](https://github.com/rsasaki0109/robot-locomotion) | legged walking templates: LIPM/DCM, capture point, ZMP preview, footsteps |
| `planning` | `planning` | `robo_planning` | [robot-planning](https://github.com/rsasaki0109/robot-planning) | motion planning by robot type and task |
| `control` | `control` | `robo_control` | [robot-control](https://github.com/rsasaki0109/robot-control) | robot models, controllers and a simulator |
| `localization` | `localization` | `robo_localization` | [robot-localization](https://github.com/rsasaki0109/robot-localization) | GNSS / LiDAR / odometry localization methods |
| `perception` | `perception` | `factor_tracker_core` (+ `perception::engine` = `factor_tracker_engine`) | [robot-perception](https://github.com/rsasaki0109/robot-perception) | multi-object tracking: 3D LiDAR, 2D camera, camera-assisted LiDAR |
| `bridge` | `perception` | — | this repository | glue between components that do not depend on each other |

`full` enables every feature. The crates are re-exported unchanged:
`robot_stack::navigation::SpaceTimeAstar` is `robot_navigation::SpaceTimeAstar`.
`robot_stack::COMPONENTS` lists the commit of each component this release was
tested with.

```mermaid
graph LR
  stack[robot-stack] --> foresight[robot-foresight]
  stack --> navigation[robot-navigation]
  stack --> manipulation[robot-manipulation]
  stack --> locomotion[robot-locomotion]
  stack --> planning[robot-planning]
  stack --> control[robot-control]
  stack --> localization[robot-localization]
  stack --> perception[robot-perception]
  navigation --> foresight
  manipulation --> foresight
  control --> planning
  localization -. render .-> planning
```

[RobotNativeEngine](https://github.com/rsasaki0109/RobotNativeEngine) is the
simulator these crates came from or are demonstrated in; robot-stack does not
depend on it.

## From a real tracker to a space-time plan

`bridge::forecast_from_tracks` turns `factor-tracker` 3D track snapshots into a
`robot_foresight::ForecastSet`: each confirmed (or lost, still predicted)
track is rolled out at its estimated velocity, and its position covariance
becomes the forecast's initial uncertainty, growing with lookahead.

```rust
use robot_stack::bridge::{forecast_from_tracks, TrackForecastConfig};

let snapshots = tracker.process_batch(&batch)?;          // robot_stack::perception
let forecast = forecast_from_tracks(&snapshots, now_s, 10.0, &TrackForecastConfig::default());
// -> robot_stack::navigation::NavProblem { forecast: Arc::new(forecast), .. }
```

`tests/perception_bridge.rs` tracks a walking person with
`Cartesian3DTracker`, forecasts it and plans across its path.

## Example: a warehouse pick through four crates

```bash
cargo run --example warehouse_pick
```

A mobile manipulator crosses a warehouse aisle past a walking worker, then
picks a box while a coworker's hand is still over the pick table:

1. one second of worker detections go through `foresight::ObstacleTracker`
   and a constant-velocity forecaster;
2. `navigation::default_pipeline` plans the base in space and time against
   that forecast (the full-speed straight line is rejected; space-time A*
   wins);
3. `manipulation::default_grasp_pipeline` picks an antipodal grasp certified
   by IK from the parked base;
4. the reach to the pre-grasp starts when the base arrives and is retimed
   around the hand, which is forecast to be pulled back 1.5 s later.

```text
base: arrives at 7.42 s over 11.12 m; executed against the real worker, closest approach 0.52 m
reach: starts 7.42 s, coworker's hand leaves 8.92 s, arm at the pre-grasp 9.62 s (waited 1.60 s)
```

## Benchmark: does a learned forecaster collide less in a real crowd?

```bash
# data: python3 training/download.py in robot-foresight
cargo run --release --example crowd_crossing --features navigation -- \
    <robot-foresight>/data/eth_ucy <robot-foresight>/models/eth_ucy 12
```

A robot (radius 0.25 m, up to 1.0 m/s) crosses each ETH/UCY scene 10 m
across the main pedestrian flow, through the **recorded** pedestrians. Every
0.4 s it replans with the navigation pipeline on a forecast made from the
last 3.2 s of observations only, then executes 0.4 s of the plan against what
the pedestrians really did. A collision is any moment closer than 0.5 m
(robot + pedestrian radii). Same planner, four world models; the learned
forecaster on each scene is the one trained without that scene. 12 crossings
per scene, 60 per model ([full output](results/crowd_crossing_12.txt)):

| world model | collisions, all scenes | collisions, without UNIV | reached goal | mean time | mean closest approach |
|---|---:|---:|---:|---:|---:|
| snapshot (nothing moves) | 53 % | 42 % (20/48) | 100 % | 10.0 s | 0.32 m |
| constant velocity | 37 % | 21 % (10/48) | 75 % | 17.5 s | 0.52 m |
| **learned** | **30 %** | **12.5 % (6/48)** | 72 % | 18.4 s | 0.59 m |
| learned 70 % + constant velocity 30 % | 32 % | 15 % (7/48) | 72 % | 18.1 s | 0.62 m |

- Forecasting at all halves the collisions of a snapshot planner; the learned
  forecaster removes a further 4 of the 10 constant-velocity collisions
  outside UNIV and keeps the robot farther from people, at about 1 s more
  per crossing.
- UNIV is a dense crowd: every model collides in every crossing there (the
  robot finds no certified plan, waits, and is walked into).
- The recorded pedestrians do not react to the robot, so some collisions
  happen while it stands still; real people would step aside.
- 48 crossings per model is a small sample: 10 against 6 collisions is a
  trend, not a statistically established difference.

## Versioning

Components are pinned by commit (`rev`) in `Cargo.toml`; `robo-planning`
follows `main` with the same specifier `robo-control` uses, so both share one
copy, and `Cargo.lock` records the exact commit. `robot_foresight` must be the
same revision that `robot-navigation` and `robot-manipulation` pin, or their
types would not be shared; `tests/components.rs` fails to compile if they
diverge. CI builds and tests the default features and `full`, and runs the
example. `full` needs Rust 1.89 (robot-perception's MSRV).

To move a component forward: update its `rev` in `Cargo.toml` and
`src/lib.rs`, run `cargo update -p <crate>`, then `cargo test --features full`.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
