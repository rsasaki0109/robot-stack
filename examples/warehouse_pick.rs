//! A mobile manipulator crosses a warehouse past a walking worker, then picks
//! a box while a coworker's hand is still over the pick table.
//!
//! One run through four `robot-*` crates:
//!
//! 1. **Perception to forecast** (`robot_foresight`): one second of worker
//!    detections go through `ObstacleTracker`; a constant-velocity
//!    forecaster turns the tracks into a `ForecastSet`.
//! 2. **Base navigation** (`robot_navigation`): the default space-time
//!    pipeline plans the base across the aisle against that forecast.
//! 3. **Grasp** (`robot_manipulation`): antipodal grasps on the box, priced
//!    by friction, certified by IK from the parked base.
//! 4. **Arm motion** (`robot_manipulation`): the reach to the pre-grasp
//!    starts when the base arrives and is retimed around the coworker's
//!    hand, forecast to be pulled back across the table 1.5 s later.
//!
//! The plan is then executed against the true worker. The pick table is
//! given to the arm planner only; the base parks beside it.
//!
//! ```bash
//! cargo run --example warehouse_pick
//! ```

use std::sync::Arc;

use glam::DVec3;
use robot_stack::foresight::{
    AgentForecast, ConstantVelocityForecaster, Detection, ForecastSet, Forecaster, ObstacleTracker,
    ObstacleTrackerConfig, TimedState, TrajectoryMode,
};
use robot_stack::manipulation::{
    default_grasp_pipeline, default_motion_pipeline, Aabb, GraspCandidate, GraspProblem,
    JointTrajectory, ManipScene, MotionProblem, PointCloud, SerialChain,
};
use robot_stack::navigation::{
    default_pipeline, KinematicLimits, NavProblem, Trajectory3, VoxelGrid,
};

const BASE_RADIUS_M: f64 = 0.35;
const BASE_HEIGHT_M: f64 = 0.5;
const ARM_MOUNT_M: f64 = 0.3;
const WORKER_RADIUS_M: f64 = 0.5;
const PARK_M: DVec3 = DVec3::new(12.0, 6.0, BASE_HEIGHT_M);
const BOX_CENTER_M: DVec3 = DVec3::new(12.55, 5.75, 0.62);
const HOME_Q: [f64; 6] = [-0.8, -0.4, 0.8, 0.0, 0.0, 0.0];

/// The worker crosses the aisle at x = 10 m, walking +y at 0.9 m/s.
fn worker_at(t_s: f64) -> DVec3 {
    DVec3::new(10.0, 0.6 + 0.9 * (t_s + 1.0), 1.0)
}

fn warehouse() -> VoxelGrid {
    let mut map = VoxelGrid::new(DVec3::ZERO, 0.25, [80, 48, 12]).expect("grid");
    for (x0, x1) in [(2.0, 9.0), (11.0, 18.5)] {
        map.fill_box(DVec3::new(x0, 0.0, 0.0), DVec3::new(x1, 4.0, 3.0));
        map.fill_box(DVec3::new(x0, 8.0, 0.0), DVec3::new(x1, 12.0, 3.0));
    }
    map
}

/// What the run produced.
#[derive(Debug)]
struct Outcome {
    base: Trajectory3,
    base_clearance_m: f64,
    grasp: GraspCandidate,
    reach: JointTrajectory,
    hand_leaves_s: f64,
    summaries: Vec<(&'static str, String)>,
}

fn perceive() -> ForecastSet {
    let mut tracker =
        ObstacleTracker::new(ObstacleTrackerConfig::default(), -1.0).expect("tracker");
    for k in 1..=10 {
        let t = -1.0 + 0.1 * f64::from(k);
        let detection = Detection {
            position_m: worker_at(t),
            radius_m: WORKER_RADIUS_M,
        };
        tracker.update(&[detection], 0.1).expect("update");
    }
    let forecaster = ConstantVelocityForecaster {
        dt_s: 0.1,
        sigma0_m: 0.05,
        sigma_growth_mps: 0.04,
    };
    forecaster
        .forecast(&tracker.agent_tracks(), tracker.time_s(), 15.0)
        .expect("forecast")
}

/// The coworker's hand rests at `at` until `leaves_s`, then is pulled back
/// along `away` (horizontally, towards the coworker) at 1.6 m/s.
fn hand_forecast(at: DVec3, away: DVec3, from_s: f64, leaves_s: f64) -> ForecastSet {
    let still = |t_s| TimedState {
        t_s,
        position_m: at,
        velocity_mps: DVec3::ZERO,
    };
    ForecastSet {
        created_at_s: from_s,
        horizon_s: 5.0,
        agents: vec![AgentForecast {
            agent_id: 100,
            radius_m: 0.06,
            half_height_m: 0.0,
            sigma0_m: 0.01,
            sigma_growth_mps: 0.0,
            modes: vec![TrajectoryMode {
                probability: 1.0,
                states: vec![
                    still(from_s),
                    still(leaves_s),
                    TimedState {
                        t_s: leaves_s + 0.5,
                        position_m: at + away * 0.8,
                        velocity_mps: away * 1.6,
                    },
                ],
            }],
        }],
    }
}

fn run() -> Outcome {
    let mut summaries = Vec::new();

    // 1-2. Perceive the worker, forecast, plan the base.
    let nav = NavProblem {
        map: Arc::new(warehouse()),
        forecast: Arc::new(perceive()),
        start_m: DVec3::new(1.0, 6.0, BASE_HEIGHT_M),
        start_t_s: 0.0,
        goal_m: PARK_M,
        goal_tolerance_m: 0.2,
        robot_radius_m: BASE_RADIUS_M,
        limits: KinematicLimits {
            max_speed_mps: 1.5,
            max_vertical_speed_mps: 0.0,
        },
        risk_threshold: 0.05,
    };
    let decision = default_pipeline(7).decide(&nav);
    summaries.push(("base navigation", decision.summary()));
    let base = decision.into_solution().expect("certified base plan");
    let base_clearance_m = base
        .sample(0.02)
        .iter()
        .map(|w| w.position_m.distance(worker_at(w.t_s)) - WORKER_RADIUS_M - BASE_RADIUS_M)
        .fold(f64::INFINITY, f64::min);
    let arrive_s = base.end_t_s();

    // 3. Grasp from the parked base.
    let arm = Arc::new(SerialChain::six_dof_arm(PARK_M + DVec3::Z * ARM_MOUNT_M));
    let grasp_problem = GraspProblem {
        cloud: Arc::new(PointCloud::sample_box(
            BOX_CENTER_M,
            DVec3::new(0.05, 0.12, 0.08),
            0.01,
        )),
        chain: arm.clone(),
        seed_q: HOME_Q.to_vec(),
        max_width_m: 0.085,
        friction_coefficient: 0.4,
        pregrasp_offset_m: 0.1,
    };
    let gd = default_grasp_pipeline(7).decide(&grasp_problem);
    summaries.push(("grasp", gd.summary()));
    let grasp = gd.into_solution().expect("certified grasp");

    // 4. Reach the pre-grasp, around the coworker's hand.
    let pregrasp_m = grasp.center_m - grasp.approach_axis * grasp_problem.pregrasp_offset_m;
    let (goal_q, residual) = arm.solve_position_ik(pregrasp_m, &HOME_Q, 200).expect("ik");
    assert!(residual < 0.005, "pre-grasp unreachable: {residual}");
    let mid_q: Vec<f64> = HOME_Q
        .iter()
        .zip(&goal_q)
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let hand_at = arm.end_effector(&mid_q).translation;
    let hand_leaves_s = arrive_s + 1.5;
    // The coworker stands across the table: away from the robot's base.
    let away = ((hand_at - PARK_M) * DVec3::new(1.0, 1.0, 0.0)).normalize();
    let motion = MotionProblem {
        chain: arm.clone(),
        scene: Arc::new(ManipScene {
            spheres: vec![],
            boxes: vec![Aabb {
                min_m: DVec3::new(12.4, 5.4, 0.0),
                max_m: DVec3::new(12.9, 6.1, 0.55),
            }],
        }),
        forecast: Arc::new(hand_forecast(hand_at, away, arrive_s, hand_leaves_s)),
        start_q: HOME_Q.to_vec(),
        goal_q,
        start_t_s: arrive_s,
        risk_threshold: 0.01,
        max_duration_s: 10.0,
    };
    let md = default_motion_pipeline(7).decide(&motion);
    summaries.push(("arm reach", md.summary()));
    let _ = &summaries;
    let reach = md
        .into_solution()
        .unwrap_or_else(|| panic!("{:?}", summaries));

    Outcome {
        base,
        base_clearance_m,
        grasp,
        reach,
        hand_leaves_s,
        summaries,
    }
}

fn main() {
    let o = run();
    for (stage, summary) in &o.summaries {
        println!("== {stage}");
        print!("{summary}");
    }
    println!();
    println!(
        "base: arrives at {:.2} s over {:.2} m; executed against the real worker, \
         closest approach {:.2} m",
        o.base.end_t_s(),
        o.base.length_m(),
        o.base_clearance_m
    );
    println!(
        "grasp: centre {:.3?}, width {:.3} m",
        o.grasp.center_m, o.grasp.width_m
    );
    println!(
        "reach: starts {:.2} s, coworker's hand leaves {:.2} s, arm at the pre-grasp {:.2} s \
         (waited {:.2} s)",
        o.base.end_t_s(),
        o.hand_leaves_s,
        o.reach.end_t_s(),
        o.reach.wait_time_s()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crosses_safely_then_picks_after_the_hand_leaves() {
        let o = run();
        assert!(
            o.base_clearance_m > 0.0,
            "base hit the worker: {}",
            o.base_clearance_m
        );
        assert!(o.grasp.width_m <= 0.085);
        assert!(o.reach.start_t_s() >= o.base.end_t_s() - 1e-9);
        assert!(
            o.reach.end_t_s() > o.hand_leaves_s - 0.5,
            "{:?}",
            o.summaries
        );
    }
}
