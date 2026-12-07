//! A Nav2-style navigator, for comparison with planning on a forecast: no
//! forecast, people as they are seen now.
//!
//! Built from `robot_navigation::planar` like Nav2's default stack: a
//! costmap (0.1 m cells) with the walls and each person as a disc, cleared
//! and marked again every `COSTMAP_S` (as Nav2's local costmap updates);
//! obstacles grown by the robot's radius, so a lethal cell is contact, and
//! inflated `NAV2_INFLATION` (0.5 m) beyond; A* (Nav2's NavFn) replanning
//! the global path every `REPLAN_S`; DWA (as Nav2's DWB: 1.7 s rollouts,
//! scored by heading, clearance, speed and path) choosing the velocity
//! every `CONTROL_S` for a differential-drive base at up to `NAV2_SPEED`
//! (1 m/s). With no path or no admissible velocity it stops (Nav2's wait
//! recovery).

use glam::DVec3;
use robot_stack::navigation::planar::{
    plan_path, Costmap, CostmapConfig, DwaConfig, DwaOutcome, DwaPlanner, GlobalPlannerConfig,
    OccupancyGrid, Path2d, Pose2d, VelocityCommand2d,
};

/// Costmap cell size (m).
pub(crate) const RES: f64 = 0.1;
const COSTMAP_S: f64 = 0.2;
const REPLAN_S: f64 = 1.0;
const CONTROL_S: f64 = 0.1;

/// Where the robot may go: cells of `RES`, cell (0, 0) centred at
/// (`ox`, `oy`); `wall` row-major.
pub(crate) struct Room {
    pub(crate) ox: f64,
    pub(crate) oy: f64,
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) wall: Vec<bool>,
}

/// One control step: where the robot was and goes, its global path, and the
/// people as its costmap had them.
#[allow(dead_code)] // the fields only some examples draw
pub(crate) struct Nav2Step {
    pub(crate) t_s: f64,
    pub(crate) at: DVec3,
    pub(crate) next: DVec3,
    pub(crate) path: Vec<DVec3>,
    pub(crate) people: Vec<DVec3>,
}

fn env_f(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Drives from `start` to within `goal_tol_m` of `goal` for at most
/// `max_s`; `people(t, robot, dt)` is where everyone is at `t` after a step
/// of `dt` with the robot at `robot`. Returns (collided, reached, time, min
/// clearance), a collision being closer than the two radii.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn drive(
    room: &Room,
    robot_r: f64,
    ped_r: f64,
    t0: f64,
    start: DVec3,
    goal: DVec3,
    goal_tol_m: f64,
    max_s: f64,
    initial_people: Vec<DVec3>,
    people_at: &mut dyn FnMut(f64, DVec3, f64) -> Vec<DVec3>,
    on_step: &mut dyn FnMut(Nav2Step),
) -> (bool, bool, f64, f64) {
    let (w, h, ox, oy) = (room.w, room.h, room.ox, room.oy);
    let centre = |i: usize, j: usize| (ox + i as f64 * RES, oy + j as f64 * RES);
    // Walls grown by the robot's radius (configuration space).
    let reach = (robot_r / RES).ceil() as i64;
    let mut static_lethal = vec![false; w * h];
    for k in (0..w * h).filter(|k| room.wall[*k]) {
        let (i, j) = ((k % w) as i64, (k / w) as i64);
        for dj in -reach..=reach {
            for di in -reach..=reach {
                let (a, b) = (i + di, j + dj);
                if a >= 0
                    && b >= 0
                    && (a as usize) < w
                    && (b as usize) < h
                    && ((di * di + dj * dj) as f64).sqrt() * RES <= robot_r
                {
                    static_lethal[b as usize * w + a as usize] = true;
                }
            }
        }
    }
    let config = CostmapConfig {
        occupied_probability: 0.65,
        free_probability: 0.35,
        inscribed_radius_m: 0.0,
        inflation_radius_m: env_f("NAV2_INFLATION", 0.5),
        cost_scaling_factor: 3.0,
    };
    let costmap_of = |people: &[DVec3]| {
        let mut lethal = static_lethal.clone();
        let r = robot_r + ped_r;
        for p in people {
            let (ci, cj) = (
                ((p.x - ox) / RES).round() as i64,
                ((p.y - oy) / RES).round() as i64,
            );
            let n = (r / RES).ceil() as i64;
            for dj in -n..=n {
                for di in -n..=n {
                    let (a, b) = (ci + di, cj + dj);
                    if a >= 0 && b >= 0 && (a as usize) < w && (b as usize) < h {
                        let (x, y) = centre(a as usize, b as usize);
                        if (x - p.x).hypot(y - p.y) <= r {
                            lethal[b as usize * w + a as usize] = true;
                        }
                    }
                }
            }
        }
        let grid = OccupancyGrid::from_log_odds(
            w,
            h,
            RES,
            Pose2d::new(ox, oy, 0.0),
            lethal
                .iter()
                .map(|l| if *l { 3500 } else { -2000 })
                .collect(),
        )
        .expect("grid");
        Costmap::from_occupancy(&grid, &config).expect("costmap")
    };
    let dwa = DwaPlanner::new(DwaConfig {
        min_linear_m_s: 0.0,
        max_angular_rad_s: 2.0,
        max_linear_accel_m_s2: 2.5,
        max_angular_accel_rad_s2: 3.2,
        linear_samples: 11,
        angular_samples: 21,
        simulate_time_s: 1.7,
        simulation_step_s: 0.1,
        goal_tolerance_m: goal_tol_m,
        heading_lookahead_m: 0.5,
        clearance_weight: env_f("NAV2_CLEARANCE", 1.0),
        max_linear_m_s: env_f("NAV2_SPEED", 1.0),
        ..DwaConfig::default()
    });
    let global = GlobalPlannerConfig::default();
    let mut pose = Pose2d::new(start.x, start.y, (goal.y - start.y).atan2(goal.x - start.x));
    let mut cmd = VelocityCommand2d::new(0.0, 0.0);
    let mut min_clear = f64::INFINITY;
    let mut people = initial_people;
    let mut costmap = costmap_of(&people);
    let mut path: Option<Path2d> = None;
    let (mut next_costmap, mut next_replan) = (t0, t0);
    let mut t = t0;
    while t < t0 + max_s {
        let at = DVec3::new(pose.x_m, pose.y_m, start.z);
        if at.truncate().distance(goal.truncate()) <= goal_tol_m {
            return (min_clear <= 0.0, true, t - t0, min_clear);
        }
        if t >= next_costmap - 1e-9 {
            costmap = costmap_of(&people);
            next_costmap = t + COSTMAP_S;
        }
        if t >= next_replan - 1e-9 || path.is_none() {
            path = plan_path(&costmap, at, goal, &global).ok();
            next_replan = t + REPLAN_S;
        }
        cmd = match path
            .as_ref()
            .map(|p| dwa.compute_command(&costmap, p, pose, cmd))
        {
            Some(Ok(DwaOutcome::Command(c))) => c,
            _ => VelocityCommand2d::new(0.0, 0.0),
        };
        let dt = CONTROL_S;
        pose = Pose2d::new(
            pose.x_m + cmd.linear_m_s * pose.yaw_rad.cos() * dt,
            pose.y_m + cmd.linear_m_s * pose.yaw_rad.sin() * dt,
            pose.yaw_rad + cmd.angular_rad_s * dt,
        );
        let q = DVec3::new(pose.x_m, pose.y_m, start.z);
        on_step(Nav2Step {
            t_s: t,
            at,
            next: q,
            path: path.as_ref().map_or_else(Vec::new, |p| {
                p.waypoints()
                    .iter()
                    .map(|w| DVec3::new(w.x_m, w.y_m, start.z))
                    .collect()
            }),
            people: people.clone(),
        });
        t += dt;
        people = people_at(t, q, dt);
        for person in &people {
            min_clear = min_clear.min(q.truncate().distance(person.truncate()) - robot_r - ped_r);
        }
    }
    (min_clear <= 0.0, false, max_s, min_clear)
}
