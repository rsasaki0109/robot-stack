//! Does a learned forecaster make a robot collide less in a real crowd?
//!
//! A robot crosses each ETH/UCY scene through the real recorded pedestrians,
//! replanning every 0.4 s (`robot_navigation::default_pipeline`'s stages) on
//! a forecast made from the last 3.2 s of observations only, and executing
//! 0.4 s of each plan against what the pedestrians really did. Four world
//! models, same planner:
//!
//! - `snapshot`: nothing moves (pedestrians are ignored, as a planner on the
//!   present alone would see a free corridor);
//! - `cv`: constant velocity;
//! - `learned`: the ETH/UCY trajectory forecaster trained without this scene;
//! - `blend`: learned 70 % + constant velocity 30 %;
//! - `nav2`: not a world model but a Nav2-style navigator
//!   (`support/nav2.rs`: costmap of people as seen now, A*, DWA).
//!
//! With no certified plan, the robot takes the least risky one
//! (`SpaceTimeAstar::plan_least_risk`, `fallback_risk_weight_s` 50) instead
//! of standing still; `CROWD_LEAST_RISK=0` turns that off.
//!
//! ```bash
//! # data from robot-foresight: python3 training/download.py
//! cargo run --release --example crowd_crossing -- <data_dir> <models_dir> [episodes_per_scene]
//! ```

#[path = "support/nav2.rs"]
mod nav2;

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use robot_stack::foresight::{
    AgentTrack, BlendedForecaster, ConstantVelocityForecaster, ForecastSet, Forecaster,
    LearnedTrajectoryForecaster, MlpModel, TimedState,
};
use robot_stack::navigation::{
    DurationCritic, ForecastCertifier, KinematicLimits, NavProblem, PathLengthCritic, RiskCritic,
    ShortcutRefiner, SpaceTimeAstar, StraightLineProposer, Trajectory3, VoxelGrid,
};

const SCENES: [&str; 5] = ["eth", "hotel", "univ", "zara1", "zara2"];
const FRAME_DT_S: f64 = 0.4;
const ROBOT_RADIUS_M: f64 = 0.25;
const PED_RADIUS_M: f64 = 0.25;
const CROSSING_M: f64 = 10.0;
const MAX_EPISODE_S: f64 = 30.0;

/// Recorded pedestrians: id -> (time, position), sorted by time.
struct Scene {
    peds: BTreeMap<i64, Vec<(f64, DVec3)>>,
    end_s: f64,
}

impl Scene {
    fn load(text: &str) -> Self {
        let mut peds: BTreeMap<i64, Vec<(f64, DVec3)>> = BTreeMap::new();
        let mut first = f64::INFINITY;
        let rows: Vec<Vec<f64>> = text
            .lines()
            .map(|l| {
                l.split_whitespace()
                    .filter_map(|s| s.parse().ok())
                    .collect::<Vec<f64>>()
            })
            .filter(|v| v.len() >= 4)
            .collect();
        for v in &rows {
            first = first.min(v[0]);
        }
        let mut end_s: f64 = 0.0;
        for v in rows {
            let t = (v[0] - first) / 10.0 * FRAME_DT_S;
            end_s = end_s.max(t);
            peds.entry(v[1] as i64)
                .or_default()
                .push((t, DVec3::new(v[2], v[3], 0.0)));
        }
        for track in peds.values_mut() {
            track.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        Self { peds, end_s }
    }

    /// True position at `t` (interpolated), if the pedestrian is present.
    fn position(track: &[(f64, DVec3)], t: f64) -> Option<DVec3> {
        let (first, last) = (track.first()?, track.last()?);
        if t < first.0 || t > last.0 {
            return None;
        }
        let i = track
            .partition_point(|p| p.0 <= t)
            .min(track.len() - 1)
            .max(1);
        let (a, b) = (track[i - 1], track[i]);
        if b.0 - a.0 > 1.5 * FRAME_DT_S {
            return None; // a gap in the recording
        }
        Some(if b.0 <= a.0 {
            b.1
        } else {
            a.1.lerp(b.1, ((t - a.0) / (b.0 - a.0)).clamp(0.0, 1.0))
        })
    }

    fn present(&self, t: f64) -> Vec<DVec3> {
        self.peds
            .values()
            .filter_map(|tr| Self::position(tr, t))
            .collect()
    }

    /// Observed tracks at `now`: the last 8 frames (3.2 s) of every
    /// pedestrian seen at `now`, at least two of them.
    fn tracks(&self, now: f64) -> Vec<AgentTrack> {
        self.peds
            .iter()
            .filter_map(|(id, tr)| {
                let history: Vec<TimedState> = tr
                    .iter()
                    .filter(|(t, _)| *t <= now + 1e-9 && *t > now - 8.0 * FRAME_DT_S + 1e-9)
                    .map(|(t, p)| TimedState {
                        t_s: *t,
                        position_m: *p,
                        velocity_mps: DVec3::ZERO,
                    })
                    .collect();
                let seen_now = history.last().is_some_and(|s| (s.t_s - now).abs() < 1e-6);
                (seen_now && history.len() >= 2).then_some(AgentTrack {
                    agent_id: *id as u64,
                    radius_m: PED_RADIUS_M,
                    history,
                })
            })
            .collect()
    }

    /// Unit vector of the dominant walking axis (x or y).
    fn flow_axis(&self) -> DVec3 {
        let (mut ax, mut ay) = (0.0, 0.0);
        for tr in self.peds.values() {
            for w in tr.windows(2) {
                let d = w[1].1 - w[0].1;
                ax += d.x.abs();
                ay += d.y.abs();
            }
        }
        if ax >= ay {
            DVec3::X
        } else {
            DVec3::Y
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    episodes: usize,
    collided: usize,
    reached: usize,
    time_s: f64,
    min_clearance_m: f64,
}

type Pipeline = robot_stack::foresight::HybridPipeline<NavProblem, Trajectory3>;

fn pipeline() -> Pipeline {
    // default_pipeline's stages with a search budget fitted to 0.4 s replanning.
    let astar = SpaceTimeAstar {
        max_duration_s: 20.0,
        max_expansions: 60_000,
        ..SpaceTimeAstar::default()
    };
    Pipeline::new(1)
        .with_proposer(StraightLineProposer::default())
        .with_proposer(astar)
        .with_refiner(ShortcutRefiner::default())
        .with_critic(1.0, DurationCritic)
        .with_critic(0.1, PathLengthCritic)
        .with_critic(5.0, RiskCritic::default())
        .with_certifier(ForecastCertifier::default())
}

fn least_risk_weight() -> f64 {
    std::env::var("CROWD_LEAST_RISK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(50.0)
}

/// The Nav2-style navigator on the same crossing, 8 m around its middle, no
/// walls.
fn episode_nav2(scene: &Scene, t0: f64, start: DVec3, goal: DVec3) -> (bool, bool, f64, f64) {
    let centre = (start + goal) * 0.5;
    let n = (16.0 / nav2::RES).round() as usize;
    let room = nav2::Room {
        ox: centre.x - 8.0 + 0.5 * nav2::RES,
        oy: centre.y - 8.0 + 0.5 * nav2::RES,
        w: n,
        h: n,
        wall: vec![false; n * n],
    };
    nav2::drive(
        &room,
        ROBOT_RADIUS_M,
        PED_RADIUS_M,
        t0,
        start,
        goal,
        0.3,
        MAX_EPISODE_S,
        scene.present(t0),
        &mut |t, _, _| scene.present(t),
        &mut |_| {},
    )
}

/// Runs one crossing; returns (collided, reached, time, min clearance).
fn episode(
    scene: &Scene,
    forecaster: Option<&dyn Forecaster>,
    t0: f64,
    start: DVec3,
    goal: DVec3,
    pipe: &Pipeline,
) -> (bool, bool, f64, f64) {
    let centre = (start + goal) * 0.5;
    let map = Arc::new(
        VoxelGrid::new(centre - DVec3::new(8.0, 8.0, 0.5), 0.4, [40, 40, 3]).expect("grid"),
    );
    let (mut p, mut t) = (start, t0);
    let mut min_clear = f64::INFINITY;
    while t < t0 + MAX_EPISODE_S {
        if p.distance(goal) <= 0.3 {
            return (min_clear <= 0.0, true, t - t0, min_clear);
        }
        let forecast = match forecaster {
            Some(f) => f.forecast(&scene.tracks(t), t, 6.0).expect("forecast"),
            None => ForecastSet::empty(t),
        };
        let problem = NavProblem {
            map: map.clone(),
            forecast: Arc::new(forecast),
            start_m: p,
            start_t_s: t,
            goal_m: goal,
            goal_tolerance_m: 0.3,
            robot_radius_m: ROBOT_RADIUS_M,
            limits: KinematicLimits {
                max_speed_mps: 1.0,
                max_vertical_speed_mps: 0.0,
            },
            risk_threshold: 0.05,
        };
        let mut plan = pipe.decide(&problem).into_solution();
        // With no certified plan, the least risky one, not standing still.
        let least_risk = least_risk_weight();
        if plan.is_none() && least_risk > 0.0 && forecaster.is_some() {
            plan = SpaceTimeAstar {
                max_duration_s: 20.0,
                max_expansions: 60_000,
                fallback_risk_weight_s: least_risk,
                ..SpaceTimeAstar::default()
            }
            .plan_least_risk(&problem)
            .ok();
        }
        // Execute 0.4 s against the real pedestrians (stay put without a plan).
        for k in 1..=8 {
            let tt = t + FRAME_DT_S * f64::from(k) / 8.0;
            let q = plan.as_ref().and_then(|tr| tr.position_at(tt)).unwrap_or(p);
            for ped in scene.present(tt) {
                min_clear = min_clear.min(q.distance(ped) - ROBOT_RADIUS_M - PED_RADIUS_M);
            }
        }
        p = plan
            .as_ref()
            .and_then(|tr| tr.position_at(t + FRAME_DT_S))
            .unwrap_or(p);
        t += FRAME_DT_S;
    }
    (min_clear <= 0.0, false, MAX_EPISODE_S, min_clear)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = args.get(1).map_or("data/eth_ucy", String::as_str);
    let models = args.get(2).map_or("models/eth_ucy", String::as_str);
    let per_scene: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(12);
    let methods = ["snapshot", "cv", "learned", "blend", "nav2"];
    let mut totals: BTreeMap<&str, Tally> = BTreeMap::new();
    let mut totals_wo_univ: BTreeMap<&str, Tally> = BTreeMap::new();
    // Paired outcomes: (scene, crossing) -> method -> collided.
    let mut paired: BTreeMap<(&str, usize), BTreeMap<&str, bool>> = BTreeMap::new();
    for scene_name in SCENES {
        let scene = Scene::load(
            &std::fs::read_to_string(format!("{data}/{scene_name}.txt")).expect("scene file"),
        );
        let json = std::fs::read_to_string(format!("{models}/eth_ucy_traj_wo_{scene_name}.json"))
            .expect("model");
        let mut learned =
            LearnedTrajectoryForecaster::eth_ucy(MlpModel::from_json(&json).expect("json"))
                .expect("shape");
        learned.sigma0_m = 0.05;
        learned.sigma_growth_mps = 0.15;
        let cv = ConstantVelocityForecaster {
            dt_s: 0.1,
            sigma0_m: 0.05,
            sigma_growth_mps: 0.15,
        };
        let blend = BlendedForecaster {
            primary: learned.clone(),
            secondary: cv,
            secondary_weight: 0.3,
        };
        let axis = scene.flow_axis();
        let cross = DVec3::new(-axis.y, axis.x, 0.0);
        // Start times: evenly spread where at least 3 pedestrians are present.
        let candidates: Vec<f64> = (8..)
            .map(|k| f64::from(k) * FRAME_DT_S)
            .take_while(|t| *t < scene.end_s - MAX_EPISODE_S)
            .filter(|t| scene.present(*t).len() >= 3 && !scene.tracks(*t).is_empty())
            .collect();
        let stride = (candidates.len() / per_scene).max(1);
        let starts: Vec<f64> = candidates
            .iter()
            .step_by(stride)
            .take(per_scene)
            .copied()
            .collect();
        let jobs: Vec<(f64, &str)> = starts
            .iter()
            .flat_map(|&t0| methods.iter().map(move |&m| (t0, m)))
            .collect();
        let workers = std::thread::available_parallelism().map_or(1, usize::from);
        // Episodes are independent: run them on every core, then tally in job
        // order so the output does not depend on scheduling.
        let mut results: Vec<(usize, (bool, bool, f64, f64))> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|w| {
                    let (jobs, scene, cv, learned, blend) = (&jobs, &scene, &cv, &learned, &blend);
                    s.spawn(move || {
                        let pipe = pipeline();
                        let mut out = Vec::new();
                        for (i, &(t0, m)) in jobs.iter().enumerate().skip(w).step_by(workers) {
                            let peds = scene.present(t0);
                            let c = peds.iter().copied().sum::<DVec3>() / peds.len() as f64;
                            let (start, goal) =
                                (c - cross * CROSSING_M * 0.5, c + cross * CROSSING_M * 0.5);
                            let f: Option<&dyn Forecaster> = match m {
                                "cv" => Some(cv),
                                "learned" => Some(learned),
                                "blend" => Some(blend),
                                _ => None,
                            };
                            out.push((
                                i,
                                if m == "nav2" {
                                    episode_nav2(scene, t0, start, goal)
                                } else {
                                    episode(scene, f, t0, start, goal, &pipe)
                                },
                            ));
                        }
                        out
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("worker"))
                .collect()
        });
        results.sort_by_key(|r| r.0);
        let mut per: BTreeMap<&str, Tally> = BTreeMap::new();
        for (i, (hit, reached, time, clear)) in results {
            let m = jobs[i].1;
            paired
                .entry((scene_name, i / methods.len()))
                .or_default()
                .insert(m, hit);
            let mut tallies = vec![per.entry(m).or_default(), totals.entry(m).or_default()];
            if scene_name != "univ" {
                tallies.push(totals_wo_univ.entry(m).or_default());
            }
            for tally in tallies {
                tally.episodes += 1;
                tally.collided += usize::from(hit);
                tally.reached += usize::from(reached);
                tally.time_s += time;
                tally.min_clearance_m += clear.min(5.0);
            }
        }
        print_table(scene_name, &per, &methods);
    }
    print_table("all", &totals, &methods);
    print_table("all but univ", &totals_wo_univ, &methods);
    print_paired(&paired);
}

/// Exact two-sided sign test on discordant pairs (McNemar): `b` crossings
/// where only the first model collided, `c` where only the second did.
fn mcnemar_p(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 {
        return 1.0;
    }
    // P(X <= min(b, c)) for X ~ Binomial(n, 1/2), doubled.
    let mut pmf = 0.5f64.powi(n as i32);
    let mut tail = 0.0;
    for k in 0..=b.min(c) {
        if k > 0 {
            pmf *= (n - k + 1) as f64 / k as f64;
        }
        tail += pmf;
    }
    (2.0 * tail).min(1.0)
}

/// Wilson 95 % interval for `k` successes in `n`.
fn wilson(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let (z, n, p) = (1.96f64, n as f64, k as f64 / n as f64);
    let centre = (p + z * z / (2.0 * n)) / (1.0 + z * z / n);
    let half = z / (1.0 + z * z / n) * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt();
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

fn print_paired(paired: &BTreeMap<(&str, usize), BTreeMap<&str, bool>>) {
    println!("== paired collision comparisons (same crossings; exact McNemar test)");
    let pairs = [
        ("cv", "snapshot"),
        ("learned", "snapshot"),
        ("learned", "cv"),
        ("blend", "cv"),
        ("cv", "nav2"),
        ("nav2", "snapshot"),
    ];
    for (scope, keep) in [("all", None), ("all but univ", Some("univ"))] {
        for (a, b) in pairs {
            let (mut only_a, mut only_b) = (0, 0);
            for ((scene, _), r) in paired {
                if Some(*scene) == keep {
                    continue;
                }
                match (r.get(a), r.get(b)) {
                    (Some(true), Some(false)) => only_a += 1,
                    (Some(false), Some(true)) => only_b += 1,
                    _ => {}
                }
            }
            println!(
                "  {scope:12} {a:>8} vs {b:<8}: only {a} collided {only_a:>3}, only {b} collided {only_b:>3}, p = {:.4}",
                mcnemar_p(only_a, only_b)
            );
        }
    }
}

fn print_table(name: &str, t: &BTreeMap<&str, Tally>, methods: &[&str]) {
    println!("== {name}");
    println!(
        "  {:9} {:>8} {:>10} {:>15} {:>9} {:>10} {:>14}",
        "model", "episodes", "collisions", "95% CI", "reached", "mean time", "mean min clear"
    );
    for m in methods {
        let x = t.get(m).copied().unwrap_or_default();
        let n = x.episodes.max(1) as f64;
        let (lo, hi) = wilson(x.collided, x.episodes);
        println!(
            "  {m:9} {:>8} {:>9.1}% {:>6.1}-{:<6.1}% {:>8.0}% {:>9.1}s {:>13.2}m",
            x.episodes,
            100.0 * x.collided as f64 / n,
            100.0 * lo,
            100.0 * hi,
            100.0 * x.reached as f64 / n,
            x.time_s / n,
            x.min_clearance_m / n
        );
    }
}
