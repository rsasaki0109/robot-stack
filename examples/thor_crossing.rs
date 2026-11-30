//! Does forecasting people help a robot in a real indoor crowd? THÖR:
//! people walking between goals in a lab, tracked by motion capture.
//!
//! - **Data:** THÖR (Rudenko et al., RA-L 2020; CC BY 4.0), 13 runs of
//!   about 5 minutes with 9 or 10 people, helmets tracked by a Qualisys
//!   motion-capture system; `scripts/thor_tracks.py` reduces them to 2D
//!   tracks at 2.5 Hz.
//! - **The room:** the lab has furniture the tracks do not show; the free
//!   space is taken from where people walked (every 0.4 m cell within
//!   0.3 m of a tracked person in any run of that experiment), and the
//!   rest is a wall.
//! - **Crossings:** a robot (0.25 m radius, 1 m/s) crosses the room
//!   between opposite corners of the walked space, through the recorded
//!   people, replanning every 0.4 s with `SpaceTimeAstar` on a forecast
//!   from the last 3.2 s of observations, and executing 0.4 s of each plan
//!   against what the people really did. The people do not react to it.
//! - **World models, same planner:**
//!   - `static`: people where they are now, standing still, as a costmap's
//!     obstacle layer has them;
//!   - `cv`: constant velocity, uncertainty growing with lookahead.
//!
//! ```bash
//! python3 scripts/thor_tracks.py data/thor
//! cargo run --release --example thor_crossing --features navigation -- data/thor [starts_per_run]
//! ```

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use glam::DVec3;
use robot_stack::foresight::{AgentTrack, ConstantVelocityForecaster, Forecaster, TimedState};
use robot_stack::navigation::{KinematicLimits, NavProblem, SpaceTimeAstar, VoxelGrid};

const FRAME_DT_S: f64 = 0.4;
const ROBOT_RADIUS_M: f64 = 0.25;
const PED_RADIUS_M: f64 = 0.25;
const MAX_EPISODE_S: f64 = 40.0;
const CELL_M: f64 = 0.4;
const RUNS: [&str; 13] = [
    "Exp_1_run_1",
    "Exp_1_run_2",
    "Exp_1_run_3",
    "Exp_1_run_4",
    "Exp_2_run_1",
    "Exp_2_run_2",
    "Exp_2_run_3",
    "Exp_2_run_4",
    "Exp_2_run_5",
    "Exp_3_run_1",
    "Exp_3_run_2",
    "Exp_3_run_3",
    "Exp_3_run_4",
];

/// Recorded people of one run: id -> (time, position), sorted by time.
struct Run {
    people: BTreeMap<i64, Vec<(f64, DVec3)>>,
    end_s: f64,
}

impl Run {
    fn load(text: &str) -> Self {
        let mut people: BTreeMap<i64, Vec<(f64, DVec3)>> = BTreeMap::new();
        let mut end_s: f64 = 0.0;
        for line in text.lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            if f.len() < 5 || f[2] == "Velodyne" {
                continue;
            }
            let (Ok(t), Ok(id), Ok(x), Ok(y)) = (
                f[0].parse::<f64>(),
                f[1].parse::<i64>(),
                f[3].parse::<f64>(),
                f[4].parse::<f64>(),
            ) else {
                continue;
            };
            end_s = end_s.max(t);
            people
                .entry(id)
                .or_default()
                .push((t, DVec3::new(x, y, 0.0)));
        }
        Self { people, end_s }
    }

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
            return None;
        }
        Some(if b.0 <= a.0 {
            b.1
        } else {
            a.1.lerp(b.1, ((t - a.0) / (b.0 - a.0)).clamp(0.0, 1.0))
        })
    }

    fn present(&self, t: f64) -> Vec<DVec3> {
        self.people
            .values()
            .filter_map(|tr| Self::position(tr, t))
            .collect()
    }

    /// The last 3.2 s of everyone seen now; with `still`, every
    /// observation is moved to where they are now (no motion to forecast).
    fn tracks(&self, now: f64, still: bool) -> Vec<AgentTrack> {
        self.people
            .iter()
            .filter_map(|(id, tr)| {
                let mut history: Vec<TimedState> = tr
                    .iter()
                    .filter(|(t, _)| *t <= now + 1e-9 && *t > now - 8.0 * FRAME_DT_S + 1e-9)
                    .map(|(t, p)| TimedState {
                        t_s: *t,
                        position_m: *p,
                        velocity_mps: DVec3::ZERO,
                    })
                    .collect();
                let last = history.last()?.position_m;
                if (history.last()?.t_s - now).abs() > 1e-6 || history.len() < 2 {
                    return None;
                }
                if still {
                    for s in &mut history {
                        s.position_m = last;
                    }
                }
                Some(AgentTrack {
                    agent_id: *id as u64,
                    radius_m: PED_RADIUS_M,
                    history,
                })
            })
            .collect()
    }
}

/// Free space: cells people walked through in any run of the experiment.
fn free_space(runs: &[&Run]) -> HashSet<(i64, i64)> {
    let mut free = HashSet::new();
    walked(runs, &mut free);
    // Keep the largest connected part: crossings must be possible.
    let mut best: HashSet<(i64, i64)> = HashSet::new();
    let mut seen: HashSet<(i64, i64)> = HashSet::new();
    for &c in &free {
        if seen.contains(&c) {
            continue;
        }
        let mut part = HashSet::from([c]);
        let mut stack = vec![c];
        seen.insert(c);
        while let Some((x, y)) = stack.pop() {
            for n in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
                if free.contains(&n) && seen.insert(n) {
                    part.insert(n);
                    stack.push(n);
                }
            }
        }
        if part.len() > best.len() {
            best = part;
        }
    }
    best
}

fn walked(runs: &[&Run], free: &mut HashSet<(i64, i64)>) {
    for r in runs {
        for tr in r.people.values() {
            for (_, p) in tr {
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        let c = (
                            ((p.x + f64::from(dx) * 0.3) / CELL_M).floor() as i64,
                            ((p.y + f64::from(dy) * 0.3) / CELL_M).floor() as i64,
                        );
                        free.insert(c);
                    }
                }
            }
        }
    }
}

/// The map: a 0.4 m grid over the walked space, walls elsewhere; and two
/// crossings, along the walked space and across it.
fn room(free: &HashSet<(i64, i64)>) -> (Arc<VoxelGrid>, [DVec3; 4]) {
    let (x0, x1) = (
        free.iter().map(|c| c.0).min().unwrap_or(0) - 1,
        free.iter().map(|c| c.0).max().unwrap_or(0) + 1,
    );
    let (y0, y1) = (
        free.iter().map(|c| c.1).min().unwrap_or(0) - 1,
        free.iter().map(|c| c.1).max().unwrap_or(0) + 1,
    );
    let dims = [(x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize, 1];
    let origin = DVec3::new(x0 as f64 * CELL_M, y0 as f64 * CELL_M, 0.0);
    let mut map = VoxelGrid::new(origin, CELL_M, dims).expect("grid");
    for ix in 0..dims[0] {
        for iy in 0..dims[1] {
            let c = (x0 + ix as i64, y0 + iy as i64);
            map.set_occupied_cell([ix, iy, 0], !free.contains(&c));
        }
    }
    // Crossing points: along the walked space's long axis and across it,
    // at cells with free space 0.8 m around them.
    let centres: Vec<DVec3> = free
        .iter()
        .filter(|c| (-2..=2).all(|dx| (-2..=2).all(|dy| free.contains(&(c.0 + dx, c.1 + dy)))))
        .map(|c| {
            DVec3::new(
                (c.0 as f64 + 0.5) * CELL_M,
                (c.1 as f64 + 0.5) * CELL_M,
                CELL_M * 0.5,
            )
        })
        .collect();
    let n = centres.len().max(1) as f64;
    let mean = centres.iter().copied().sum::<DVec3>() / n;
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for c in &centres {
        let d = *c - mean;
        sxx += d.x * d.x;
        sxy += d.x * d.y;
        syy += d.y * d.y;
    }
    let angle = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let long = DVec3::new(angle.cos(), angle.sin(), 0.0);
    let across = DVec3::new(-long.y, long.x, 0.0);
    let extent = |axis: DVec3| {
        centres
            .iter()
            .map(|c| (*c - mean).dot(axis).abs())
            .fold(0.0, f64::max)
    };
    let nearest = |p: DVec3| {
        centres
            .iter()
            .copied()
            .min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)))
            .unwrap_or(p)
    };
    let (el, ea) = (0.6 * extent(long), 0.7 * extent(across));
    let corners = [
        nearest(mean - long * el),
        nearest(mean + long * el),
        nearest(mean - across * ea),
        nearest(mean + across * ea),
    ];
    (Arc::new(map), corners)
}

#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    episodes: usize,
    collided: usize,
    reached: usize,
    time_s: f64,
    min_clearance_m: f64,
}

/// One crossing; returns (collided, reached, time, min clearance).
fn episode(
    run: &Run,
    map: &Arc<VoxelGrid>,
    still: bool,
    t0: f64,
    start: DVec3,
    goal: DVec3,
) -> (bool, bool, f64, f64) {
    let forecaster = ConstantVelocityForecaster {
        dt_s: 0.2,
        sigma0_m: 0.05,
        sigma_growth_mps: if still { 0.0 } else { 0.15 },
    };
    let planner = SpaceTimeAstar {
        max_duration_s: 30.0,
        max_expansions: 60_000,
        ..SpaceTimeAstar::default()
    };
    let (mut p, mut t) = (start, t0);
    let mut min_clear = f64::INFINITY;
    while t < t0 + MAX_EPISODE_S {
        if p.distance(goal) <= 0.4 {
            return (min_clear <= 0.0, true, t - t0, min_clear);
        }
        let forecast = forecaster
            .forecast(&run.tracks(t, still), t, 6.0)
            .expect("forecast");
        let problem = NavProblem {
            map: map.clone(),
            forecast: Arc::new(forecast),
            start_m: p,
            start_t_s: t,
            goal_m: goal,
            goal_tolerance_m: 0.4,
            robot_radius_m: ROBOT_RADIUS_M,
            limits: KinematicLimits {
                max_speed_mps: 1.0,
                max_vertical_speed_mps: 0.0,
            },
            risk_threshold: 0.05,
        };
        let plan = planner.plan(&problem).ok();
        for k in 1..=8 {
            let tt = t + FRAME_DT_S * f64::from(k) / 8.0;
            let q = plan.as_ref().and_then(|tr| tr.position_at(tt)).unwrap_or(p);
            for person in run.present(tt) {
                min_clear = min_clear
                    .min(q.truncate().distance(person.truncate()) - ROBOT_RADIUS_M - PED_RADIUS_M);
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
    let data = args.get(1).map_or("data/thor", String::as_str);
    let per_run: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let methods = ["static", "cv"];
    let runs: Vec<(&str, Run)> = RUNS
        .iter()
        .map(|r| {
            (
                *r,
                Run::load(&std::fs::read_to_string(format!("{data}/{r}.csv")).expect("run csv")),
            )
        })
        .collect();
    let mut totals: BTreeMap<&str, Tally> = BTreeMap::new();
    let mut paired: BTreeMap<(&str, usize), BTreeMap<&str, bool>> = BTreeMap::new();
    for exp in ["Exp_1", "Exp_2", "Exp_3"] {
        let of_exp: Vec<&Run> = runs
            .iter()
            .filter(|(n, _)| n.starts_with(exp))
            .map(|(_, r)| r)
            .collect();
        let (map, corners) = room(&free_space(&of_exp));
        println!(
            "{exp}: room {:.1} x {:.1} m, {} free cells; crossing points {:?}",
            map.dims()[0] as f64 * CELL_M,
            map.dims()[1] as f64 * CELL_M,
            (0..map.dims()[0])
                .flat_map(|x| (0..map.dims()[1]).map(move |y| (x, y)))
                .filter(|(x, y)| !map.is_occupied_cell([*x, *y, 0]))
                .count(),
            corners
                .iter()
                .map(|c| ((c.x * 10.0).round() / 10.0, (c.y * 10.0).round() / 10.0))
                .collect::<Vec<_>>()
        );
        for (name, run) in runs.iter().filter(|(n, _)| n.starts_with(exp)) {
            let candidates: Vec<f64> = (10..)
                .map(|k| f64::from(k) * FRAME_DT_S)
                .take_while(|t| *t < run.end_s - MAX_EPISODE_S)
                .filter(|t| run.present(*t).len() >= 4)
                .collect();
            let stride = (candidates.len() / per_run).max(1);
            let jobs: Vec<(usize, f64, &str, DVec3, DVec3)> = candidates
                .iter()
                .step_by(stride)
                .take(per_run)
                .enumerate()
                .flat_map(|(i, &t0)| {
                    let (a, b) = if i % 2 == 0 {
                        (corners[0], corners[1])
                    } else {
                        (corners[2], corners[3])
                    };
                    let (s, g) = if (i / 2) % 2 == 0 { (a, b) } else { (b, a) };
                    methods.iter().map(move |m| (i, t0, *m, s, g))
                })
                .collect();
            let workers = std::thread::available_parallelism().map_or(1, usize::from);
            let mut results: Vec<(usize, (bool, bool, f64, f64))> = std::thread::scope(|sc| {
                let handles: Vec<_> = (0..workers)
                    .map(|w| {
                        let (jobs, run, map) = (&jobs, run, &map);
                        sc.spawn(move || {
                            jobs.iter()
                                .enumerate()
                                .skip(w)
                                .step_by(workers)
                                .map(|(j, &(_, t0, m, s, g))| {
                                    (j, episode(run, map, m == "static", t0, s, g))
                                })
                                .collect::<Vec<_>>()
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
            for (j, (hit, reached, time, clear)) in results {
                let (i, _, m, _, _) = jobs[j];
                paired.entry((name, i)).or_default().insert(m, hit);
                for tally in [per.entry(m).or_default(), totals.entry(m).or_default()] {
                    tally.episodes += 1;
                    tally.collided += usize::from(hit);
                    tally.reached += usize::from(reached);
                    tally.time_s += time;
                    tally.min_clearance_m += clear.min(5.0);
                }
            }
            print_table(name, &per, &methods);
        }
    }
    print_table("all runs", &totals, &methods);
    let (mut only_cv, mut only_static) = (0, 0);
    for r in paired.values() {
        match (r.get("cv"), r.get("static")) {
            (Some(true), Some(false)) => only_cv += 1,
            (Some(false), Some(true)) => only_static += 1,
            _ => {}
        }
    }
    println!(
        "== paired (same crossings): only cv collided {only_cv}, only static collided {only_static}, exact McNemar p = {:.4}",
        mcnemar_p(only_cv, only_static)
    );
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
