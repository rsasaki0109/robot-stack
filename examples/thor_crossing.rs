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
//!   against what the people really did. The people do not react to it,
//!   unless `--react` is given: then each person is pushed aside by a
//!   social force from the robot and drawn back onto their recording
//!   (`support/thor.rs`, `Reaction`), and the forecast sees where they
//!   really went.
//! - **World models, same planner:**
//!   - `static`: people where they are now, standing still, as a costmap's
//!     obstacle layer has them;
//!   - `cv`: constant velocity, uncertainty growing with lookahead;
//!   - `goal` (with `--goal`): goal-directed and map-aware
//!     (`support/thor.rs`, `GoalForecaster`): goals are where people
//!     stood still in the experiment's other runs; each person heads for
//!     each goal along the shortest way through the walked space, weighted
//!     by how well their last 3.2 s fit it, with a constant-velocity mode
//!     to hedge;
//!   - `floor` (with `--floor`): along the floor plan
//!     (`robot_navigation::FloorPlanForecaster`): each walking person
//!     keeps walking at their speed along shortest ways through the space
//!     walked in the experiment's other runs, up to three ways that start
//!     out the way they head; someone standing stays.
//!
//! - `nav2` (with `--nav2`): not a world model but a Nav2-style navigator
//!   (`support/thor.rs`, `episode_nav2`): costmap of people as seen now,
//!   A* global path, DWA local planner, differential drive;
//!   `NAV2_INFLATION`, `NAV2_CLEARANCE`, `NAV2_SPEED` tune it.
//! - `tracked` (with `--tracked`, `--features navigation,perception`): the
//!   `cv` planner on what the robot's own simulated laser sees, through a
//!   detector and `robot-perception`'s tracker (`support/sense.rs`;
//!   `SENSE_LEGS`, `SENSE_BEAMS`, `SENSE_RANGE_M`, `SENSE_NOISE_M` set the
//!   laser, `SENSE_STATS` prints how well it detected).
//! - `anticipate` (with `--anticipate`): the `cv` forecast with each
//!   person stepping aside for the robot as `Reaction` has them
//!   (`support/thor.rs`, `step_aside`), against the robot's last plan, or
//!   with `THOR_ANTICIPATE=line` against the straight line to the goal.
//! - **Planner:** with no plan under the risk threshold, the least risky
//!   one (`SpaceTimeAstar::fallback_risk_weight_s`, 50); `THOR_LEAST_RISK=0`
//!   turns that off and the robot stands where it is.
//! - **Slowing down near people:** `THOR_SLOW_S` > 0 caps the planner's
//!   speed at the clearance to the nearest person seen, covered in that
//!   many seconds, and at least `THOR_SLOW_MIN` (0.3 m/s), only with
//!   `THOR_SLOW_CROWD` people or more within 3 m (0: always); `THOR_SPEED`
//!   sets the top speed (1 m/s).
//! - **Real Nav2:** `--export FILE` writes the crossings (walls, start,
//!   goal, people every 0.1 s, and the second before) as JSON for `scripts/nav2_thor.py`;
//!   `--outcomes FILE` writes one JSON line per crossing and method to
//!   pair with it.
//!
//! ```bash
//! python3 scripts/thor_tracks.py data/thor
//! cargo run --release --example thor_crossing --features navigation -- data/thor [starts_per_run] [--react] [--goal] [--floor] [--nav2] [--tracked] [--anticipate]
//! ```

use std::collections::BTreeMap;

use glam::DVec3;

#[path = "support/nav2.rs"]
mod nav2;
#[cfg(feature = "perception")]
#[path = "support/sense.rs"]
mod sense;
#[path = "support/thor.rs"]
mod thor;

use thor::{
    crossings, episode, episode_anticipating, episode_nav2, episode_reactive, episode_with,
    floor_forecaster, free_space, room, GoalForecaster, Reaction, Run, CELL_M, RUNS,
};

#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    episodes: usize,
    collided: usize,
    reached: usize,
    time_s: f64,
    min_clearance_m: f64,
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = args.get(1).map_or("data/thor", String::as_str);
    let per_run: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let react = args.iter().any(|a| a == "--react").then(Reaction::default);
    if let Some(r) = react {
        println!("people react to the robot: {r:?}");
    }
    let with_goal = args.iter().any(|a| a == "--goal");
    let with_floor = args.iter().any(|a| a == "--floor");
    let mut methods: Vec<&str> = vec!["static", "cv"];
    if with_goal {
        methods.push("goal");
    }
    if with_floor {
        methods.push("floor");
    }
    let with_nav2 = args.iter().any(|a| a == "--nav2");
    let with_tracked = args.iter().any(|a| a == "--tracked");
    if args.iter().any(|a| a == "--anticipate") {
        methods.push("anticipate");
    }
    if with_nav2 {
        methods.push("nav2");
    }
    if with_tracked {
        methods.push("tracked");
    }
    let methods = methods.as_slice();
    let forecast_error = args.iter().any(|a| a == "--forecast-error");
    let runs: Vec<(&str, Run)> = RUNS
        .iter()
        .map(|r| {
            (
                *r,
                Run::load(&std::fs::read_to_string(format!("{data}/{r}.csv")).expect("run csv")),
            )
        })
        .collect();
    if forecast_error {
        forecast_errors(&runs);
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--export") {
        export(
            &runs,
            per_run,
            args.get(i + 1)
                .map_or("thor_crossings.json", String::as_str),
        );
        return;
    }
    let mut totals: BTreeMap<&str, Tally> = BTreeMap::new();
    let mut paired: BTreeMap<(&str, usize), BTreeMap<&str, bool>> = BTreeMap::new();
    let outcomes_path = args
        .iter()
        .position(|a| a == "--outcomes")
        .and_then(|i| args.get(i + 1));
    let mut outcomes = String::new();
    for exp in ["Exp_1", "Exp_2", "Exp_3"] {
        let of_exp: Vec<&Run> = runs
            .iter()
            .filter(|(n, _)| n.starts_with(exp))
            .map(|(_, r)| r)
            .collect();
        let free = free_space(&of_exp);
        let (map, corners) = room(&free);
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
            // Goals from the experiment's other runs, not this one.
            let others: Vec<&Run> = runs
                .iter()
                .filter(|(n, _)| n.starts_with(exp) && n != name)
                .map(|(_, r)| r)
                .collect();
            let goals = GoalForecaster::learn(&others, &free, 5);
            let floor = floor_forecaster(&free_space(&others));
            if with_goal {
                println!(
                    "  {name}: {} goals from the other runs: {:?}",
                    goals.goals.len(),
                    goals
                        .goals
                        .iter()
                        .map(|g| ((g.x * 10.0).round() / 10.0, (g.y * 10.0).round() / 10.0))
                        .collect::<Vec<_>>()
                );
            }
            let jobs: Vec<(usize, f64, &str, DVec3, DVec3)> = crossings(run, &corners, per_run)
                .into_iter()
                .flat_map(|(i, t0, s, g)| methods.iter().map(move |m| (i, t0, *m, s, g)))
                .collect();
            let workers = std::thread::available_parallelism().map_or(1, usize::from);
            let mut results: Vec<(usize, (bool, bool, f64, f64))> = std::thread::scope(|sc| {
                let handles: Vec<_> = (0..workers)
                    .map(|w| {
                        let (jobs, run, map, goals, floor, free) =
                            (&jobs, run, &map, &goals, &floor, &free);
                        sc.spawn(move || {
                            jobs.iter()
                                .enumerate()
                                .skip(w)
                                .step_by(workers)
                                .map(|(j, &(_, t0, m, s, g))| {
                                    (
                                        j,
                                        match react {
                                            _ if m == "tracked" => {
                                                episode_tracked(run, map, free, react, t0, s, g)
                                            }
                                            _ if m == "anticipate" => {
                                                episode_anticipating(run, map, react, t0, s, g)
                                            }
                                            _ if m == "nav2" => {
                                                episode_nav2(run, free, react, t0, s, g)
                                            }
                                            _ if m == "floor" => episode_with(
                                                run,
                                                map,
                                                floor,
                                                false,
                                                react,
                                                None,
                                                t0,
                                                s,
                                                g,
                                                &mut Vec::new(),
                                            ),
                                            _ if m == "goal" => episode_with(
                                                run,
                                                map,
                                                goals,
                                                false,
                                                react,
                                                None,
                                                t0,
                                                s,
                                                g,
                                                &mut Vec::new(),
                                            ),
                                            Some(r) => episode_reactive(
                                                run,
                                                map,
                                                m == "static",
                                                r,
                                                t0,
                                                s,
                                                g,
                                            ),
                                            None => episode(run, map, m == "static", t0, s, g),
                                        },
                                    )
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
                outcomes.push_str(&format!(
                    "{{\"run\":\"{name}\",\"index\":{i},\"method\":\"{m}\",\"collided\":{hit},\"reached\":{reached},\"time_s\":{time:.2},\"min_clear_m\":{clear:.3}}}\n"
                ));
                for tally in [per.entry(m).or_default(), totals.entry(m).or_default()] {
                    tally.episodes += 1;
                    tally.collided += usize::from(hit);
                    tally.reached += usize::from(reached);
                    tally.time_s += time;
                    tally.min_clearance_m += clear.min(5.0);
                }
            }
            print_table(name, &per, methods);
        }
    }
    print_table("all runs", &totals, methods);
    if let Some(path) = outcomes_path {
        std::fs::write(path, &outcomes).expect("write outcomes");
    }
    let mut pairs: Vec<(&str, &str)> = vec![("cv", "static")];
    if with_goal {
        pairs.extend([("goal", "static"), ("goal", "cv")]);
    }
    if with_floor {
        pairs.extend([("floor", "static"), ("floor", "cv")]);
    }
    if with_nav2 {
        pairs.extend([("nav2", "static"), ("cv", "nav2")]);
    }
    if with_tracked {
        pairs.extend([("tracked", "static"), ("tracked", "cv")]);
        if with_nav2 {
            pairs.push(("tracked", "nav2"));
        }
    }
    if methods.contains(&"anticipate") {
        pairs.push(("anticipate", "cv"));
    }
    for (a, b) in &pairs {
        let (mut only_a, mut only_b) = (0, 0);
        for r in paired.values() {
            match (r.get(a), r.get(b)) {
                (Some(true), Some(false)) => only_a += 1,
                (Some(false), Some(true)) => only_b += 1,
                _ => {}
            }
        }
        println!(
            "== paired (same crossings): only {a} collided {only_a}, only {b} collided {only_b}, exact McNemar p = {:.4}",
            mcnemar_p(only_a, only_b)
        );
    }
}

/// The crossings for another navigator (`scripts/nav2_thor.py`), as JSON:
/// per experiment the walls (0.4 m cells), and per crossing its run, index,
/// start time, start, goal and everyone's position every 0.1 s for
/// `MAX_EPISODE_S` (people absent are left out of that frame).
fn export(runs: &[(&str, Run)], per_run: usize, path: &str) {
    use std::fmt::Write;
    let mut out = String::from("{\"cell_m\": 0.4, \"experiments\": {");
    let mut crossings_json = Vec::new();
    for (e, exp) in ["Exp_1", "Exp_2", "Exp_3"].iter().enumerate() {
        let of_exp: Vec<&Run> = runs
            .iter()
            .filter(|(n, _)| n.starts_with(exp))
            .map(|(_, r)| r)
            .collect();
        let free = free_space(&of_exp);
        let (map, corners) = room(&free);
        let d = map.dims();
        let o = map.origin_m();
        let occ: Vec<String> = (0..d[1])
            .flat_map(|y| (0..d[0]).map(move |x| (x, y)))
            .map(|(x, y)| u8::from(map.is_occupied_cell([x, y, 0])).to_string())
            .collect();
        if e > 0 {
            out.push(',');
        }
        write!(
            out,
            "\"{exp}\": {{\"origin\": [{}, {}], \"nx\": {}, \"ny\": {}, \"occupied\": [{}]}}",
            o.x,
            o.y,
            d[0],
            d[1],
            occ.join(",")
        )
        .expect("write");
        for (name, run) in runs.iter().filter(|(n, _)| n.starts_with(exp)) {
            for (i, t0, s, g) in crossings(run, &corners, per_run) {
                let frame = |t: f64| {
                    let ps: Vec<String> = run
                        .present(t)
                        .iter()
                        .map(|p| format!("[{:.3},{:.3}]", p.x, p.y))
                        .collect();
                    format!("[{}]", ps.join(","))
                };
                let frames: Vec<String> = (0..=(thor::MAX_EPISODE_S * 10.0) as usize)
                    .map(|k| frame(t0 + 0.1 * k as f64))
                    .collect();
                // The second before the start, for a robot that watches the
                // people before it sets off (as `--tracked` does).
                let before: Vec<String> = (1..=10)
                    .rev()
                    .map(|k| frame(t0 - 0.1 * f64::from(k)))
                    .collect();
                crossings_json.push(format!(
                    "{{\"exp\": \"{exp}\", \"run\": \"{name}\", \"index\": {i}, \"t0\": {t0}, \"start\": [{}, {}], \"goal\": [{}, {}], \"people\": [{}], \"before\": [{}]}}",
                    s.x,
                    s.y,
                    g.x,
                    g.y,
                    frames.join(","),
                    before.join(",")
                ));
            }
        }
    }
    out.push_str("}, \"crossings\": [");
    out.push_str(&crossings_json.join(",\n"));
    out.push_str("]}\n");
    std::fs::write(path, out).expect("write export");
    println!("wrote {path}: {} crossings", crossings_json.len());
}

/// How far the forecasts are from where people really were, 1, 2 and 3 s
/// ahead: every person walking (over 0.3 m/s) every 2 s of every run;
/// goals learned from the experiment's other runs. Most likely mode, and
/// the best of the modes.
fn forecast_errors(runs: &[(&str, Run)]) {
    use robot_stack::foresight::{ConstantVelocityForecaster, Forecaster};
    let cv = ConstantVelocityForecaster {
        dt_s: 0.2,
        sigma0_m: 0.05,
        sigma_growth_mps: 0.15,
    };
    // [model][horizon] -> (sum ml, sum best, n)
    let mut err = [[(0.0f64, 0.0f64, 0usize); 3]; 3];
    for exp in ["Exp_1", "Exp_2", "Exp_3"] {
        let of_exp: Vec<&Run> = runs
            .iter()
            .filter(|(n, _)| n.starts_with(exp))
            .map(|(_, r)| r)
            .collect();
        let free = free_space(&of_exp);
        for (name, run) in runs.iter().filter(|(n, _)| n.starts_with(exp)) {
            let others: Vec<&Run> = runs
                .iter()
                .filter(|(n, _)| n.starts_with(exp) && n != name)
                .map(|(_, r)| r)
                .collect();
            let goal = GoalForecaster::learn(&others, &free, 5);
            let floor = floor_forecaster(&free_space(&others));
            let mut t = 10.0;
            while t < run.end_s - 4.0 {
                let tracks = run.tracks(t, false);
                for (m, f) in [&cv as &dyn Forecaster, &goal, &floor].iter().enumerate() {
                    let fs = f.forecast(&tracks, t, 3.0).expect("forecast");
                    for (a, tr) in fs.agents.iter().zip(&tracks) {
                        let h = &tr.history;
                        let speed = h[0].position_m.distance(h[h.len() - 1].position_m)
                            / (h[h.len() - 1].t_s - h[0].t_s).max(1e-6);
                        if speed < 0.3 {
                            continue;
                        }
                        let Some(person) = run.people.get(&(tr.agent_id as i64)) else {
                            continue;
                        };
                        for (k, dt) in [1.0, 2.0, 3.0].iter().enumerate() {
                            let Some(truth) = Run::position(person, t + dt) else {
                                continue;
                            };
                            let at = |mode: &robot_stack::foresight::TrajectoryMode| {
                                mode.states
                                    .iter()
                                    .min_by(|x, y| {
                                        (x.t_s - t - dt).abs().total_cmp(&(y.t_s - t - dt).abs())
                                    })
                                    .map_or(f64::INFINITY, |st| {
                                        st.position_m.truncate().distance(truth.truncate())
                                    })
                            };
                            let ml = a
                                .modes
                                .iter()
                                .max_by(|x, y| x.probability.total_cmp(&y.probability))
                                .map_or(f64::INFINITY, at);
                            let best = a.modes.iter().map(at).fold(f64::INFINITY, f64::min);
                            let e = &mut err[m][k];
                            e.0 += ml;
                            e.1 += best;
                            e.2 += 1;
                        }
                    }
                }
                t += 2.0;
            }
        }
    }
    println!("forecast error of walking people (m): most likely mode / best of modes");
    for (m, name) in ["cv", "goal", "floor"].iter().enumerate() {
        let cells: Vec<String> = err[m]
            .iter()
            .zip([1, 2, 3])
            .map(|(e, h)| {
                let n = e.2.max(1) as f64;
                format!("{h} s: {:.2} / {:.2} (n {})", e.0 / n, e.1 / n, e.2)
            })
            .collect();
        println!("  {name:5} {}", cells.join(", "));
    }
}

/// The forecast planner on what the robot's own laser tracks
/// (`support/sense.rs`).
#[cfg(feature = "perception")]
fn episode_tracked(
    run: &Run,
    map: &std::sync::Arc<robot_stack::navigation::VoxelGrid>,
    free: &std::collections::HashSet<(i64, i64)>,
    react: Option<Reaction>,
    t0: f64,
    start: DVec3,
    goal: DVec3,
) -> (bool, bool, f64, f64) {
    sense::episode_sensed(run, map, free, react, t0, start, goal, &mut Vec::new())
}

#[cfg(not(feature = "perception"))]
fn episode_tracked(
    _: &Run,
    _: &std::sync::Arc<robot_stack::navigation::VoxelGrid>,
    _: &std::collections::HashSet<(i64, i64)>,
    _: Option<Reaction>,
    _: f64,
    _: DVec3,
    _: DVec3,
) -> (bool, bool, f64, f64) {
    panic!("--tracked needs --features navigation,perception");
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
