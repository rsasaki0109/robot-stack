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
//!   - `cv`: constant velocity, uncertainty growing with lookahead.
//!
//! ```bash
//! python3 scripts/thor_tracks.py data/thor
//! cargo run --release --example thor_crossing --features navigation -- data/thor [starts_per_run] [--react]
//! ```

use std::collections::BTreeMap;

use glam::DVec3;

#[path = "support/thor.rs"]
mod thor;

use thor::{crossings, episode, episode_reactive, free_space, room, Reaction, Run, CELL_M, RUNS};

#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    episodes: usize,
    collided: usize,
    reached: usize,
    time_s: f64,
    min_clearance_m: f64,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = args.get(1).map_or("data/thor", String::as_str);
    let per_run: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let react = args.iter().any(|a| a == "--react").then(Reaction::default);
    if let Some(r) = react {
        println!("people react to the robot: {r:?}");
    }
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
            let jobs: Vec<(usize, f64, &str, DVec3, DVec3)> = crossings(run, &corners, per_run)
                .into_iter()
                .flat_map(|(i, t0, s, g)| methods.iter().map(move |m| (i, t0, *m, s, g)))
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
                                    (
                                        j,
                                        match react {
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
