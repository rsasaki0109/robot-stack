//! The THÖR benchmark's crossings as a GIF: one real crossing, the same
//! planner, two world models side by side.
//!
//! - **Data:** THÖR (Rudenko et al., RA-L 2020; CC BY 4.0): people walking
//!   between goals in a lab, tracked by motion capture, as in
//!   `examples/thor_crossing.rs` (same room, same crossings, same planner).
//! - **Left:** people as a costmap's obstacle layer has them: where they
//!   are now, standing still (`static`). **Right:** people where a
//!   constant-velocity forecast puts them over the next seconds (`cv`),
//!   drawn as lines ahead of each person.
//! - The robot (orange) replans every 0.4 s; its plan is the faint line
//!   ahead of it. A red ring is a moment closer than 0.5 m to a person.
//!   The recorded people do not react to the robot.
//!
//! ```bash
//! python3 scripts/thor_tracks.py data/thor
//! # list crossings where only the costmap collided:
//! cargo run --release --example thor_replay --features navigation -- data/thor
//! # draw one:
//! cargo run --release --example thor_replay --features navigation -- \
//!     data/thor thor.gif Exp_1_run_3 7
//! # the Nav2-style navigator (costmap, A*, DWA) on the left instead:
//! cargo run --release --example thor_replay --features navigation -- data/thor --nav2
//! # real Nav2 runs traced by scripts/nav2_thor.py (NAV2_TRACE_DIR), one
//! # panel each, then the forecast:
//! cargo run --release --example thor_replay --features navigation -- \
//!     data/thor nav2.gif Exp_3_run_3 3 --real dwb=trace_dwb/Exp_3_run_3_3.json \
//!     --real mppi=trace_mppi/Exp_3_run_3_3.json
//! # --tracked: the forecast on what the robot's own laser tracks
//! # (support/sense.rs; SENSE_* set the laser) instead of the recorded tracks:
//! cargo run --release --example thor_replay --features navigation,perception -- \
//!     data/thor nav2.gif Exp_3_run_3 3 --real dwb=... --tracked
//! ```

#[path = "support/nav2.rs"]
mod nav2;
#[cfg(feature = "perception")]
#[path = "support/sense.rs"]
mod sense;
#[path = "support/thor.rs"]
mod thor;

use std::collections::HashSet;
use std::sync::Arc;

use glam::{DVec2, DVec3};
use robot_stack::navigation::VoxelGrid;
use thor::{crossings, episode, free_space, room, Run, Step, CELL_M, RUNS};

/// Width of one panel; the GIF is as wide as its panels.
const PANEL_W: usize = 320;
const H: usize = 360;
const TOP: i64 = 62;
const FOOT: i64 = 34;
/// Frame step and GIF frame delay: real time.
const FRAME_DT_S: f64 = 0.2;
const DELAY_CS: u16 = 20;
const PER_RUN: usize = 16;
const COLLIDE_M: f64 = 0.5;

const BG: [f32; 3] = [0.07, 0.08, 0.1];
const FLOOR: [f32; 3] = [0.86, 0.85, 0.82];
const WALL: [f32; 3] = [0.3, 0.31, 0.34];
const PERSON: [f32; 3] = [0.22, 0.42, 0.75];
const TRAIL: [f32; 3] = [0.55, 0.65, 0.85];
const ROBOT: [f32; 3] = [1.0, 0.55, 0.1];
const GOAL: [f32; 3] = [0.15, 0.65, 0.3];
const RED: [f32; 3] = [0.9, 0.12, 0.1];
const WHITE: [f32; 3] = [1.0, 1.0, 1.0];
const LASER: [f32; 3] = [0.95, 0.8, 0.1];
#[cfg(feature = "perception")]
const WALL_HIT: [f32; 3] = [0.55, 0.5, 0.45];

/// One model's crossing: the trace, and how it went.
struct Replay {
    /// "static", "cv", "nav2", or "real-<controller>" for real Nav2.
    kind: String,
    trace: Vec<Step>,
    reached: bool,
    time_s: f64,
}

impl Replay {
    /// Where the robot is at `t`: on the plan of the last replanning step.
    fn robot(&self, t: f64) -> DVec3 {
        let Some(step) = self.trace.iter().rev().find(|s| s.t_s <= t + 1e-9) else {
            return self.trace.first().map_or(DVec3::ZERO, |s| s.at);
        };
        let tt = t.min(step.t_s + thor::FRAME_DT_S);
        let plan = &step.plan;
        if plan.len() < 2 {
            return step.at;
        }
        let k = plan.partition_point(|p| p.0 <= tt).clamp(1, plan.len() - 1);
        let (a, b) = (plan[k - 1], plan[k]);
        let u = ((tt - a.0) / (b.0 - a.0).max(1e-9)).clamp(0.0, 1.0);
        a.1.lerp(b.1, u)
    }

    fn end_s(&self, t0: f64) -> f64 {
        t0 + self.time_s
    }

    /// A real Nav2 run traced by `scripts/nav2_thor.py`: where the robot
    /// was every 0.1 s and Nav2's global path then; the people drawn as
    /// they are now, as its costmap has them.
    fn real(controller: &str, path: &str, run: &Run, t0: f64) -> Self {
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("trace file"))
                .expect("trace json");
        let pts: Vec<(f64, DVec3, Vec<DVec3>)> = v["trace"]
            .as_array()
            .expect("trace")
            .iter()
            .map(|s| {
                let f = |k: &str| s[k].as_f64().expect("number");
                let plan = s["plan"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .map(|p| {
                                DVec3::new(
                                    p[0].as_f64().unwrap_or(0.0),
                                    p[1].as_f64().unwrap_or(0.0),
                                    0.0,
                                )
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                (t0 + f("t"), DVec3::new(f("x"), f("y"), 0.0), plan)
            })
            .collect();
        let trace = pts
            .iter()
            .enumerate()
            .map(|(k, (t, at, path))| {
                let (t1, next) = pts.get(k + 1).map_or((*t + 0.1, *at), |p| (p.0, p.1));
                let mut plan = vec![(*t, *at), (t1, next)];
                let (mut d, mut last) = (0.0, next);
                for p in path {
                    d += last.distance(*p);
                    last = *p;
                    plan.push((t1 + d, *p));
                }
                Step {
                    t_s: *t,
                    at: *at,
                    plan,
                    forecast: thor::still_people(&run.present(*t), *t),
                }
            })
            .collect();
        let reached = v["reached"].as_bool().unwrap_or(false);
        let time_s = v["time_s"].as_f64().unwrap_or(0.0);
        println!(
            "real nav2 {controller}: collided {}, reached {reached} in {time_s:.1} s, min clearance {:.2} m",
            v["collided"], v["min_clear_m"].as_f64().unwrap_or(0.0)
        );
        Self {
            kind: format!("real-{controller}"),
            trace,
            reached,
            time_s,
        }
    }
}

fn main() {
    let all: Vec<String> = std::env::args().collect();
    // --nav2: the Nav2-style navigator on the left instead of `static`.
    let nav2 = all.iter().any(|a| a == "--nav2");
    // --tracked: the forecast on the robot's own laser and tracker.
    let tracked = all.iter().any(|a| a == "--tracked");
    // --real CONTROLLER=TRACE.json, repeated: real Nav2 runs, one panel each.
    let real: Vec<(String, String)> = all
        .windows(2)
        .filter(|w| w[0] == "--real")
        .filter_map(|w| {
            w[1].split_once('=')
                .map(|(a, b)| (a.to_string(), b.to_string()))
        })
        .collect();
    let mut args: Vec<String> = Vec::new();
    let mut it = all.into_iter();
    while let Some(a) = it.next() {
        if a == "--real" {
            it.next();
        } else if a != "--nav2" && a != "--tracked" {
            args.push(a);
        }
    }
    let data = args.get(1).map_or("data/thor", String::as_str);
    let runs: Vec<(&str, Run)> = RUNS
        .iter()
        .map(|r| {
            (
                *r,
                Run::load(&std::fs::read_to_string(format!("{data}/{r}.csv")).expect("run csv")),
            )
        })
        .collect();
    let setting = |exp: &str| {
        let of_exp: Vec<&Run> = runs
            .iter()
            .filter(|(n, _)| n.starts_with(exp))
            .map(|(_, r)| r)
            .collect();
        let free = free_space(&of_exp);
        let (map, corners) = room(&free);
        (map, corners, free)
    };
    let Some(out) = args.get(2) else {
        // List the crossings where only the costmap model collided.
        for exp in ["Exp_1", "Exp_2", "Exp_3"] {
            let (map, corners, free) = setting(exp);
            for (name, run) in runs.iter().filter(|(n, _)| n.starts_with(exp)) {
                let jobs = crossings(run, &corners, PER_RUN);
                let results: Vec<String> = std::thread::scope(|sc| {
                    let handles: Vec<_> = jobs
                        .iter()
                        .map(|&(i, t0, s, g)| {
                            let (map, free) = (&map, &free);
                            sc.spawn(move || {
                                let st = if nav2 {
                                    thor::episode_nav2(run, free, None, t0, s, g)
                                } else {
                                    episode(run, map, true, t0, s, g)
                                };
                                let cv = episode(run, map, false, t0, s, g);
                                (st.0 && !cv.0 && cv.1).then(|| {
                                    format!(
                                        "{name} {i}: {} hit (min clear {:.2} m), cv clear {:.2} m in {:.1} s",
                                        if nav2 { "nav2" } else { "static" },
                                        st.3, cv.3, cv.2
                                    )
                                })
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .filter_map(|h| h.join().expect("worker"))
                        .collect()
                });
                for r in results {
                    println!("{r}");
                }
            }
        }
        return;
    };
    let name = args.get(3).map_or("Exp_1_run_3", String::as_str);
    let index: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(7);
    let run = &runs.iter().find(|(n, _)| *n == name).expect("run name").1;
    let exp = &name[..5];
    let (map, corners, free) = setting(exp);
    let (_, t0, start, goal) = crossings(run, &corners, PER_RUN)
        .into_iter()
        .find(|c| c.0 == index)
        .expect("crossing index");
    let replay = |kind: &str| {
        let mut trace = Vec::new();
        let (collided, reached, time_s, clear) = if kind == "nav2" {
            thor::episode_nav2_traced(run, &free, None, t0, start, goal, &mut trace)
        } else if kind == "tracked" {
            #[cfg(feature = "perception")]
            {
                sense::episode_sensed(run, &map, &free, None, t0, start, goal, &mut trace)
            }
            #[cfg(not(feature = "perception"))]
            panic!("--tracked needs --features navigation,perception")
        } else {
            thor::episode_traced(
                run,
                &map,
                kind == "static",
                None,
                t0,
                start,
                goal,
                &mut trace,
            )
        };
        println!(
            "{kind}: collided {collided}, reached {reached} in {time_s:.1} s, min clearance {clear:.2} m"
        );
        Replay {
            kind: kind.to_string(),
            trace,
            reached,
            time_s,
        }
    };
    let mut models: Vec<Replay> = if real.is_empty() {
        vec![replay(if nav2 { "nav2" } else { "static" })]
    } else {
        real.iter()
            .map(|(c, p)| Replay::real(c, p, run, t0))
            .collect()
    };
    models.push(replay(if tracked { "tracked" } else { "cv" }));
    let end = models.iter().map(|m| m.end_s(t0)).fold(t0, f64::max) + 2.0;
    let frames: Vec<Vec<u8>> = (0..)
        .map(|k| t0 + FRAME_DT_S * f64::from(k))
        .take_while(|t| *t <= end)
        .map(|t| frame(run, &map, &free, &models, name, t0, start, goal, t))
        .collect();
    write_gif(out, &frames);
    println!("wrote {out}: {} frames", frames.len());
}

/// Where the room's free space is, and the pixels it is drawn in.
struct View {
    origin: DVec2,
    scale: f64,
    x0: f64,
    y0: f64,
}

impl View {
    fn new(map: &VoxelGrid, panel: usize) -> Self {
        let d = map.dims();
        let (w, h) = (d[0] as f64 * CELL_M, d[1] as f64 * CELL_M);
        let (pw, ph) = (PANEL_W as f64 - 12.0, (H as i64 - TOP - FOOT) as f64 - 8.0);
        let scale = (pw / w).min(ph / h);
        Self {
            origin: map.origin_m().truncate(),
            scale,
            x0: (panel * PANEL_W) as f64 + (PANEL_W as f64 - w * scale) / 2.0,
            y0: TOP as f64 + 4.0 + (ph - h * scale) / 2.0 + h * scale,
        }
    }

    fn px(&self, p: DVec3) -> (f64, f64) {
        let q = p.truncate() - self.origin;
        (self.x0 + q.x * self.scale, self.y0 - q.y * self.scale)
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn frame(
    run: &Run,
    map: &Arc<VoxelGrid>,
    free: &HashSet<(i64, i64)>,
    models: &[Replay],
    name: &str,
    t0: f64,
    start: DVec3,
    goal: DVec3,
    t: f64,
) -> Vec<u8> {
    let mut cv = Canvas::new(models.len() * PANEL_W);
    let people = run.present(t);
    for (panel, model) in models.iter().enumerate() {
        let v = View::new(map, panel);
        let px0 = (panel * PANEL_W) as i64;
        cv.clip = Some((px0 + 1, px0 + PANEL_W as i64 - 1));
        let d = map.dims();
        // Room.
        for ix in 0..d[0] {
            for iy in 0..d[1] {
                let c = map.origin_m() + DVec3::new(ix as f64, iy as f64 + 1.0, 0.0) * CELL_M;
                let (x, y) = v.px(c);
                let s = CELL_M * v.scale;
                let colour = if map.is_occupied_cell([ix, iy, 0]) {
                    WALL
                } else {
                    FLOOR
                };
                cv.rect(x, y, x + s, y + s, colour);
            }
        }
        // People: trails over the last 2 s, then what the model plans on.
        for track in run.people.values() {
            let mut last: Option<(f64, f64)> = None;
            for k in 0..=10 {
                let tt = t - 2.0 + 0.2 * f64::from(k);
                let p = Run::position(track, tt).map(|p| v.px(p));
                if let (Some(a), Some(b)) = (last, p) {
                    cv.line(a, b, 1.5, TRAIL, 0.3 + 0.06 * f64::from(k) as f32);
                }
                last = p;
            }
        }
        let step = model.trace.iter().rev().find(|s| s.t_s <= t + 1e-9);
        let finished = t >= model.end_s(t0);
        if let Some(step) = step.filter(|_| !finished) {
            for a in &step.forecast.agents {
                let Some(mode) = a.modes.first() else {
                    continue;
                };
                let pts: Vec<(f64, f64)> = mode
                    .states
                    .iter()
                    .filter(|s| s.t_s <= step.t_s + 3.0)
                    .map(|s| v.px(s.position_m))
                    .collect();
                if model.kind != "cv" && model.kind != "tracked" {
                    // Standing still: the space it keeps clear, as now.
                    if let Some(p) = pts.first() {
                        cv.ring(
                            *p,
                            (thor::PED_RADIUS_M + thor::ROBOT_RADIUS_M) * v.scale,
                            1.2,
                            RED,
                            0.55,
                        );
                    }
                } else {
                    for w in pts.windows(2) {
                        cv.line(w[0], w[1], 2.0, RED, 0.6);
                    }
                    if let Some(p) = pts.last() {
                        cv.disc(*p, 2.5, RED, 0.6);
                    }
                }
            }
        }
        for p in &people {
            cv.disc(v.px(*p), thor::PED_RADIUS_M * v.scale, PERSON, 1.0);
        }
        // The robot's laser: where its beams hit, people's in yellow.
        if model.kind == "tracked" && !finished {
            #[cfg(feature = "perception")]
            {
                let laser = sense::Laser::from_env();
                let o = model.robot(t);
                let vel = sense::velocities(&people, &run.present(t - 0.1), 0.1);
                for (h, fg) in sense::hits(&laser, &sense::Walls(free), o, &people, &vel, t) {
                    if fg {
                        cv.disc(v.px(h), 1.6, LASER, 1.0);
                    } else {
                        cv.disc(v.px(h), 1.0, WALL_HIT, 0.8);
                    }
                }
            }
            #[cfg(not(feature = "perception"))]
            let _ = free;
        }
        // Start and goal.
        let (sx, sy) = v.px(start);
        cv.rect(sx - 4.0, sy - 4.0, sx + 4.0, sy + 4.0, ROBOT);
        cv.ring(v.px(goal), 0.4 * v.scale, 2.5, GOAL, 1.0);
        // The robot: where it went, its plan, itself.
        let mut last: Option<(f64, f64)> = None;
        let mut tt = t0;
        while tt <= t {
            let p = v.px(model.robot(tt));
            if let Some(a) = last {
                cv.line(a, p, 2.0, ROBOT, 0.8);
            }
            last = Some(p);
            tt += 0.1;
        }
        if let Some(step) = step.filter(|_| !finished) {
            let ahead: Vec<(f64, f64)> = step
                .plan
                .iter()
                .filter(|p| p.0 >= t)
                .map(|p| v.px(p.1))
                .collect();
            for w in ahead.windows(2) {
                cv.line(w[0], w[1], 1.5, ROBOT, 0.45);
            }
        }
        let at = model.robot(t.min(model.end_s(t0)));
        let hit = !finished
            && people
                .iter()
                .any(|p| p.truncate().distance(at.truncate()) < COLLIDE_M);
        cv.disc(v.px(at), thor::ROBOT_RADIUS_M * v.scale, ROBOT, 1.0);
        if hit {
            cv.ring(v.px(at), 0.55 * v.scale, 3.0, RED, 1.0);
        }
        cv.clip = None;
        // When it first came too close.
        let first_hit = (0..)
            .map(|k| t0 + 0.1 * f64::from(k))
            .take_while(|tt| *tt <= t.min(model.end_s(t0)))
            .find(|tt| {
                let at = model.robot(*tt);
                run.present(*tt)
                    .iter()
                    .any(|p| p.truncate().distance(at.truncate()) < COLLIDE_M)
            });
        let real_title = model
            .kind
            .strip_prefix("real-")
            .map(|c| format!("NAV2 {}", c.to_ascii_uppercase()));
        let (title, sub, title_c) = if model.kind == "tracked" {
            (
                "OURS: OWN LASER",
                "YELLOW: LASER ON PEOPLE. RED: TRACKED, IN 3 S",
                WHITE,
            )
        } else if let Some(t) = &real_title {
            (t.as_str(), "ROS 2 NAV2. RED: PEOPLE AS SEEN NOW", RED)
        } else if model.kind == "nav2" {
            ("NAV2-STYLE", "COSTMAP+A*+DWA. RED: PEOPLE AS SEEN NOW", RED)
        } else if model.kind == "static" {
            (
                "PEOPLE AS OBSTACLES",
                "RED: KEPT CLEAR AS IF THEY STOOD STILL (COSTMAP)",
                RED,
            )
        } else {
            (
                "PEOPLE FORECAST",
                "RED: WHERE THEY WILL BE IN 3 S (CONSTANT VEL.)",
                WHITE,
            )
        };
        cv.text(px0 + 12, 26, title, title_c, 2);
        cv.text(px0 + 12, 46, sub, [0.75; 3], 1);
        let status = match (first_hit, finished) {
            (Some(h), true) => (
                format!("HIT AT {:.1} S, THERE {:.1} S", h - t0, model.time_s),
                RED,
            ),
            (Some(h), false) => (format!("HIT AT {:.1} S", h - t0), RED),
            (None, true) if model.reached => {
                (format!("NO CONTACT, THERE {:.1} S", model.time_s), GOAL)
            }
            (None, true) => ("NOT THERE IN 40 S".to_string(), WHITE),
            (None, false) => (format!("{:.1} S", t - t0), WHITE),
        };
        cv.text(px0 + 12, H as i64 - FOOT + 10, &status.0, status.1, 2);
    }
    for k in 1..models.len() {
        cv.vline(k * PANEL_W, TOP, H as i64 - 4);
    }
    cv.text(
        12,
        8,
        &format!(
            "THOR: A LAB, PEOPLE BY MOTION CAPTURE ({}), ONE CROSSING{}",
            name.replace('_', " ").to_ascii_uppercase(),
            if models[0].kind == "static" {
                ", SAME PLANNER"
            } else {
                ""
            }
        ),
        [0.75; 3],
        1,
    );
    cv.bytes()
}

// ---------------------------------------------------------------- canvas

struct Canvas {
    w: usize,
    rgb: Vec<[f32; 3]>,
    /// Where pixels are drawn: x in this range and y between `TOP` and
    /// `H - FOOT`; anywhere when `None`.
    clip: Option<(i64, i64)>,
}

impl Canvas {
    fn new(w: usize) -> Self {
        Self {
            w,
            rgb: vec![BG; w * H],
            clip: None,
        }
    }

    fn blend(&mut self, x: i64, y: i64, c: [f32; 3], a: f32) {
        if x < 0 || y < 0 || x >= self.w as i64 || y >= H as i64 || a <= 0.0 {
            return;
        }
        if let Some((x0, x1)) = self.clip {
            if x < x0 || x >= x1 || y < TOP || y >= H as i64 - FOOT {
                return;
            }
        }
        let px = &mut self.rgb[y as usize * self.w + x as usize];
        let a = a.min(1.0);
        for i in 0..3 {
            px[i] = px[i] * (1.0 - a) + c[i] * a;
        }
    }

    fn rect(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, c: [f32; 3]) {
        for y in y0.round() as i64..y1.round() as i64 {
            for x in x0.round() as i64..x1.round() as i64 {
                self.blend(x, y, c, 1.0);
            }
        }
    }

    /// Pixels within `r_out` of a point, with a soft edge, and more than
    /// `r_in` from it.
    fn shape(&mut self, p: (f64, f64), r_in: f64, r_out: f64, c: [f32; 3], a: f32) {
        let r = r_out.ceil() as i64 + 1;
        let (cx, cy) = (p.0.round() as i64, p.1.round() as i64);
        for y in cy - r..=cy + r {
            for x in cx - r..=cx + r {
                let d = ((x as f64 + 0.5 - p.0).powi(2) + (y as f64 + 0.5 - p.1).powi(2)).sqrt();
                let cover =
                    ((r_out - d + 0.5).clamp(0.0, 1.0) * (d - r_in + 0.5).clamp(0.0, 1.0)) as f32;
                self.blend(x, y, c, a * cover);
            }
        }
    }

    fn disc(&mut self, p: (f64, f64), r: f64, c: [f32; 3], a: f32) {
        self.shape(p, -1.0, r.max(1.0), c, a);
    }

    fn ring(&mut self, p: (f64, f64), r: f64, width: f64, c: [f32; 3], a: f32) {
        self.shape(p, r - width / 2.0, r + width / 2.0, c, a);
    }

    fn line(&mut self, a: (f64, f64), b: (f64, f64), width: f64, c: [f32; 3], alpha: f32) {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = (dx * dx + dy * dy).sqrt();
        let (x0, x1) = (a.0.min(b.0) - width, a.0.max(b.0) + width);
        let (y0, y1) = (a.1.min(b.1) - width, a.1.max(b.1) + width);
        for y in y0.floor() as i64..=y1.ceil() as i64 {
            for x in x0.floor() as i64..=x1.ceil() as i64 {
                let (px, py) = (x as f64 + 0.5 - a.0, y as f64 + 0.5 - a.1);
                let u = if len > 1e-9 {
                    ((px * dx + py * dy) / (len * len)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let d = ((px - u * dx).powi(2) + (py - u * dy).powi(2)).sqrt();
                let cover = (width / 2.0 - d + 0.5).clamp(0.0, 1.0) as f32;
                self.blend(x, y, c, alpha * cover);
            }
        }
    }

    fn vline(&mut self, x: usize, y0: i64, y1: i64) {
        for y in y0..y1 {
            self.blend(x as i64, y, [0.4; 3], 1.0);
        }
    }

    /// 5x7 bitmap text at `scale` (upper case, digits, a little
    /// punctuation).
    fn text(&mut self, x: i64, y: i64, s: &str, c: [f32; 3], scale: i64) {
        for (i, ch) in s.chars().enumerate() {
            let rows = glyph(ch.to_ascii_uppercase());
            for (r, bits) in rows.iter().enumerate() {
                for col in 0..5 {
                    if bits >> (4 - col) & 1 == 1 {
                        for dy in 0..scale {
                            for dx in 0..scale {
                                let px = x + 6 * scale * i as i64 + scale * col + dx;
                                let py = y + scale * r as i64 + dy;
                                self.blend(px, py, c, 1.0);
                            }
                        }
                    }
                }
            }
        }
    }

    fn bytes(&self) -> Vec<u8> {
        self.rgb
            .iter()
            .flat_map(|c| c.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8))
            .collect()
    }
}

fn write_gif(path: &str, images: &[Vec<u8>]) {
    let w = images.first().map_or(0, |img| img.len() / 3 / H) as u16;
    let mut sample: Vec<u8> = images
        .iter()
        .flat_map(|img| {
            img.chunks(3)
                .step_by(37)
                .flat_map(|c| [c[0], c[1], c[2], 255])
        })
        .collect();
    for c in [ROBOT, RED, GOAL, PERSON, WHITE, FLOOR, WALL, LASER] {
        let px = c.map(|v| (v * 255.0) as u8);
        for _ in 0..4000 {
            sample.extend([px[0], px[1], px[2], 255]);
        }
    }
    let quant = color_quant::NeuQuant::new(10, 256, &sample);
    let palette = quant.color_map_rgb();
    let mut lut = vec![u16::MAX; 1 << 18];
    let file = std::fs::File::create(path).expect("gif file");
    let mut enc =
        gif::Encoder::new(std::io::BufWriter::new(file), w, H as u16, &palette).expect("gif");
    enc.set_repeat(gif::Repeat::Infinite).expect("repeat");
    for img in images {
        let indices: Vec<u8> = img
            .chunks(3)
            .map(|c| {
                let key = (usize::from(c[0] >> 2) << 12)
                    | (usize::from(c[1] >> 2) << 6)
                    | usize::from(c[2] >> 2);
                if lut[key] == u16::MAX {
                    lut[key] = quant.index_of(&[c[0], c[1], c[2], 255]) as u16;
                }
                lut[key] as u8
            })
            .collect();
        let mut frame = gif::Frame::from_indexed_pixels(w, H as u16, indices, None);
        frame.delay = DELAY_CS;
        enc.write_frame(&frame).expect("frame");
    }
}

fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        '+' => [
            0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        ':' => [
            0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000,
        ],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        '=' => [
            0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000,
        ],
        '*' => [
            0b00000, 0b00100, 0b10101, 0b01110, 0b10101, 0b00100, 0b00000,
        ],
        ',' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b00100, 0b01000,
        ],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        _ => [0; 7],
    }
}
