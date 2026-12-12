//! Glue between components that do not depend on each other.
//!
//! [`forecast_from_tracks`] turns `factor-tracker` 3D track snapshots
//! (`robot-perception`) into a `robot_foresight` [`ForecastSet`], so a real
//! LiDAR/camera tracker feeds the space-time planners directly. Each track is
//! rolled out at its estimated velocity; its position covariance sets the
//! forecast's initial uncertainty, which then grows with lookahead.

use factor_tracker_core::{Track3DSnapshot, TrackLifecycleState};
use glam::DVec3;

use crate::foresight::{AgentForecast, AgentTrack, ForecastSet, TimedState, TrajectoryMode};

/// Settings of [`forecast_from_tracks`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackForecastConfig {
    /// Bounding-sphere radius (m) given to every track.
    pub radius_m: f64,
    /// Spacing (s) of the forecast states.
    pub dt_s: f64,
    /// Growth of the position standard deviation per second of lookahead (m/s).
    pub sigma_growth_mps: f64,
    /// Also forecast tracks that are not yet confirmed.
    pub include_tentative: bool,
    /// When above 0, a track whose velocity is uncertain (one just
    /// started, or seen again after being hidden) spreads faster: its
    /// position's standard deviation grows by its velocity's standard
    /// deviation, up to this (m/s), when that is above `sigma_growth_mps`.
    /// 0 keeps `sigma_growth_mps` for every track.
    pub velocity_sigma_cap_mps: f64,
}

impl Default for TrackForecastConfig {
    fn default() -> Self {
        Self {
            radius_m: 0.4,
            dt_s: 0.1,
            sigma_growth_mps: 0.15,
            include_tentative: false,
            velocity_sigma_cap_mps: 0.0,
        }
    }
}

fn seconds(t: factor_tracker_core::Timestamp) -> f64 {
    t.as_nanos() as f64 * 1e-9
}

fn kept(s: &Track3DSnapshot, include_tentative: bool) -> bool {
    match s.lifecycle {
        TrackLifecycleState::Confirmed | TrackLifecycleState::Lost => true,
        TrackLifecycleState::Tentative => include_tentative,
        TrackLifecycleState::Deleted => false,
    }
}

fn position(s: &Track3DSnapshot) -> DVec3 {
    DVec3::new(s.position[0], s.position[1], s.position[2])
}

fn velocity(s: &Track3DSnapshot) -> DVec3 {
    DVec3::new(s.velocity[0], s.velocity[1], s.velocity[2])
}

/// Standard deviation (m) of the largest position axis of a track.
fn position_sigma_m(s: &Track3DSnapshot) -> f64 {
    let c = &s.covariance;
    c[(0, 0)].max(c[(1, 1)]).max(c[(2, 2)]).max(0.0).sqrt()
}

/// How fast the track's position uncertainty grows (m/s): the configured
/// rate, or, with `velocity_sigma_cap_mps`, the track's own velocity
/// standard deviation if larger (up to the cap).
fn sigma_growth_mps(s: &Track3DSnapshot, config: &TrackForecastConfig) -> f64 {
    if config.velocity_sigma_cap_mps <= 0.0 {
        return config.sigma_growth_mps;
    }
    let c = &s.covariance;
    let v = c[(3, 3)].max(c[(4, 4)]).max(0.0).sqrt();
    config
        .sigma_growth_mps
        .max(v.min(config.velocity_sigma_cap_mps))
}

/// Track snapshots as `robot_foresight` [`AgentTrack`]s (one state each), for
/// any `robot_foresight::Forecaster`.
#[must_use]
pub fn agent_tracks(
    snapshots: &[Track3DSnapshot],
    config: &TrackForecastConfig,
) -> Vec<AgentTrack> {
    snapshots
        .iter()
        .filter(|s| kept(s, config.include_tentative))
        .map(|s| AgentTrack {
            agent_id: s.track_id.value(),
            radius_m: config.radius_m,
            history: vec![TimedState {
                t_s: seconds(s.state_timestamp),
                position_m: position(s),
                velocity_mps: velocity(s),
            }],
        })
        .collect()
}

/// A constant-velocity [`ForecastSet`] from track snapshots, made at `now_s`
/// over `horizon_s`, with each track's own position uncertainty.
///
/// Tentative tracks are skipped unless `include_tentative`; deleted tracks
/// always are. A track whose state is older than `now_s` is extrapolated to
/// `now_s` first.
#[must_use]
pub fn forecast_from_tracks(
    snapshots: &[Track3DSnapshot],
    now_s: f64,
    horizon_s: f64,
    config: &TrackForecastConfig,
) -> ForecastSet {
    let steps = (horizon_s.max(0.0) / config.dt_s).ceil() as usize;
    let agents = snapshots
        .iter()
        .filter(|s| kept(s, config.include_tentative))
        .map(|s| {
            let v = velocity(s);
            let start = position(s) + v * (now_s - seconds(s.state_timestamp));
            let states = (0..=steps)
                .map(|k| {
                    let tau = (k as f64 * config.dt_s).min(horizon_s);
                    TimedState {
                        t_s: now_s + tau,
                        position_m: start + v * tau,
                        velocity_mps: v,
                    }
                })
                .collect();
            AgentForecast {
                agent_id: s.track_id.value(),
                radius_m: config.radius_m,
                half_height_m: 0.0,
                sigma0_m: position_sigma_m(s),
                sigma_growth_mps: sigma_growth_mps(s, config),
                modes: vec![TrajectoryMode {
                    probability: 1.0,
                    states,
                }],
            }
        })
        .collect();
    ForecastSet {
        created_at_s: now_s,
        horizon_s,
        agents,
    }
}
