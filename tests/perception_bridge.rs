//! factor-tracker tracks -> robot_foresight forecast -> space-time plan.
#![cfg(all(feature = "perception", feature = "navigation"))]

use std::sync::Arc;

use glam::DVec3;
use nalgebra::{Matrix3, Vector3};
use robot_stack::bridge::{forecast_from_tracks, TrackForecastConfig};
use robot_stack::foresight::WorldForecast;
use robot_stack::perception::{
    Cartesian3DTracker, Cartesian3DTrackerConfig, FrameId, ObservationBatch3D,
    Position3DObservation, SensorId, Timestamp,
};

/// A person walking +y at 1.2 m/s across x = 6 m, observed at 10 Hz for 1 s.
fn track_person() -> Vec<robot_stack::perception::Track3DSnapshot> {
    let mut tracker = Cartesian3DTracker::new(Cartesian3DTrackerConfig::default()).unwrap();
    let mut snapshots = Vec::new();
    for k in 0..=10i64 {
        let t = -1.0 + 0.1 * k as f64;
        let batch = ObservationBatch3D {
            sensor_id: SensorId::new(0),
            sequence: k as u64,
            timestamp: Timestamp::from_nanos((t * 1e9).round() as i64),
            frame_id: FrameId::new("world"),
            observations: vec![Position3DObservation {
                position: Vector3::new(6.0, -3.0 + 1.2 * (t + 1.0), 1.0),
                covariance: Matrix3::identity() * 0.01,
                class_label: None,
                appearance: None,
                score: Some(0.9),
                velocity: None,
            }],
        };
        snapshots = tracker.process_batch(&batch).unwrap();
    }
    snapshots
}

#[test]
fn factor_tracker_tracks_become_a_forecast() {
    let snapshots = track_person();
    assert_eq!(snapshots.len(), 1);
    let forecast = forecast_from_tracks(&snapshots, 0.0, 10.0, &TrackForecastConfig::default());
    assert_eq!(forecast.agents.len(), 1);
    let agent = &forecast.agents[0];
    assert!(
        agent.sigma0_m > 0.0 && agent.sigma0_m < 0.5,
        "{}",
        agent.sigma0_m
    );
    // At t = 2 s the person should be near y = -1.8 + 2.4 = 0.6.
    let predicted = agent.modes[0].position_at(2.0).unwrap();
    assert!(
        predicted.distance(DVec3::new(6.0, 0.6, 1.0)) < 0.3,
        "{predicted}"
    );
    assert!(forecast.collision_probability(predicted, 0.2, 2.0) > 0.5);
}

#[test]
fn a_plan_on_tracked_people_avoids_them() {
    use robot_stack::navigation::{default_pipeline, KinematicLimits, NavProblem, VoxelGrid};
    let forecast =
        forecast_from_tracks(&track_person(), 0.0, 12.0, &TrackForecastConfig::default());
    let p = NavProblem {
        map: Arc::new(VoxelGrid::new(DVec3::ZERO, 0.25, [48, 24, 16]).unwrap()),
        forecast: Arc::new(forecast),
        start_m: DVec3::new(1.0, 3.0, 1.0),
        start_t_s: 0.0,
        goal_m: DVec3::new(11.0, 3.0, 1.0),
        goal_tolerance_m: 0.2,
        robot_radius_m: 0.2,
        limits: KinematicLimits {
            max_speed_mps: 2.0,
            max_vertical_speed_mps: 1.0,
        },
        risk_threshold: 0.05,
    };
    let traj = default_pipeline(3)
        .decide(&p)
        .into_solution()
        .expect("certified plan");
    for w in traj.sample(0.02) {
        let person = DVec3::new(6.0, -1.8 + 1.2 * w.t_s, 1.0);
        assert!(w.position_m.distance(person) > 0.6, "{w:?}");
    }
}
