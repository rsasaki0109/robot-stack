//! Every enabled component is reachable through `robot_stack`, and the
//! shared `robot_foresight` types are the ones the other crates take.

use std::any::type_name;

#[test]
fn foresight_is_always_there() {
    let set = robot_stack::foresight::ForecastSet::empty(0.0);
    assert!(set.agents.is_empty());
    assert_eq!(robot_stack::COMPONENTS.len(), 8);
}

#[cfg(feature = "navigation")]
#[test]
fn navigation_takes_the_shared_forecast_type() {
    use std::sync::Arc;
    // Compiles only if robot_navigation and robot_stack resolve the same
    // robot_foresight revision.
    let forecast: Arc<robot_stack::foresight::ForecastSet> =
        Arc::new(robot_stack::foresight::ForecastSet::empty(0.0));
    let map = robot_stack::navigation::VoxelGrid::new(glam::DVec3::ZERO, 0.5, [4, 4, 2]).unwrap();
    let p = robot_stack::navigation::NavProblem {
        map: Arc::new(map),
        forecast,
        start_m: glam::DVec3::new(0.75, 0.75, 0.25),
        start_t_s: 0.0,
        goal_m: glam::DVec3::new(1.25, 1.25, 0.25),
        goal_tolerance_m: 0.2,
        robot_radius_m: 0.1,
        limits: robot_stack::navigation::KinematicLimits {
            max_speed_mps: 1.0,
            max_vertical_speed_mps: 0.0,
        },
        risk_threshold: 0.05,
    };
    assert!(robot_stack::navigation::default_pipeline(1)
        .decide(&p)
        .selected()
        .is_some());
}

#[cfg(feature = "manipulation")]
#[test]
fn manipulation_is_there() {
    let arm = robot_stack::manipulation::SerialChain::six_dof_arm(glam::DVec3::ZERO);
    assert_eq!(arm.dof(), 6);
}

#[cfg(feature = "locomotion")]
#[test]
fn locomotion_is_there() {
    assert!(
        type_name::<robot_stack::locomotion::ZmpPreviewController>().contains("robot_locomotion")
    );
}

#[cfg(feature = "planning")]
#[test]
fn planning_is_there() {
    assert!(type_name::<robot_stack::planning::Vec2>().contains("robo_planning"));
}

#[cfg(feature = "control")]
#[test]
fn control_is_there() {
    assert!(type_name::<robot_stack::control::DVector<f64>>().contains("nalgebra"));
}

#[cfg(feature = "localization")]
#[test]
fn localization_is_there() {
    assert!(type_name::<robot_stack::localization::geometry::Pose2>().contains("robo_localization"));
}

#[cfg(feature = "perception")]
#[test]
fn perception_is_there() {
    assert!(
        type_name::<robot_stack::perception::Cartesian3DTracker>().contains("factor_tracker_core")
    );
    assert!(type_name::<robot_stack::perception::engine::EngineError>()
        .contains("factor_tracker_engine"));
}
