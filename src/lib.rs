//! One entry point to the `robot-*` crates, pinned to versions that work
//! together.
//!
//! | module | crate | repository |
//! |---|---|---|
//! | [`foresight`] | `robot_foresight` | forecasts of future world states; the hybrid learned/classical pipeline |
//! | `navigation` | `robot_navigation` | 3D space-time navigation; the classical 2D stack in `planar` |
//! | `manipulation` | `robot_manipulation` | forecast-aware arm motion and grasp planning |
//! | `locomotion` | `robot_locomotion` | legged walking templates (LIPM/DCM, ZMP preview, footsteps) |
//! | `planning` | `robo_planning` | motion planning by robot type and task |
//! | `control` | `robo_control` | robot models, controllers and a simulator |
//! | `localization` | `robo_localization` | GNSS / LiDAR / odometry localization methods |
//! | `perception` | `factor_tracker_core`, `factor_tracker_engine` | multi-object tracking (LiDAR 3D, camera 2D, camera-assisted LiDAR) |
//! | `bridge` | — | glue between components, e.g. `factor-tracker` tracks into `robot_foresight` forecasts |
//!
//! Each module except [`foresight`] is behind a feature of the same name;
//! `default` enables navigation, manipulation and locomotion, `full`
//! enables everything. The crates are re-exported unchanged, so
//! `robot_stack::navigation::SpaceTimeAstar` is
//! `robot_navigation::SpaceTimeAstar`.

#![deny(missing_docs)]

/// Forecasts and the hybrid learned/classical pipeline (`robot_foresight`).
pub use robot_foresight as foresight;

/// 3D space-time navigation and the classical 2D stack (`robot_navigation`).
#[cfg(feature = "navigation")]
pub use robot_navigation as navigation;

/// Forecast-aware arm motion and grasp planning (`robot_manipulation`).
#[cfg(feature = "manipulation")]
pub use robot_manipulation as manipulation;

/// Legged walking templates (`robot_locomotion`).
#[cfg(feature = "locomotion")]
pub use robot_locomotion as locomotion;

/// Motion planning by robot type and task (`robo_planning`).
#[cfg(feature = "planning")]
pub use robo_planning as planning;

/// Robot models, controllers and a simulator (`robo_control`).
#[cfg(feature = "control")]
pub use robo_control as control;

/// GNSS / LiDAR / odometry localization methods (`robo_localization`).
#[cfg(feature = "localization")]
pub use robo_localization as localization;

/// Multi-object tracking from `robot-perception` (`factor_tracker_core`); the
/// camera-assisted LiDAR SDK is [`perception::engine`].
#[cfg(feature = "perception")]
pub mod perception {
    pub use factor_tracker_core::*;
    /// Camera-assisted LiDAR tracking SDK (`factor_tracker_engine`).
    pub use factor_tracker_engine as engine;
}

#[cfg(feature = "perception")]
pub mod bridge;

/// Commit of every component this release of `robot_stack` was tested with.
pub const COMPONENTS: &[(&str, &str)] = &[
    (
        "robot-foresight",
        "71e20a104ff1923fcf3c763a0d94b24f31d28f3b",
    ),
    (
        "robot-navigation",
        "87f8f3d5c0d4b61ab4be84ad905f996851cfa194",
    ),
    (
        "robot-manipulation",
        "f41af526f0ca638559e810ece4e405f46e9b966d",
    ),
    (
        "robot-locomotion",
        "b494d21167ae9733732130879316eb0287447f01",
    ),
    ("robot-planning", "main (see Cargo.lock)"),
    ("robot-control", "f6d581406c46fa42b2a375758196c402f83ca42e"),
    (
        "robot-localization",
        "ec0e64ae18630dd2da2d01a6c635f11134e7ac41",
    ),
    (
        "robot-perception",
        "571218dbdc435b00ce1071072152225809219ad7",
    ),
];
