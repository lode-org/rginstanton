//! Instanton paths at a fixed energy or a fixed temperature, and harmonic
//! quantum transition-state rates.
//!
//! - [`lineb`] finds the tunnelling path at a fixed energy by the line-integral
//!   nudged elastic band, with its temperature and rate. [`line_neb`] is the
//!   same band for a caller that owns the loop.
//! - [`ring_search`] and [`arc_search`] find the closed path at a fixed
//!   temperature, as a ring polymer or as an arc with a harmonic tail.
//!   [`ring_rate`] and [`loop_rate`] give the rate through it.
//!   [`geodesic`] builds a fixed-energy path that those searches can start from.
//! - [`learned_path`] and [`optimize_learned_line_neb`] search on a model that
//!   learns the surface on the way.
//! - [`vibration`] gives the energy levels of anharmonic vibrations in one to three
//!   coordinates, and the partition function of their sum.
//!
//! The manual is at <https://rginstanton.rgoswami.me/>.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

pub use rgsaddle::{BandSurface, PointSurface, SaddleError, Spline, SplineEnds, exact_eigh};
pub use rgsaddle::{
    eigensolve, error, kabsch, linalg, mass_metric, minmode, projection, reparam, spline, spring,
    tangent,
};
#[macro_use]
mod config;
pub mod arc_newton;
pub mod arc_path;
pub mod arc_search;
pub mod arc_tail;
mod band;
#[cfg(feature = "faer")]
pub mod bath_reference;
pub mod bath_response;
pub mod calibrated_model;
#[cfg(feature = "capi")]
pub mod capi;
mod checked;
mod continuous_rate;
pub mod cyclic_chain;
pub mod force_gradient;
pub mod gaussian_segment;
pub mod geodesic;
pub mod goswami;
pub mod harmonic_reference;
pub mod harmonic_tail;
pub mod influence;
pub mod learned_path;
pub mod learned_surface;
pub mod line_neb;
pub mod lineb;
pub mod loop_rate;
pub mod midpoint_action;
pub mod modelled_surface;
pub mod orbit_check;
pub mod path_correction;
pub mod path_search;
pub mod rate_response;
pub mod rigid_motion;
pub mod ring;
pub mod ring_amplitude;
pub mod ring_bath;
pub mod ring_fluctuations;
pub mod ring_rate;
pub mod ring_search;
pub mod segment_chain;
mod sparse_hessian;
pub mod spectral_bath;
pub mod spectral_determinant;
pub mod vibration;
pub mod weighted_surface;
pub use arc_newton::{
    ArcDuration, ArcNewtonStep, IndexOneKernel, arc_newton_step, index_one_kernel,
};
pub use arc_path::{
    ArcPath, FixedEnergyTrajectory, PathFrame, PathGeometry, TrajectoryPoint, arc_at_time,
};
pub use arc_search::{
    ArcResiduals, ArcSearch, ArcSearchOptions, ArcState, average_reflection, optimize_arc,
    reflect_outgoing,
};
pub use arc_tail::{ArcQuadrature, ArcTailAction, ArcTailEvaluation};
#[cfg(feature = "faer")]
pub use bath_reference::{bounded_stationary_bath_reference, stationary_bath_reference};
pub use bath_response::{BathModel, ResponseBounds, bound_response};
pub use calibrated_model::CalibratedModel;
pub use cyclic_chain::{
    CurvatureInfluence, CyclicChain, CyclicDeterminant, CyclicSolution, nodal_curvature_influence,
};
pub use force_gradient::{
    ArcForceGradient, HessianDifferences, ReferenceForceGradient, reference_force_gradient,
    reference_force_gradient_quadratic,
};
pub use gaussian_segment::{GaussianSegment, exact_segment};
pub use geodesic::{ThermalInstantonStart, ThermalStartOptions, thermal_instanton_start};
pub use goswami::{
    GoswamiFactor, GoswamiInput, OrbitFamily, ThermalGoswamiResult, TurningQuadrature,
    TurningQuadratureRule, deep_tunnelling_endpoint_tail, desingularized_turning_quadrature,
    desingularized_turning_quadrature_with_rule, effective_w2_dynamic, goswami_factor,
    goswami_factor_two_moment, goswami_thermal_factor,
};
pub use harmonic_reference::{
    HarmonicLinkEvaluation, HarmonicReference, PotentialEvaluation, ReferenceDiscretization,
    frequency_fitted_kinetic,
};
pub use harmonic_tail::{HarmonicTail, HarmonicTurningTail};
pub use influence::{GaussianInfluence, coordinate_gradient, coordinate_hessian, influence};
pub use learned_path::{LearnedPathOptions, optimize_learned_arc, optimize_learned_ring};
pub use learned_surface::{LearnedSurface, NodeUncertainty, SurfaceVariance, most_uncertain_nodes};
pub use line_neb::*;
pub use lineb::*;
pub use loop_rate::{
    ArcRate, FamilyLoop, log_constrained_weight, log_family_rate, log_observable_jacobian,
    log_plane_jacobian,
};
pub use mass_metric::{MassMetric, MetricCovector, MetricPoint, MetricTangent};
pub use midpoint_action::midpoint_taylor_action;
pub use modelled_surface::ModelledSurface;
pub use orbit_check::require_orbit;
pub use path_correction::{HarmonicLoop, HarmonicPathCorrection, PointCurvature};
pub use path_search::{PathConstraints, PathSearchCounts, PathSearchStatus, PathSurface};
pub use rate_response::{RateResponse, curvature_trace_gradients};
pub use rgmin::laplace_quad::{DynamicTier, LaplaceQuadEstimate, LaplaceQuadOptions};
#[cfg(test)]
pub(crate) use rgsaddle::{IrcConfig, IrcDirection, IrcKind, IrcSession};
pub use rigid_motion::{RigidMotion, RigidOrbit};
pub use ring::{RingAction, RingClosure, RingEvaluation};
pub use ring_amplitude::{
    RingAmplitudeOptions, RingAmplitudeSample, RingAmplitudeSearch, optimize_ring_amplitude,
};
pub use ring_bath::{
    BathKernel, BathPotential, KernelSensitivity, RateWeights, RingSample, bound_kernel,
    log_rate_sensitivity, matsubara_shifts, mode_weight, project_ring, ring_matrix,
};
pub use ring_fluctuations::{RingFluctuations, RingShift, RingSpread, UnstableMode};
pub use ring_rate::{MetastableWell, RingRate, StationaryPoint};
pub use ring_search::{RingResiduals, RingSearch, RingSearchOptions, RingState, optimize_ring};
pub use segment_chain::{Inertia, RestrictedDeterminant, SegmentChain};
pub use spectral_bath::{
    DiscreteOscillators, MemoryFriction, ParabolicBarrier, crossover_temperature, discretize_drude,
    explicit_relaxed_kernel, harmonic_well_ratio, log_escape_rate, log_escape_rate_with_kernel,
    oscillator_kernel, wolynes_factor,
};
pub use spectral_determinant::{
    LogDetPlus, SoftModePartition, scaled_bessel_i0, shifted_log_det_plus, soft_mode_partition,
};
pub use vibration::{
    Coordinate, LogPartition, Vibration, VibrationGrid, VibrationLevel, VibrationLevels,
    VibrationOptions, VibrationPotential, VibrationStates,
};
pub use weighted_surface::WeightedSurface;

/// Connect a native rgpot engine to the fixed-energy solver.
#[cfg(feature = "rgpot")]
pub mod rgpot;

/// Gaussian-process proposals checked against the physical surface.
#[cfg(feature = "gpridge")]
pub mod gpridge;
