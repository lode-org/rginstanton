//! Geodesics on the energy shell, and the periodic paths they start.
//!
//! The public functions are the steps from a path of fixed energy to a periodic
//! path. Helpers stay private to this module.

mod evaluate;
mod mesh;
mod numeric;
mod optimize;
mod period;
mod seed;
mod sphere;
mod trust;

pub use evaluate::{
    ZeroEnergyEvaluation, evaluate_zero_energy_geodesic, regrid_geodesic_path,
    solve_zero_energy_geodesic_step,
};
pub use mesh::{geodesic_mesh_constraints, retract_geodesic_mesh};
pub use optimize::{ZeroEnergyOptions, ZeroEnergyState, optimize_zero_energy_geodesic};
pub use period::{ThermalJacobiPeriod, jacobi_arc_to_turning_contour, match_thermal_jacobi_period};
pub use seed::ThermalGeodesicSeed;
pub use sphere::{SphereEnergyProjection, project_sphere_energy};
pub use trust::GeodesicProposal;
