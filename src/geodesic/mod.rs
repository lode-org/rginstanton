//! Geodesics on the energy shell, and the periodic paths they start.
//!
//! [`thermal_instanton_start`] is the call a search makes. The other public
//! functions are the steps it is built from. Helpers stay private to this module.

mod clock;
mod evaluate;
mod held;
mod mesh;
mod numeric;
mod optimize;
mod oscillation;
mod period;
mod relax;
mod seed;
mod sphere;
mod start;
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
pub use start::{ThermalInstantonStart, ThermalStartOptions, thermal_instanton_start};
pub use trust::GeodesicProposal;
