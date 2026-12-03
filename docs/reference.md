# Coordinates and callbacks

Rust `PointSurface::eval` takes one coordinate vector and returns its energy and the energy gradient. Python `lineb_solve` accepts a callable `surface(positions)`, where the NumPy input has shape `(rows, 3 * atoms)`. Return CPU arrays of shapes `(rows,)` and `(rows, 3 * atoms)` for energies and gradients. Contiguous float64 arrays can be copied directly. The Python binding converts other supported real numeric CPU arrays to contiguous float64. Each callback owns its position snapshot and may retain it after returning. The native ABI passes the corresponding row-major arrays in `rginstanton_surface_request_t`. Fill both output buffers and return `RGINSTANTON_OK` on success. Forces produced by an atomistic calculator are the negative of these gradients.

Python atom masses contain one positive value per atom. Rust `Masses` supports Cartesian-coordinate masses and molecular alignment. Choose units consistently across the callback, target energy, masses, ħ and Boltzmann constant. In particular, use eV and Å with the constants appropriate to an amu/eV/Å mass-weighted path when driving an atomistic potential in those units.

# Path construction and convergence

| Rust entry point                        | Purpose                                                                                                |
|-----------------------------------------|--------------------------------------------------------------------------------------------------------|
| `LinebConfig::new`                      | Set optimization tolerances on the path drive and perpendicular component.                             |
| `LinebSession::new`                     | Start from prepared image coordinates at the target energy.                                            |
| `LinebSession::from_seed`               | Clip a supplied path against the target energy to locate both turning sides.                           |
| `LinebSession::run`                     | Advance the optimization to convergence or its step limit. Check the returned status.                  |
| `LinebSession::path`                    | Measure action, period, temperature and phase costs on the optimized band.                             |
| `continue_from_mep_with_observer`       | Follow a descending ladder, observing completed energy levels.                                         |
| `continue_from_path_with_observer`      | Continue an existing path from its recorded energy.                                                    |
| `fixed_energy_action_force`             | Return the Cartesian action force with zero endpoint rows for the alternative line-NEB discretization. |
| `FixedEnergyTrajectory::from_gradients` | Construct the imaginary-time trajectory from measured image gradients.                                 |

# Rates and their diagnostics

`hqtst_rate` computes bead curvature directly; `hqtst_rate_interpolated_hessian` samples image Hessians and interpolates them to the rate beads. Both report a log flux. For free molecules this quantity excludes the rigid translation and rotation factors. Use the molecular normalization in the LI-NEB tutorial with a reactant reference on the same surface and in the same units. Report the fluctuation index alongside the rate.

A Python call with `beads=0` requests a path. A positive bead count requests the rate. `return_orbit=True` returns the Cartesian bead positions and measured gradients. `LinebResult.surface_calls` separates seed preparation, optimizer steps, path preparation, quadrature, dynamics and rate evaluations. The fields `curvature_evaluations` and `bead_evaluations` distinguish curvature and bead work when the chosen native call supplies that breakdown. The Rust provider method `RgpotSurface::cache_counts` reports computed and served results from the rgpot engine. Geometry evaluations can be served without another physical calculation.

# Native calls and ownership

Initialize `rginstanton_lineb_config_t` with `rginstanton_lineb_config_default`. Use `rginstanton_lineb_solve` for the basic solve. The progressively richer entry points `rginstanton_lineb_solve_counted`, `rginstanton_lineb_solve_counted_diagnostics`, `rginstanton_lineb_solve_counted_orbit`, `rginstanton_lineb_solve_counted_turning` and `rginstanton_lineb_solve_counted_rate` expose phase counts, curvature index, sampled orbit, force-clock turning error and rate breakdown. Caller-owned output arrays must stay valid throughout the call. The header documents capacities and optional null pointers for each call. Use `rginstanton_status_name` and `rginstanton_last_error` to report a failed native request. The diagnostic string belongs to the calling thread. Generate Rust API documentation with `cargo doc --locked --features capi,rgpot --no-deps`.

# Physical and model evaluations

With `capi,gpridge`, `rginstanton_lineb_solve_configured` accepts the resolved rgconf fields, mobile atom numbers and optional frozen reference atoms. Its `training_evaluations` and `audit_evaluations` count successful physical energy/gradient responses for the training and proposed bands. `training_rows` counts rows used by a completed fit. A seed that already meets the requested tolerance can give positive `training_evaluations` and zero fits. Record the provider's computed and served counts to recover the number of physical calculations required to supply those responses.

During a failed acquisition the native `counts.optimizer` includes the attempt that failed. For example, if the third training request fails, the phase records three optimizer requests and the search diagnostics record two training evaluations. The original Python provider exception carries these counts in its `lineb_counts` attribute. A GP prediction uses the fitted model and incurs zero physical provider requests.
