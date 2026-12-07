# What LI-NEB computes

At a fixed energy `E` below a barrier, the optimal tunneling path minimizes the JWKB action between two points on the surface `V = E`. Ásgeirsson, Arnaldsson and Jónsson, J. Chem. Phys. 148, 102334 (2018), [10.1063/1.5007180](https://doi.org/10.1063/1.5007180), find that path with a line integral extension of the nudged elastic band (LI-NEB). In mass-weighted coordinates `q = M^{1/2} x` the discretized action of `n` images is

    W = sum_j (sigma_j + sigma_{j+1}) |q_{j+1} - q_j| / 2,   sigma = sqrt(2 (V - E))

Interior images move along the part of `-grad W` perpendicular to the chain. Springs keep them evenly spaced. Each end is pulled back onto `V = E` by a restraint along its own force, and the part of its spring perpendicular to that force slides it along the contour, so the turning points move to where the action is lowest. Along the spline the half period is `-dW/dE`, the integral of `ds / sqrt(2 (V - E))`. The periodic orbit on the inverted potential, the surface `-V` with the barrier turned into a valley, sets the temperature `hbar / (2 k_B half_period)` at which the path is an instanton, the tunnelling orbit. The ring polymer built on that orbit gives the harmonic quantum TST rate.

The module takes any `PointSurface`. Energies, lengths and masses are in the surface's own units. `LinebConfig::hbar` and `LinebConfig::boltzmann` use those same units. Both default to one. With those defaults the temperature is in the surface's reduced units. The [eOn LI-NEB job](https://eondocs.org/user_guide/lineb) sets both constants for energies in eV, lengths in Angstrom and masses in amu, and then reports the temperature in kelvin.

# When to run it

Use this solver when the tunneling energy is chosen and the potential can return an energy and a Cartesian gradient. One call optimizes the path. A positive bead count adds the harmonic rate. `Continuation` walks a ladder of energies down from a minimum-energy path.

The [eOn job](https://eondocs.org/user_guide/lineb.html) (`job = lineb`) calls this library. Use it when the potential and the seed already live in an eOn `CON` file. The Morse barrier in the [eOn LI-NEB tutorial](https://eondocs.org/tutorials/lineb.html) is the worked atomistic example. [Theory and comparison](theory.md) relates LI-NEB to ring-polymer instanton codes.

The host-stepped fixed-energy action, and the quick-min session that exposes one step at a time, are the [Host-stepped LI-NEB](line-neb.md) page. This page is `LinebSession` and `lineb_solve`, which also measure the period and the rate.

# Prerequisites

A seed band has one Cartesian row per image, endpoints included, and at least three rows. Supply one positive finite mass per coordinate, or one positive finite mass per atom for a free molecule. `opt_tol` and `perp_tol` are required. They have no default. Both are norms in mass-weighted coordinates, so they carry units of the square root of an energy.

A tolerance stated on the dimensionless action `W / hbar` per Cartesian length converts by `tol = g hbar / sqrt(m)`. The paper's 1e-2 per Angstrom for H, in eV, Angstrom and amu, is 6.44e-4.

Install the Rust library, the C ABI or the Python wheel from [the install guide](guide.md). The runnable one-atom script in the repository is [examples/eckart.py](../examples/eckart.py). The script below is a separate three-coordinate barrier with transverse oscillators.

# A minimal Eckart script

The barrier is dimensionless. Its turning points sit at `x = +/- arccosh(2)` when `E = 0.25`. The two transverse coordinates are independent unit-mass harmonic oscillators. The callback returns an energy for each input row and the Cartesian energy gradient with the same shape as the coordinates.

``` python
import numpy as np
from rginstanton import lineb_solve

def barrier(x, omega=1.0):
    energy = 1.0 / np.cosh(x[:, 0])**2
    gradient = omega**2 * x.copy()
    gradient[:, 0] = -2.0 * energy * np.tanh(x[:, 0])
    return energy + 0.5 * omega**2 * (x[:, 1:]**2).sum(axis=1), gradient

seed = np.zeros((9, 3))
seed[:, 0] = np.linspace(-2.0, 2.0, len(seed))
path = lineb_solve(
    barrier, seed, np.ones(1), energy=0.25, opt_tol=1e-5, perp_tol=1e-5,
    endpoint_kappa=0.2, linear_seed=True, endpoint_convergence=True,
)
np.testing.assert_allclose(
    np.asarray(path.positions)[[0, -1], 0], np.array([-1, 1]) * np.arccosh(2)
)
print(path.action, path.temperature)
```

Save that script and run it with the interpreter from the install guide. `atom_masses` is one mass. `molecular` stays false, so that mass is copied onto the three coordinates and the band is left unaligned.

# Walk through the script

The longitudinal potential is `sech^2(x)`. At `E = 0.25` the classical turning points of that coordinate are `+/- arccosh(2)`. The seed places nine images on a straight line from `x = -2` to `x = 2`, with the transverse coordinates at zero. Those outer images sit below `E = 0.25`. `linear_seed=True` clips both ends onto the crossings and fills the interior with the straight line between them. On the first optimizer step every interior image must sit at `V >= E + w`, where `w` is `turning_width` times the height of the highest starting image above `E`. `endpoint_kappa=0.2` uses a constant endpoint coefficient. `endpoint_convergence=True` compares `opt_tol` with the larger endpoint force and `perp_tol` with the largest perpendicular action gradient among the interior images.

The assertion checks the optimized endpoints. The exact action is `pi / sqrt(2)` and the exact temperature is `1 / (2 pi sqrt(2))` in these units. The nine-image example prints

    2.2214428587401174 0.11253946044330344

The same seed checks the fluctuation factor. Doubling both transverse frequencies leaves the longitudinal path and the period unchanged. Each oscillator contributes its finite-bead partition function to the flux, so the change in `log_rate_over_reactant` is fixed without a reactant reference. The listing passes `beads=32` and `return_orbit=True`, and it sets `interpolated_hessian=True` with `image_hessian_step=0.001`. The next listing continues the script above.

``` python
from functools import partial

P = 32
def flux(omega):
    return lineb_solve(
        partial(barrier, omega=omega), seed, np.ones(1), 0.25, 1e-5, 1e-5,
        endpoint_kappa=0.2, linear_seed=True, endpoint_convergence=True,
        beads=P, return_orbit=True, interpolated_hessian=True,
        image_hessian_step=0.001,
    )

low, high = flux(1.0), flux(2.0)
def log_partition(omega):
    a = P * np.arcsinh(low.half_period * omega / P)
    return -np.log(2 * np.sinh(a))

shift = high.log_rate_over_reactant - low.log_rate_over_reactant
np.testing.assert_allclose(shift, 2 * (log_partition(2) - log_partition(1)))
print(low.negative_modes, low.modes, low.surface_calls["rate"], round(shift, 5))
```

This prints `1 95 86 -8.69356`. The 86 rate requests comprise two displacements for each of three coordinates at nine images, plus 32 orbit observations. A cache can serve repeated geometries among these requests.

# Read a result

The script prints `action` and `temperature`. `positions` has shape `(n_images, 3N)`. `iterations` is the optimizer step count. `beads=0` leaves `log_rate_over_reactant` as NaN and leaves `modes` and `negative_modes` as `None`. The same Python result also carries `half_period`, `half_period_dynamics` and `temperature_dynamics`.

The half period is `-dW/dE`, the integral of `ds / sqrt(2 (V - E))` along the spline. This script leaves `interpolated_force_clock` off, so `half_period` is the quadrature of that integrand and `half_period_dynamics` is the travel time of the constrained dynamics along the path from fourth-order Runge-Kutta with step doubling. Each half period has a temperature `hbar / (k_B tau)`, with `tau` the full period built from that half period. `path::temperature` returns one temperature. `LinebSession::path` calls it twice and stores the two results. The printed `temperature` uses the quadrature half period, and `temperature_dynamics` uses the Runge-Kutta half period. With `interpolated_force_clock` on, `measured_path` stores the velocity-Verlet return time in `half_period` and copies it to `half_period_dynamics`, so both temperatures use that return time. The action on that call is the Simpson integral. The period quadrature and the Runge-Kutta integrator run on the default clock.

On the default clock, `calls` puts the action integral, the period integral and the imaginary-time table in the quadrature tally, and the Runge-Kutta samples in the dynamics tally. With `interpolated_force_clock` on, the quadrature tally holds the Simpson action integral and the dynamics tally holds the imaginary-time table: one energy-gradient sample at each image plus the return energy check. `gradient_end_tangents` adds its two endpoint gradients to that quadrature tally. `surface_calls["total"]` includes the seed for that energy.

`LinebResult.surface_calls` gives integer configuration evaluations for `seed`, `optimization`, `path_preparation`, `quadrature`, `dynamics` and `rate`. Their sum is `total`. The rate entry is zero on a path-only run. `optimizer_calls` is `seed` plus `optimization`. `measure_calls` is `path_preparation` plus `quadrature`. In C, pass a `rginstanton_lineb_counts_t` to `rginstanton_lineb_solve_counted`. The combined `optimizer_calls` and `measure_calls` on the original result remain available.

For a rate, `modes` is the number of retained fluctuation eigenvalues and `negative_modes` counts those below zero. A first-order instanton has one retained negative eigenvalue. C consumers check for `RGINSTANTON_HAS_LINEB_RATE_DIAGNOSTICS` and pass the two optional `int64_t` outputs to `rginstanton_lineb_solve_counted_diagnostics`. Each output holds `-1` unless the call computed a rate.

`LinebReport` from `session.run` carries `status`, the discrete action, and three maxima: `opt_max` over the whole band, `endpoint_max` at the ends, and `perp_max` on the interior images. `LinebStatus::Converged` means both tolerances are met.

# One energy in Rust

``` rust
let config = LinebConfig::new(opt_tol, perp_tol);
let masses = Masses::coordinates(mass.view())?;
let mut session = LinebSession::new(config, masses, images, energy)?;
let report = session.run(&surface, 1000)?;
assert_eq!(report.status, LinebStatus::Converged);
let path = session.path(&surface)?;
```

`LinebSession::new` keeps the supplied images. It checks the image count, the coordinate count and that every coordinate is finite. The documented contract asks that every image start strictly above `energy`. On the first step every interior image must sit at `V >= E + w`, where `w` is `turning_width` times the height of the highest image above `E`. The endpoints then move onto `V = E`. For a full path between two minima, use `LinebSession::from_seed(&surface, config, masses, images, energy)`. `from_seed` passes the band to `clip_seed`. When both endpoint energies are at or above the target, `clip_seed` keeps that band at the stored coordinates. The test is `left >= energy` and `right >= energy`. When the ends straddle the target, the band stays only when each end lies within `64 * f64::EPSILON * energy.abs()` of the target, the absolute width `energy_roundoff` returns. A wider straddle is invalid. When both ends lie below the target, `clip_seed` keeps the barrier segment. It places the new endpoints on the crossings around the highest image and resamples to the original image count. Both ends one unit in the last place below the target still take this clip. `LinebSession::from_seed_with_interpolation` with `linear_seed` true replaces the interior of that clipped band with the straight line joining the crossings. A seed with a crossing on only one side of the barrier is invalid. The C and Python solvers take the same band.

`opt_tol` stops the nudged force on every image. `perp_tol` stops the perpendicular action gradient on the interior images. For the paper's convergence test, set `with_endpoint_convergence(true)`. The optimizer then compares `opt_tol` with the larger endpoint force and `perp_tol` with the largest perpendicular action gradient among the interior images. The spring still redistributes interior images. The endpoint-convergence flag selects which force norms stop the run. The momentum still uses the configured turning width.

To read an interior image's perpendicular action gradient in force units, take its two adjacent mass-weighted chord lengths, `d_prev` and `d_next`. Write `sigma` for the momentum used in the discrete action and `c = (d_prev + d_next) * (d sigma / dV) / 2`. This coefficient multiplies the mass-weighted physical force in the image's action gradient. For a perpendicular drive component `g_perp[k]`, the equivalent Cartesian force imbalance is `sqrt(m[k]) * g_perp[k] / c`. The same `perp_tol` can therefore admit different force imbalances across images or atoms. The conversion applies to interior images. Check the physical residual on the equal-time orbit separately, including at both turns.

# Parameter reference

`LinebConfig::new(opt_tol, perp_tol)` and `rginstanton_lineb_config_default` write the same defaults. `spring` 0.1 and `endpoint_scale` 0.2 are the products `k dt^2 = 0.1` and `kappa |grad V| dt^2 = 0.2` at a unit time step, as `LinebConfig` records from Zhang, Nimmrich, Johnson, Schenter, Khalil and Govind, J. Chem. Theory Comput. 21, 7517 (2025), [10.1021/acs.jctc.5c00673](https://doi.org/10.1021/acs.jctc.5c00673). Python `lineb_solve` uses the same numbers. A zero `endpoint_kappa` passed through `lineb_solve_from_ini` selects this default restraint.

- `opt_tol`: Stop the nudged force. Default: none, required, finite and \>= 0. Set from: Rust, Python, C.
- `perp_tol`: Stop the interior perpendicular action gradient. Default: none, required, finite and \>= 0. Set from: Rust, Python, C.
- `spring`: Parallel spacing force. Default: 0.1, finite and \> 0. Set from: Rust, Python, C.
- `endpoint_scale`: Gradient-normalized endpoint restraint. Default: 0.2, finite and \> 0. Set from: Rust, Python, C.
- `endpoint_kappa`: Constant coefficient in place of `endpoint_scale`. Default: unset. Set from: Rust `with_endpoint_kappa`, Python, C `rginstanton_lineb_solve_with_kappa`.
- `endpoint_convergence`: `opt_tol` on the ends, `perp_tol` on the interior. Default: false. Set from: Rust, Python, C `RGINSTANTON_LINEB_ENDPOINT_CONVERGENCE`.
- `time_step`: Initial FIRE step. Default: 0.1, finite and \> 0. Set from: Rust, Python, C.
- `max_move`: Step cap. Zero leaves the step uncapped. Default: 0.2, finite and \>= 0. Set from: Rust, Python, C.
- `turning_width`: Multiplies the height of the highest starting image above `E` to set the momentum width. Default: 0.001, strictly between 0 and 1. Set from: Rust, Python, C.
- `hbar`: Enters the temperature. The path is unchanged. Default: 1, finite and \> 0. Set from: Rust, Python, C.
- `boltzmann`: Boltzmann constant in that temperature. Default: 1, finite and \> 0. Set from: Rust, Python, C.
- `quadrature_pairs`: Simpson pairs on each chord of the period integral. Default: 4, at least 1. Set from: Rust, Python, C.
- `method`: Default: FIRE 2.0 (`fire2`). Also `fire`, `lbfgs`, `bb` (Barzilai-Borwein), `quickmin`, `ode12r`, and `projected-verlet`. Set from: Rust `LinebConfig::with_method`, Python `method`, C `rginstanton_lineb_solve_optimizer` (`rginstanton_lineb_optimizer_t`).
- `lbfgs_memory`: Correction pairs kept by L-BFGS (at least 1). Default: 10. Set from: Rust `Method::lbfgs_with_memory`, Python `lbfgs_memory`, C `rginstanton_lineb_optimizer_t.lbfgs_memory`.
- `lbfgs_h0`: Fixed initial inverse-Hessian scale for L-BFGS. Default: unset (Nocedal-Wright scaling). Set from: Rust `with_lbfgs_h0`, Python `lbfgs_h0`, C `rginstanton_lineb_optimizer_t.lbfgs_h0`.
- `fire_variant`: FIRE schedule variant (`rgmin` default or `guenole2020`). Set from: Rust `with_fire_variant`, Python `fire_variant`, C `rginstanton_lineb_optimizer_t.fire_variant`.
- `quickmin_adapt`: Adaptive time-step toggle for quick-min. Default: unset (rgmin default). Set from: Rust `with_quickmin_adapt`, Python `quickmin_adapt`, C `rginstanton_lineb_optimizer_t.quickmin_adapt`.
- `projected_verlet`: Fixed-step projected velocity Verlet in place of `method`. Default: false. Set from: Rust `with_projected_verlet`, Python, C `RGINSTANTON_LINEB_PROJECTED_VERLET`.
- `linear_replica_clock`: Piecewise-linear time map. The default is monotone cubic Hermite. Default: false. Set from: Rust `with_linear_replica_clock`.
- `interpolated_force_clock`: Signed image force, Eq. (27), integrated by velocity Verlet. Default: false. Set from: Rust, Python, C `RGINSTANTON_LINEB_INTERPOLATED_FORCE_CLOCK`.
- `gradient_end_tangents`: Unit mass-weighted endpoint tangents. On the default spline, not-a-knot ends apply only with at least four knots, and a three-image band has zero end curvature. Default: false. Set from: Rust.
- `linear_seed`: Straight line between the two energy crossings. Default: false. Set from: Rust continuation and `from_seed_with_interpolation`, Python, C `RGINSTANTON_LINEB_LINEAR_SEED`.
- `max_steps`: A level still running at this count is an error. Default: 1000. Set from: Python argument, `Continuation::new`; Rust `run` takes the count.
- `beads`: `0` returns the path. Otherwise at least 2. Default: 0. Set from: Python, C.
- `molecular`: False expands each atom mass to three coordinates. Default: false. Set from: Python. C uses 0, 1 or 2.
- `adjacent_alignment`: Fit each image to the preceding aligned image. Default: false. Set from: Python; C molecular value 2; Rust `Masses::with_adjacent_alignment`.
- `return_orbit`: Keep bead positions and gradients. Default: false. Set from: Python, Rust `hqtst_rate_with_orbit`, C `rginstanton_lineb_solve_counted_orbit`.
- `interpolated_hessian`: Interpolate image Hessians onto the ring. Default: false. Set from: Python, C `RGINSTANTON_LINEB_INTERPOLATED_HESSIAN`, Rust feature `lineb-interpolated-hessian`.
- `image_hessian_step`: Positive Cartesian displacement. The result reports the applied value. Default: unset. Set from: Python, C counted rate.
- `batch_surface`: The callback receives a matrix of geometries. Default: false. Set from: Python, C `RGINSTANTON_LINEB_BATCH_SURFACE`.

`gradient_end_tangents` is a Rust-only control and false by default. `with_gradient_end_tangents(true)` evaluates the two endpoint gradients, converts them to unit mass-weighted directions oriented along increasing path parameter, and supplies them as the endpoint tangents of the measured path spline. On the default spline, not-a-knot ends apply only with at least four knots, and a three-image band has zero end curvature. The flag spends two extra surface evaluations on the measure counter. Compare the force residual at the turn and at its neighboring replicas to see how well the band resolves the turning region.

L-BFGS accepts the trial step. The nudged force differs from the gradient of the action, so the line search has no action value to accept. `projected_verlet` replaces `method`. Each step is velocity Verlet at `time_step`, with the velocity replaced by `rgmin::quickmin_project` after the kick. Feasible-set retries, force caching and surface-error returns match the FIRE path.

An omitted `image_hessian_step` uses the square root of machine epsilon times the largest absolute mass-weighted coordinate. The two gradients in each Hessian column are separated by twice the displacement, independent of the displaced atom's mass. The direct bead Hessian, used when `interpolated_hessian` is false and the surface has no analytic `hessian_vector`, takes its central-difference step as the cube root of machine epsilon times the Cartesian length of the path.

Python also accepts `resolved_fields_json`, `atomic_numbers`, `frozen_atomic_numbers` and `frozen_positions` for the configured solve. Their roles are in [the API reference](reference.md).

# Masses and the endpoint restraint

The default endpoint restraint has magnitude `endpoint_scale |V - E| / |M^(-1/2) grad V|`. The gradient is Cartesian and `M` is the diagonal mass matrix. The endpoint drive is that restraint along the unit mass-weighted force, plus the spring to the neighboring image with its parallel part removed. To use a constant coefficient as in Eqs. (19) and (21), set `with_endpoint_kappa(kappa)` in Rust, pass `endpoint_kappa` to Python, or call `rginstanton_lineb_solve_with_kappa` from C. Its force magnitude is `kappa |V - E|`. Express the coefficient and the spring constant in the units of the action and coordinates used by the solver.

`Masses::coordinates` takes one mass per coordinate and leaves rigid motions alone. Use it for atoms in an external field, such as adsorbates over a fixed slab. `Masses::molecule` takes one mass per atom for a free molecule of at least two atoms. It centers each image and fits it to the first image by a mass-weighted quaternion rotation. `Masses::with_adjacent_alignment(true)` fits each image to the preceding aligned image instead. Each chord then has the minimum length over relative rigid motions, so reversing the band preserves its discrete action. The two choices agree for short paths and differ once the band turns far from its first image. The setting has no effect on coordinate masses. `Masses` stores a `MassMetric`. Both constructors require every mass to be finite and positive. The metric multiplies a `MetricPoint` and a `MetricTangent` by the square root of the mass and divides a `MetricCovector` by it.

In Python, `molecular=False` expands each atom mass to three coordinates. `molecular=True` aligns the free molecule. `adjacent_alignment=True` selects the neighbor fit and requires the molecular mass mode. In C, `molecular` 0 expands each of the `n_atoms` masses onto the three Cartesian coordinates without rigid alignment (`Masses::coordinates`). `molecular` 1 uses quaternion alignment to the first image (`Masses::molecule`). `molecular` 2 aligns each image to its neighbor (`Masses::with_adjacent_alignment`).

For the Cu example in the 2018 paper, pass `linear_seed=True` and `endpoint_convergence=True` to `lineb_solve` with a full MEP and the converted `spring` and `endpoint_kappa`. The first flag selects a straight path between the two energy crossings. The second applies the endpoint and perpendicular force tolerances separately. Pass `projected_verlet=True` to select the projected Verlet band integrator.

# Steps, momentum and the turning width

`time_step` is the initial FIRE step. From rest a step moves an image by about `time_step^2 |F|`, with `F` the nudged force in mass-weighted units, and FIRE grows the step from there. The default 0.1 converges the Müller-Brown continuation (barrier of order 100 energy units, coordinates of order one, unit masses) with every other setting at its default. A step of 0.2 and above bends that band until the action gradient points out of the feasible set. A surface with a stiffer action, meaning a larger force over a smaller `sqrt(V - E)`, needs a smaller step.

`max_move` caps the step of one atom when the masses come from `Masses::molecule`, and the Euclidean length of the whole band step when the masses come from `Masses::coordinates`. Zero leaves the step uncapped.

An interior image stays at or above `E + w`. Here `w` is `turning_width` times the height of the highest starting image above `E`, fixed on the first step. A step that would put an image below that floor is retried at a shorter length. Any other error from the surface ends the step and is returned.

The optimizer uses a smooth momentum near a turning point. For an image with energy gap `d = V - E`, its momentum in mass-weighted coordinates is `sqrt(d + hypot(d, w))`. At the turning surface this gives `sqrt(w)`. Equation (12) of Ásgeirsson, Arnaldsson and Jónsson gives zero there. For a width sensitivity check, rerun the same starting band and energy with a smaller positive `turning_width` and compare the optimized coordinates, the period and the rate.

# Clocks and the return turn

Set `with_interpolated_force_clock(true)` in Rust or `interpolated_force_clock=True` in Python to use the parallel projection in Eq. (27) of Ásgeirsson, Arnaldsson and Jónsson (2018). At each prepared image the solver dots the unit tangent of the mass-weighted cubic coordinate spline into `+grad V`. That vector is the force from the inverted potential, defined just before Eq. (27) as `f^p = +grad V`. The band optimizer uses the higher-energy neighboring chord on monotonic energy segments, the rule in the sentence after Eq. (16) on page 102334-5. These two tangent estimates can differ for a curved path at finite image spacing. The clock interpolates the projected forces with a cubic spline in arc length and integrates the resulting one-dimensional motion by velocity Verlet. The period, temperature, equally spaced replicas and rate all use this orbit. In this mode `measured_path` stores the velocity-Verlet return time in `half_period` and in `half_period_dynamics`. The period quadrature and the Runge-Kutta integrator run on the default clock.

The spline force can integrate to nonzero work between the two optimized turning images. The solver launches at rest from the end whose trajectory turns inside the measured interval, locates the first velocity reversal, and orders the replicas in increasing path coordinate on the outgoing half. The opposite turning replica can therefore sit away from its nominal endpoint. The `LinebTurning` value in `turning` records the launch image, the return arc coordinate, the full spline length, the largest Cartesian component of the displacement from the opposite image, and two energy differences measured on the supplied surface. The first is relative to the target energy and the second is relative to the opposite prepared image. Python exposes the same fields as `launch_image`, `path_arc_length`, `return_arc`, `max_cartesian_displacement`, `energy_residual` and `endpoint_energy_difference`. A short orbit can turn away from its nominal endpoint. Report `max_cartesian_displacement` in the input length units. To measure the fraction of the mass-weighted path missed at the return, set `L = path_arc_length` and `s = return_arc`. The fraction is `(L - s) / L` for a launch at image zero and `s / L` for a launch at the last image. Compare the energy residual with the barrier height above the target. At fixed `E`, repeat the path optimization with more images and compare the return geometry, the energy residual and the half period. Increasing the number of replicas on a fixed path leaves the Verlet return turn and its energy unchanged.

For path length `L`, maximum absolute image force `F` and `Q` quadrature pairs per chord, the integration step is `sqrt(L/F)/(64 Q)`. The cubic coordinate spline is parameterized by mass-weighted chord length. Its arc-length map uses `8 Q` Simpson panels per chord. With the interpolated force clock, the dynamics counter is the imaginary-time table: one energy-gradient request for each image plus one at the return point for the energy check. Verlet integration adds no potential requests. After path preparation, the measure counter is the Simpson action integral, plus the two endpoint gradients when `gradient_end_tangents` is set.

On the default clock the inverse time map uses monotone cubic Hermite interpolation. The spline speed comes from the tunneling energy at each quadrature knot and vanishes at both turning points, so the reflected orbit has a continuous velocity at each turn. For comparisons, `with_linear_replica_clock(true)` selects piecewise-linear interpolation on the same time knots. Vary `with_quadrature_pairs` independently of the bead count to check the resolution of the time integral.

# An energy ladder from a minimum energy path

``` rust
let ladder = Continuation::new(delta, images, levels);
let paths = continue_from_mep(&surface, mep.view(), &masses, &config, &ladder)?;
```

The first energy is the highest MEP energy minus `delta`, seeded by the MEP segment between its two crossings of that energy. With `with_linear_seed(true)`, the first path follows the straight line joining the two crossings, as in the Cu(110) example in section II. Each lower energy is `delta` further down and starts from the previous path with both ends walked downhill to the new energy. The MEP has to fall below the lowest energy on both sides of the barrier. A level still running after `max_steps` (1000 by default) is an error.

`path.calls.total_with_seed()` includes the seed for that energy. To measure backend work, use `continue_from_mep_with_observer` with the same arguments and a final closure `|level, path|` returning `Result<(), SaddleError>`. The closure runs after the path converges and before the next energy is seeded. Take a snapshot before the ladder and at each callback to include the work of preparing each seed in its level.

A saved turning-to-turning band can supply another energy ladder. Pass its Cartesian images and tunneling energy to `continue_from_path_with_observer`. A first target equal to the saved energy refines the image resolution. A lower target walks both endpoints along the mass-weighted force before resampling the band. The new ladder counts these seed evaluations.

# The harmonic rate

``` rust
let rate = hqtst_rate(&surface, &path, beads)?;
```

`beads` replicas are placed at equal imaginary times along the path. The ring-polymer Hessian is applied block by block from Hessian-vector products at the `beads / 2 + 1` distinct replicas, and its log-determinant comes from Lanczos with the zero mode and any rigid modes deflated. Without an analytic `hessian_vector` each product is a central difference, so the rate takes `(beads / 2 + 1) (1 + 2 dof)` force calls. `log_rate_over_reactant` gives the projected log flux on the surface's energy zero. For coordinate masses with only the path mode removed, this equals `ln(k Z_r)`. For a free nonlinear molecule, apply the rigid-body factors and reactant normalization in the rate conversion below. On a total energy far from zero, `rate_over_reactant` overflows or underflows while the log stays finite.

For the interpolated rate, the solver eliminates successive bead blocks from the ring Hessian. It retains the closing bead, the permutation direction and any whole-ring rigid directions in a border. The gauge Gram determinant removes the dependence on gauge-vector normalization. Summing the signed pivot inertias gives the number of unstable modes in the projected space. For a fixed molecular size the work grows linearly with the bead count. An ill-conditioned bead pivot selects a dense Householder projection and a symmetric eigensolve.

Select `interpolated_hessian=True` in Python or `RGINSTANTON_LINEB_INTERPOLATED_HESSIAN` in the C solve to interpolate image Hessians onto the ring. In Rust, `hqtst_rate_interpolated_hessian_observed` takes an optional Cartesian displacement and a flag to retain the measured orbit. The `lineb-interpolated-hessian` feature provides this rate. Building the C interface with `--features capi` includes it. The `lineb-oracle` feature enables `lineb-interpolated-hessian`.

For `N` path images with `D` Cartesian degrees of freedom and `P` replicas, image interpolation requests `2 N D` displaced gradients for curvature and `P` replica energies and gradients. The returned `curvature_evaluations` and `bead_evaluations` sum to the rate count. The optional observed orbit uses those same measured replica positions and gradients. C callers can discover `rginstanton_lineb_solve_counted_rate` at link time and read the same fields from `rginstanton_lineb_rate_diagnostics_t`.

To check the image-Hessian approximation, evaluate `hqtst_rate` and `hqtst_rate_interpolated_hessian` on the same `LinebPath` with the same surface and bead count. Subtract the direct result's `log_rate_over_reactant` from the interpolated result's value. Exponentiating this difference gives the ratio of the two fluxes because their common energy zero cancels. Check the mode counts on both results. Increasing the bead count samples the interpolant more densely. Increasing the number of path images supplies additional curvature measurements and also lets the optimized path change.

For an electronic-structure potential, `hqtst_rate_interpolated_hessian_with_step(surface, path, beads, step)` uses the same Cartesian displacement for every atom. Halving the displacement tests the sensitivity of the fluctuation spectrum to gradient noise. The result records `image_hessian_displacement` in the surface's length units and `negative_modes` on the gauge-deflated ring. A first-order instanton has one unstable mode.

The `lineb-interpolated-hessian` feature gates `cartesian_image_hessian(surface, cartesian, step)`, which measures one Cartesian energy Hessian. The default build enables that feature, and `--features capi` pulls it in. It evaluates the positive and negative displacement along each coordinate in one ordered batch. Each column contains the central gradient difference divided by twice the displacement. The resulting Cartesian Hessian is unsymmetrized.

`hqtst_rate_from_image_hessians(surface, path, beads, blocks)` takes one Cartesian energy Hessian per path image in path order. Evaluate each block at the corresponding row of `path.cartesian`, using the same Cartesian axes and atom order. For a free molecule these rows contain the aligned geometries. If an external calculator rotates a molecule to its own axes, rotate the Hessian back to the axes of that row before supplying it. The library mass-weights the blocks and interpolates them onto the ring. It issues `beads` additional geometry requests for the replica energies. Measure the cost of the supplied blocks at their provider. For finite differences the count is `2 * dof * images + beads` geometry requests. A surface implementing `PointSurface::eval_batch` can evaluate the independent displacements for each image and the replica energies in parallel. Return the results in input row order.

# Python and the C ABI

`rginstanton.lineb_solve(surface, positions, atom_masses, energy, opt_tol, perp_tol, molecular=False, max_steps=1000, beads=0, ...)` runs the path and any requested rate calculation. `positions` is `(n_images, 3N)`. `atom_masses` is one mass per atom. The callback receives a matrix with one Cartesian geometry per row and returns the associated energy vector and gradient matrix. A calculator exception propagates. An unconverged search raises with the C status.

Pass `batch_surface=True` when `surface` can evaluate a matrix of Cartesian geometries. A callback receives an array of shape `(rows, 3N)` and returns energies of shape `(rows,)` and gradients of shape `(rows, 3N)`, in input order. Independent band, quadrature and curvature evaluations can use multiple rows. Adaptive queries can still use a single row. The reported call counts count geometries.

``` c
rginstanton_lineb_config_t cfg;
rginstanton_lineb_config_default(opt_tol, perp_tol, &cfg);
rginstanton_lineb_result_t out;
rginstanton_status_t st = rginstanton_lineb_solve(
    &cfg, n_images, n_atoms, positions, atom_masses, molecular,
    energy, max_steps, beads, surface, user, optimized, &out);
```

Positions are contiguous image, atom, xyz. `beads` 0 returns the path only and leaves `log_rate_over_reactant` as NaN. An unconverged search returns `RGINSTANTON_STALLED` after writing the last images. Read `rginstanton_last_error()` on the calling thread for the force residuals and their tolerances when the iteration budget is exhausted. See [the native consumer guide](guide.md) and [the C example](../tests/c/lineb_abi.c).

For a surface with fixed substrate atoms, pass the coordinates and masses of the mobile atoms to the solver and reconstruct the full geometry in the surface callback. Use identical substrate coordinates, mass conventions and energy zeros when comparing barriers or rates. Record the image count, the bead count, both force tolerances and the temperature estimator with each result.

# Orbit residual and the rate in inverse seconds

Repeat the calculation at fixed tunneling energy with more path images and more ring replicas independently. The images determine the spatial path. The replicas sample that path in imaginary time. Record the quadrature temperature at each image resolution. Compare different replica counts at the same path and period to isolate the ring discretization.

For a ring of `P` Cartesian configurations over a full period `tau`, let `dt = tau / P`. With energies, masses, lengths and times in a consistent unit system, the discrete stationarity residual at atom `i` and bead `j` is

    R[j,i] = grad_V(x[j])[i] + m[i] * (2*x[j,i] - x[j-1,i] - x[j+1,i]) / dt**2

Request `return_orbit=True` when calling `lineb_solve` with a positive `beads` value. The optional `LinebOrbit` returned as `result.orbit` contains `positions` and `gradients`, both shaped `(beads, 3 * n_atoms)`. Each returning bead has the exact coordinates of its outbound partner. With bead Hessians the solver reuses the outbound measurement. With interpolated image Hessians it requests the full ring in one batch, so an exact-coordinate cache can serve the repeated geometries. `orbit.max_abs_residual` and `orbit.rms_residual` are in energy per length. `orbit.max_bead` and `orbit.max_coordinate` are zero-based. A path-only solve returns `None`. The rate evaluation count is the same with or without the observations.

The C entry point `rginstanton_lineb_solve_counted_orbit` accepts a nullable `rginstanton_lineb_orbit_t`. Each supplied coordinate or gradient buffer must hold `beads * 3 * n_atoms` doubles. A caller requesting only the summary may leave both buffer pointers null. In Rust, use `hqtst_rate_with_orbit` to obtain the rate and its `LinebRateOrbit`.

Wrap both neighbor indices around the ring. Use the physical Cartesian energy gradient at each stored bead and restrict the check to mobile coordinates. Report the maximum absolute component and the RMS residual in force units. Inspect the turning-point beads individually. A stable logarithmic prefactor and one unstable mode can coexist with a large turning-point residual.

The rate uses adjacent beads to normalize translation around the periodic orbit. For mass-weighted coordinates `q`, the squared length in the prefactor is the sum of `|q[j] - q[j-1]|^2` over the full ring. The same differences define the direction removed from the fluctuation determinant. When comparing with Eq. (8) of Ásgeirsson et al., record the indexing convention. The printed expression uses the displacement from bead `j-1` to bead `j+1`. This spans two time intervals, so a centered estimate of displacement per interval includes a factor of one half before squaring.

For a system with coordinate masses and no rigid-body projection, subtract the log of the reactant partition function on the same energy origin and convert the resulting rate to inverse seconds.

For an unconstrained nonlinear molecule, `log_rate_over_reactant` is the log flux with translations, rotations and the path mode projected out of the fluctuation determinant. To obtain a single-channel unimolecular rate in inverse seconds, use the same energy origin for the ring and the reactant electronic energy $E_r$. Write $L$ for `log_rate_over_reactant`. For $P$ beads, inverse temperature $\beta$, and a native time unit of $t_0$ seconds, the conversion is

$$\begin{aligned} \ln k = {}& L + \beta E_r - \ln Q_{\mathrm{vib},r}^{(P)} \\ &+ 6\ln P + \frac{1}{2}\ln(\det I_{\mathrm{ring}}/\det I_r) \\ &- \ln t_0. \end{aligned}$$

Here $Q_{\mathrm{vib},r}^{(P)}$ is the finite-bead harmonic partition function of the internal reactant modes. The six rigid directions each contribute a free-ring spring factor of $1/P$ in the reactant. Translation cancels at equal total mass. Compute the ring inertia about the common center of mass with each bead weighted by $1/P$. Apply symmetry and equivalent-path multiplicities for the physical channel. Linear molecules and constrained systems require the rigid-mode count and partition functions appropriate to their geometry.

# Troubleshooting

An unconverged search returns `RGINSTANTON_STALLED` in C and raises that status in Python, after writing the last images. `rginstanton_last_error()` on the calling thread reports the force residuals and the tolerances when the iteration budget is exhausted. Raise `max_steps` or loosen the two tolerances and run again from the same seed. A stiff action needs a smaller `time_step` than 0.1.

The band needs at least three images and one mass per coordinate. `Masses::molecule` needs at least two atoms. `beads` is 0 for the path, or at least 2 for the rate. `turning_width` lies strictly between zero and one. `spring`, `time_step`, `hbar` and `boltzmann` are finite and positive. `opt_tol`, `perp_tol` and `max_move` are finite and non-negative. A vanishing endpoint force has no equipotential direction, and the step returns that error.

If the return turn misses the opposite image, report `max_cartesian_displacement` and the missed-arc fraction, then repeat at the same `E` with more images. More replicas on a fixed path leave that Verlet turn where it is. If `rate_over_reactant` overflows, keep `log_rate_over_reactant`.

# Next

The [install guide](guide.md) builds the Rust example, the C consumer and the Python wheel, and records the printout of [examples/eckart.py](../examples/eckart.py). The [Host-stepped LI-NEB](line-neb.md) page is the host-stepped action. The [API reference](reference.md) lists callback shapes, the counted entry points and the configured solve. The [eOn LI-NEB job](https://eondocs.org/user_guide/lineb) is the `CON` input, the Morse barrier and the `[Lineb]` keys that map onto the controls above. The C consumer checked in the repository is [the C example](../tests/c/lineb_abi.c).
