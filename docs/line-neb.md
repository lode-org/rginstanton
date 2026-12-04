This page drives the fixed-energy band one step at a time from Rust. The `line_neb` module seeds a band from an index-one saddle, evaluates the abbreviated action, exposes each quick-min step to the caller, and integrates the motion along a converged path. The [LI-NEB tutorial](lineb.md) covers `lineb_solve` and `LinebSession`, which run the whole optimization in one call and also return the period and the rate.

# What the module computes

At a fixed energy `E` below the barrier, the optimal JWKB tunnelling path between two classical turning points minimizes the abbreviated action. Ásgeirsson, Arnaldsson, and Jónsson, J. Chem. Phys. 148, 102334 (2018), <doi:10.1063/1.5007180>, find that path with a line-integral extension of the nudged elastic band (LI-NEB). The band itself is the nudged elastic band as practised in Goswami, MethodsX 16, 103899 (2026), <doi:10.1016/j.mex.2026.103899>, and Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026), <doi:10.3389/fchem.2026.1807063>.

Coordinates are mass scaled by a `MassMetric`: a position is a `MetricPoint`, a displacement is a `MetricTangent`, and a force is a `MetricCovector`. The weight `xi_i` covers every image, both endpoints included, so `fixed_energy_action` is the trapezoid

``` text
q_i  = sqrt(m) x_i
xi_i = sqrt(2 (E_i - E)) / hbar
S    = sum_i (xi_i + xi_{i+1}) |q_{i+1} - q_i| / 2
```

An endpoint at `E` is a turning point with zero weight. An endpoint above `E` keeps its weight. An endpoint below `E` is refused with `SaddleError::Invalid`, and so is an interior image at or below `E`. On three images at unit spacing with energies 4, 2, and 4 and a fixed energy of 1 the action is `sqrt(6) + sqrt(2)`. `fixed_energy_action_force` is its negative gradient on the interior images; the endpoint weights enter those rows through the two end segments. The trapezoid divides the integrand by `hbar`. The [Theory and comparison](theory.md) page keeps `hbar` outside `W` and forms the probability as `exp(-2 W / hbar)`. With the default `hbar = 1` the printed action equals `W`, so a change of `hbar` is applied in one of those two places.

# When to use it

Pick this module when the host owns the loop: it counts its own force calls, checkpoints the band between steps, stops on its own criterion, or passes a `BandSurface` into each `LineNebSession::step`. `LineNebSession::step` takes one optimizer step and returns. In the published run the first step evaluates all nine images twice (18 surface rows) and each later step evaluates them once (9 rows). The quick-min step evaluates again when the accepted point differs from the last point it evaluated. The session has no run loop and no force budget.

Pick `lineb_solve` or `LinebSession` from the [LI-NEB tutorial](lineb.md) when one call should optimize the path, measure the period and temperature, and build the harmonic quantum transition-state rate. Those entry points are also the ones bound in C and Python. The `line_neb` module is Rust only.

# Prerequisites

- The Rust crate from [the install guide](guide.md), and `ndarray` 0.17 for the arrays.
- A surface that implements `BandSurface`. Its `eval` receives one image per row and fills one energy per image and one Cartesian gradient row per image.
- For `fixed_energy_mep_seed`: an index-one saddle, its unstable mode, and the saddle energy. A climbing image of a band relaxed from an image dependent pair potential (IDPP) path gives both (Smidstrup, Pedersen, Stokbro, and Jónsson, J. Chem. Phys. 140, 214106 (2014), <doi:10.1063/1.4878664>).
- One positive finite mass per coordinate. A host with `3N` coordinates repeats each atomic mass three times.

# A minimal Rust example

The surface is the two-dimensional double well `V(x, y) = (x^2 - 1)^2 + y^2`. Its saddle sits at the origin with `V = 1`, and the unstable mode points along `x`. The example tunnels at `E = 0.25` with masses 1 and 2, the values the double-well tests in [tests/line_neb.rs](../tests/line_neb.rs) use.

``` rust
use ndarray::{Array1, Array2, ArrayView2, array};
use rginstanton::{
    BandSurface, FixedEnergySeed, FixedEnergyTrajectory, LineNebConfig, LineNebSession,
    LineNebStatus, SaddleError, fixed_energy_mep_seed,
};

/// V(x, y) = (x^2 - 1)^2 + y^2, saddle at the origin with V = 1.
struct DoubleWell;

impl BandSurface for DoubleWell {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (i, row) in positions.outer_iter().enumerate() {
            let (x, y) = (row[0], row[1]);
            energies[i] = (x * x - 1.0).powi(2) + y * y;
            gradients[(i, 0)] = 4.0 * x * (x * x - 1.0);
            gradients[(i, 1)] = 2.0 * y;
        }
        Ok(())
    }
}

fn main() -> Result<(), SaddleError> {
    let target = 0.25;
    let masses = array![1.0, 2.0];

    // 1. Seed nine images from the saddle down to V = E on both sides.
    let seed = fixed_energy_mep_seed(
        &DoubleWell,
        array![0.0, 0.0].view(),
        array![1.0, 0.0].view(),
        masses.view(),
        FixedEnergySeed::default()
            .with_saddle_energy(1.0)
            .with_target_energy(target)
            .with_images(9)
            .with_max_evaluations(20_000),
    )?;
    // Bow the interior images off the axis so the session has work to do.
    let mut seed = seed;
    let last = seed.nrows() - 1;
    for i in 1..last {
        let fraction = i as f64 / last as f64;
        seed[(i, 1)] = 0.18 * (std::f64::consts::PI * fraction).sin();
    }

    // 2. Configure the session and 3. step it until it converges.
    let config = LineNebConfig::default()
        .with_energy(target)
        .with_masses(masses.clone())
        .with_spring_k(0.4)
        .with_endpoint_kappa(1.5)
        .with_force_tol(2.0e-6)
        .with_time_step(0.03);
    let mut session = LineNebSession::new(config, seed)?;
    let mut rows = 0;
    let report = loop {
        let report = session.step(&DoubleWell)?;
        rows += report.surface_rows;
        if report.status == LineNebStatus::Converged {
            break report;
        }
        if rows > 80_000 {
            return Err(SaddleError::Invalid("host force budget exhausted".into()));
        }
    };
    println!(
        "converged after {} steps ({} surface rows), action {:.6}",
        report.iteration, rows, report.action
    );

    // 4. Integrate the motion on -V along the converged path.
    let path = session.positions();
    let trajectory = FixedEnergyTrajectory::from_images(&DoubleWell, &path, masses.view())?;
    let period = trajectory.period(1.0e-3, 1_000_000)?;
    println!("period {period:.6}, temperature {:.6} (hbar = k_B = 1)", 1.0 / period);
    Ok(())
}
```

Built against this release, the program prints

``` text
converged after 941 steps (8478 surface rows), action 1.248581
period 4.017039, temperature 0.248940 (hbar = k_B = 1)
```

The converged path lies on `x`, where the mass is 1, and the images in the example bow off that line only so the session has work to do. The exact action of this barrier along `x`, between its turning points `x = +/- 1/sqrt(2)`, is 1.30102. The one-dimensional integral of `ds / sqrt(2 (V - E))` between those turning points is the half period, 2.00215, the time of one crossing. The exact period is twice that integral, 4.00431, as `tau(E) / 2 = -dW/dE` on the [Theory and comparison](theory.md) page. The printed period 4.017039 is `FixedEnergyTrajectory::period` of the spline, which is also twice the time of one crossing. The nine-image trapezoid sits below the exact action because the weight `sqrt(2 (V - E)) / hbar`, with `hbar = 1`, rises as a square root from each turning point. The trapezoid chords lie under that square-root weight, so the sum sits below the integral. More images close that gap.

# Step by step

## 1. Seed the band

`fixed_energy_mep_seed` starts from the saddle and its unstable mode. Each branch follows the mass-scaled force down from the saddle, places images at equal energy drops by bracketing, and both branches are resampled to equal arc length. The returned band has `images` rows in physical coordinates, and both of its ends lie on `V = E`.

`FixedEnergySeed` is non-exhaustive: build it with `Default` and `with_saddle_energy`, `with_target_energy`, `with_images`, and `with_max_evaluations`. The default energies are equal and are refused until both are set. A spent budget is `SaddleError::Invalid` with a message that starts `work budget exhausted`.

The opening step off the saddle, and the first bracket of each energy slice, is the square root of machine epsilon times a distance along the path. The opening step uses the distance from the saddle, along the mode of that branch, at which the energy has fallen by a tenth of the first energy drop. A slice uses the distance between the last two images already placed on its branch. Both are measured on the surface in mass-scaled coordinates, so translating the saddle and the surface together leaves the seed unchanged, and a change of length unit scales the step with the coordinates. A mode along which the energy never falls to that level is `SaddleError::Invalid`. The step is fixed for a given saddle, mode, masses, and `FixedEnergySeed`.

On the double well the seed is the minimum-energy path along `x`, which is already the tunnelling path, so a session started on it converges in one step and records 18 surface rows.

## 2. Configure the session

`LineNebConfig` is non-exhaustive. Start from `LineNebConfig::default` and chain the `with_*` setters listed in the parameter list below. `LineNebSession::new` takes the configuration and the band in physical coordinates. It refuses fewer than three images, a mass count that differs from the coordinate count, a coincident pair of neighbouring images, and a spring constant, restraint, force tolerance or time step that is not positive and finite.

## 3. Step the session

`LineNebSession::step` takes one global quick-min step with a fixed time step, the eOn variant (Goswami et al., eOn v2.9.0.1 (2026), <doi:10.5281/zenodo.18529496>). In the published run the first step passes 18 image rows and each later step passes 9, because the quick-min step evaluates the band again when the accepted point differs from the last evaluated point. The host decides when to stop, and `LineNebReport::surface_rows` is the number of image rows this step passed to the surface, so the host can keep its own force budget as the example does.

Each interior image moves under the action force perpendicular to the improved tangent of Henkelman and Jónsson, J. Chem. Phys. 113, 9978 (2000), <doi:10.1063/1.1323224>, plus a uniform spring along it. When the two neighbour energies are equal the weighted tangent points along the secant from the previous image to the next, so on a plateau of three equal energies that secant is used unscaled. Each endpoint moves under the spring perpendicular to its own force and a restraint `endpoint_kappa (E_end - E)` along that force.

`LineNebSession::positions` returns the current band, endpoints included. `LineNebSession::iteration` counts completed steps, and `LineNebSession::config` returns the configuration.

## 4. Read the report

`LineNebReport` describes the band after the step:

`status`\
`LineNebStatus::Converged` when all three maxima are within `force_tol`, otherwise `LineNebStatus::Running`.

`max_interior_perpendicular`\
Largest absolute component of the transverse action force on the interior images.

`max_interior_spring`\
Largest absolute component of the tangential spring force on the interior images.

`max_endpoint_optimized`\
Largest absolute component of the endpoint force, projected spring plus restraint.

`action`\
Abbreviated action after the step.

`iteration`\
Steps completed, counting this one.

`surface_rows`\
Image rows passed to `BandSurface::eval` this step.

With one coordinate per image the transverse force is zero by construction and the endpoints can already sit on `E`, so the spring residual is what keeps an unevenly spaced band from stopping early.

## 5. Choose the endpoint policy

Equations 19 to 22 of Ásgeirsson, Arnaldsson, and Jónsson define the endpoint steepest descent direction. The session works in mass-scaled coordinates, with `f_hat` the unit mass-scaled force and `g_sp` the spring:

``` text
q       = sqrt(m) x
force_q = -grad V / sqrt(m)
f_hat   = force_q / |force_q|
g_sp    = k (q_neighbour - q_end)
g_opt   = g_sp - (g_sp . f_hat) f_hat
          + endpoint_kappa (V(q_end) - E) f_hat
```

The projection removes the spring component along the mass-scaled force, which is the direction normal to the isoenergy contour. The positive sign on the last term moves an endpoint above `E` along `f_hat`, which lowers its energy. Below `E` the negative energy difference reverses that direction and raises the energy. In both cases the endpoint returns to the contour `V = E`.

Set the session policy with `with_endpoint_below_energy`:

- `EndpointBelowEnergy::Restrained` is the default and follows the paper's scheme. The session gives an endpoint below `E` zero action weight, as at a turning point, while the restraint returns it to the contour. The session continues, and `LineNebReport::action` equals `fixed_energy_action` again when both endpoints are at or above `E`. A converged restrained session can still sit slightly below `E` when the band approaches the contour from below, because convergence tests the force residual rather than the energy. `fixed_energy_action` then still returns `SaddleError::Invalid`.
- `EndpointBelowEnergy::Strict` stops immediately and never substitutes a turning point weight. It returns `SaddleError::Invalid`, so the error enum is unchanged. The message names the endpoint (`first` or `last`), the signed difference `V - E`, and the one-based session step. `LineNebEndpointViolation` carries those three fields, `LineNebSession::endpoint_violation` reads them, and `LineNebEndpointViolation::from_error` recovers them from the error. The failed step leaves the stored band in place, and a retry starts from that band with the quick-min velocity reset.

## 6. Integrate along the path

`FixedEnergyTrajectory` splines a converged path in mass-weighted coordinates from a `MassMetric` and integrates the motion on the inverted potential along it, the dynamics Ásgeirsson, Arnaldsson, and Jónsson use to find the temperature at which the path is an instanton. `FixedEnergyTrajectory::from_gradients` takes positions and gradients the host already has. `FixedEnergyTrajectory::from_images` calls the surface once per image. `from_gradients` requires finite positions and gradients and positive finite masses, and returns `SaddleError::NonFinite` or `SaddleError::Invalid` rather than building a path from a bad input. `from_images` runs the checks that need only positions and masses (shape, finiteness, positive masses, nonzero arc length) before its first surface call, so a surface is never evaluated on input it would refuse.

Both splines are a `Spline` with `SplineEnds::Natural`, zero curvature at the end knots; string reparametrization keeps the not-a-knot spline. `Spline::new` with `SplineEnds::NotAKnot` uses the same knot, shape, and finiteness checks as `SplineEnds::Natural` and returns the same typed error. `Spline::sample` returns a `SplineSample` with the value and the first two derivatives.

`half` takes a fixed time step and a step budget. It runs from the left turning point until the path ends or the velocity turns back. The returned vector starts with that turning point and then holds one `TrajectoryPoint` per step, so its length is the number of steps plus one. Each point carries the time, the normalized arc and its velocity. `period` is twice the time of that half trajectory, and `arc_at_time` interpolates the arc between stored points. A spent step budget is `SaddleError::Invalid` with a message that starts `work budget exhausted`. The period is the imaginary-time period of the orbit, so the path is an instanton at the temperature `hbar / (k_B period)`, the value the example prints with both constants set to one.

# Parameters

Each field has a setter named `with_` followed by the field name, for instance `with_spring_k`. `LineNebConfig` starts from `LineNebConfig::default()`:

`energy`, default 0\
Fixed tunnelling energy `E`.

`masses`, default `None` (unit mass on every coordinate)\
One positive mass per physical coordinate.

`spring_k`, default 1\
Uniform spring constant in the mass-scaled chart.

`endpoint_kappa`, default 1\
Coefficient of the endpoint energy restraint.

`force_tol`, default 1e-3\
Tolerance on each of the three report maxima.

`time_step`, default 0.1\
Fixed time step of the eOn quick-min variant.

`reduced_planck`, default 1\
Reduced Planck constant in the host's units.

`endpoint_below_energy`, default `EndpointBelowEnergy::Restrained`\
Policy for an endpoint below `E`.

`FixedEnergySeed` starts from `FixedEnergySeed::default()`:

`saddle_energy`, default 0 (must be set)\
Energy at the index-one saddle.

`target_energy`, default 0 (must be set below the saddle)\
Energy both branches descend to.

`images`, default 9\
Images on the joined path, both ends included, at least 3.

`max_evaluations`, default 10,000\
Surface calls shared by every slice on both branches.

The defaults are values in units where `hbar = 1`. A host in other units sets every field it relies on.

# Units

None are prescribed. Positions, energies, masses, `hbar`, the spring constant, the restraint, and the time step form one consistent system: `hbar` has units of energy times time, the spring maps a mass-scaled displacement to an action-gradient force, and `endpoint_kappa` times an energy has those same force units.

# Troubleshooting

Every failure is a `SaddleError`:

- `SaddleError::Invalid` from `fixed_energy_mep_seed` with the message `fixed-energy MEP seed input is inconsistent`: fewer than three images, mismatched saddle, mode and mass lengths, a mass that is not positive and finite, or a target energy that is non-finite or that sits at or above the saddle energy. The default seed energies trigger it until both are set.
- `SaddleError::Invalid` from `fixed_energy_mep_seed` with the message `fixed-energy MEP seed mode must be nonzero`: the mode has zero length.
- `SaddleError::Invalid` starting `work budget exhausted`: the seed or `FixedEnergyTrajectory::half` used its budget. Raise `max_evaluations` or the step budget, or take a larger trajectory time step.
- `SaddleError::Invalid` when the energy along the mode never falls to the length-scale level, or a slice meets a stationary point or never crosses its level: check the saddle, the mode and the saddle energy.
- `SaddleError::Invalid` from `fixed_energy_action`: an endpoint below `E`, an interior image at or below `E`, a segment of zero length, or a mass or reduced Planck constant that is not positive and finite.
- `SaddleError::Invalid` naming the `first` or `last` endpoint: a strict session found that endpoint below `E`. Read `LineNebSession::endpoint_violation`, then retry, lower the time step, or switch to the restrained policy.
- `SaddleError::Shape` from the session: fewer than three nonempty images, or a mass array whose length differs from the coordinate count. `fixed_energy_action` returns that `SaddleError::Shape`. It also returns `SaddleError::Shape` when the energy length differs from the band. `fixed_energy_action_force` returns the `SaddleError::Shape` errors of `fixed_energy_action`, and `SaddleError::Shape` when a gradient array differs in shape from the positions. `FixedEnergyTrajectory::from_gradients` returns `SaddleError::Shape` for that gradient mismatch. `FixedEnergyTrajectory` returns `SaddleError::Shape` for fewer than two nonempty images.
- `SaddleError::NonFinite`: a position, energy or gradient is not finite, a target energy passed to `fixed_energy_action` is not finite, or the action or its force overflowed. A non-finite mass is `SaddleError::Invalid` from `fixed_energy_action`, `fixed_energy_mep_seed` and `LineNebSession::new`. `FixedEnergyTrajectory::from_gradients` and `from_images` return `SaddleError::NonFinite` with the label `fixed-energy path masses` for a non-finite mass, and `SaddleError::Invalid` when a mass is zero or negative. `MassMetric::coordinates` returns `SaddleError::NonFinite` with the label `mass` for a non-finite mass, and `SaddleError::Invalid` when a mass is zero or negative.
- `SaddleError::Solver`: the quick-min optimizer failed inside `step`.

A session that keeps reporting `LineNebStatus::Running` is still a valid band. Lower `time_step` for a stiff action, or loosen `force_tol`.

# Next

The [LI-NEB tutorial](lineb.md) runs the same optimization in one call and adds the rate. [Theory and comparison](theory.md) derives the period and the temperature from the action. The [API reference](reference.md) lists every entry point. The tests in [tests/line_neb.rs](../tests/line_neb.rs) exercise each behaviour on this page.
