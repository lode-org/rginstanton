# Reference values

The quantum-path units of [GPRidge](https://github.com/TheochemUI/gpridge)
(`gpr/quantum`) were written in C++ before they moved here. The programs in
this directory call them on fixed inputs and print what they return; the tests
next to them repeat each calculation in Rust and compare every number.

## Files

- `NAME.cpp`: a program that includes the C++ units and writes inputs and
  results.
- `NAME.txt`: its output. Each line holds a key, the number of rows, the number
  of columns and the entries row by row with 17 significant digits, which
  restores every double exactly.
- `NAME.rs`: the same calculation with this crate.
- `emit.hpp`, `read.rs`: the two ends of the text format.
- `process.hpp`: a small Gaussian process, the model of the searches in `gp`,
  `arcs` and `paths`. `../common/gaussian_process.rs` is the same in Rust.
- `published.txt`: tangents of the bands in `bands.txt` from the public code of
  Zhang et al., J. Chem. Theory Comput. 21, 7517 (2025),
  doi:10.1021/acs.jctc.5c00673, written by `published_tangents.py`. GPRidge
  takes each link's derivative at its first image, that code at the image
  itself, and this crate follows the published code.

## How the values were made

| | |
|---|---|
| GPRidge | 1.5.4, commit `834b077b86319674bafd70fde6335c6ce4e3edb7` |
| Eigen | 3.4.1 |
| Compiler | g++ 15.2.0, `-std=c++20 -O2`, x86-64 |

`baths.txt` was made later, from GPRidge commit `aee1b62cbd9a00378138b9f7459b0524cdfdc3b4`,
with g++ 13.3.0 and Eigen 3.4.0
(`EIGEN_WORLD_VERSION` 3, `EIGEN_MAJOR_VERSION` 4, `EIGEN_MINOR_VERSION` 0),
still at `-std=c++20 -O2`. Its three rows below are the release run
`cargo +1.89.0 test --locked --offline --release --features capi,rgpot --test reference -- --nocapture`.

To make them again, or to add a program:

```sh
sh tests/reference/generate.sh PATH_TO_GPRIDGE PATH_TO_EIGEN_INCLUDE [NAME...]
cargo test --release --test reference -- --nocapture
```

`geodesics` was compiled with g++ 13.3.0 and Eigen 3.4.0, `-std=c++20 -O2`.

The second command prints the agreement of each unit. `gp` includes headers of
the whole library, so it needs the complete source tree with its subprojects:

```sh
git clone --branch v1.5.4 https://github.com/TheochemUI/gpridge
(cd gpridge && meson subprojects download)
```

The published tangents come from
[i-pi-GPR-LINEB](https://github.com/Phyzch/i-pi-GPR-LINEB) at commit
`22125fd06dba5217d75942056fbd5af32f626098`:

```sh
uv run --with numpy python tests/reference/published_tangents.py \
    PATH_TO/ipi/utils/nebinstool.py >tests/reference/published.txt
```

## Agreement

The largest difference of any entry, divided by the largest entry of the
matrix it belongs to (by the entry itself for the soft modes). Logarithms are
compared by their plain difference, which is the relative difference of the
determinant, weight or rate they stand for. The stationary bands and paths were
found independently, each to its own tolerance.
`GPArcTailOptimizer` cannot reduce the forces below the noise of its process
and is stopped at 6e-7; the loop found here with a process is compared with
that search and with the loop of the exact model. From one start GPRidge gives
up at a force of 0.04 (`fixed.2.refused` in `arcs.txt`), and this crate finds
the loop.

The residuals that the geodesic search drives to zero are compared by their
plain difference, because both are rounding error. The recorded thermal period
comes from a bisection that stops at a residual of 2e-13 of the period, and
this crate takes the root by Brent's method. The energy at the end of a
harmonic tail falls exponentially with its duration, so its two values are
compared within twice that residual. The durations, times and actions are in
the table.

`MolecularBlockRate` and this crate hold the phase of a ring on a plane;
`MolecularRingRate` leaves out the eigenvector next to it, and the test
converts its rates. `InstantonRatePosterior` leaves it out too and
differentiates the length of the ring where the rate has its speed, the root of
the summed squares of the links. It is compared with the plane and the speed
put in. With the speed alone its change of `ln k` approaches the one here with
the time step: the two differ by 3.5e-3 at 16 links and by 1.7e-4 at 32. As it
is, they differ by 0.10 at both (`change_by_length` in `ring_rates.txt`).

| Unit | Values | Largest relative difference |
|---|---|---|
| `exactSegment` | 349 | 1.2e-15 |
| `frequencyFittedKinetic` | 30 | 1.1e-15 |
| `HarmonicReference` | 72 | 3.3e-16 |
| `stationaryBathReference` | 16 | 9.2e-16 |
| `boundedStationaryBathReference` | 32 | 1.2e-14 |
| `gaussian::Factorization`, restriction, density ratio | 156 | 3.5e-14 |
| `GaussianTwistedTrace` | 4 | 1.1e-14 |
| `GaussianTwistedRestriction` | 697 | 2.9e-14 |
| `nodalCurvatureRateInfluence` | 46 | 6.4e-15 |
| `ArcTailAction` | 84 | 4.5e-16 |
| `PositiveArcAction` | 84 | 3.8e-16 |
| `PositiveArcAction::referenceModalGreen` | 50 | 4.4e-16 |
| `ArcTailForceGradient`, products | 105 | 4.2e-16 |
| `ArcTailForceGradient`, differences | 21 | 3.7e-17 |
| `referenceForceGradientQuadratic` | 8 | 1.5e-16 |
| `ArcTailNewton`, both durations | 58 | 9.6e-15 |
| `IndexTargetedArc` | 4 | 0 |
| `ArcTailOptimizer` | 69 | 5.2e-13 |
| `FixedTimeArc` | 819 | 5.7e-14 |
| `ReflectionEvenBand` | 22 | 0 |
| `HarmonicPathCorrection` | 60 | 6.4e-15 |
| rate of a `FixedTimeArc` | 105 | 3.2e-14 |
| `SaddleFamilyRate` | 9 | 3.6e-15 |
| `ConstrainedFamilyRate` | 7 | 1.6e-14 |
| `ConstrainedQuantumProfile` | 6 | 2.2e-15 |
| `MolecularGeometry` | 326 | 4.4e-15 |
| `MolecularBlockRate` | 6 | 9.9e-14 |
| `MolecularRingRate` | 108 | 4.9e-14 |
| `InstantonRatePosterior` | 1452 | 5.4e-13 |
| `RingCentroidSpread` | 45 | 3.4e-13 |
| `JacobiAction` | 10 | 1.4e-16 |
| `LineIntegralNEB`, both quadratures and scaled forces | 132 | 3.7e-16 |
| `LineIntegralNEB`, smoothed forces and schedule | 48 | 2.5e-16 |
| `lineIntegralENOTangents` | 75 | 3.7e-15 |
| published tangents | 180 | 2.0e-15 |
| `LineIntegralString` | 88 | 2.8e-16 |
| `reparameterizeLineIntegralString` | 21 | 0 |
| `restoreLineIntegralInterior` | 70 | 0 |
| `lineIntegralOrbit` | 24 | 0 |
| stationary bands, trapezoid | 38 | 9.2e-12 |
| stationary bands, linear potential | 38 | 5.3e-11 |
| `optimizeGPLineIntegralNEB`, exact model | 26 | 2.8e-10 |
| `optimizeGPLineIntegralNEB`, Gaussian process | 26 | 2.9e-9 |
| `selectGPBandNodes` | 6 | 0 |
| `GPArcTailOptimizer`, exact model | 104 | 1.4e-12 |
| `GPArcTailOptimizer`, Gaussian process | 68 | 3.9e-7 |
| `GPArcTailOptimizer`, start that GPRidge gives up | 68 | 1.9e-13 |
| `NativeGPPath`, search | 49 | 1.7e-13 |
| `NativeGPPath`, calibrated model | 28 | 3.9e-11 |
| `PotentialPath`, actions and links | 156 | 2.4e-16 |
| `PotentialPath`, search | 49 | 4.4e-15 |
| `ReflectedPotentialPath`, action | 7 | 2.4e-16 |
| `ReflectedPotentialPath`, search | 76 | 5.5e-12 |
| `TwistedConstraintNewton` | 54 | 2.1e-14 |
| `AmplitudeContinuation` | 165 | 3.1e-15 |
| `HarmonicTurningTail` | 28 | 1.4e-14 |
| `scaledBesselI0`, `softModePartition` | 25 | 1.7e-15 |
| `shiftedLogDetPlus` | 2 | 5.5e-13 |
| `stochasticLogDet`, against `rgmin::slq` | 2 | 1.8e-15 |
| geodesic regrid | 16 | 4.0e-17 |
| geodesic mesh retraction | 73 | 7.1e-16 |
| sphere energy projection | 9 | 9.5e-17 |
| zero-energy geodesic residual and step | 144 | 8.3e-16 |
| zero-energy geodesic search | 28 | 5.9e-16 |
| thermal period and seed | 45 | 1.7e-13 |
| geodesic proposal trust | 23 | 3.5e-16 |
| `HarmonicBathResponse` | 24 | 1.7e-16 |
| `RingBathKernel` | 201 | 1.7e-16 |
| `GaussianInfluenceFunctional` | 15 | 5.4e-15 |
