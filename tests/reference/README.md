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

## How the values were made

| | |
|---|---|
| GPRidge | 1.5.4, commit `834b077b86319674bafd70fde6335c6ce4e3edb7` |
| Eigen | 3.4.1 |
| Compiler | g++ 15.2.0, `-std=c++20 -O2`, x86-64 |

To make them again, or to add a program:

```sh
sh tests/reference/generate.sh PATH_TO_GPRIDGE PATH_TO_EIGEN_INCLUDE [NAME...]
cargo test --release --test reference -- --nocapture
```

The second command prints the agreement of each unit.

## Agreement

The largest difference of any entry, divided by the largest entry of the
matrix it belongs to (by the entry itself for the soft modes).

| Unit | Values | Largest relative difference |
|---|---|---|
| `exactSegment` | 349 | 1.2e-15 |
| `frequencyFittedKinetic` | 30 | 1.1e-15 |
| `HarmonicReference` | 72 | 2.9e-15 |
| `gaussian::Factorization`, restriction, density ratio | 156 | 5.4e-14 |
| `GaussianTwistedTrace` | 4 | 1.2e-15 |
| `GaussianTwistedRestriction` | 697 | 2.9e-14 |
| `nodalCurvatureRateInfluence` | 46 | 6.4e-15 |
| `ArcTailAction` | 84 | 4.5e-16 |
| `PositiveArcAction` | 84 | 3.8e-16 |
| `PositiveArcAction::referenceModalGreen` | 50 | 4.4e-16 |
| `ArcTailForceGradient`, products | 105 | 4.2e-16 |
| `ArcTailForceGradient`, differences | 21 | 3.7e-17 |
| `referenceForceGradientQuadratic` | 8 | 1.5e-16 |
| `ArcTailNewton`, both durations | 58 | 1.0e-14 |
| `IndexTargetedArc` | 4 | 0 |
| `ArcTailOptimizer` | 69 | 8.8e-13 |
| `FixedTimeArc` | 819 | 6.4e-16 |
| `ReflectionEvenBand` | 22 | 0 |
| `HarmonicPathCorrection` | 60 | 3.8e-15 |
| rate of a `FixedTimeArc` | 105 | 6.7e-15 |
| `SaddleFamilyRate` | 9 | 1.5e-15 |
| `ConstrainedFamilyRate` | 7 | 3.0e-14 |
| `ConstrainedQuantumProfile` | 6 | 9.6e-16 |
| `JacobiAction` | 10 | 0 |
| `HarmonicTurningTail` | 28 | 7.2e-15 |
| `scaledBesselI0`, `softModePartition` | 25 | 1.7e-15 |
| `shiftedLogDetPlus` | 2 | 8.7e-14 |
| `stochasticLogDet`, against `rgmin::slq` | 2 | 1.6e-16 |
