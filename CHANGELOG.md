# Changelog

All notable changes to `rginstanton` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Require `rgsaddle` `2.1.0` and `rgmin` `1.7.0` from crates.io in place of `rgsaddle` `0.8` and the `rgmin` `v1.1.1` Git tag, so that one build with either crate resolves a single version of each, and of `rgsafemath-core`.

### Fixed

- `fixed_energy_mep_seed` follows a valley that bends. When the energy along a line rises again above the next level, the search turns to the force at the last point before the rise; it used to double its step past the lowest point of the line and could leave the valley until the surface returned a non-finite value.

## [0.6.0] - 2026-12-20

### Added

- Explicit turning-point quadrature selection (`TurningQuadratureRule::{TrigonometricMidpoint, GaussLegendre, GaussJacobi}` and `desingularized_turning_quadrature_with_rule`) with optional `gjp-native` feature delegating Gauss–Legendre and Gauss–Jacobi nodes and weights to `gauss-jacobi-quad` `0.5.1`.
- `TwoStateQuadraticPrior` in `rginstanton::gpridge` for coupled two-state quadratic diabatic priors (`V_1`, `V_2`, constant coupling `delta`) with cancellation-free lower adiabatic energy and Hellmann–Feynman gradient evaluation (`adiabatic_lower`).

### Changed

- Upgrade `rgsafemath-core` to `0.10.1` (fixing AArch64 NEON compilation) and wire compensated `rgsafemath-core` summation and inner-product kernels across `src/goswami.rs`, `src/gpridge/mod.rs`, and `src/segment_chain.rs`.

### Fixed

- Emit dynamic `gpridge` linker flags after compiling the static `rginstanton_gpridge` C shim in `build.rs` so `--as-needed` linkers resolve `gpr_*` symbols cleanly.

### Documentation

- Document `TurningQuadratureRule`, `desingularized_turning_quadrature_with_rule`, `gjp-native`, `TwoStateQuadraticPrior`, and `v0.6.0` install commands across `docs/orgmode/{index,guide,goswami,gpridge-active,reference}.org`.

## [0.5.0] - 2026-12-20

### Added

- Off-stationary molecular Ward rigid-column Hessian completion (`src/lineb/ward.rs`, re-exported from `rginstanton::lineb` and the crate root):
  - `WardStencil` (`Central`, `FivePointD5`, `SevenPointD7`), `WardRigidFrame`, and `WardHessian`.
  - `ward_rigid_frame`, `ward_complete_from_internal_hvps`, `ward_cartesian_hessian`, and `ward_cartesian_hessian_with_symmetry` recovering full symmetric mass-weighted and Cartesian Hessians from only the `3N - r` internal directional derivatives (`r = 6` nonlinear, `r = 5` linear, `r = 3` translation-only) via `W U = B Z Σ⁻¹`.
- `hqtst_rate_ward_interpolated_hessian_supports` (`src/lineb/rate.rs`): Ward-completed support-subset Hessian interpolation for harmonic quantum transition-state rates with optional base-gradient reuse and automatic fallback to full Cartesian stencils on non-molecular or rank-deficient geometries.

### Documentation

- Document molecular Ward rigid-column Hessian completion and `hqtst_rate_ward_interpolated_hessian_supports` across `docs/orgmode/reference.org`, `docs/orgmode/gpridge-active.org`, `docs/orgmode/theory.org`, `docs/orgmode/lineb.org`, `docs/llms.txt`, and `README.md`.

### Fixed

- Gate interpolated-Hessian integration tests in `tests/lineb.rs` behind `#[cfg(feature = "lineb-interpolated-hessian")]` so `--no-default-features` builds and passes cleanly.
- Resolve Rust 1.100 clippy lints in `src/arc_tail.rs`, `src/gaussian_segment.rs`, and `src/line_neb.rs`, and avoid `.unwrap()` on fetched support gradients in `src/lineb/rate.rs`.

### Changed

- Align `cog.toml` commit types and `.editorconfig` with TurtleTech engineering standards.

## [0.4.0] - 2026-12-20

### Changed

- Integrate `rgsafemath-core` `0.10.0` across `rginstanton`:
  - Replace uncompensated inner products and chunk partial sums in `src/sparse_hessian.rs` (`fixed_dot`, `serial_dot`, `chunk_dot`) with 106-bit AVX2/AVX-512 SIMD compensated `dot2` / `sum2` / `Sum2::add_prod`.
  - Replace sequential scalar `hypot` accumulation in `src/lineb/rate.rs` (`orbit_residual`) with overflow- and underflow-safe SIMD `blue_norm2`.
- Bump package version across `Cargo.toml`, `pyproject.toml`, and `Cargo.lock` to `0.4.0` and align MSRV to Rust `1.89`.

## [0.3.4] - 2026-12-16

### Added

- `linear_potential_action`: the fixed-energy action, its traversal time and
  its gradient for a potential that is linear on each link, exact up to and
  including a turning point at the end of a link.
- `LineNebConfig::action` selects the quadrature of a line-integral NEB
  session: `LineNebAction::MomentumTrapezoid` (the default, unchanged) or
  `LineNebAction::LinearPotential`, which drives the band with the exact link
  action.
- `HarmonicTurningTail`: the closed-form imaginary-time round trip in a
  positive harmonic well from a matching point, with its action, abbreviated
  action, turning point, momentum and the logarithm of its energy, and the
  inversion from that logarithm to the duration.
- `exact_segment` and `GaussianSegment`: the endpoint blocks and the
  normalisation of the exact fixed-end bridge of a constant Hessian over one
  time segment, for stable, free and unstable modes up to the first caustic.
- `HarmonicReference`: one time link measured against a harmonic reference,
  either the exact bridge plus the trapezoid of the residual potential or a
  frequency-fitted kinetic coupling (`frequency_fitted_kinetic`), with the
  link action, its end gradients and its fluctuation quadratic.
- `ArcTailAction`: a closed thermal loop made of a resolved anharmonic arc and
  one exact harmonic tail, with the action and its first and second
  derivatives in the nodes and the arc duration. `evaluate_positive` is the
  primitive arc with free kinetic links and the trapezoid of the potential.
- `SegmentChain`: block elimination of the fluctuation operator of a chain
  of links, with its signed determinant ratio, inertia, solves, the diagonal
  blocks of its inverse and the restriction to the complement of one nodal
  direction.

## [0.3.3] - 2026-12-08

### Documentation

- Migrated documentation to Org-mode Sphinx and added `robots.txt` and `llms.txt` SEO assets.

### CI

- SHA-pinned GitHub Actions workflows and updated artifact action pins.
## [0.3.2] - 2026-12-07

### Fixed

- `tests/python/test_lineb.py`: skip `test_gpridge_multipass_oie_active_learning_python`
  cleanly on builds without `RGINSTANTON_GPRIDGE=ON` (catching `ValueError` in
  addition to `RuntimeError`).

## [0.3.1] - 2026-12-07

### Added

- Full Org-mode manual tutorial and Markdown overview for multi-pass
  `TheochemUI/gpridge` active-learning LI-NEB and decoupled support-subset
  Hessian rates (`docs/orgmode/gpridge-active.org`, `docs/gpridge-active.md`),
  linked from `docs/orgmode/index.org`, `docs/orgmode/guide.org`,
  `docs/orgmode/reference.org`, `docs/conf.py`, and `README.md`.
- Runnable synthetic benchmark examples (`examples/gpridge_active_lineb.py`
  and `examples/support_subset_hessians.py`), measured TSV datasets
  (`docs/data/gpridge_active_benchmark.tsv`, `docs/data/support_subset_hessians.tsv`),
  and plotting script (`docs/data/make_gpridge_active_figures.py`) rendering
  `docs/_static/gpridge-active-lineb.{svg,png}` and
  `docs/_static/support-subset-hessians.{svg,png}`.

### Changed

- Updated documentation version pins and navigation links across `docs/orgmode/`
  and `docs/conf.py` to include both `gpridge-active` and `goswami` pages and
  link `TheochemUI/gpridge` in the Ecosystem menu.

## [0.3.0] - 2026-12-06

### Added

- Upgraded the native `TheochemUI/gpridge` C ABI integration (`src/gpridge/model.c`,
  `src/gpridge/mod.rs`) to ABI `1.12`–`1.26`: `rginstanton_gp_create` with
  `prefer_cholesky` and `active_frozen_radius`, `rginstanton_gp_append_fixed`,
  `rginstanton_gp_predict_batch`, `rginstanton_gp_posterior_variance_batch`,
  `rginstanton_gp_mean_hessian_batch`, and `rginstanton_gp_hessian_trace_variance`.
- Multi-pass `TheochemUI/gpridge` active-learning LI-NEB driver in
  `LinebSession::propose_gpridge` / `propose_gpridge_with_prior` with exact-bit
  observation archive, bounded `localWindow`, judged Cholesky fixed appends
  (`judgedAppendSigmas`), variance-guided OIE batch acquisition (`acquisitionBatch`),
  per-image `trustRadius`, `activeFrozenRadius`, optional `QuadraticPrior`,
  and mandatory exact physical band verification.
- Decoupled curvature support-subset harmonic rate evaluation
  (`hqtst_rate_from_support_hessians`, `hqtst_rate_interpolated_hessian_supports`,
  C ABI `rginstanton_lineb_rate_from_hessians`, and Python
  `rginstanton.lineb_rate_from_hessians`).
- Optional `RGINSTANTON_BUNDLE_GPRIDGE` CMake wheel bundling with `$ORIGIN` RPATH.

## [0.2.1] - 2026-12-06

### Changed

- Upgraded `rgmin` dependency pin to `v1.1.1` (machine-epsilon steps, adaptive
  Split-Laplace order doubling, zero bare magic literals).
- Replaced bare numeric tolerances and constants in `src/goswami.rs` with
  `f64::EPSILON`-derived bounds and the exact two-moment Abel–Dunham sextic
  ratio `TWO_MOMENT_SEXTIC_RATIO = (5/16)/(1/128) = 40`.
- Replaced finite-difference barrier-top approximation in `examples/goswami_dynamic.rs`
  with the exact analytical Gaussian barrier-top second period `W_{2,‡} = -3 π √2 ħ / 32`.

## [0.2.0] - 2026-12-06

### Added

- `rginstanton::goswami::effective_w2_dynamic`: zero-parameter conformal/drift
  Padé-[1/1] second-period resummation
  `W_2^dyn(E) = W_2(E) / [1 + max(0, W_{2,‡} - W_2(E))]`, exact through
  `O(ħ²)`, identical to `W_2(E)` on parabolic and Eckart barriers, and free of
  the deep-tunnelling cumulant overshoot on rapidly decaying Gaussian barriers.
- `rginstanton::goswami::goswami_thermal_factor` and `ThermalGoswamiResult`:
  thermal Boltzmann-weighted Goswami flux integration delegating directly to
  `rgmin::laplace_quad::integrate_laplace_1d` (Split-Laplace core + arctan
  tails, Student-`t` PSIS with Zhang–Stephens `k̂`, and Neal doubling slice MCMC
  with Meng–Wong optimal bridge sampling), placing an automatic interior seam
  at the barrier energy.
- Runnable example `examples/goswami_dynamic.rs` benchmarking symmetric Eckart
  and Gaussian barriers across crossover and deep-tunnelling regimes.
- Theory documentation (`docs/theory.md`, `docs/orgmode/theory.org`) and
  diagnostic figure (`docs/_static/goswami-thermal-tiers.svg`) illustrating the
  conformal/drift resummation and PSIS `k̂` diagnostics.

### Changed

- Upgraded the `rgmin` dependency to `1.1.0` to consume `rgmin::laplace_quad`
  directly without duplicating generic quadrature or MCMC code.

## [0.1.5] - 2026-12-02

### Added

- Exposed `rgmin` force-driven optimizers across the C ABI and Python bindings.
- Added non-parametric `rginstanton::goswami` anharmonic transmission factor
  with desingularized turning-point Abel–WKB quadrature (`W`, `τ_half`, `I_3`,
  `I_5`) and regularized deep-tunnelling endpoint tails.
