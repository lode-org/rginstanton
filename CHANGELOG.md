# Changelog

All notable changes to `rginstanton` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `log_rate_replica_error` of `HqtstRate` and of the Python result is the part of `log_rate_path_error` that comes from the number of replicas, and `rginstanton_lineb_log_rate_replica_error()` in C, with the macro `RGINSTANTON_HAS_LINEB_LOG_RATE_REPLICA_ERROR`.

### Fixed

- `log_rate_path_error` was too small for stiff vibrations, such as the stretch of an N-H bond, because it took a third of what half of the replicas change. An odd number of replicas had no such part at all. A model of NH3 was off by 1.62 at 31 replicas with an error of 0.02, and by 0.53 at 56 with an error of 0.48, both without a warning.
  - What too few replicas do to the vibrations now comes from the Hessians of the replicas, without new evaluations. No rate of a band changes. An odd number of replicas has this part alone, and `path_error_is_lower_limit` stays true.
  - On 94 rates of molecules like NH3 and of bent ones, with 8 to 129 replicas, 27 were off by more than 0.5 without a warning, and none is now. With an even number 34 of 47 were off by more than their error, and none is now. With an odd number it was 42 of 47 and is 23, so take an even number.
  - With `relax_ring=True` a relaxed ring is no longer turned down because of this part alone, which the band has as well. Its rate then counts, where that of the band did.
  - The warning of Python names the number of beads when most of the error comes from it, and asks for more, and for an even number. It said to relax the band further.

## [0.11.0] - 2027-01-01

### Added

- `MetastableWell::ring_rate_with_beside` gives the rate of `ring_rate` with a `log_rate_error` that knows how a soft vibration changes along itself. It asks once for the Hessians beside the ring, where noise in the forces moves it most. On rings of systems held in place, with a very soft bend and noise of 1e-5 to 3e-4 in every force, 134 of 210 rates missed the rate without noise by more than the error of `ring_rate`, and 2 miss this one. With exact forces the error can be several times that of `ring_rate` beside a very soft bend, because the gradients on the ring can't exclude a small noise.
- `RingRate::error_is_lower_limit` says when the error of `ring_rate` leaves out something larger than itself: a soft vibration of a system held in place changes along itself, and noise in the forces moves the ring along it. The nodes near the minimum tell how large that change is. On such rings 129 of the 130 rates that missed have the mark, and none of 216 in curved valleys. No other field changes.
- The rate of an LI-NEB band can come from the ring that is at rest beside the band. A band within its tolerance can leave a soft vibration, such as the turn of a methyl group, far from its place, and `ln k` is then off by 1 or more. The option takes the replicas on to the stationary ring of the same temperature and measures the Hessians there. It is off by default, and no rate without it changes.
  - In Rust: `hqtst_rate_relaxed`, `hqtst_rate_relaxed_interpolated_hessian` and `hqtst_rate_relaxed_from_support_hessians`. `HqtstRate::relaxation` is a `RingRelaxation`, which holds the rate of the band or the reason why the ring did not relax, and `HqtstRate::relaxation_evaluations` counts the evaluations.
  - In C: the option `RGINSTANTON_LINEB_RELAX_RING`, and the functions `rginstanton_lineb_ring_relaxed()` and `rginstanton_lineb_ring_kept_reason()`. The macro `RGINSTANTON_HAS_LINEB_RELAX_RING` tells whether they are there.
  - In Python: `relax_ring=True` in `lineb_solve`, `lineb_rate_from_hessians` and `lineb_solve_from_ini`, and `ring_relaxed` and `ring_kept_reason` of the result. The warning about a large `log_rate_path_error` names the option.
  - On 420 rates of model chains of three and four atoms with exact forces, 174 were off by more than 0.5, and all of them are within 0.04 with the option. It takes about twice the evaluations of the rate, and two to three times for CH3 + CH4 on GFN2-xTB.
  - A ring that does not come to rest as a saddle with one direction down keeps the rate of its band, with its error, and Python warns. With noise of 1e-4 in the forces 36 of 42 rings of such chains relax.
  - The ring of a bent band can come to rest on a line, and its rate then counts two rotations in place of three. Where noise or a small bend leaves open which of the two it is, the rate stays that of the band, and `ring_kept_reason` says so.
- Energy levels of anharmonic vibrations in one to three coordinates, each with its own mass, in Rust, C and Python. A coordinate is a line, a period such as an angle, or the distance from the axis of a bend in two directions.
  - `Vibration::lowest` and `Vibration::below` give the levels, and `Vibration::log_partition` gives `ln Q` of all of them at a temperature. In C these are `rginstanton_vibration_lowest`, `rginstanton_vibration_below` and `rginstanton_vibration_log_partition`, and in Python `vibration_levels` and `log_partition`.
  - The potential is a function, for which the grid grows until the levels stay, or energies at the points of a `VibrationGrid`.
  - Each result has an error from finer grids and from ends of the range that come inwards. A level that depends on an end is refused with the name of this end. `VibrationOptions` sets where.
  - `VibrationStates` has the waves, at any place as well, and the elements between the states of two potentials on one grid.
  - A program in C can test for `RGINSTANTON_HAS_VIBRATION_LEVELS`.

### Changed

- `ln k` of an LI-NEB band changes for everyone who gives no `image_hessian_step`. The default step of the Hessians is now 3e-3 of the length of the path, where it was 6e-6. Noise in the forces is divided by the step, so the old one needed forces without noise. A rate with a given step has the same bits as before.
  - The error of the longer step is taken out. The Hessian of the image or replica in the middle of the path is measured once more over twice the step, and what this shows is taken out of all Hessians. That takes two gradients for each coordinate, about 1 part in 15 of the Hessians for 15 images. Where the surface fails at twice the step nothing is taken out, and `path_error_is_lower_limit` is true.
  - With exact forces `ln k` changes by 1e-6 in half of 105 model chains and by 0.005 at most, and by 5e-4 for CH3 + CH4 on GFN2-xTB. In a model of a proton transfer deep in tunneling it changed by up to 0.06.
  - With noise of 1e-7 hartree/bohr in the forces of CH3 + CH4 the rate was off by 4.9 in the median of 20 draws and is off by 0.15, with 0.6 at most. With noise of 3e-6 in the model chains it was off by up to 4.9, or refused, and is off by less than 0.2 in 60 draws.
  - The size of what was taken out counts in `log_rate_hessian_error` where it is above the noise, because the error of the step differs from place to place.
  - `hqtst_rate`, which takes the Hessians of the replicas, uses the same default. It could not take a step before. `hqtst_rate_with_step` does in Rust, and `image_hessian_step` without `interpolated_hessian` in Python and in C, where `RGINSTANTON_HAS_LINEB_REPLICA_HESSIAN_STEP` tells it. A surface that gives its own Hessian products uses no step, and its rates don't change.
  - To get the old rate, give `image_hessian_step` as 6.06e-6, the cube root of the machine epsilon, times the length of the path. In Python that is `np.finfo(float).eps ** (1 / 3) * np.linalg.norm(np.diff(result.positions, axis=0), axis=1).sum()`.
- A rate of an LI-NEB band whose orbit has not exactly one negative mode is an error (`InvalidParameter`, in Python `RuntimeError`). Noise in the forces can turn more directions down in the Hessians, and `ln k` then came out off by several units, from Hessians that the caller had made symmetric even with an error near 0. All other rates keep every digit.
  - The error names noise in the forces, too long a step of the Hessians, or motions of the whole molecule that nothing holds, and otherwise what is left. The Hessians of a molecule show noise in a shift of all atoms, also when they are symmetric.
  - A free molecule without `molecular=True` often gives this error in place of a wrong rate with a warning, and the error names that setting.
  - Noise that hides whether a molecule is linear is an error as well.
  - With `relax_ring=True` only a ring that does not relax gives the error.
  - Of 4484 rates that were off by at most 0.5, on model chains, curved valleys, bent molecules and CH3 + CH4, 68 stop.
- rginstanton uses rgmin 2.3 or a later 2.x and, with the feature `rgpot`, rgpot-core 4.1. A program that uses this feature together with the newest rgmin links again. `RgpotSurface::new` takes an engine of rgpot-core 4.1.

### Fixed

- `ward_rigid_frame_with_rank` refuses rank 6 for a straight molecule at every distance from the origin. From about 100 Å on it accepted some of them, and the Hessian completed from such a frame was wrong, without an error. Only callers that ask for rank 6 are affected.
- `ArcState::rate` gave rates that were off to one side, by more than their `log_rate_error`, when the forces had noise and a soft vibration decides the rate. The path was off its minimum at a force that the tolerance accepts, and the error covered the links alone.
  - `optimize_arc` goes on after it has converged until only the noise of the forces is left, as `optimize_ring` does. It then takes one more set of search Hessians beside the path. With noise of 1e-4 the arcs with a very soft bend below take about 350 evaluations on average instead of 175, and 420 Hessians instead of 110. On 624 searches with exact forces and tolerances of 1e-7, the default, and below no digit and no count changed.
  - `log_rate_error` of `ArcRate` has a part for the noise of the forces. It takes the minimum of the action to be exact.
  - On arcs beside a very soft bend with noise of 1e-4 in every force, 51 of 72 rates missed the rate without noise by more than their error, and none does now. The mean shift of `ln k` was -0.28 and is -0.007. At 3e-4 1 of 70 misses, where 55 did.
- `optimize_learned_ring` and `optimize_learned_arc` go on in the same way, with the curvature of the model. With a model 5 % off, 75 of 644 rates of bent molecules missed by more than their error at noise of 1e-5 to 3e-4, and 2 do now. These rings take about 920 evaluations on average at 1e-4 instead of 540.
- `log_rate_path_error`, the estimate of the error of an LI-NEB rate from its band, left out the prefactor. A soft vibration, such as the bend of a nearly straight molecule, is still far from its place at a force that a usual tolerance accepts, and `ln k` was then off by up to 3 with an estimate of about 0.01 and no warning.
  - The estimate now holds the change of the prefactor too. The ring takes a step to its orbit, and the curvature is measured there along the soft directions. No rate changes, and Python gives its `RuntimeWarning` above 0.5 as before.
  - On 384 rates of model chains of three and four atoms, at tolerances from 2e-4 to 1.2e-3, 156 were off by more than 0.5. The estimate was below 0.5 in 150 of these and is in 6 now. For CH3 + CH4 on GFN2-xTB, 6 of 12 rates were off by 0.6 to 1.8 without a warning, and all 6 have one now. The estimate can be several times the error for a group that turns.
  - With noise of 1e-4 in the forces, 7 of 288 good rates of H + CH4 got the warning from this part.
  - This takes evaluations where a vibration is soft: about 110 gradients at 32 replicas in these chains and 210 for H + CH4. That is 30 % more for `hqtst_rate`, and four times as many in all where the caller gives the Hessians. `HqtstRate::path_error_evaluations` counts them, and `rate_calls` of Python and C has them. A band without soft vibrations takes none.
  - Where the change of the prefactor can't be told, the estimate holds the action alone. That is so where the surface fails beside the path. `path_error_is_lower_limit` of `HqtstRate` and of the Python result says it now, and `rginstanton_lineb_path_error_is_lower_limit()` in C.
- `log_rate_path_error` was too small where the ring at rest lies far from the band, and it left out that 32 replicas are not many. One step to the ring does not tell what the later ones change.
  - The estimate now follows two steps and adds up what the later ones would change. Where the steps do not get shorter, or move a replica by more than a fifth of the path, it is infinite. Python then warns that the band is too far from the ring, and `relax_ring=True` gives the rate. No rate changes.
  - It also holds the error of the number of replicas. **Rates with few replicas can get a warning that they did not have**, such as NH3 at 32 replicas, which is about 1.5 off. With an odd number of replicas this can't be told, and `path_error_is_lower_limit` is true.
  - On 160 bands of chains and bent molecules of three and four atoms, 62 rates were off by more than an estimate that follows one step, 15 of them by more than 0.5 without a warning, and none is now. 27 have no finite estimate, and with `relax_ring=True` these are right to 0.07. Of the 97 whose estimate of before was large enough, 12 have no finite one now.
  - A rate takes one more gradient at each distinct replica and a few along the soft directions, 62 more for a chain of three atoms at 32 replicas and 89 for four.
  - With Hessians from the caller, differences of forces over a long step were taken for noise and left out. The noise is now at most what the Hessians show.
- `log_rate_path_error` left out the errors of the Hessians. Noise in the forces is divided by the `image_hessian_step`, and a step that is too long makes a soft vibration look stiff. Both put `ln k` off by more than 1 without a warning.
  - The estimate now holds both. The noise is twice its standard deviation, from how far the measured Hessians are from symmetric. For a given step above 1e-4 of the path, the Hessian of the middle image is measured once more over twice the step. This changes no rate, and Python names the Hessians in its `RuntimeWarning` when most of the error is theirs.
  - `log_rate_hessian_error` of `HqtstRate` and of the Python result is their part of the estimate, and `rginstanton_lineb_log_rate_hessian_error()` in C, with the macro `RGINSTANTON_HAS_LINEB_LOG_RATE_HESSIAN_ERROR`.
  - On 1657 rates of model chains, with steps up to 0.3 of the path and noise up to 3e-5 in the forces, 350 were off by more than 0.5. The estimate was above 0.5 in 30 of these and is in all 350 now. It is also above 0.5 in 90 rates that are off by less, 9 of them by less than 0.05. All but one of the 90 have noise, which can be small by chance in one rate. For CH3 + CH4 on GFN2-xTB, 12 of 22 rates were off by 0.6 to 10 with an estimate below 0.4, and all 12 have one above 0.5 now.
  - A given step above 1e-4 of the path takes two gradients for each coordinate, once. Where the surface fails at twice the step, `path_error_is_lower_limit` is true.
  - The step of Hessians that the caller gives can't be told. Their noise can where they come as measured. Hessians that were made symmetric show it only for a molecule that moves and turns freely, because no force answers a shift of all atoms and the forces turn with the molecule. Symmetric Hessians of atoms that something outside holds show none, so give them as measured.
  - On 411 rates of NH3 from noisy symmetric Hessians of the caller, 162 had an error that held the exact rate, and all have one now.
- Noise in the forces raised `ln k` of an LI-NEB band on average, because a soft vibration that it makes softer raises `ln k` by more than one that it makes stiffer lowers it. The rate now loses this shift, and `log_rate_path_error` holds its size. Exact forces keep every digit.
  - `log_rate_noise_shift` of `HqtstRate` and of the Python result says what was taken out, and `rginstanton_lineb_log_rate_noise_shift()` in C, with the macro `RGINSTANTON_HAS_LINEB_LOG_RATE_NOISE_SHIFT`.
  - Where noise could turn a soft direction down, its stiffness can't be told. It counts at least 1.3 in the error, `path_error_is_lower_limit` is true, and the warning of Python says "or more".
  - On 3925 rates of NH3, CH3 + CH4 and bent molecules with noise, the error held the exact rate in 3577 and does in 3775. 52 were off by more than 1 with an error that did not hold it, and 6 are now. 1286 have an error above 1, where 699 had, and 774 of these are off by at most 0.5.
- A model whose atoms all sit on one point at the barrier, as displacements from rest do, was taken for a free molecule although springs hold it. Its rate asked for `molecular=True`, left a part out of its error, and `relax_ring=True` kept the band.
- With GPRidge 2.0 the feature `gpridge` uses all functions of the library again. GPRidge 2.0 starts its minor interface number at 0, and the check read only that number, so it took the library for an old one: the product of a Hessian with a vector was missing without a word, the variance of the trace of a Hessian and the joint covariance gave an error, every update refitted the model, and the Cholesky solver was never chosen. The check now reads the major and the minor number together. Hessians themselves were right before.
- A GPRidge with a major interface number above 2 stops the build with a message.
- `gpridge::library_limits` says what an old GPRidge lacks, which version it needs and what happens without it. The error of `Model::hessian_trace_variance` with an old GPRidge had no text and now has this one.

## [0.10.0] - 2026-12-31

This release takes a harmonic bath out of the rate, in Rust only, and fits each image of a molecule to the one before it by default in Rust and Python.

Its version is 0.10.0 and not 0.9.2, because `log_rate` of `RingRate` and `ArcRate` changes its meaning. A caller that wants the old number reads `mesh_log_rate`. Twelve result structures in Rust, `HqtstRate` among them, are now `#[non_exhaustive]`, so code outside the library can't build one any more and needs `..` to take one apart. The C interface has new functions and constants and no other changes: programs built against 0.9.1 still work, its ABI version is still 1.0, and a macro such as `RGINSTANTON_HAS_LINEB_FREE_MOLECULE` tells whether a function is there.

Rust callers of `optimize_ring`, `optimize_learned_ring` and `optimize_ring_amplitude` have to pass `RingSearch::ring` to `ring_rate`, and to every other function that takes the ring of the path, in place of the ring they gave to the search. The search may return a path on more nodes or on a ring without the harmonic reference, and the ring of the caller is then refused with an error or gives another rate. `RingSearchOptions::with_maximum_nodes(0)` keeps the ring of the caller.

### Added

- A caller can fix the rigid rank of a Ward frame with `ward_rigid_frame_with_rank` and a `WardRigidRank`.
  Rank 3 covers the three translations, and rank 5 or 6 covers the leading singular directions of the six rigid generators, also for a nearly linear molecule.
  The function refuses a rank above the numerical rank.
  For another gradient on the same frame, `WardFixedFrame::columns` and `ward_rigid_columns` compute the rigid columns without a second decomposition.
  The existing `ward_rigid_frame` keeps its own choice of rank and its results.
- A harmonic bath on a ring: `bound_kernel` gives the imaginary-time kernel that a harmonic bath leaves on the coordinates it couples to, at each frequency of the ring. It takes the products of the bath stiffness with an orthonormal basis that contains the coupling. On a complete basis the kernel is exact, and on a smaller one it lies between two bounds. `log_rate_sensitivity` turns that gap into the largest change of the logarithm of a ring rate, and refuses a ring that is no orbit of the surface with its bath (`RingSample::require_orbit`). `BathModel`, `bound_response`, `ring_matrix`, `project_ring` and `influence` are the parts.
- The rate over a parabolic barrier that is coupled to a harmonic bath, above the crossover temperature: `log_escape_rate`, `wolynes_factor` and `crossover_temperature`, for the ohmic and the Drude friction of `MemoryFriction`. At and below the crossover they return an error. `log_escape_rate_with_kernel` takes any other bath, and `discretize_drude` gives the oscillators of a Drude bath.
- `MetastableWell::require_orbit` refuses a ring that is no orbit of the surface, and `require_orbit` does so for the energies and momenta of any path. `RingRate` and `ArcRate` have the field `energy_spread`.
- `RingRate` and `ArcRate` have the fields `log_rate_error`, how far `log_rate` may be off by the length of the links, and `mesh_log_rate`, the rate of the links alone that `log_rate` was before.
- `ThermalJacobiPeriod::inner_turning_point`, where the motion turns beside the minimum.
- `ThermalInstantonStart::enough_nodes`, the number of nodes that follow the motion. A search from a ring with fewer nodes may find no orbit. Its `energy_spread` is the change of the energy along the nodes, over the height that they climb, without the small motion of held coordinates.
- `ThermalInstantonStart::origin` and `basis` place the geodesic of the start: its point `x` is `origin + basis . x`.
- `thermal_instanton_start` has a start near the crossover temperature. It returned the error "Thermal period is too short for this harmonic-cut branch" there, because no motion that comes near the minimum has such a period. The start is now a small oscillation about the saddle, where the geodesic gives none and the temperature is above a third of the crossover temperature.
  - On 453 model valleys at 1.02 to 3 times the crossover period, 2059 of 2350 runs that ended in an error now lead to an orbit with one unstable direction. The starts that worked before are the same.
  - Where no small orbit exists, as in most valleys that bend strongly just below the crossover temperature, it is still an error, which says so.
- The searches for a ring go on without the harmonic reference when that has a curvature: `optimize_ring`, `optimize_learned_ring` and `optimize_ring_amplitude`. A reference with a curvature along the motion moves the ring off the orbit, and the rate of such a ring could miss its own `log_rate_error`. In a double well whose other well is hardly deeper `ln k` was -26.307 ± 0.021, where the converged value is -26.105.
  - `RingSearch::ring` is then the ring without the reference, and the rate takes this ring. `RingSearchOptions::maximum_nodes` of 0 keeps the given ring. A search that finds no orbit without the reference keeps it as well.
  - On 3000 bent model wells with the curvature of the well as the reference, 27 of 2984 rates missed their converged value by more than their error, and none does now. The median distance fell from 3.2e-3 to 1.8e-4 and the median error from 3.4e-2 to 7.1e-3. On 2000 tilted double wells with one or two starts each, about half of them without a reference, 116 of 2000 rates missed it and none of 2082 does now.
  - It takes a median of 96 evaluations and 64 Hessians on top of 128 and 96. A ring with a zero matrix as the reference has the same numbers and calls as before, and is the better choice from the start.
  - A search with constraints goes on when its path is stationary without their force. A path that they hold away from a stationary one keeps the reference, and so does a ring that ends on an image of its start: these have no rate.
  - `optimize_ring_amplitude` goes on without the plane of the amplitude, and the selected sample is then the path without the reference. The rate takes `RingSearch::ring` of this sample.
  - `optimize_learned_ring` goes on with the curvature of the model alone where its values lead nowhere without the reference.
  - Rates that missed their converged value by more than their error, on wells of the same two kinds:

    | Search | Bent wells before | now | Double wells before | now |
    |---|---|---|---|---|
    | Periodic ring, one constraint for its phase | 5 of 410 | 0 of 461 | 23 of 641 | 0 of 686 |
    | `optimize_learned_ring`, a model 5 % off that learns nothing | 5 of 410 | 0 of 458 | 13 of 367 | 2 of 394 |
    | `optimize_ring_amplitude` | 26 of 408 | 0 of 412 | 8 of 961 | 0 of 961 |

    The two that are left found no orbit without the reference, so they keep it. Both reach the converged value with a model that learns.
  - Where the search without the reference stops on the way, it takes the reference out in three parts. That takes a median of 3900 more evaluations and at most 8900. On 709 searches in tilted double wells with a model 10 % off that learns nothing, 378 have a rate, and none of the 364 with a known converged value misses it by more than its error.
- `optimize_ring` tries once more by itself with more nodes when the links of a reflected ring without constraints are too long. It takes as many nodes as the fastest vibration along the path needs, and at most `RingSearchOptions::maximum_nodes`, 1024 by default. With 0 there is no second try.
  - `RingSearch` has the new field `ring`, the ring of the path that was found. Give this ring to `MetastableWell::ring_rate`: the ring of the caller has too few nodes after a second try, and the rate refuses it.
  - It does so when the search stops at a singular step or at its limit of iterations while the links are too long for this vibration, and when it converges on a path that is no orbit and has no rate. The check of the path takes no evaluation.
  - On 3000 bent model wells with the default start, 2403 have a rate after the first try, and 2984 with the second, 2 of them from a first path that was small but not at rest. A search whose first path has a rate does not try again. `optimize_learned_ring` has no second try.

    | First try | Wells | With a rate now | Evaluations and Hessians, first try | Second try |
    |---|---|---|---|---|
    | Singular step | 128 | 128 | 5936, 1024 | 1096, 848 |
    | Limit of iterations | 44 | 44 | 10944, 2048 | 1080, 840 |
    | No orbit | 408 | 407 | 224, 192 | 700, 522 |

    The costs are medians. The well that is left has an orbit, and its rate asks for 424 nodes instead of 349.
  - The rates of the last two groups agree with those on at least 384 nodes within their error.
  - A ring that has come to rest in one point is not tried again.

- The rate of a free molecule without alignment gives a warning. With `molecular=False` its six rigid motions count as vibrations of almost no frequency, and the rate is wrong: for H + CH4 `ln k` was between -35 and -38, depending on the kind of Hessian, where `molecular=True` gives -95.7 for its own quantity with both kinds.
  - Python gives a `RuntimeWarning` that names `molecular=True`, from `lineb_solve`, `lineb_solve_from_ini` and `lineb_rate_from_hessians`. Rust has the field `HqtstRate::free_molecule`, and C the function `rginstanton_lineb_free_molecule()` with the macro `RGINSTANTON_HAS_LINEB_FREE_MOLECULE`. No number changes.
  - A molecule that a surface or an outer field holds gives none, and neither does a path without a rate.
  - It moves and turns copies of the highest replica and compares their energies, so noise in the forces doesn't hide a free molecule. That takes six evaluations for a free molecule, five for a linear one and a few more where a surface holds some of the motions. `HqtstRate::motion_evaluations` counts them.
  - It also covers motions that a surface leaves free. On a smooth wall, along a tube or in a uniform field the molecule moves or turns in some ways without a change of the energy, and the rate counts these as vibrations and is wrong.
  - The Python warning names the motions, such as `moves along (1.00, 0.00, 0.00) and turns about (0.00, 0.00, 1.00)`, or gives only their number when noise hides the directions. Rust has them in `HqtstRate::free_motions`. C has their number in `rginstanton_lineb_free_motions()` and the text in `rginstanton_lineb_free_motion_names()`, with the macro `RGINSTANTON_HAS_LINEB_FREE_MOTIONS`.
- The rate of an LI-NEB band has an estimate of its error from a band that has not converged. `lineb_rate_from_hessians`, and the Rust and C functions behind it, take any band, such as one that was relaxed on a learned model, and gave no sign that it was no instanton of the surface. In curved valleys `ln k` was then off by almost 20.
  - The estimate is `log_rate_path_error` of the Python result and of `HqtstRate`, and `rginstanton_lineb_log_rate_path_error()` in C with the macro `RGINSTANTON_HAS_LINEB_LOG_RATE_PATH_ERROR`. Above 0.5 Python gives a `RuntimeWarning`. It comes from the forces and Hessians that the rate has anyway, and no rate changes.
  - It is the error of the action, and leaves out that of the prefactor. Where the action is off by more than 0.5, on model valleys and a bent molecule, it is between 0.85 and 1.43 times that error.

### Changed

- Route production elementary math through `rgsafemath-core` 0.25 with a clippy guard blocking host float methods outside tests.
- `mass_metric`, `MassMetric`, `MetricPoint`, `MetricTangent` and `MetricCovector` come from `rgsaddle`, so one metric serves both crates.
  `weight_point_rows`, `unweight_point_rows`, `weight_force_rows` and `unweight_covector_rows` are public.
  On a unit metric, `sqrt_at` panics past the last coordinate, where it returned 1.0.
  The orbits of `RigidMotion` keep the same values.
- Twelve result structures of the Rust interface are `#[non_exhaustive]`, as those of the ring and arc searches are, so that a later field breaks nobody: `HqtstRate`, `LinebRateOrbit`, `LinebReport`, `LinebTurning`, `WardHessian`, `GoswamiFactor`, `ThermalGoswamiResult`, `HarmonicTail`, `HarmonicLinkEvaluation`, `RestrictedDeterminant`, `LinearPotentialAction` and `TrajectoryPoint`. Read their fields as before. A pattern that takes one apart needs `..`, and code outside the library can no longer build one. Structures that a caller fills in stay open.
- An omitted `image_hessian_step` is the cube root of machine epsilon times the Cartesian length of the path, the step that the bead Hessian has. It was a mass-weighted length, which changed with the units and with the distance of the molecule from the origin.
- `MetastableWell::ring_rate` and `ArcState::rate` refuse a path whose energy changes by more than 0.6 of the height that it climbs (0.8 with the force-gradient correction), with an error that asks for more links. With too few links a search converges on paths that the mesh holds and not the surface. On a tilted double well at 0.05 of the crossover temperature, three rings of 32 nodes had the rates `exp(-22.06)`, `exp(-25.02)` and `exp(-27.08)` without an error, where the exact one is `exp(-26.90)`.
- `MetastableWell::ring_rate`, `MetastableWell::require_orbit` and `ArcState::rate` refuse forces that do not match the energies. With a gradient per bohr and positions in angstrom the rate of the cubic well was 2.8 times too small, without an error and with a `log_rate_error` of 4e-4. Forces that were too large by 1.9 or more were refused with the advice to use more links, and the error now names the forces.
  - The work of the forces along the nodes has to be the change of the energy to within 20 %. It is fitted over the links and over every second link, and a fit that does not track the energy is left out. The forces are refused when each remaining fit is outside the limit on one side, and so is the fit over the links give or take a third of the difference of the two fits, the error that the links leave. A path whose fit over the links does not track the energy passes. The work has the fourth order of the step, from the Hessians that the rate has anyway, so exact forces on long links are not blamed. It takes no evaluation. No ring that has a rate with exact forces was refused, among 306, and none of 3719 with errors of up to 6 % of the largest force. A factor of 1.25 is refused on a ring of 24 nodes of the cubic well, whose rate would be `exp(-10.08)` where the exact one is `exp(-8.35)`, and on an arc of 25 nodes. A short wave in a correct force is not taken for a wrong unit.
  - A path of fewer than 6 nodes, or with links too long to tell, passes as before.
- `LineNebSession::step`, `LineNebConfig::orbit` and `optimize_learned_line_neb` refuse a converged band whose forces do not match its energies. The energies alone give the action, and the forces decide where a band comes to rest in a curved valley. On a barrier along a parabola, whose action is 2.154, a gradient per bohr with positions in angstrom gave `Converged` and 2.192, and one in eV with energies in hartree 2.272. The limit is the 20 % of the rule for rings, without another evaluation, and a band of fewer than 8 images is not checked. No band of 8 or more images was refused with exact forces on 2754 random barriers in bent valleys. With smooth errors of 6 % of the largest force up to 11 were, and with 15 % up to 334. A band with only one to three images in the upper half of its barrier can be refused with exact forces. The error says that the band needs more images only when the upper half is that coarse.
  - `optimize_learned_line_neb` returns this error also when the model leads nowhere and the search takes its steps on the surface itself.
- `log_rate` of `RingRate` and `ArcRate` has the leading error of the links taken out. In a valley that is bent or gets narrower along the path the old rate could be wrong by a factor of 100 without an error, on a ring that follows its orbit closely. A rate that may still be off by more than a factor of e is refused, with the number of links that it needs, or with the advice to use a longer arc.
  - It takes no more evaluations of the surface. The rate itself takes seven to ten times as long as before, about a second for 30 coordinates and 64 links.
  - Of 880 stationary rings on model wells that passed as orbits, 57 had a rate that was wrong by more than a factor of 2. Now 871 have an error of `ln k` of at most 0.095, within the stated one, and 9 are refused.
  - The error has a part for loops with a soft fluctuation, as in a double well whose other well is hardly higher. The step that takes the nodes onto the orbit is long there, and the error says what a second step would change.
  - Arcs with `ArcQuadrature::Residual` and no correction are covered least: in tilted double wells 313 of 2289 rates are refused, and 22 of the 1976 that are left miss the converged value by more than their error.
  - An arc that ends too far from its well is refused, with the advice to take a longer one. On 450 wells in bent valleys 1 of 2130 rates of arcs missed the converged value by more than its error.
  - `ring_response` gives the derivatives of `mesh_log_rate`.
- `ArcSearchOptions::fixed_duration()` takes `ArcQuadrature::Positive` in place of `Residual`. `with_force_gradient(true)` takes `Residual`, the only one with that correction, and `with_quadrature(ArcQuadrature::Residual)` gives the arc of before. `free_duration()`, the default, stays as it is.
- `thermal_instanton_start` takes more nodes at a low temperature by default: 32 down to a fifth of the crossover temperature, and 6.4 times the ratio of the two temperatures below it. A `ThermalStartOptions::ring_nodes` of 0, the new default, stands for this number.
- `ThermalInstantonStart::geodesic` and `matching` are an `Option`. They are `None` where the start is an oscillation about the saddle.
- `thermal_instanton_start` takes 37 to 183 calls and no Hessian on the wells of its guide, where it took 250 to 310 calls and two or three Hessians for each image. In straight valleys between a light and a heavy coordinate, with mass ratios from 1 to 1836, half of the starts take fewer than 200 calls. It estimates the curvature along the path from the gradients it has and the Hessians at the minimum and the saddle.
- `thermal_instanton_start` refuses a `ring_nodes` that is too small to follow the motion, with the number that it takes. By default it takes more nodes in valleys that bend toward a heavy coordinate and where a light coordinate crosses fast.
- The rules `GaussLegendre` and `GaussJacobi` of `TurningQuadratureRule` take their nodes and weights from the pure-Rust module `rules` of `gauss-jacobi-quad` 0.6.1, which rounds each number once. On two model barriers with 4 to 512 nodes, the actions and periods from them change by at most 1.3e-15, and the Goswami factors by at most 8e-14. The default rule keeps all its digits.
- The feature `gjp-native` no longer does anything. It selected the Fortran library for the same two rules, and it stays so that a build that names it still works.

### Fixed

- `MetastableWell::ring_rate` gave rates of bent molecules that were off to one side, by more than their `log_rate_error`, when the forces had noise. A soft bend is far from its minimum at a force that a tolerance above the noise accepts, and the rate took its Hessians there.
  - `optimize_ring` goes on after it has converged until only the noise of the forces is left, in at most eight steps with new Hessians, and more only where `maximum_step` cuts them short. A first path that has already converged takes one set of Hessians, where it took none. On 296 model wells with exact forces, tolerances of 1e-7, the default, and below changed no digit and no call. A tolerance of 1e-3 takes about a sixth more evaluations. With noise of 1e-4 the rings of the molecules below take 256 on average instead of 170.
  - The step in `ring_rate` that takes the nodes onto the orbit changes the Hessian as the rotations of a molecule ask. With exact forces that moves rates of molecules by less than a tenth of their error, and those of other systems not at all.
  - `log_rate_error` has a part for the noise of the forces, on the ring and at the well. It can be above 1 for a molecule that is hardly bent, which says that the rate is unknown at this noise. Only the part of the links refuses a rate, because more links do not help against noise. For a system that is held in place this part can be too small where a very soft vibration decides the rate.
  - On rings of 30 bent molecules with noise of 1e-4 in every force, 133 of 212 rates missed the rate without noise by more than their error, and 2 of 217 do now. With an exact well the mean shift of `ln k` was -0.29 for bends below 0.1 rad and is -0.01, and the median error fell from 1.4e-2 to 2.0e-3. What is left comes mostly from the minimum of the well: relax it as far as the forces allow.
- The rates of a linear molecule no longer count a third rotation when its atoms are a little off the line, as after every search. The rotation took the place of one bend and came with a moment of inertia of almost zero. 0.9.0 and 0.9.1 have this too.
  - For a molecule of three atoms relaxed from a bent start, `ln k` of `MetastableWell::log_transition_state_rate` was off by up to 11, that of the LI-NEB rates by 1.7 to 3.4, and that of `ring_rate` with noise in the forces by 5.5 to 22.3, with an error of at most 1. All three now have the value of the molecule on its line.
  - The Hessians decide: a turn about the axis is as stiff as a bend in a linear molecule, and costs nothing in a bent one. The rates of bent molecules keep every digit. Where noise in the forces hides the shape of a molecule that is bent by a few hundredths of a radian or less, the rate is refused with the reason.
  - `ward_cartesian_hessian` takes the turn of a nearly linear molecule about its axis as an internal direction. It took this column of the Hessian from the forces over a tiny way.
- The rate of an arc at fixed times is that of its orbit. The curvature of the well in every link moved the path off it, and `ln k` by up to 2.0 on 126 tilted double wells. None of 4059 rates there now misses the converged value by more than its error.
- `ArcState::rate` puts the nodes of an arc with the force-gradient correction back on the orbit, where the correction holds them beside it. On 187 tilted double wells and bent wells 1236 of 2244 such arcs have a rate, and 2 missed the converged value by more than their error.
- A search for a ring with `RingSearchOptions::refine_above` returns its last path with the reason where the linear equations of a step have no accurate solution. It returned the error alone.
- `optimize_learned_line_neb` tells two bands apart by `1e-12` of the mass-weighted length of the band. The cutoff was a length of `1e-12`. With the electron mass in kg and the bohr in m, a mass-weighted bohr is `5.05e-26`, below the old cutoff, so the search reaches its round limit. A double well in atomic units and the same well in kg, m and J meet at the same images. Bands in atomic units do not change.
- Every search refuses an array of the wrong size from a surface or a model, with `SaddleError::Shape` and a message such as `surface energies of a band: expected 5 values, received 4`. `LineNebSession::step` panicked on too few energies and dropped the last ones of too many. `FixedEnergyTrajectory::from_images` spread a gradient of one column over all coordinates.
- `LineNebRule::EqualArc` spaces the images evenly in any unit of length, also in a band that follows a learned model. With masses in kg and lengths in m it could report `Converged` with uneven links: by 8 % on a bent band of 31 images, whose action moved by 2e-4 of its value. Bands in atomic units, or in angstrom with dalton or electron masses, were spaced evenly and do not change.
- `rginstanton_lineb_rate_from_hessians` and `rginstanton.lineb_rate_from_hessians` turn each supplied Hessian together with its image when they align a molecule. The images were aligned and the Hessians kept the axes of the caller, so the rate was wrong without an error when the images of the band did not share one orientation: by a factor of 1.6 for H + H2 on a LEPS surface at 332 K.
  - All releases from 0.3.0 to 0.9.1 have this fault, 0.9.0 and 0.9.1 included.
  - It affects C calls with `molecular` 1 or 2 and Python calls with `molecular=True`, for a band that this library did not align. Calls with one mass per coordinate and the rates of `lineb_solve` are right. The Rust functions ask for Hessians on the axes of `path.cartesian` and are right with those.
  - To avoid it in these releases, align the images first and compute the Hessians at the aligned images. The positions that `lineb_solve` returns are aligned. Your own alignment has to be the mass-weighted fit of each image to the first one, or to the one before it with `molecular` 2 or `adjacent_alignment=True`.
- Rates and paths of the fixed-energy route no longer depend on the units of the input. The rate was wrong without an error when the unit of time was long: for an H atom at 119 K and 64 beads, `ln k` was off by 0.02 with time in units of 10 ns and by 3.7 with microseconds. In SI units the band stopped with the error "band image coincides with both neighbours". Atomic units, and eV, angstrom and dalton with fs or ps, gave the right rate and still do.
- `MetastableWell::ring_rate`, `ArcState::rate`, the ring and arc searches and `CyclicChain` accept any unit of time. With time in seconds they stopped with "the fluctuations of the ring or of its well are singular or unresolved" or "the closed-chain border does not resolve its constraints". Rates in atomic units, fs and ps were right and do not change. The constraint scale balances the closed-chain border against the interior response to the constraints. A link of duration 1e-8 beside links of duration about 0.4, placed where the chain opens, used to set that scale, and the determinant was dropped; a long link at one end beside stiff interior links keeps its constraints and determinant as well.
- The rate and the search of a long arc no longer end in "singular or unresolved unpivoted Schur block". The fluctuations of a closed path were factored from the place where it moves fastest. An orbit has two such places, one on each side of its turning point, and rounding chose between them. From the one behind the turning point a pivot at that point is zero to rounding for a period of about 40 over the frequency of the well. The other place is now taken when a pivot is that small.
  - All releases from 0.7.0 to 0.9.1 have this fault. It stopped 7 of 1400 arcs of 129 nodes on model wells, and all 7 now have a rate. No rate was wrong.
- A molecular band converges to the path of least action by default when the molecule turns far along it. Each image is now fitted to the one before it (`adjacent_alignment`), where it was fitted to the first image. The old fit left a rotation between neighboring images, and the action stayed too large for any number of images. All releases from 0.1.0 to 0.9.1 have the old default.
  - Other numbers come from Rust with `Masses::molecule`, and from Python with `molecular=True` in `lineb_solve`, `lineb_rate_from_hessians` and `lineb_solve_from_ini`, where `adjacent_alignment` is not set. Runs with one mass per coordinate keep their numbers.
  - The change is small for a molecule that hardly turns: 4e-4 in `ln k` for a slightly bent transfer of an atom. For an atom of mass 1 that swings around a diatomic of masses 12 and 14, the action at a fifth of the barrier goes from 46.912 to 45.386, where 45.386 is exact, and the rate at 120 K rises by a factor of 4.0. At 100 K the factor is 52.
  - The C interface has no default and keeps its numbers. `molecular` 0, 1 and 2 mean what they meant. C callers with `molecular` 1 (`RGINSTANTON_LINEB_MASSES_MOLECULE`) still get the fit to the first image and should pass 2 (`RGINSTANTON_LINEB_MASSES_MOLECULE_ADJACENT`).
  - `Masses::with_adjacent_alignment(false)` in Rust and `adjacent_alignment=False` in Python select the old fit.
- `thermal_instanton_start` records the period of the orbit at the energy it records. It joined a harmonic dwell to straight links between the images, and wrote the requested period on an orbit of another one: 31.4 for 49.5 on the double well `(x^2 - 1)^2 / 4` at a fifth of the crossover temperature, and 1 % off on a cubic well. The time now comes from the energies of the surface along the path, both turning points lie on the recorded energy, and the nodes are the places of that motion. Wells of one coordinate agree with the elliptic integrals to 3e-6 of the period.
- `thermal_instanton_start` finds a start in valleys between a light and a heavy mass, where the search for the geodesic stopped. A straight valley turned by 30 degrees between the masses 1 and 1836 is one of them, and so are valleys that bend strongly toward the heavy coordinate.
- `thermal_instanton_start` holds a coordinate that is too slow to move within the period where the mean force on it vanishes. The search for the geodesic failed there, or a search from the start found no orbit.
- `beads` and `quadrature_pairs` have an upper limit in Rust, C and Python. `lineb_solve(..., beads=2**40)` ended the Python process, and `quadrature_pairs=2**40` never came back.
  - `beads` goes to 65536 (`lineb::MAX_BEADS`, `RGINSTANTON_LINEB_MAX_BEADS`), and `quadrature_pairs` to 4096 (`lineb::MAX_QUADRATURE_PAIRS`, `RGINSTANTON_LINEB_MAX_QUADRATURE_PAIRS`). A larger value is an error that names the limit, before the search starts.
  - A rate below that limit can still need more memory than there is, for example 65536 beads for one atom with interpolated Hessians. That was the end of the process too, and is now an error that gives the size. The memory of the ring is asked for before the search and before any image Hessian.
  - `rginstanton_lineb_rate_from_hessians` refuses more support indices than images before it reads them.
- `fixed_energy_mep_seed` refuses a branch that begins below its next energy level. It took the point as the image of that level.
- `lineb_solve` and `LinebSession::path` no longer end in "the half-period step underflowed" when the forces have small errors. The half period from the dynamics follows the forces alone, and with an error of one sign the motion turned back before the end of the path. With smooth errors of 1e-5 hartree/bohr this stopped 11 of 36 runs of a free molecule, although the action was right.
  - With an error of the other sign, `half_period_dynamics` and `temperature_dynamics` were off without an error, by up to 5 % in those runs. They are now within 0.8 % of the half period from the energies. The action, `half_period`, `temperature` and the rate do not change.
  - Forces whose work along the path misses the energy by more than half the height of the barrier are an error that says so, whether they do too much work or too little. So are forces that turn the motion back before the last chord of the path, where the time to the end would skip the rest of the barrier.
- `half_period_dynamics` and `temperature_dynamics` of `lineb_solve`, `rginstanton_lineb_solve` and `LinebSession::path` follow a barrier with a steep side. The step of the motion came from the distance of the images and could jump over that side. With right forces the time was off by up to 28 % with the default `quadrature_pairs=4`, and by a factor of 7.5 with 1, without an error, or the run ended because the motion turned back. It is now within 1.5 %.
  - When the two half periods differ by more than 1 %, the motion is repeated with shorter steps until their difference settles. With errors of 1e-4 hartree/bohr on a barrier of 0.005 hartree that took 830 evaluations for 230. Noise that differs from one point to the next cannot settle, and the motion stops after about 5 times the evaluations. Without such a difference nothing changes.
  - The action, `half_period`, `temperature` and the rate do not change.
- A Hessian step that is too short for the coordinates is an error. The displaced images were equal to the image itself, so the Hessians were zero and the rate was wrong without an error: with `image_hessian_step=1e-16` on a barrier 4 bohr from the origin it was too fast by a factor of 3.5 million, and with 1e-15 by a factor of 1.4.
  - The step has to be at least 1e-11 times the largest Cartesian coordinate. From there on the error of `ln k` was below 5e-5 on that barrier, and it grows as the step gets shorter.
  - The check covers `image_hessian_step` in Python, C and INI files, and in Rust `hqtst_rate_interpolated_hessian_with_step`, the other rates with a step, `cartesian_image_hessian`, `ward_cartesian_hessian`, `HessianDifferences` and the `hessian_step` of the ring and arc searches. `curvature_trace_gradients` takes a second difference and needs a step of at least 1e-6 times the largest coordinate.
- Forces that do not match the energies are an error in `lineb_solve`, `rginstanton_lineb_solve` and `LinebSession::path`, with both clocks. The search converges on forces in a wrong unit, because the energies alone fix the action. The rate was wrong without an error: by a factor of 350 for forces in hartree/angstrom with lengths in bohr, and by `exp(27)` for forces in eV/bohr with energies in hartree, on a barrier of 0.02 hartree.
  - The work of the forces along the path has to be the change of the energy to within 20 %. The check reads the values that the action takes. When they put the forces in doubt, it takes more points along the path, at most 512 panels on each chord, before it refuses, so a band that is too coarse to tell does not make right forces wrong.
  - Errors of real forces pass. Errors of 3e-4 hartree/bohr moved that ratio by less than 2 % on barriers of 0.002 to 0.02 hartree, and a constant error does not count.
  - With the wrong sign the search often does not converge. Its error now says that the forces of the last band do not match the energies.
- `optimize_ring` names the cause when it stops at a ring that can move without a force. It said "closed-chain response misses its equations", as if the solution were wrong. The solution was right to about 1e-6 or better, but the equations were almost singular.
  - With links that are too long for the fastest vibration along the path, the error gives their length and the number of nodes to use.
  - Where the links are short and the path of a reflected ring turns back between its ends, the error names the node.
  - `CyclicChain::solve` says that the chain is almost singular. Its bounds are the same.
  - A response that does miss its equations, because a small pivot cost digits, is solved once more for what is left. All other responses are the same.
- A molecule on a surface that is fixed in space is an error when the images are aligned (`molecular=True` in Python and INI files, `molecular` 1 or 2 in C, `Masses::molecule` in Rust). The alignment moved the images to other places of the surface and dropped the net force and torque, so the path and the rate were wrong without an error. A diatomic that hops over a ridge had the action 2.36 instead of 19.12, and an atom that moves between two atoms held in place had 73.1 instead of 7.44.
  - Set `molecular=False` (`molecular` 0, `Masses::coordinates`) on such a surface.
  - Two more evaluations at the start of each run compare the energy of the highest image with that of two moved and turned copies. A change above 2 % of the height of that image above the tunneling energy is refused. Weaker surfaces pass; they changed the action by less than 1 % in the case tested.
  - Forces with errors do not trigger it.
- `lineb_solve`, `rginstanton_lineb_solve` and `LinebSession::path` give the half period when the energies carry noise. Next to a turning point the noise hides how far the energy lies above `E`, and the integral of the half period halved its step without end. The run failed after the whole search with "the tunneling momentum vanishes before the end of the path", or went on calling the surface. For H + CH4 with 16 images and noise of 1e-8 hartree this stopped the runs at all of 10 energies, and noise of 1e-14 stopped 6.
  - All releases up to 0.9.1 have this fault. It affects every surface whose energies are not smooth to rounding, such as electronic-structure programs, with the default clock. `interpolated_force_clock` does not use this integral.
  - The noise is measured from the energies, and only where the integral does not settle. With exact energies the results do not change in any bit. With noise of 1e-8 hartree all 10 energies now have their action to within 2e-6 of its value and their temperature to within 0.2 %, in 2400 to 5900 calls.
  - `energy_noise` of `LinebPath` and of the Python result, and `rginstanton_lineb_energy_noise()` in C, give the standard deviation of the noise where it decided how finely the half period was measured.
  - Noise too large for the rise of the energy between an end of the path and the next image is an error that names it. So is a search whose `opt_tol` lies more than 30 times below the force that the noise leaves on an end image: it stops when the force has not fallen for 100 steps, where it used all of `max_steps`.
  - The integral of the half period and the motion along the path have an upper limit of calls.

## [0.9.1] - 2026-12-25

### Fixed

- `cyclic_chain` handles zero-length slice views without calling `to_owned()` on empty array views, fixing debug-build assertion panics under `ndarray` 0.17.2.

### Changed

- Production library paths replace `unwrap()` and `expect()` calls with error propagation and bounds-checked slice access.
- Build, release, policy, and documentation workflows call the pinned shared definitions in `stackhands/.github` `v0.1.0` and `meerkat` 0.10.1 with a locked `pixi.lock`, alongside `CONTRIBUTING.md` and `CITATION.cff`.

## [0.9.0] - 2026-12-25

This release starts a thermal search without a guess for the path, and places an image of a fixed-energy seed with about ten surface calls instead of about eighty. The new interface is Rust only. The C interface and the Python package keep theirs.

### Added

- `thermal_instanton_start` builds the start of a reflected ring from a minimum, a saddle and a period, without a guess for the shape of the path. It lowers a path of fixed energy from the saddle, shortens it as a geodesic of the Jacobi metric at zero energy, joins a harmonic dwell so that the round trip has the period, and reads the nodes off that orbit. The module `geodesic` holds the steps.

### Changed

- The crate needs `rgsaddle` 3.2, `rgmin` 2.2.1 and `rgsafemath-core` 0.12.
- `fixed_energy_mep_seed` finds the images of its branches with about ten surface calls each, where it took about eighty. The first step of an energy slice is the one a straight slope needs, and the crossing is the root of `rgmin::root::brent`. Where the straight line to the next level reaches it, the image is the same to rounding error. Where a valley bends, a branch turns at other points.

### Fixed

- `goswami_factor` keeps the anharmonic shift for every energy above the reactant energy. It returned a shift of 0 when `alpha_e` was below about 1.8e-12, where the exact shift of a barrier `cos^2 s` at an energy of 1e-14 is about 48. The transmission there was too large by that exponent.
- `goswami_factor` keeps the digits of the shift on a very thin barrier, with an action far below `hbar`. The error was about 0.02 at an action of 4e-8 `hbar`.
- `LinebPath::goswami_factor` finds the anharmonic weight next to the barrier top. It took the weight from the difference of the action and the half period, whose quadrature errors exceed that difference at a relative depth below about 1e-5. On a parabola, where the shift is 0, it gave -0.40 at a depth of 1e-5 and -0.57 at 1e-6. Below 3e-8 it gave 0 for every barrier, where the shift of an Eckart barrier is -0.57. The weight now comes from one integral that vanishes on a parabola, over the same surface calls. It is 0 only where the rounding of the energies hides the shape of the barrier. The manual page [Goswami factor](https://rginstanton.rgoswami.me/goswami.html) gives these depths.
- `goswami_factor` without the moment `I_3` keeps the anharmonic weight down to a relative depth of 7e-12 below the barrier top, where it dropped it at 3e-8.

## [0.8.0] - 2026-12-24

This release moves to `rgsaddle` 3 and `rgmin` 2, so a program that links them next to this crate has one copy of each. It also gives the error of a rate: how the rate through a ring changes with the surface, and how uncertain it is on a learned one. The new interface is Rust only. The C interface and the Python package keep theirs.

### Added

- **The error of a rate.** `MetastableWell::ring_response` gives the derivative of the logarithm of the rate through a ring in the energies, gradients and Hessians of the surface. `RateResponse::change` corrects a rate on a model or a cheaper surface by the values of a better one at the same points, and `RateResponse::variance` takes the covariance of a model. `curvature_trace_gradients` takes the third derivatives that this needs from differences of gradients.
- `RingFluctuations` holds the fluctuations about a stationary ring: its unstable direction (`unstable_mode`), its move under other forces (`shift`, `shift_width`) and its width (`spread`).
- `LearnedSurface::covariance` gives the joint covariance of the energies and gradients of a model at a set of points. `gpridge::Model` and `WeightedSurface` answer it.
- `RigidOrbit::log_volume_gradient`.
- `midpoint_taylor_action`, the classical action of one frozen quadratic potential over a single imaginary-time segment, including a constant gradient and a negative mode short of its first caustic.

### Changed

- **Breaking:** require `rgsaddle` 3 and `rgmin` 2, which bring `linkcell` 0.8 and `minimage` 0.3. The modules and types that this crate re-exports from `rgsaddle`, the optimizer of `LinebConfig` and the types of `rgmin::laplace_quad` are those of these versions. The logarithms and errors of `goswami_thermal_factor` change by at most 1e-15.
- Require `rgsafemath-core` 0.11, whose logarithms have smaller errors. The exponents and factors of `goswami_factor` change by at most 5e-15. In the examples, the rates of rings and arcs, the action of a path at a fixed energy, and the thermal factors keep all their digits.

### Fixed

- The rates of rings and arcs accept the Hessians of a model, which are symmetric to its rounding only. A skew part between the rounding of the elimination and 1e-12 of the norm passed the first check and then failed as "Schur block asymmetry exceeds arithmetic roundoff", and a larger one was refused. A link now has the symmetric parts of the Hessians at its ends. `ArcTailAction::evaluate_force_gradient` does the same with the derivatives of the Hessians, and `ArcTailAction::curvature_changes` with its Hessians.

### Documentation

- The Rust modules and the manual name the sources of the links with a harmonic reference, of the determinants and of the fluctuations about a ring. The module `arc_tail` derives its harmonic tail and the order of the error that the tail leaves.

## [0.7.0] - 2026-12-23

This release adds instantons at a fixed temperature: ring polymers and arcs with harmonic tails, decay rates through them, and searches on a model that learns the surface on the way. The new interface is Rust only. The C interface and the Python package keep theirs.

### Added

- **Ring polymers.** `RingAction` joins the nodes of a closed path by exact harmonic links. `RingClosure::{Periodic, Image, Reflected}` ends the last link on the first node, on a symmetry image of it, or lets the path run back the way it came, so that only half of it is stored. `optimize_ring` finds the stationary path in a time linear in the number of nodes, and `optimize_ring_amplitude` finds the small orbit just below the crossover temperature.
- **Arcs with a harmonic tail.** `optimize_arc` finds the stationary loop of an `ArcTailAction` at a free or a fixed duration. `ArcQuadrature` selects its quadrature, and the correction of `ArcForceGradient` raises the order of the residual quadrature from two to four.
- **Rates.** `MetastableWell::ring_rate` and `ArcState::rate` give the decay rate of a well through a stationary path, and `MetastableWell::log_transition_state_rate` that of harmonic transition-state theory with quantum vibrations. `log_family_rate` and `log_constrained_weight` add up loops that share a soft coordinate. `RigidMotion` takes the translations and rotations of a system out of the fluctuations, also for linear molecules.
- **Searches on a model.** A `LearnedSurface` is a model that learns the values a search measures; `gpridge::Model` is one. `optimize_learned_line_neb`, `optimize_learned_ring` and `optimize_learned_arc` move the whole path on the model, and the surface alone decides whether it is stationary. `ModelledSurface` lets `optimize_ring` and `optimize_arc` take their Hessians from a model. `CalibratedModel` gives a model the exact energy, gradient and Hessian of one point.
- **Bands.** `LineNebRule::EqualArc` spaces the images of a band at equal distances without springs, and `LineNebRule::Smoothed` uses non-oscillatory tangents and smoothed action forces. `InteriorBelowEnergy::Restore` brings back an image that a step carried out of the barrier. `LineNebConfig::with_geometric_scaling` keeps the step of an image near a turning point finite, and `with_endpoint_kappa_last` sets the restraint of the last image on its own.
- `LineNebConfig::evaluate` and `MeasuredBand` return the action and the forces of a band to a host that has its own optimizer. `LineNebConfig::orbit` returns the closed orbit along a band: its action, period and temperature, its Euclidean action, and its positions at equal times.
- `LineNebReport::enters_barrier` says whether a band is a tunnelling path. `transverse_force_sum` and `endpoint_energy_error` report its residuals.
- `CyclicChain` factors a closed chain of links with a symmetry operation and linear constraints. `HarmonicPathCorrection` updates the determinant of a loop for curvature changes at a few nodes. `SegmentChain::solve_columns`, `RestrictedDeterminant::log_density_ratio`, `Inertia::is_positive`, `shifted_log_det_plus` and `soft_mode_partition` complete the determinants of open chains and soft modes.
- `stationary_bath_reference` and `bounded_stationary_bath_reference` take a harmonic bath from the Hessian of a saddle.
- `WeightedSurface` shows a Cartesian `PointSurface` in mass-weighted coordinates, with energies from the bottom of a well.
- `gpridge::Model::feature_distances` and `gpridge::Model::posterior_covariance`. The latter needs version 1.27 of the GPRidge C ABI.
- The manual page [Instantons at a fixed temperature](https://rginstanton.rgoswami.me/thermal.html) with the example `metastable_decay`, and sections on actions, spacing rules and models in [Host-stepped LI-NEB](https://rginstanton.rgoswami.me/line-neb.html).

### Changed

- **Breaking:** require `rgsaddle` `2.1.0` and `rgmin` `1.7.0` from crates.io in place of `rgsaddle` `0.8` and the `rgmin` `v1.1.1` Git tag, so that one build with either crate resolves a single version of each, and of `rgsafemath-core`. The types and modules that this crate re-exports from `rgsaddle` are those of 2.1; `SpringKind::EnergyWeighted` has the new field `ends`.
- **Breaking:** `ArcTailEvaluation` has the new field `quadrature` and is non-exhaustive.
- `gpridge::Model::update_observations` keeps at least one row for every image of its band, also when `local_window` is smaller. It fits again when other rows have become the nearest, even if none is new.
- The feature `gjp-native` uses `gauss-jacobi-quad` `0.6`.

### Fixed

- The crate builds again as a dependency. A new resolution of 0.6.0 pairs `rgsaddle` `0.8.0` with `rgmin` `0.9.1`, which do not compile together.
- `fixed_energy_mep_seed` follows a valley that bends. When the energy along a line rises again above the next level, the search turns to the force at the last point before the rise; it used to double its step past the lowest point of the line and could leave the valley until the surface returned a non-finite value.
- The shared library links against GPRidge 1.5.
- `serde_json` `1.0.157` in the lock file resolves RUSTSEC-2026-0649, RUSTSEC-2026-0650 and RUSTSEC-2026-0659.
- The guide asks for the version of `rgconf` that reads the configuration profiles, 0.6.0 or later.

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
