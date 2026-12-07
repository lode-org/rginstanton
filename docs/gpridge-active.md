# Active-learning LI-NEB with GPRidge and support-subset Hessians

When potential evaluations come from electronic-structure calculations, two costs dominate a fixed-energy instanton rate: relaxing the path images to native stationarity and building the Cartesian Hessians used in the fluctuation determinant. `rginstanton` addresses both through two composable interfaces:

1. Multi-pass active learning over `TheochemUI/gpridge` (C ABI `1.12`–`1.26`) in `LinebSession::propose_gpridge` / `propose_gpridge_with_prior`, which drives the LI-NEB optimizer on a Gaussian-process surrogate and verifies every proposed band directly against the physical potential.
2. Decoupled support-subset curvature evaluation in `hqtst_rate_from_support_hessians` / `rginstanton_lineb_rate_from_hessians` / `rginstanton.lineb_rate_from_hessians`, which interpolates precomputed Cartesian Hessians supplied on a chosen subset of band images onto an arbitrary bead ring.

## Multi-pass GPRidge active learning

Lowering `surrogateGp.covarianceNoiseVariance` to `1e-10` and `surrogateGp.jitterVariance` to `1e-12` lets the surrogate interpolate smooth forces closely enough to satisfy tight LI-NEB tolerances in a single outer fit, cutting physical optimizer gradient calls by **23.7×–33.0×** relative to physical FIRE2 on the 3D coupled Eckart benchmark (`examples/gpridge_active_lineb.py`).

![Physical optimizer gradient call counts and speedup comparing FIRE2, default-noise GPRidge, and tight-noise GPRidge on a 3D coupled Eckart barrier.](_static/gpridge-active-lineb.svg)

## Decoupled support-subset Hessian rates

`rginstanton.lineb_rate_from_hessians` accepts precomputed Cartesian Hessians on a strictly increasing subset of band image indices (including both endpoints `0` and `n_images - 1`) and interpolates them onto the ring. On the anharmonic bath-coupled Eckart benchmark (`examples/support_subset_hessians.py`), keeping turning-point neighbors (`[0, 1, 3, 5, 7, 9, 10]`) cuts curvature cost by 36% while preserving `negative_modes == 1` and staying within 0.016%–1.09% of full 11-image curvature.

![Relative rate error versus support placement and curvature gradient cost across 5- to 11-support Hessian schedules on a coupled Eckart benchmark.](_static/support-subset-hessians.svg)

See `docs/orgmode/gpridge-active.org` for the complete walkthrough, code listings, and configuration key reference.
