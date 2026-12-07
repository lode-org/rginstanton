This page explains what rginstanton solves, how the fixed-energy formulation relates to the fixed-temperature ring-polymer instanton used by i-PI and DL-FIND, and what that difference buys in practice. It starts with a picture of the path search, then outlines the derivation from the tunnelling action to the rate, works one example by hand, and ends with a measured comparison on a molecular reaction.

# What the path search finds

Pick an energy `E` below the top of the barrier. On each side of the barrier the points where the potential equals `E` form a contour, `V = E`. Classically the system stops there and turns back, so these points are the turning points. Between the two sides lies the barrier region `V > E`, and a quantum particle tunnels through that region.

Every path that joins the two sides of the contour has a cost, the abbreviated action `W = integral of sqrt(2 (V - E)) ds` taken along the path in mass-weighted coordinates. Each step `ds` costs more where the barrier rises far above `E`. In the figure below, the short chord crosses the high ground inside the arc and costs the most (`W = 1.506`), the longer minimum-energy path follows the arc through the saddle (`W = 1.431`), and the minimum-action path cuts the corner between them (`W = 1.373`). The probability of tunnelling at energy `E` is about `exp(-2 W / hbar)`, so the path with the smallest `W` dominates. This page keeps `hbar` outside `W`. The [Host-stepped LI-NEB](line-neb.md) page divides that same integral by `hbar` inside the reported action, and the default `hbar = 1` makes the two numbers equal. The path search finds that minimum-action path, and its ends are free to slide along the contour to wherever the total cost is lowest.

LI-NEB finds it with a chain of images, the way a nudged elastic band finds a minimum-energy path. Each interior image moves along the part of `-grad W` perpendicular to the chain. Springs along the chain keep the images evenly spaced. Each end image keeps only the part of its spring force perpendicular to its own energy gradient, which is the part tangent to the contour, plus a restraint along that gradient, which returns the endpoint to `V = E`. The ends stay turning points while they slide. When the chain stops moving it is the discretized minimum-action path.

The search returns `W(E)`, and with it the tunnelling probability `exp(-2 W(E) / hbar)` at that energy. One crossing is motion on the inverted potential, the surface `-V` with the barrier turned into a valley, and that one-way time is the half period `tau(E) / 2`. The full orbit, out and back, has period `tau(E)`. The temperature `T = hbar / (k_B tau)` comes from that full period, and at that temperature the path is the instanton, the tunnelling orbit. Weighting the probability by the Boltzmann factor and integrating over `E` gives the thermal rate. A ring-polymer instanton code fixes the temperature instead and searches for the periodic orbit of period `hbar / (k_B T)`.

![Contours of a two-dimensional model surface with a curved valley and a barrier at the top of the arc. The black contours are V = E, one loop around each well. Three paths join the two sides: the minimum-energy path along the arc with W = 1.431, the straight line between the same turning points with W = 1.506, and the minimum-action path between the arc and the chord with W = 1.373.](_static/path-search-contour.svg)

*A curved valley in a two-dimensional model surface, one unit mass per coordinate, at `E = 0.25`, with the saddle at `V = 1`; energies and lengths are in reduced units of the model. The minimum-energy path follows the arc and climbs to the saddle. The straight line between the same turning points crosses the high ground inside the arc. The minimum-action path cuts part of the corner and has the smallest abbreviated action `W`. Its ends slide along the contour `V = E` (black). `docs/data/make_path_search_figure.py` computes all three paths and draws the figure.*

The rest of the page states these steps as equations.

# Semiclassical tunneling at a fixed energy

Write `q = M^{1/2} x` for mass-weighted Cartesian coordinates and `s` for arc length in `q`. Below the barrier, the semiclassical (JWKB) tunneling probability at energy `E` is `exp(-2 W(E) / hbar)`, with the abbreviated action

``` math
 W(E) = \int_{q'}^{q''} \sqrt{2\,[V(q) - E]}\,\mathrm{d}s
```

taken between two turning points `q'` and `q''` on the surface `V = E`, one on each side of the barrier. The optimal tunneling path makes `W` stationary over all paths joining the two turning surfaces. It plays the role for tunnelling at fixed energy that the minimum energy path plays for classical passage over the saddle.

The same path is the trajectory of a classical particle on the inverted surface `-V`. Leaving `q'` at rest, it reaches `q''` after the half period

``` math
 \tau(E)/2 = -\frac{\mathrm{d}W}{\mathrm{d}E} = \int_{q'}^{q''} \frac{\mathrm{d}s}{\sqrt{2\,[V(q)-E]}}
```

and returns. The closed orbit of period `tau` is the instanton for the temperature `T = hbar / (k_B tau)`. Its Euclidean action is the Legendre transform `S(tau) = 2 W(E) + E tau`, with `dS/dtau = E`. A stationary path at fixed `E` is therefore the stationary orbit of period `tau(E)`, and an energy ladder `E_1 > E_2 > ...` maps one to one onto a temperature ladder below the crossover temperature, where the instanton period matches the period of the unstable mode at the saddle and above which there is no tunnelling orbit below the barrier.

# The line-integral nudged elastic band

LI-NEB discretizes the path into `n` images `q_1 ... q_n` and evaluates `W` by the trapezoid rule shown on the [LI-NEB tutorial](lineb.md). Interior images move along the component of `-grad W` perpendicular to the improved tangent, and springs along the tangent keep them evenly spaced. The two endpoints are restrained to `V = E` by the force projection of Eqs. 19 to 22 of the paper, described on the [Host-stepped LI-NEB](line-neb.md) page. The search space therefore has `n D` coordinates for `D` mobile Cartesian degrees of freedom. A short band resolves `W`, because `W` is a smooth line integral.

Once the band converges, rginstanton splines it in mass-weighted coordinates, integrates the motion on `-V` along the spline to obtain `tau(E)` and the temperature, and places `P` replicas at equal imaginary times `j tau / P`. These replicas form the ring polymer. On that ring the library evaluates Richardson's harmonic quantum transition-state rate, Int. Rev. Phys. Chem. 37, 171 (2018), eq. 52. The library returns the logarithm of the projected flux below. When the permutation mode alone is projected out, that flux is the product of the rate and the reactant partition function,

``` math
 \begin{aligned} k Z_r = {}& \Lambda_N^{-1}\,(\beta_N \hbar)^{-1}\sqrt{B_N} \\ &\times \prod_k'\left(\beta_N \hbar \sqrt{|\lambda_k|}\right)^{-1} \\ &\times \exp(-\beta_N U) \end{aligned}
```

with `beta_N = tau / (hbar P)` and `Lambda_N = sqrt(2 pi beta_N hbar^2)` in mass-weighted coordinates. `B_N` is the sum of the squared mass-weighted steps around the ring. `U` is the ring-polymer potential of the replicas, so the exponent `beta_N U` is the bead action. The prime on the product means it runs over the eigenvalues `lambda_k` of the ring-polymer Hessian after the gauge modes are removed. `log_rate_over_reactant` is the natural logarithm of the whole displayed flux: `Lambda_N^{-1}`, `(beta_N hbar)^{-1}`, `sqrt(B_N)`, the primed product and `exp(-beta_N U)`. The masses decide which modes are gauge modes.

- Coordinate masses (`Masses::coordinates`, `molecular=False` in Python, `molecular` 0 in C) remove only the permutation mode, the time translation of the replicas around the ring. Then `log_rate_over_reactant` equals `ln(k Z_r)`, and subtracting `ln Z_r` on the same energy origin gives `ln k`.
- Atomic masses for a free molecule (`Masses::molecule`, `molecular=True` in Python, `molecular` 1 or 2 in C) also remove the rigid translations and rotations of the whole ring. The stored value is then a projected flux, not `ln(k Z_r)`. The [LI-NEB tutorial](lineb.md) gives the conversion to an absolute rate at the end of its section on the orbit residual and the rate in inverse seconds. For a nonlinear molecule that conversion subtracts the log of the reactant vibrational partition function and adds the rigid-mode terms `6 ln P` and half the log of `det I_ring / det I_r`, with `I_ring` the inertia of the instanton ring. Dividing by `Z_r` alone drops the rigid-mode terms. On the 240-bead ammonia-borane rings below, `6 ln 240` alone is 32.9 nats.

# From the action to the rate

The steps from the path to the rate follow the microcanonical instanton theory of Richardson:

1.  The JWKB tunnelling probability at energy `E` is `N(E) = exp(-2 W(E) / hbar)` in the deep-tunnelling limit, with `W(E)` the minimum over paths found above.
2.  The thermal rate integrates the flux over energy with the Boltzmann weight, `k(T) Z_r = (2 pi hbar)^{-1} integral N(E) exp(-beta E) dE` with `beta = 1 / (k_B T)`.
3.  The exponent `-2 W(E) / hbar - beta E` is stationary where `-2 dW/dE = beta hbar`. The full period is `tau = -2 dW/dE`, so that stationarity condition is `tau(E) = beta hbar`. The energy that dominates the integral at temperature `T` is the one whose orbit has period `hbar / (k_B T)`. That orbit is the instanton.
4.  At that energy the exponent equals `-S(tau) / hbar`, the Euclidean action of the orbit, by the Legendre transform above. A second-order expansion about the orbit supplies the primed product over `lambda_k` in the rate formula above. Evaluated on the `P` replicas, the harmonic quantum transition-state rate is the displayed flux above: `Lambda_N^{-1}`, `(beta_N hbar)^{-1}`, `sqrt(B_N)`, the primed product and `exp(-beta_N U)`. The library returns the logarithm of that flux under the mass conditions above.

The path search supplies steps 1 and 3 at once, because one converged path gives both `W(E)` and `tau(E)`. rginstanton then evaluates step 4 on the ring built from that path.

# Two ways to build the ring Hessian

The determinant needs second derivatives at every replica. rginstanton offers two routes, and both report their gradient counts.

- The direct rate applies the ring-polymer Hessian `H_P` block by block from Hessian-vector products at the `P/2 + 1` symmetry-distinct replicas. With central differences this costs `(P/2 + 1)(1 + 2 D)` gradients.
- The interpolated rate measures one Cartesian Hessian at each of the `n` converged images, interpolates the blocks onto the replicas along the path, and evaluates one energy and gradient per replica. This is the image-Hessian approximation of section II.D of Ásgeirsson et al. It costs `2 n D + P` gradients.

The second count grows with the number of images, not with `D` times the number of beads. Raising `P` to approach the continuum limit adds one gradient per bead. For ammonia borane (`D = 24`) with ten images and 240 beads, the interpolated rate costs 720 gradients, where the direct central-difference ring Hessian at the same bead count would cost `(240/2 + 1)(1 + 2 x 24) = 5,929`. The i-PI count used in the cost figure below, `(P/2)(1 + 2 D) = 5,880`, has one fewer replica.

# Fixed temperature versus fixed energy

Ring-polymer instanton (RPI) codes such as i-PI and DL-FIND choose a temperature, discretize the orbit into `P` beads with `beta_P = beta / P`, and locate a first-order saddle of the ring-polymer potential in `(P/2) D` coordinates for a half ring. The two formulations describe the same orbit. They differ in what is fixed, what is optimized, and how the cost scales.

|  | Ring-polymer instanton (i-PI, DL-FIND) | LI-NEB (rginstanton) |
|----|----|----|
| Fixed quantity | temperature `T` | energy `E` |
| Search coordinates | `(P/2) D` bead coordinates | `n D` image coordinates, `n` independent of `P` |
| Stationary point sought | first-order saddle of the ring-polymer potential | minimum of `W` over paths between turning surfaces |
| Bead count | set before the search; a finer ring means a new search | chosen after the search; the converged path is resampled |
| Rate Hessian | finite differences at every distinct bead | direct, or interpolated from `n` image Hessians at `2 n D + P` gradients |
| Bead convergence | extrapolation over separate searches in `1/P^2` | evaluate several `P` on one converged path |
| By-products | `S(beta)` at the chosen `T` | `W(E)`, `tau(E)`, `T(E)` and the turning points |
| Near the crossover | the ring collapses towards the saddle as `T` rises | an energy just below the barrier gives a short path and a well-defined `T` |

The fixed-energy form has three practical consequences.

1.  The bead count is a post-processing parameter. A converged band supports any `P`, so a continuum-limit check reuses one search, and a 240-bead rate is affordable on an electronic-structure surface.
2.  The temperature is an output. Each energy gives the temperature at which that path is the instanton, so a ladder of energies traces the rate curve without guessing where the crossover lies, and the microcanonical quantities `W(E)` and `tau(E)` come at no extra cost.
3.  Every call is accounted for. The solver reports surface calls by phase (seed, optimization, path preparation, quadrature, dynamics, rate), the stationarity residual of the reconstructed ring, and the number of unstable modes, so a rate is reported together with its cost and its quality.

# Where the discretization error enters

A ring-polymer instanton discretizes one object, the ring of `P` beads, and both the orbit and its fluctuations come from it. The saddle of the `P`-bead ring-polymer potential is a different point for every `P`, and the rate converges towards the continuum value as the ring is refined. The leading error in `ln k` goes as `1/P^2`, which is why i-PI rates are extrapolated from two or more bead counts, each with its own search and its own ring Hessian.

LI-NEB separates two discretizations that a ring couples.

- The path. The search minimizes the line integral `W(E)` over `n` images joined by an interpolating curve. Its error depends on `n` and on the interpolation, not on `P`. Ten images were enough for ammonia borane.
- The ring. After the search, the `P` replicas are placed on the converged path at equal steps of imaginary time, using the period `tau(E)` of that path, and the fluctuation determinant is evaluated there. Only this step depends on `P`, and refining it costs `P` further gradients with interpolated image Hessians.

So the continuum limit in `P` is reached on a fixed orbit, without moving the stationary point. On ammonia borane the 240-bead LI rate fell within -0.14% to +1.06% of the i-PI rate extrapolated in `1/P^2` from 32 and 64 beads, at 20 temperatures, while 64-bead i-PI rings sat 0.4% to 1.9% below it. That gap is the bead error of the ring, and it closes as the i-PI ring is refined.

# When each route costs less

The measured costs below set the trade-off. LI-NEB spends more gradients on the path search and fewer on the rate.

- A ring-polymer code costs less for one rate at one temperature with a modest ring. On ammonia borane a 64-bead i-PI rate took 1,728 gradients in the median, against 2,216 requested gradients for one LI energy at 240 beads.
- LI-NEB costs less once the ring needs many beads. A 240-bead i-PI ring Hessian alone needs 5,880 gradients, and every further bead count needs a new search. One converged LI path supports every later bead count, and each count costs `P` further gradients on that path.
- LI-NEB also costs less for a rate curve near the crossover temperature defined above. There a ring-polymer search starts from a ring that collapses towards the saddle. An energy just below the barrier still gives a short, well-defined path.
- A ring-polymer code is the direct choice when the temperature is the input and the force driver already speaks its protocol, as i-PI does for many electronic-structure codes. rginstanton needs a callback that returns an energy and a Cartesian gradient, and builds the image Hessians of the interpolated rate from central differences of that gradient.

# Beyond the primitive WKB probability

The probability `exp(-2 W / hbar)` is the leading term of the JWKB expansion. It tends to one at the barrier top, where the transmission through a parabolic top is one half, and it misses the anharmonicity of the barrier. The `goswami` module corrects both from quantities the converged path already carries, so the correction needs no further surface evaluations.

The inputs are the one-way action `W(E)`, the half period `tau_half(E) = -dW/dE`, and optionally the moment `I_3(E)`, together with the barrier energy `V_b` and the reactant energy `V_R`. `desingularized_turning_quadrature` evaluates `W`, `tau_half`, `I_3` and `I_5` along a turning bracket with the substitution `s = (s_L + s_R)/2 - (s_R - s_L) cos(theta) / 2`, which cancels the inverse square root at both turning points:

``` text
W       = int sqrt(2 (V - E)) ds
tau_half = int ds / sqrt(2 (V - E))
I_3     = int [2 (V - E)]^{3/2} ds,     dI_3/dE = -3 W
I_5     = int [2 (V - E)]^{5/2} ds,     dI_5/dE = -5 I_3
```

`goswami_factor` then forms the dimensionless shape invariant

``` text
eta = 2 W / (4 (V_b - E) tau_half)
```

which is 1/2 for a parabolic barrier top and below 1/2 for a barrier that softens away from its top, such as the Eckart barrier of the example below. With `I_3` it also forms `eta_2 = I_3 / (3 (V_b - E) W)`, again 1/2 on a parabola. The deviations from 1/2 set an anharmonic weight, zero on a parabola and one on an Eckart barrier, and that weight scales a Dunham shift `Delta sigma` of the reduced barrier action. The transmission probability is the uniform Kemble form

``` text
sigma_eff = 2 W / hbar + Delta sigma
P(E)      = 1 / (1 + exp(sigma_eff))
G(E)      = P(E) / exp(-2 W / hbar)
```

On a parabolic barrier `Delta sigma` vanishes and `P` reduces to the Kemble probability `1 / (1 + exp(2 W / hbar))`, which stays below one at every energy. Deep in the tunnelling regime `P` approaches the primitive probability and `G` approaches one when `Delta sigma` is small.

The factor refuses an input instead of returning a number it cannot support. It returns `SaddleError::Invalid` for an energy at or outside the interval from `V_R` to `V_b`, for a negative action or a non-positive half period, and for a shape invariant outside 0.05 to 0.98. An endpoint that stops above `E` instead of at a turning point gets an analytic tail added to `W`, `tau_half` and `I_3` (`deep_tunnelling_endpoint_tail`). Each result also names its orbit family: near the barrier top, shallow curved tunnelling, or deep tunnelling.

## Thermal Goswami flux and conformal/drift resummation

When integrating the microcanonical transmission against the Boltzmann factor across crossover and deep-tunnelling temperatures, `goswami_thermal_factor` delegates the energy integral to `rgmin::laplace_quad::integrate_laplace_1d` (placing an automatic Split-Laplace seam at the barrier top and pairing deterministic Gauss–Legendre refinement with Student-`t` PSIS tail diagnostics and Neal doubling slice MCMC + Meng–Wong bridge sampling). To remove the deep-tunnelling cumulant overshoot of static second-order WKB on rapidly decaying Gaussian barriers while remaining exact through `O(hbar^2)` and identical to `W_2` on parabolic and Eckart barriers, `effective_w2_dynamic` applies the zero-parameter conformal/drift Padé-[1/1] resummation `W_2^dyn(E) = W_2(E) / [1 + max(0, W_{2,b} - W_2(E))]`.

![Thermal Goswami flux correction and PSIS k-hat diagnostics comparing static W_2 and conformal/drift W_2^dyn across Eckart and Gaussian barriers.](_static/goswami-thermal-tiers.svg)

*Thermal Goswami log-flux shift relative to uniform Kemble transmission and Vehtari (2024) PSIS tail diagnostic `k_hat` across symmetric Eckart (`alpha = 12`) and Gaussian (`alpha = 12, 6`) barriers. Run `cargo run --release --example goswami_dynamic` and `docs/data/make_goswami_figure.py` to reproduce.*

# Units and conventions

- Coordinates are mass weighted, `q = M^{1/2} x`, and `s` is arc length in `q`. `W` then has units of action, and only `W / hbar` enters the probability.
- Energies, lengths and masses are those of the surface. rginstanton prescribes no unit system. `LinebConfig::hbar` and `LinebConfig::boltzmann` carry the constants in those units and default to one, so the default temperature is in the surface's reduced units. The [eOn LI-NEB job](https://eondocs.org/user_guide/lineb) sets them for eV, Angstrom and amu and reports kelvin.
- The fixed energy `E` is on the same scale as `V`, so a constant shift of the surface shifts `E` with it.
- `tau` is the full imaginary-time period of the orbit, `tau / 2` the time of one crossing, and `T = hbar / (k_B tau)`.
- `log_rate_over_reactant` is a natural logarithm. The [LI-NEB tutorial](lineb.md) gives its normalization against the reactant partition function.

# A worked example: the Eckart barrier

The one-dimensional barrier `V(x) = sech^2(x)` with unit mass and `hbar = k_B = 1` has closed forms for every quantity above. It is the barrier of [examples/eckart.py](../examples/eckart.py) and of the closed-form test `eckart_action_period_and_temperature_match_the_closed_form` in [tests/lineb.rs](../tests/lineb.rs).

At `E = 1/4` the turning points satisfy `sech^2(x) = 1/4`, so `x = +/- acosh(2) = +/- 1.31696`. At this energy `sqrt(2 E) = 1/sqrt(2)`, and the action is

``` math
\begin{aligned} W(E) = {}& \pi\left(\sqrt{2} - \frac{1}{\sqrt{2}}\right) \\ &= \frac{\pi}{\sqrt{2}} = 2.221441 \end{aligned}
```

to six decimals. Its derivative gives the half period, `tau / 2 = -dW/dE = pi / sqrt(2 E) = pi sqrt(2) = 4.44288`. The full period is `tau = 8.88577`, and the temperature from that full orbit is `T = 1 / tau = sqrt(2) / (4 pi) = 0.112540` to six decimals. The tunnelling probability at this energy is `exp(-2 W) = exp(-pi sqrt(2)) = 0.0118`.

The example optimizes nine images at `E = 0.25` and prints `Action 2.221443, temperature 0.112539`. The closed forms to six decimals are the action 2.221441 and the temperature 0.112540. The print agrees with those closed forms to about 2e-6. The [install guide](guide.md) records the printed line.

# Measured comparison on ammonia borane

The H<sub>2</sub> elimination from ammonia borane is the molecular example of Ásgeirsson et al. The authors' benchmark ran rginstanton through eOn, i-PI 3.3.1, and DL-FIND on the same electronic-structure surface, with the electronic gradients counted at the calculator. The LI runs used ten images and 240 beads with interpolated image Hessians.

- At 316.6 K, the first energy of the ladder, the LI rate exceeded independently optimized i-PI rings of 32 and 64 beads by 6.44% and 1.99%. Extrapolating the i-PI log rate in `1/P^2` closed the gap to 0.54%. The i-PI rate approached the LI value as its ring was refined.
- At 288.8 K, the LI rate exceeded 64- and 128-bead i-PI rings by 2.96% and 1.88%. Doubling the i-PI bead count raised its rate by 1.06%, again towards the LI value.
- At 316.6 K, DL-FIND with 16 and 32 half-path images (32 and 64 beads) gave rates 0.15% and 0.61% above i-PI rings of the same bead count. The LI rate was 1.37% above the 64-bead DL-FIND rate. At 208.9 K, the coldest energy of the ladder, the 64-bead DL-FIND rate was 0.44% above 64-bead i-PI and the LI rate was 1.30% below it.
- At the 20 i-PI temperatures from 213.1 K to 316.0 K, inside the LI ladder of 208.9 K to 316.6 K, the LI rate, interpolated in inverse temperature, was 0.43% to 1.95% above 64-bead i-PI and within -0.14% to +1.06% of the i-PI bead extrapolation.
- Every 240-bead LI ring was checked for stationarity by evaluating the gradient at all 240 replicas. The largest bead force ranged from 0.035 to 0.20 eV/Å across the ladder.

The LI rate at 240 beads therefore agrees with the bead-converged i-PI result to about one per cent, without a bead ladder or an extrapolation. It exceeded finite i-PI rings of 32 to 128 beads by 1.9% to 6.4%.

![LI-NEB rate above i-PI, in per cent, against temperature from 213 K to 316 K. Against 64-bead i-PI the excess is 0.4% to 2.0%; against the 32/64 bead extrapolation it is between -0.1% and 1.1%. Against 64-bead DL-FIND it is +1.4% at 316.6 K and -1.3% at 208.9 K.](_static/borane-rate-agreement.svg)

*The 240-bead LI-NEB rate above the i-PI rate, in per cent, against temperature in kelvin, at the 20 i-PI temperatures. Blue: 64-bead i-PI rings. Orange: the i-PI log rate extrapolated in `1/P^2` from 32 and 64 beads. Purple diamonds: 64-bead DL-FIND at the two ends of the ladder. The gap to a 64-bead ring is the i-PI bead error; the extrapolation removes most of it. Data: `docs/data/ammonia-borane-rates.csv` and `docs/data/ammonia-borane-dlfind.csv`, drawn by `docs/data/make_comparison_figures.py`.*

On cost, each LI energy required 1,565 to 2,098 fresh electronic gradients, including 720 requested for the 240-bead rate. The median of 2,216 requested gradients quoted above is the search requests plus that rate block, a different total from this fresh range. A 64-bead i-PI ring needs 1,568 gradients for its finite-difference Hessian alone. A warm-started i-PI search between neighbouring temperatures needed 128 to 288 further gradients on top of that Hessian, and the cost table records the median of those searches as 160. Those 64-bead rates therefore total 1,696 to 1,856 gradients, and the median total is 1,728. Every one of those totals sits below the requested median of 2,216. The smallest of them, 1,696, sits above 1,565, the lower end of the fresh range, so the fresh range is a separate baseline. The comparison changes at equal bead count. A 240-bead i-PI rate would need 5,880 gradients for the ring Hessian alone, more than the complete LI calculation at that resolution. LI-NEB pays more in the search and less in the rate, and only the rate grows with the number of beads. DL-FIND at 64 beads needed 448 gradients for its orbit and 1,568 for its rate at 316.6 K, 2,016 in all. At 208.9 K its orbit search took 2,080 gradients, 3,648 in all.

![Gradient evaluations for one temperature. LI-NEB with 10 images and 240 beads uses 1,496 for the search and 720 for the rate, 2,216 in all. i-PI with 64 beads uses 160 for a warm-started search and 1,568 for the rate, 1,728 in all. i-PI with 240 beads needs 5,880 for the rate alone. DL-FIND with 64 beads uses 448 for the orbit and 1,568 for the rate at 316.6 K, 2,016 in all, and 2,080 plus 1,568, 3,648 in all, at 208.9 K.](_static/borane-gradient-cost.svg)

*Electronic gradient evaluations for one temperature, split into the path search (blue) and the rate (orange): medians over 19 LI energies and 22 warm-started i-PI temperatures, and single DL-FIND runs at 316.6 K and 208.9 K. The 240-bead i-PI bar is the ring Hessian alone, `(P/2)(1 + 2D)` with `D = 24`. Data: `docs/data/ammonia-borane-costs.csv` and `docs/data/ammonia-borane-dlfind.csv`, drawn by `docs/data/make_comparison_figures.py`.*

# Where to go next

- [LI-NEB tutorial](lineb.md) runs a complete Eckart calculation and lists every parameter.
- [Host-stepped LI-NEB](line-neb.md) covers seeding from a saddle, stepping the band from Rust, and the trajectory on the inverted surface.
- The [eOn LI-NEB tutorial](https://eondocs.org/tutorials/lineb.html) runs the solver on an atomistic CON band, and the [eOn LI-NEB reference](https://eondocs.org/user_guide/lineb.html) lists the `[Lineb]` keys.
