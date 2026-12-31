//! The rate of the orbit in continuous time from the nodes of its mesh.
//!
//! The action of a mesh joins its nodes by links on which it knows neither
//! how the surface pulls nor how its curvature changes. Its stationary path
//! lies off the orbit, and its determinant is that of the curvatures at the
//! nodes. Both errors fall with the square of the time step only. In a valley
//! that is bent or gets narrower along the path a stiff direction feels the
//! steps long before the motion itself does, and the rate can be wrong by
//! orders of magnitude on a ring that follows its orbit closely.
//!
//! The energies, gradients and Hessians at the nodes hold enough to take the
//! leading error out:
//!
//! 1. An orbit has the acceleration `V'(q)`. The nodes with their gradients
//!    and `H v` give the path between them to the fourth power of the step,
//!    and the velocities with which every link leaves and arrives.
//! 2. Where a link arrives with another velocity than the next one leaves,
//!    the path is not the orbit. One Newton step in the inverse of the
//!    fluctuations moves the nodes onto it. The surface at the moved nodes
//!    follows from its Taylor series, with the change of the Hessian from the
//!    neighbours and from the rotations of a molecule.
//! 3. The action is the integral over the path between the nodes, and the
//!    determinant that of exact bridges with the mean Hessian of their time
//!    and its slope. The well has its exact partition function.
//!
//! The error that is left falls with the fourth power of the step, down to
//! about a thousandth of the error of the mesh, which [`RIDGE`] leaves. The
//! same from every second node has sixteen times as much of it, so the
//! difference is an estimate that is too large rather than too small. Half of
//! what the Newton step changed is added to it, because the difference between
//! the two can vanish by chance where the links are long. That part falls with
//! the square of the step. What a second Newton step would change is added as
//! well. It is small unless the first one was long, as on a loop with a soft
//! fluctuation. The action, the speed and the determinant add up with the sizes
//! of their changes, as their errors can cancel by chance.
//!
//! An arc is closed by a link that rests in the well. It is harmonic, and the
//! surface leaves the harmonic well beside its ends. The loop therefore goes on
//! into the well with further nodes on the path of that link, where the Hessian
//! follows from the last two nodes of the arc. What the surface adds beside the
//! last of them follows in the first order from the fall of the path into the
//! well.
//!
//! A rate whose estimate is above [`LARGEST_ERROR`] is refused with the number
//! of links that it needs.
//!
//! The nodes can come from any action: none of the numbers belongs to the
//! links of the mesh.

use ndarray::{Array, Array1, Array2, ArrayView2, Axis, Dimension, s};
use rgsafemath_core::{
    cos_certified, exact_sum_f64, exp_certified, expm1_certified, ln_certified, pow_certified,
    sin_certified, sinh_certified, tanh_certified,
};

use crate::cyclic_chain::CyclicChain;
use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::{GaussianSegment, exact_segment, from_modes, symmetrized};
use crate::path_search::{Bend, SETTLED, blocks, extent, flat, norm};
use crate::rigid_motion::{RigidMotion, Shape};
use crate::ring_rate::DEVIATIONS;

/// The largest estimated error of the logarithm of a rate.
///
/// Among 880 stationary rings on wells of one coordinate and on bent valleys,
/// at 0.03 to 0.95 of the crossover temperature and with 16 to 512 links, the
/// 871 below had errors of up to 0.095, none above its estimate. The 9 above
/// had errors of at least 3.75 on their mesh.
pub(crate) const LARGEST_ERROR: f64 = 1.0;

/// Exact bridges in every link. Twice as many change the logarithm of no rate
/// on those rings by more than 2 % of its estimate.
const BRIDGES: usize = 2;

/// Part of the distance to the neighbours that a node may move without a
/// Hessian that changes along the way. It keeps the change finite where the
/// path stands still or is straight.
const RIDGE: f64 = 1e-3;

/// The part of a loop within this share of its longest distance from the minimum
/// tells how the Hessian changes there.
const NEAR: f64 = 0.1;

/// Rounds of the power iteration for the way in which noise moves a loop most.
const ROUNDS: usize = 30;

/// Orders of the differences along a ring that tell noise from its motion.
const SMOOTH: usize = 4;
const ROUGHEST: usize = 8;

/// Longest link, in units of the frequency of a direction, on which the
/// displacement of that direction is resolved. Beyond it the direction
/// follows its slope.
const LONGEST: f64 = 12.0;

/// Growth of the links from one to the next on the way into the well. With 1.1
/// or 1.5 the median error of 1178 arcs changes by a quarter at most.
const GROWTH: f64 = 1.25;

/// Part of the slowest motion at the end of an arc that is left where the
/// nodes on the way into the well end.
const FALLEN: f64 = 0.02;

/// Five nodes and weights of the Gauss rule on the interval from 0 to 1.
const GAUSS: [(f64, f64); 5] = [
    (0.046_910_077_030_668_02, 0.118_463_442_528_094_54),
    (0.230_765_344_947_158_45, 0.239_314_335_249_683_24),
    (0.5, 0.284_444_444_444_444_44),
    (0.769_234_655_052_841_5, 0.239_314_335_249_683_24),
    (0.953_089_922_969_332, 0.118_463_442_528_094_54),
];

/// A node of a loop with the surface there.
#[derive(Debug, Clone)]
pub(crate) struct LoopNode {
    pub(crate) position: Array1<f64>,
    pub(crate) energy: f64,
    pub(crate) gradient: Array1<f64>,
    pub(crate) hessian: Array2<f64>,
}

impl LoopNode {
    /// The node moved by `shift`, along which its Hessian changes by `turn`,
    /// with the surface there from its Taylor series.
    pub(crate) fn displaced(&self, shift: &Array1<f64>, turn: &Array2<f64>) -> Self {
        let (pull, bend) = (self.hessian.dot(shift), turn.dot(shift));
        Self {
            position: &self.position + shift,
            energy: exact_sum_f64(&[
                self.energy,
                self.gradient.dot(shift),
                0.5 * shift.dot(&pull),
                shift.dot(&bend) / 6.0,
            ]),
            gradient: &self.gradient + &pull + bend * 0.5,
            hessian: &self.hessian + turn,
        }
    }
}

/// A closed loop of nodes in mass-weighted coordinates.
#[derive(Debug, Clone)]
pub(crate) struct ContinuousLoop<'a> {
    pub(crate) nodes: Vec<LoopNode>,
    /// Time from every node to the next one, and from the last to the first.
    pub(crate) steps: Vec<f64>,
    /// The curvature of the well at the origin, when the last link rests in it.
    pub(crate) resting: Option<ArrayView2<'a, f64>>,
    /// Whether node `n - 1 - j` has the surface of node `j`, with equal steps.
    pub(crate) mirrored: bool,
    pub(crate) motion: &'a RigidMotion,
    /// How the atoms of the path lie. It stays when the nodes move, which noise
    /// in the forces does across the line of a linear molecule.
    pub(crate) shape: Shape,
    pub(crate) reduced_planck: f64,
}

/// The logarithm of the weight of a loop per unit of time, and how far it may
/// be off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ContinuousWeight {
    pub(crate) logarithm: f64,
    pub(crate) error: f64,
}

/// Values and derivatives on the interval from 0 to 1 of the six polynomials
/// of the fifth degree with one end value, slope or curvature: those at 0,
/// then those at 1.
fn quintic(x: f64) -> [[f64; 2]; 6] {
    let at_start = |x: f64| {
        let square = x * x;
        [
            [
                1.0 + x * square * (-10.0 + x * (15.0 - 6.0 * x)),
                -30.0 * square * (1.0 - x).powi(2),
            ],
            [
                x + x * square * (-6.0 + x * (8.0 - 3.0 * x)),
                1.0 + square * (-18.0 + x * (32.0 - 15.0 * x)),
            ],
            [
                0.5 * square * (1.0 - x).powi(3),
                0.5 * x * (1.0 - x).powi(2) * (2.0 - 5.0 * x),
            ],
        ]
    };
    let [v0, s0, c0] = at_start(x);
    let [[v, dv], [s, ds], [c, dc]] = at_start(1.0 - x);
    [v0, s0, c0, [v, -dv], [-s, ds], [c, -dc]]
}

/// The end values, slopes and curvatures over a link of the duration `step`,
/// in the order of [`quintic`].
fn scaled<T: Clone>(ends: [[T; 3]; 2], step: f64, times: impl Fn(&T, f64) -> T) -> [T; 6] {
    let [[a, b, c], [d, e, f]] = ends;
    let square = step * step;
    [
        a,
        times(&b, step),
        times(&c, square),
        d,
        times(&e, step),
        times(&f, square),
    ]
}

/// `(sinh(x / 2) / (x / 2))^2` for the square `z = x^2`, which may be
/// negative.
fn stretch(z: f64) -> f64 {
    let half = 0.5 * z.abs().sqrt().min(LONGEST);
    if half < 1e-4 {
        return 1.0 + z / 12.0;
    }
    let part = if z > 0.0 {
        sinh_certified(half)
    } else {
        sin_certified(half)
    };
    (part / half).powi(2)
}

impl ContinuousLoop<'_> {
    fn neighbours(&self, j: usize) -> [usize; 2] {
        let n = self.nodes.len();
        [(j + n - 1) % n, (j + 1) % n]
    }

    /// Whether the link after node `j` rests in the well.
    fn rests(&self, j: usize) -> bool {
        self.resting.is_some() && j + 1 == self.nodes.len()
    }

    /// The slope at node `j` of the parabola through its value `own` and those
    /// at its two neighbours.
    fn slope<D: Dimension>(
        &self,
        j: usize,
        [before, after]: [&Array<f64, D>; 2],
        own: &Array<f64, D>,
    ) -> Array<f64, D> {
        let (h, k) = (self.steps[self.neighbours(j)[0]], self.steps[j]);
        ((after - own) * (h / k) + (own - before) * (k / h)) / (h + k)
    }

    fn bridge(&self, j: usize) -> Result<Option<GaussianSegment>, SaddleError> {
        match self.resting {
            Some(well) if self.rests(j) => exact_segment(well, self.steps[j]).map(Some),
            _ => Ok(None),
        }
    }

    /// The time over which a `power` of the distance from the well counts on
    /// the link at rest, in units of its value at the end `at`.
    ///
    /// The path falls into the well as `exp(-w t)`. In the leading order the
    /// Hessian less that of the well does the same, and the energy less that
    /// of the well falls with the third power.
    fn time_beside_rest(&self, at: &LoopNode, power: f64) -> f64 {
        let (Some(well), Some(step)) = (self.resting, self.steps.last()) else {
            return 0.0;
        };
        let q = &at.position;
        let rate = power * (q.dot(&well.dot(q)) / q.dot(q)).sqrt();
        // An end in the well itself has no rate and leaves nothing out.
        if rate > 0.0 {
            tanh_certified(0.5 * rate * step) / rate
        } else {
            0.0
        }
    }

    /// The momentum that the surface takes from the path beside the harmonic
    /// link at rest, the derivative of its action there in the end `at`.
    fn pull_beside_rest(&self, at: &LoopNode) -> Array1<f64> {
        let harmonic = self.resting.map(|well| well.dot(&at.position));
        let harmonic = harmonic.unwrap_or_else(|| at.gradient.clone());
        (&at.gradient - &harmonic) * self.time_beside_rest(at, 3.0)
    }

    /// The velocities with which every link leaves its first node and arrives
    /// at its second one, when the acceleration is the cubic through the
    /// gradients and `rates` at its ends.
    fn velocities(
        &self,
        rates: Option<&[Array1<f64>]>,
    ) -> Result<Vec<[Array1<f64>; 2]>, SaddleError> {
        let link = |j: usize| {
            let next = self.neighbours(j)[1];
            let (a, b, h) = (&self.nodes[j], &self.nodes[next], self.steps[j]);
            if let Some(bridge) = self.bridge(j)? {
                return Ok([
                    bridge.l.dot(&b.position)
                        - bridge.a.dot(&a.position)
                        - self.pull_beside_rest(a),
                    bridge.a.dot(&b.position) - bridge.l.dot(&a.position)
                        + self.pull_beside_rest(b),
                ]);
            }
            let mean = (&b.position - &a.position) / h;
            let (f, g) = (&a.gradient, &b.gradient);
            Ok(match rates {
                None => [
                    &mean - &((f * 2.0 + g) * (h / 6.0)),
                    mean + (f + &(g * 2.0)) * (h / 6.0),
                ],
                Some(rates) => {
                    let (df, dg) = (&rates[j], &rates[next]);
                    let square = h * h;
                    [
                        &mean
                            - &((f * 7.0 + g * 3.0) * (h / 20.0))
                            - (df * 3.0 - dg * 2.0) * (square / 60.0),
                        mean + (f * 3.0 + g * 7.0) * (h / 20.0)
                            + (df * 2.0 - dg * 3.0) * (square / 60.0),
                    ]
                }
            })
        };
        (0..self.nodes.len()).map(link).collect()
    }

    /// The velocity at every node and by how much it jumps there.
    fn motion(&self) -> Result<[Vec<Array1<f64>>; 2], SaddleError> {
        let mean = |links: &[[Array1<f64>; 2]], j: usize| {
            let before = self.neighbours(j)[0];
            // The shorter link knows the velocity better, and a link at rest
            // knows it exactly.
            let length = |j: usize| if self.rests(j) { 0.0 } else { self.steps[j] };
            let (arriving, leaving) = (length(before), length(j));
            (&links[before][1] * leaving + &links[j][0] * arriving) / (arriving + leaving)
        };
        let nodes = 0..self.nodes.len();
        let coarse = self.velocities(None)?;
        // `H v` would take the errors of the velocity times the stiffness.
        let rate = |j: usize| {
            let [before, after] = self.neighbours(j);
            if self.rests(before) || self.rests(j) {
                return self.nodes[j].hessian.dot(&mean(&coarse, j));
            }
            self.slope(
                j,
                [before, after].map(|i| &self.nodes[i].gradient),
                &self.nodes[j].gradient,
            )
        };
        let rates: Vec<_> = nodes.clone().map(rate).collect();
        let links = self.velocities(Some(&rates))?;
        let jump = |j: usize| &links[j][0] - &links[self.neighbours(j)[0]][1];
        Ok([
            nodes.clone().map(|j| mean(&links, j)).collect(),
            nodes.map(jump).collect(),
        ])
    }

    /// The planes that hold the rigid motions and the phase, the length of the
    /// velocity across the rigid motions, and the logarithm of the volume of
    /// their orbit.
    fn planes(&self, velocity: &[Array1<f64>]) -> Result<(Array2<f64>, f64, f64), SaddleError> {
        let path: Vec<_> = self.nodes.iter().map(|at| at.position.clone()).collect();
        let orbit = self.motion.orbit_as(&path, self.shape)?;
        let rigid = &orbit.directions;
        let mut along = flat(velocity);
        for _ in 0..2 {
            along -= &rigid.dot(&rigid.t().dot(&along));
        }
        let speed = norm(&along);
        if !(speed > 0.0 && speed.is_finite()) {
            return Err(SaddleError::Invalid(
                "a loop that stands still has no phase".into(),
            ));
        }
        let mut planes = Array2::zeros((rigid.nrows(), rigid.ncols() + 1));
        planes.slice_mut(s![.., ..rigid.ncols()]).assign(rigid);
        planes.column_mut(rigid.ncols()).assign(&(along / speed));
        Ok((planes, speed, orbit.log_volume))
    }

    /// One Newton step to the path on which no velocity jumps.
    ///
    /// The steps of the Numerov scheme for `d'' = H d + r` are those of a
    /// chain of free links with the curvature `H S` in `y = d / S`, up to the
    /// fourth power of the time step. With `S` from [`stretch`] they are exact
    /// for a constant `H`, however stiff it is.
    fn moved(&self) -> Result<Self, SaddleError> {
        let n = self.nodes.len();
        let d = self.nodes[0].position.len();
        let [velocity, jumps] = self.motion()?;
        let (planes, _, _) = self.planes(&velocity)?;
        let spectra: Vec<_> = self
            .nodes
            .iter()
            .map(|at| exact_eigh(at.hessian.view()))
            .collect::<Result<_, _>>()?;
        let end = |j: usize, h: f64| {
            let (values, vectors) = &spectra[j];
            let own = |w: &f64| 1.0 / h + 0.5 * h * w * stretch(w * h * h);
            from_modes(vectors, &values.iter().map(own).collect())
        };
        let links: Vec<_> = (0..n)
            .map(|j| {
                if let Some(bridge) = self.bridge(j)? {
                    return Ok(bridge);
                }
                let h = self.steps[j];
                Ok(GaussianSegment {
                    a: end(j, h),
                    l: Array2::eye(d) / h,
                    log_det_l: -(d as f64) * ln_certified(h),
                    duration: h,
                    minimum_caustic_distance: f64::INFINITY,
                    right_a: Some(end(self.neighbours(j)[1], h)),
                })
            })
            .collect::<Result<_, SaddleError>>()?;
        let chain = CyclicChain::new(&links, None, Some(planes.view()))?;
        let found = chain.solve(flat(&jumps).insert_axis(Axis(1)).view())?;
        let found = blocks(&found.values.column(0).to_owned(), n);
        let nodes = found
            .iter()
            .enumerate()
            .map(|(j, response)| {
                let [before, _] = self.neighbours(j);
                let square = [before, j]
                    .map(|i| {
                        if self.rests(i) {
                            0.0
                        } else {
                            self.steps[i].powi(2)
                        }
                    })
                    .iter()
                    .sum::<f64>()
                    * 0.5;
                let (values, vectors) = &spectra[j];
                let scale = values.iter().map(|w| stretch(w * square)).collect();
                self.shifted(j, &from_modes(vectors, &scale).dot(response))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            nodes,
            steps: self.steps.clone(),
            ..*self
        })
    }

    /// Node `j` moved by `shift`, with the surface there from its Taylor
    /// series. The Hessian changes along the ways to the two neighbours, and
    /// as the rotations of a molecule ask.
    fn shifted(&self, j: usize, shift: &Array1<f64>) -> Result<LoopNode, SaddleError> {
        let own = &self.nodes[j];
        let along = self.turn_along(j, shift);
        let way = [&own.position, shift];
        let turn = self.motion.turned(self.shape, way, &own.hessian, along)?;
        Ok(own.displaced(shift, &turn))
    }

    /// The change of the Hessian of node `j` along the shortest combination of
    /// the ways to the two neighbours that gives `shift`, by the same
    /// combination of their Hessians.
    fn turn_along(&self, j: usize, shift: &Array1<f64>) -> Array2<f64> {
        let own = &self.nodes[j];
        let near = self.neighbours(j).map(|i| &self.nodes[i]);
        let ways = near.map(|at| &at.position - &own.position);
        let [p, q, r] = [(0, 0), (0, 1), (1, 1)].map(|(a, b)| ways[a].dot(&ways[b]));
        let ridge = RIDGE * (p + r);
        let (p, r) = (p + ridge, r + ridge);
        let along = ways.each_ref().map(|way| way.dot(shift));
        let determinant = p * r - q * q;
        let mut turn = Array2::<f64>::zeros(own.hessian.dim());
        if determinant > 0.0 {
            let shares = [
                (r * along[0] - q * along[1]) / determinant,
                (p * along[1] - q * along[0]) / determinant,
            ];
            for (at, share) in near.iter().zip(shares) {
                turn.scaled_add(share, &(&at.hessian - &own.hessian));
            }
        }
        turn
    }

    /// The derivative of the logarithm of the determinant of `chain`, whose
    /// nodes are those of this ring, in the positions of the nodes.
    fn determinant_slopes(
        &self,
        chain: &CyclicChain<'_>,
        shares: &[f64],
    ) -> Result<Array1<f64>, SaddleError> {
        let d = self.nodes[0].position.len();
        let mut slopes = Array1::zeros(self.nodes.len() * d);
        for (j, width) in chain.inverse_diagonal_blocks()?.iter().enumerate() {
            let own = &self.nodes[j];
            let bending = self
                .motion
                .bending(self.shape, &own.position, &own.hessian)?;
            for k in 0..d {
                let mut shift = Array1::zeros(d);
                shift[k] = 1.0;
                let turn = bending.along(&shift, &own.hessian, self.turn_along(j, &shift));
                slopes[j * d + k] = shares[j] * (width * &turn).sum();
            }
        }
        Ok(slopes)
    }

    /// The root mean square noise of the gradients: what is left of them after
    /// differences of a high order along the ring, or what the Hessians of a
    /// molecule do not confirm. The smaller one counts, as each of them has
    /// other errors on top.
    pub(crate) fn noise(&self) -> Result<f64, SaddleError> {
        let (n, d) = (self.nodes.len(), self.nodes[0].position.len());
        if self.resting.is_some() {
            return Ok(self.noise_of_arc());
        }
        let mean = |squares: f64| (squares / (n * d) as f64).sqrt();
        let mut left: Vec<_> = self.nodes.iter().map(|at| at.gradient.clone()).collect();
        let mut noise = f64::INFINITY;
        let mut grown = 1.0;
        for order in 1..=ROUGHEST.min(n - 1) {
            left = (0..n).map(|j| &left[(j + 1) % n] - &left[j]).collect();
            // The sum of the squared binomial coefficients.
            grown *= (4 * order - 2) as f64 / order as f64;
            if order >= SMOOTH.min(n - 1) {
                let squares: f64 = left.iter().map(|v| v.dot(v)).sum();
                noise = noise.min(mean(squares / grown));
            }
        }
        let mut squares = 0.0;
        for at in &self.nodes {
            let Some((implied, _)) = self.motion.implied_gradient(&at.position, &at.hessian)?
            else {
                return Ok(noise);
            };
            let left = &at.gradient - &implied;
            squares += left.dot(&left);
        }
        Ok(noise.min(mean(squares)))
    }

    /// The same for an arc, from the divided differences between its ends.
    fn noise_of_arc(&self) -> f64 {
        let (n, d) = (self.nodes.len(), self.nodes[0].position.len());
        let mut times = vec![0.0; n];
        for j in 1..n {
            times[j] = times[j - 1] + self.steps[j - 1];
        }
        let left = |first: usize, order: usize| -> f64 {
            let own = &times[first..=first + order];
            let long = own[order] - own[0];
            let shares = own.iter().enumerate().map(|(i, t)| {
                let others = own.iter().enumerate().filter(|(k, _)| *k != i);
                others.map(|(_, s)| long / (t - s)).product::<f64>()
            });
            let (mut sum, mut squares) = (Array1::<f64>::zeros(d), 0.0);
            for (share, at) in shares.zip(&self.nodes[first..]) {
                sum.scaled_add(share, &at.gradient);
                squares += share * share;
            }
            sum.dot(&sum) / squares
        };
        (SMOOTH.min(n - 1)..=ROUGHEST.min(n - 1))
            .map(|order| {
                let squares: f64 = (0..n - order).map(|first| left(first, order)).sum();
                (squares / ((n - order) * d) as f64).sqrt()
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// The time that each node stands for. A link that rests has the forces of
    /// the well.
    fn shares(&self) -> Vec<f64> {
        let own = |j: usize| if self.rests(j) { 0.0 } else { self.steps[j] };
        (0..self.nodes.len())
            .map(|j| 0.5 * (own(j) + own(self.neighbours(j)[0])))
            .collect()
    }

    /// Nodes `j` at the place of an earlier one `i` that have its error too, as
    /// pairs. A loop that turns back meets every point twice, and most surfaces
    /// give the same wrong forces there again.
    fn revisits(&self, noise: f64) -> Vec<(usize, usize)> {
        let path: Vec<_> = self.nodes.iter().map(|at| at.position.clone()).collect();
        let near = SETTLED * extent(&path);
        let alike = 0.1 * noise * (path[0].len() as f64).sqrt();
        let same = |i: usize, j: usize| {
            norm(&(&path[i] - &path[j])) <= near
                && norm(&(&self.nodes[i].gradient - &self.nodes[j].gradient)) <= alike
        };
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        let mut first = Vec::new();
        for j in 0..path.len() {
            match first.iter().find(|i| same(**i, j)) {
                Some(i) => pairs.push((j, *i)),
                None => first.push(j),
            }
        }
        pairs
    }

    /// Standard deviation of the logarithm of the weight by the noise `noise` of
    /// the gradients. `chain` has the fluctuations of this ring.
    ///
    /// A gradient that is wrong by `e` moves the ring by `-X h e` with the
    /// inverse `X` of the chain, and the Hessians that are known are those of
    /// the wrong place.
    pub(crate) fn error_of_noise(
        &self,
        chain: &CyclicChain<'_>,
        noise: f64,
        bend: Option<&Bend>,
    ) -> Result<f64, SaddleError> {
        let shares = self.shares();
        let mut slopes = self.determinant_slopes(chain, &shares)? * 0.5;
        if let Some(bend) = bend {
            let d = self.nodes[0].position.len();
            let widths = chain.inverse_diagonal_blocks()?;
            let ridge = RIDGE * flat(&bend.way).pow2().sum() / shares.len() as f64;
            for (j, way) in bend.way.iter().enumerate() {
                let mut own = slopes.slice_mut(s![j * d..(j + 1) * d]);
                let change = 0.5 * shares[j] * (&widths[j] * &bend.turns[j]).sum();
                let missing = (change - own.dot(way)) / (way.dot(way) + ridge);
                own.scaled_add(missing, way);
            }
        }
        let moved = chain.solve(slopes.view().insert_axis(Axis(1)))?.values;
        let moved = blocks(&moved.column(0).to_owned(), shares.len());
        let mut pulls: Vec<_> = moved
            .iter()
            .zip(&shares)
            .map(|(moved, share)| moved * *share)
            .collect();
        for (j, i) in self.revisits(noise) {
            let pull = std::mem::replace(&mut pulls[j], Array1::zeros(0));
            pulls[i] += &pull;
        }
        let square: f64 = pulls.iter().map(|pull| pull.dot(pull)).sum();
        // The two halves of a mirrored ring have the same noise.
        let copies: f64 = if self.mirrored { 2.0 } else { 1.0 };
        Ok(noise * (square * copies).sqrt())
    }

    /// The way by which a noise of `noise` in the gradients moves the loop most,
    /// across the directions `along` of its motion, in three deviations.
    pub(crate) fn way_of_noise(
        &self,
        chain: &CyclicChain<'_>,
        noise: f64,
        along: &[Array1<f64>],
    ) -> Result<Vec<Array1<f64>>, SaddleError> {
        let shares = self.shares();
        let mut size = 0.0;
        // A node that moves or turns as a whole keeps its curvatures, and a slow
        // motion of that kind is softer than many vibrations.
        let free: Vec<_> = self
            .nodes
            .iter()
            .map(|at| {
                let at = std::slice::from_ref(&at.position);
                Ok(self.motion.orbit_as(at, self.shape)?.directions)
            })
            .collect::<Result<_, SaddleError>>()?;
        let hold = |own: &mut [Array1<f64>]| {
            for (own, free) in own.iter_mut().zip(&free) {
                if free.ncols() > 0 {
                    *own -= &free.dot(&free.t().dot(own));
                }
            }
        };
        // Any start serves that no motion of the loop is orthogonal to.
        let mut way = Array1::from_shape_fn(shares.len() * self.nodes[0].position.len(), |i| {
            cos_certified(1.0 + 2.0_f64.sqrt() * i as f64)
        });
        for _ in 0..ROUNDS {
            let mut own = blocks(&way, shares.len());
            if self.mirrored {
                own = (0..own.len())
                    .map(|j| (&own[j] + &own[own.len() - 1 - j]) * 0.5)
                    .collect();
            }
            for (own, along) in own.iter_mut().zip(along) {
                let square = along.dot(along);
                if square > 0.0 {
                    let part = own.dot(along) / square;
                    own.scaled_add(-part, along);
                }
            }
            hold(&mut own);
            way = flat(&own);
            way /= norm(&way);
            let moved = chain.solve(way.view().insert_axis(Axis(1)))?.values;
            let mut moved = blocks(&moved.column(0).to_owned(), shares.len());
            for (moved, share) in moved.iter_mut().zip(&shares) {
                *moved *= *share;
            }
            size = norm(&flat(&moved));
            for (moved, share) in moved.iter_mut().zip(&shares) {
                *moved *= *share;
            }
            let next = chain
                .solve(flat(&moved).view().insert_axis(Axis(1)))?
                .values;
            way = next.column(0).to_owned();
        }
        // The two halves of a mirrored ring have the same noise.
        let copies: f64 = if self.mirrored { 2.0 } else { 1.0 };
        way *= DEVIATIONS * noise * copies.sqrt() * size / norm(&way);
        let mut way = blocks(&way, shares.len());
        hold(&mut way);
        Ok(way)
    }

    /// The change of the logarithm of the weight on the way `way` by which noise
    /// moves the loop, when the Hessians change along it as they do about the
    /// minimum `well` with the Hessian `rest`. Nothing, when the loop does not
    /// tell that.
    ///
    /// Near the minimum the nodes lie off it by the motion, which grows from
    /// node to node, and by the noise, which moves them all alike. A fit to both
    /// tells how the Hessian changes along each.
    pub(crate) fn change_along(
        &self,
        chain: &CyclicChain<'_>,
        way: &[Array1<f64>],
        well: &Array1<f64>,
        rest: &Array2<f64>,
    ) -> Result<Option<f64>, SaddleError> {
        let free = self
            .motion
            .orbit_as(std::slice::from_ref(well), self.shape)?;
        let free = free.directions;
        let off = self.nodes.iter().map(|at| &at.position - well);
        let off: Vec<_> = off
            .map(|off| &off - &free.dot(&free.t().dot(&off)))
            .collect();
        let far: Vec<_> = off.iter().map(norm).collect();
        let nearest = (0..far.len()).fold(0, |i, j| if far[j] < far[i] { j } else { i });
        let reach = (NEAR * far.iter().copied().fold(0.0, f64::max)).max(2.0 * far[nearest]);
        let near: Vec<usize> = (0..far.len())
            .filter(|&j| far[j] > 0.0 && far[j] <= reach)
            .collect();
        let across = &way[nearest] / norm(&way[nearest]);
        let along = near
            .iter()
            .map(|&j| &off[j] - &(&across * off[j].dot(&across)));
        let along = along.fold(Array1::zeros(well.len()), |a: Array1<f64>, b| {
            if norm(&b) > norm(&a) { b } else { a }
        });
        let along = &along / norm(&along);
        let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
        let mut turns = [Array2::zeros(rest.dim()), Array2::zeros(rest.dim())];
        for &j in &near {
            let (x, y) = (off[j].dot(&along) / far[j], off[j].dot(&across) / far[j]);
            let turn = (&self.nodes[j].hessian - rest) / far[j];
            (xx, xy, yy) = (xx + x * x, xy + x * y, yy + y * y);
            turns[0].scaled_add(x, &turn);
            turns[1].scaled_add(y, &turn);
        }
        let determinant = xx * yy - xy * xy;
        if determinant.is_nan() || determinant <= 1e-6 * xx * yy {
            return Ok(None);
        }
        let turn = (&turns[1] * xx - &turns[0] * xy) / determinant;
        let widths = chain.inverse_diagonal_blocks()?;
        let change = way.iter().zip(&widths).zip(self.shares());
        let change = change.map(|((way, width), share)| share * norm(way) * (width * &turn).sum());
        Ok(Some(0.5 * change.sum::<f64>().abs()))
    }

    /// The loop of every second node. A link at rest keeps both of its ends.
    fn halved(&self) -> Self {
        let n = self.nodes.len();
        let mut kept: Vec<_> = (0..n).step_by(2).collect();
        if self.resting.is_some() && n.is_multiple_of(2) {
            kept.push(n - 1);
        }
        let steps = (0..kept.len())
            .map(|i| {
                let end = kept.get(i + 1).copied().unwrap_or(n);
                self.steps[kept[i]..end].iter().sum()
            })
            .collect();
        Self {
            nodes: kept.iter().map(|&j| self.nodes[j].clone()).collect(),
            steps,
            mirrored: false,
            ..*self
        }
    }

    /// The action of the path between the nodes.
    fn action(&self, velocity: &[Array1<f64>]) -> Result<f64, SaddleError> {
        let end = |j: usize| {
            let (at, v) = (&self.nodes[j], &velocity[j]);
            let curvature = v.dot(&at.hessian.dot(v)) + at.gradient.dot(&at.gradient);
            (
                [at.position.clone(), v.clone(), at.gradient.clone()],
                [at.energy, at.gradient.dot(v), curvature],
            )
        };
        let mut terms = Vec::with_capacity(GAUSS.len() * self.nodes.len());
        for (j, &h) in self.steps.iter().enumerate() {
            let next = self.neighbours(j)[1];
            if let Some(bridge) = self.bridge(j)? {
                let (a, b) = (&self.nodes[j].position, &self.nodes[next].position);
                terms.push(0.5 * (a.dot(&bridge.a.dot(a)) + b.dot(&bridge.a.dot(b))));
                terms.push(-a.dot(&bridge.l.dot(b)));
                continue;
            }
            let ((path, energy), (path_after, energy_after)) = (end(j), end(next));
            let path = scaled([path, path_after], h, |v, s| v * s);
            let energy = scaled([energy, energy_after], h, |v, s| v * s);
            for (x, weight) in GAUSS {
                let basis = quintic(x);
                let mut speed = Array1::<f64>::zeros(velocity[j].len());
                let mut potential = 0.0;
                for (k, [value, slope]) in basis.into_iter().enumerate() {
                    speed.scaled_add(slope / h, &path[k]);
                    potential += value * energy[k];
                }
                terms.push(weight * h * (0.5 * speed.dot(&speed) + potential));
            }
        }
        Ok(exact_sum_f64(&terms))
    }

    /// The exact bridges of all links, with the Hessian from the cubic through
    /// the nodes whose slopes are those of the parabola through three.
    ///
    /// A bridge has the mean Hessian of its duration `t`. The change `D` of the
    /// Hessian over it has the first moment `D t^2 / 12` about the middle, and
    /// so have the curvatures `-D t / 12` and `D t / 12` at its two ends. This
    /// is the propagator of the fourth order in `t`.
    fn bridges(&self) -> Result<Vec<GaussianSegment>, SaddleError> {
        let n = self.nodes.len();
        let slope = |j: usize| {
            let near = self.neighbours(j).map(|i| &self.nodes[i].hessian);
            self.slope(j, near, &self.nodes[j].hessian)
        };
        let slopes: Vec<_> = (0..n).map(slope).collect();
        let mut out: Vec<GaussianSegment> = Vec::with_capacity(n * BRIDGES);
        for (j, &h) in self.steps.iter().enumerate() {
            let next = self.neighbours(j)[1];
            // A mirrored loop runs through the same bridges backwards.
            let image = (2 * n - 2 - j) % n;
            if let Some(bridge) = self.bridge(j)? {
                out.push(bridge);
                continue;
            }
            let duration = h / BRIDGES as f64;
            let at = |x: f64| {
                let y = 1.0 - x;
                &self.nodes[j].hessian * (y * y * (1.0 + 2.0 * x))
                    + &self.nodes[next].hessian * (x * x * (1.0 + 2.0 * y))
                    + &slopes[j] * (h * x * y * y)
                    - &slopes[next] * (h * x * x * y)
            };
            for i in 0..BRIDGES {
                if self.mirrored && (image, BRIDGES - 1 - i) < (j, i) {
                    let mut bridge = out[image * BRIDGES + BRIDGES - 1 - i].clone();
                    if let Some(right) = bridge.right_a.as_mut() {
                        std::mem::swap(&mut bridge.a, right);
                    }
                    out.push(bridge);
                    continue;
                }
                let [start, middle, end] =
                    [0.0, 0.5, 1.0].map(|x| at((i as f64 + x) / BRIDGES as f64));
                let mean = (&start + &end + middle * 4.0) / 6.0;
                let mut bridge = exact_segment(symmetrized(mean.view()).view(), duration)?;
                let moment = symmetrized((end - start).view()) * (duration / 12.0);
                bridge.right_a = Some(&bridge.a + &moment);
                bridge.a -= &moment;
                out.push(bridge);
            }
        }
        Ok(out)
    }

    /// The logarithm of `v W` of a loop with the speed `v` along its phase and
    /// the Gaussian weight `W` across it.
    fn log_weight(&self) -> Result<[f64; 3], SaddleError> {
        let d = self.nodes[0].position.len();
        let [velocity, _] = self.motion()?;
        let (planes, speed, log_volume) = self.planes(&velocity)?;
        let bridges = self.bridges()?;
        // Only the nodes themselves are held.
        let mut held = Array2::zeros((bridges.len() * d, planes.ncols()));
        for j in 0..self.nodes.len() {
            let start = j * BRIDGES * d;
            held.slice_mut(s![start..start + d, ..])
                .assign(&planes.slice(s![j * d..(j + 1) * d, ..]));
        }
        let chain = CyclicChain::new(&bridges, None, Some(held.view()))?;
        // Every held direction is longer over more nodes.
        let share = 0.5 * planes.ncols() as f64 * ln_certified(self.nodes.len() as f64);
        let factors = [
            -self.action(&velocity)? / self.reduced_planck,
            ln_certified(speed) + log_volume - share,
            chain.determinant().log_gaussian(self.reduced_planck, 1)? + share,
        ];
        if factors.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("weight of a loop"));
        }
        Ok(factors)
    }

    /// What the surface beside the harmonic link at rest adds to the logarithm
    /// of the weight by its curvature and by its action.
    fn beside_rest(&self) -> Result<[f64; 2], SaddleError> {
        let Some(well) = self.resting else {
            return Ok([0.0; 2]);
        };
        let (values, vectors) = exact_eigh(well)?;
        let width = from_modes(&vectors, &values.iter().map(|w| 0.25 / w.sqrt()).collect());
        let mut found = [0.0; 2];
        for at in [&self.nodes[0], &self.nodes[self.nodes.len() - 1]] {
            let energy = at.energy - 0.5 * at.position.dot(&well.dot(&at.position));
            found[0] -= ((&at.hessian - &well) * &width).sum() * self.time_beside_rest(at, 1.0);
            found[1] -= energy * self.time_beside_rest(at, 3.0) / self.reduced_planck;
        }
        Ok(found)
    }

    /// Nodes on the path of the link at rest from node `own` toward the well,
    /// and the links to them, no farther than its middle.
    ///
    /// The Hessian less that of the well is linear in the position where the
    /// surface is of the third order. It then follows from its values at the
    /// node and at its neighbour `near` on the arc.
    fn way_into_well(
        &self,
        well: &ArrayView2<'_, f64>,
        [own, near, other]: [usize; 3],
        first: f64,
    ) -> Result<Vec<(LoopNode, f64)>, SaddleError> {
        let (at, near) = (&self.nodes[own], &self.nodes[near]);
        let start = &at.position;
        let square = start.dot(start);
        if square == 0.0 {
            return Ok(Vec::new());
        }
        let (values, vectors) = exact_eigh(*well)?;
        let frequencies: Vec<f64> = values.iter().map(|w| w.sqrt()).collect();
        let slowest = frequencies.iter().copied().fold(f64::INFINITY, f64::min);
        let [from, to] = [start, &self.nodes[other].position].map(|q| vectors.t().dot(q));
        let rest = self.steps[self.nodes.len() - 1];

        let way = &near.position - start;
        let share = start.dot(&way) / square;
        let across = &way - &(start * share);
        let across_square = across.dot(&across) + RIDGE * way.dot(&way);
        let bend = &at.hessian - well;
        let turn = &near.hessian - &at.hessian;
        // What the node has beyond the third order.
        let harmonic = well.dot(start);
        let bent = bend.dot(start);
        let energy = at.energy - 0.5 * start.dot(&harmonic) - start.dot(&bent) / 6.0;
        let gradient = &at.gradient - &harmonic - bent * 0.5;

        let mut nodes = Vec::new();
        let (mut time, mut step) = (first, first);
        while time < 0.5 * rest && exp_certified(-slowest * (time - step)) > FALLEN {
            let modes = frequencies.iter().zip(from.iter().zip(&to));
            let modes = modes.map(|(w, (from, to))| {
                let fall = |t: f64| exp_certified(-w * t) * -expm1_certified(-2.0 * w * (rest - t));
                (from * fall(time) + to * fall(rest - time)) / -expm1_certified(-2.0 * w * rest)
            });
            let position = vectors.dot(&modes.collect::<Array1<f64>>());
            let along = start.dot(&position) / square;
            let turned = if across_square > 0.0 {
                across.dot(&position) / across_square
            } else {
                0.0
            };
            let change = &bend * (along - turned * share) + &turn * turned;
            let (pull, bent) = (well.dot(&position), change.dot(&position));
            let node = LoopNode {
                energy: 0.5 * position.dot(&pull)
                    + position.dot(&bent) / 6.0
                    + energy * along.powi(4),
                gradient: pull + bent * 0.5 + &gradient * along.powi(3),
                hessian: change + well,
                position,
            };
            nodes.push((node, step));
            step *= GROWTH;
            time += step;
        }
        Ok(nodes)
    }

    /// The loop with further nodes on its way into the well and out of it.
    fn beyond_ends(&self) -> Result<Option<Self>, SaddleError> {
        let (Some(well), n) = (&self.resting, self.nodes.len()) else {
            return Ok(None);
        };
        let out = self.way_into_well(well, [0, 1, n - 1], self.steps[0])?;
        let into = self.way_into_well(well, [n - 1, n - 2, 0], self.steps[n - 2])?;
        let mut steps: Vec<_> = out.iter().rev().map(|(_, step)| *step).collect();
        steps.extend(&self.steps[..n - 1]);
        steps.extend(into.iter().map(|(_, step)| *step));
        let ways = out.iter().chain(&into).map(|(_, step)| step);
        steps.push(self.steps[n - 1] - ways.sum::<f64>());
        let mut nodes: Vec<_> = out.into_iter().rev().map(|(node, _)| node).collect();
        nodes.extend(self.nodes.iter().cloned());
        nodes.extend(into.into_iter().map(|(node, _)| node));
        Ok(Some(Self {
            nodes,
            steps,
            ..*self
        }))
    }

    /// What the surface beside the harmonic link at rest adds to the logarithm
    /// of the weight `own` of the loop `moved`, and the size of its parts.
    ///
    /// The parts of the first order and those of the loop that goes on into the
    /// well can each cancel by chance, so the larger size counts.
    fn beside_well(&self, moved: &Self, own: [f64; 3]) -> Result<[f64; 2], SaddleError> {
        let size = |parts: [f64; 2]| parts[0].abs() + parts[1].abs();
        let first = moved.beside_rest()?;
        let Some(longer) = self.beyond_ends()? else {
            return Ok([0.0; 2]);
        };
        let longer = longer.moved()?;
        let (all, left) = (longer.log_weight()?, longer.beside_rest()?);
        // More nodes share the phase, which moves a part of the speed to the
        // determinant.
        let parts = [
            all[1] + all[2] + left[0] - own[1] - own[2],
            all[0] + left[1] - own[0],
        ];
        Ok([parts[0] + parts[1], size(parts).max(size(first))])
    }

    /// The weight with its estimated error, which must not be too large.
    pub(crate) fn weight(&self) -> Result<ContinuousWeight, SaddleError> {
        let links = self.nodes.len() - usize::from(self.resting.is_some());
        let found = || -> Result<_, SaddleError> {
            let moved = self.moved()?;
            let own = moved.log_weight()?;
            // Factor by factor, as their errors can cancel in the sum.
            let change = |other: [f64; 3]| -> f64 {
                let parts = own.iter().zip(other);
                parts.map(|(a, b)| (a - b).abs()).sum()
            };
            let mesh = change(moved.halved().log_weight()?)
                + 0.5 * change(self.log_weight()?)
                + change(moved.moved()?.log_weight()?);
            Ok((
                own.iter().sum::<f64>(),
                mesh,
                self.beside_well(&moved, own)?,
            ))
        };
        // The links gave a rate of their own. What fails here are steps that
        // are too long for the surface between the nodes.
        let Ok((own, mesh, [beside, beside_size])) = found() else {
            return Err(SaddleError::Invalid(format!(
                "the rate cannot be told from the {links} links of its path, as every second node gives none: use about {}",
                2 * links
            )));
        };
        let error = mesh + beside_size * (1.0 + 2.0 * beside_size);
        if error > LARGEST_ERROR {
            let advice = if mesh > 0.5 * error {
                let factor = pow_certified(2.0 * mesh / LARGEST_ERROR, 0.25).clamp(1.0, 2.0);
                format!("use about {:.0} links", (links as f64 * factor).ceil())
            } else {
                "use a longer arc, which ends closer to the well".into()
            };
            return Err(SaddleError::Invalid(format!(
                "the logarithm of the rate from the {links} links of its path may be wrong by {error:.1}: {advice}"
            )));
        }
        Ok(ContinuousWeight {
            logarithm: own + beside,
            error,
        })
    }
}
