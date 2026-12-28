//! Action of a ring polymer.
//!
//! A [`RingAction`] measures a path that closes after the imaginary time `T`
//! in equal links of the duration `h`. In mass-weighted coordinates a link
//! from `x` to `y` costs `|x - y|^2 / 2 h` plus the trapezoid of the
//! potential, or the same around a harmonic reference
//! ([`HarmonicReference`]). A stationary path of this action is the instanton
//! of a ring polymer (Richardson and Althorpe, J. Chem. Phys. 131, 214106
//! (2009), doi:10.1063/1.3267318; Andersson et al., J. Phys. Chem. A 113, 4468
//! (2009), doi:10.1021/jp811070w).
//!
//! [`RingClosure`] says where the last link ends: on the first node, or on a
//! symmetry image of it. A path that runs back the way it came needs only
//! half of its nodes; the third closure stores those.
//!
//! # Examples
//!
//! A free particle that moves on to the next cell of a lattice in the time
//! `T` has the action `b^2 / 2 T`, however many nodes there are:
//!
//! ```
//! use ndarray::array;
//! use rginstanton::{
//!     PotentialEvaluation, ReferenceDiscretization, RingAction, RingClosure, SaddleError,
//! };
//!
//! let closure = RingClosure::Image { twist: array![[1.0]], offset: array![0.8] };
//! let free = array![[0.0]];
//! let ring = RingAction::new(free.view(), ReferenceDiscretization::default(), 2.0, 4, closure)?;
//! let path = [0.0, 0.2, 0.4, 0.6].map(|q| array![q]);
//! let flat = PotentialEvaluation { energy: 0.0, gradient: array![0.0] };
//! // The surface is evaluated at the four nodes and at the image of the first.
//! let state = ring.evaluate(&path, &vec![flat; 5])?;
//! assert!((state.action - 0.8 * 0.8 / 4.0).abs() < 1e-15);
//! assert!(state.gradient.iter().flatten().all(|g| g.abs() < 1e-15));
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsafemath_core::exact_sum_f64;

use crate::cyclic_chain::require_twist;
use crate::error::SaddleError;
use crate::gaussian_segment::{GaussianSegment, symmetric_part, symmetrized};
use crate::harmonic_reference::{HarmonicReference, PotentialEvaluation, ReferenceDiscretization};
use crate::mass_metric::MassMetric;

/// Where the last link of a ring ends.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub enum RingClosure {
    /// On the first node.
    #[default]
    Periodic,
    /// On `twist q_0 + offset`, the image of the first node under a symmetry
    /// of the potential such as a lattice translation or an exchange of equal
    /// atoms. `twist` is orthogonal.
    Image {
        twist: Array2<f64>,
        offset: Array1<f64>,
    },
    /// The path comes to rest at both of its ends and runs back the way it
    /// came. The stored nodes are half of the ring; the other half has the
    /// same points in the opposite order, so that each end occurs twice in a
    /// row. This also fixes where on the ring the path starts.
    Reflected,
}

impl RingClosure {
    /// The symmetry `x -> linear x + translation` of the particles, for paths
    /// in the coordinates `sqrt(m) (x - origin)`.
    pub fn image(
        metric: &MassMetric,
        origin: ArrayView1<'_, f64>,
        linear: ArrayView2<'_, f64>,
        translation: ArrayView1<'_, f64>,
    ) -> Result<Self, SaddleError> {
        let d = metric.len();
        if origin.len() != d || translation.len() != d || linear.dim() != (d, d) {
            return Err(SaddleError::Shape(format!(
                "a symmetry of the particles does not act on {d} coordinates"
            )));
        }
        let closure = Self::Image {
            twist: Array2::from_shape_fn((d, d), |(i, j)| {
                metric.sqrt_at(i) * linear[(i, j)] / metric.sqrt_at(j)
            }),
            offset: (linear.dot(&origin) + translation - origin) * metric.sqrt_vector(),
        };
        closure.require(d)?;
        Ok(closure)
    }

    fn require(&self, d: usize) -> Result<(), SaddleError> {
        let Self::Image { twist, offset } = self else {
            return Ok(());
        };
        require_twist(twist.view(), d)?;
        if offset.len() != d {
            return Err(SaddleError::Shape(format!(
                "the offset of a ring has {} coordinates, its twist {d}",
                offset.len()
            )));
        }
        if offset.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("offset of a ring"));
        }
        Ok(())
    }
}

/// The action of a ring and its derivatives.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RingEvaluation {
    /// Action of the whole ring.
    pub action: f64,
    /// Its derivative in every stored node. The two copies of a node of a
    /// reflected ring have the same derivative, and this is that of one copy.
    pub gradient: Vec<Array1<f64>>,
}

/// The action of closed paths on equal time steps.
#[derive(Debug, Clone, PartialEq)]
pub struct RingAction {
    reference: HarmonicReference,
    closure: RingClosure,
    nodes: usize,
    duration: f64,
    energy_shift: f64,
}

impl RingAction {
    /// A ring of the imaginary time `duration` with `nodes` stored nodes, one
    /// for every link or, when it is reflected, for every two. `curvature` is
    /// the harmonic reference of all links; zero gives the ring polymer with
    /// free links.
    pub fn new(
        curvature: ArrayView2<'_, f64>,
        discretization: ReferenceDiscretization,
        duration: f64,
        nodes: usize,
        closure: RingClosure,
    ) -> Result<Self, SaddleError> {
        let (least, links) = match closure {
            RingClosure::Reflected => (2, 2 * nodes),
            _ => (1, nodes),
        };
        if nodes < least {
            return Err(SaddleError::Shape(format!(
                "a ring with {nodes} nodes needs at least {least}"
            )));
        }
        let reference = HarmonicReference::with_discretization(
            curvature,
            duration / links as f64,
            discretization,
        )?;
        closure.require(curvature.nrows())?;
        Ok(Self {
            reference,
            closure,
            nodes,
            duration,
            energy_shift: 0.0,
        })
    }

    /// Measure the potential from `energy`.
    pub fn with_energy_shift(mut self, energy: f64) -> Result<Self, SaddleError> {
        if !energy.is_finite() {
            return Err(SaddleError::NonFinite("energy shift of a ring"));
        }
        self.energy_shift = energy;
        Ok(self)
    }

    /// The same ring with another number of stored nodes.
    pub(crate) fn with_nodes(&self, nodes: usize) -> Result<Self, SaddleError> {
        Self::new(
            self.reference.curvature().view(),
            self.reference.discretization(),
            self.duration,
            nodes,
            self.closure.clone(),
        )?
        .with_energy_shift(self.energy_shift)
    }

    /// The same ring without a harmonic reference.
    pub(crate) fn without_reference(&self) -> Result<Self, SaddleError> {
        self.with_reference_share(0.0)
    }

    /// The same ring around `share` times the curvature of its reference.
    pub(crate) fn with_reference_share(&self, share: f64) -> Result<Self, SaddleError> {
        // Adding zero takes the sign from a zero.
        let curvature = self.reference.curvature().mapv(|k| share * k + 0.0);
        Self::new(
            curvature.view(),
            self.reference.discretization(),
            self.duration,
            self.nodes,
            self.closure.clone(),
        )?
        .with_energy_shift(self.energy_shift)
    }

    /// Number of stored nodes.
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// Number of links of the whole ring.
    pub fn links(&self) -> usize {
        match self.closure {
            RingClosure::Reflected => 2 * self.nodes,
            _ => self.nodes,
        }
    }

    pub fn dimension(&self) -> usize {
        self.reference.curvature().nrows()
    }

    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// Duration of one link.
    pub fn step(&self) -> f64 {
        self.reference.kernel().duration
    }

    pub fn closure(&self) -> &RingClosure {
        &self.closure
    }

    pub fn reference(&self) -> &HarmonicReference {
        &self.reference
    }

    /// The twist of the closure, as [`CyclicChain`](crate::CyclicChain)
    /// takes it.
    pub fn twist(&self) -> Option<ArrayView2<'_, f64>> {
        match &self.closure {
            RingClosure::Image { twist, .. } => Some(twist.view()),
            _ => None,
        }
    }

    fn require_path(&self, path: &[Array1<f64>]) -> Result<(), SaddleError> {
        let (nodes, d) = (self.nodes, self.dimension());
        if path.len() != nodes || path.iter().any(|q| q.len() != d) {
            return Err(SaddleError::Shape(format!(
                "a ring needs {nodes} nodes of {d} coordinates"
            )));
        }
        if path.iter().flatten().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("nodes of a ring"));
        }
        Ok(())
    }

    /// The points at which the action needs the surface: the stored nodes and,
    /// for a ring that ends on an image, the image of the first.
    pub fn points(&self, path: &[Array1<f64>]) -> Result<Vec<Array1<f64>>, SaddleError> {
        self.require_path(path)?;
        let mut points = path.to_vec();
        if let RingClosure::Image { twist, offset } = &self.closure {
            points.push(twist.dot(&path[0]) + offset);
        }
        Ok(points)
    }

    /// The nodes of the whole ring in the order of its links.
    pub fn ring(&self, path: &[Array1<f64>]) -> Result<Vec<Array1<f64>>, SaddleError> {
        self.require_path(path)?;
        Ok((0..self.links())
            .map(|i| path[self.point_of(i)].clone())
            .collect())
    }

    /// Where link `i` starts, and link `i - 1` ends, among [`Self::points`].
    pub(crate) fn point_of(&self, i: usize) -> usize {
        match self.closure {
            RingClosure::Periodic => i % self.nodes,
            RingClosure::Image { .. } => i,
            RingClosure::Reflected => {
                let i = i % (2 * self.nodes);
                i.min(2 * self.nodes - 1 - i)
            }
        }
    }

    fn point_count(&self) -> usize {
        self.nodes + usize::from(self.twist().is_some())
    }

    /// How the points move with the nodes.
    pub(crate) fn point_displacements(&self, nodal: &[Array1<f64>]) -> Vec<Array1<f64>> {
        let mut out = nodal.to_vec();
        if let Some(twist) = self.twist() {
            out.push(twist.dot(&nodal[0]));
        }
        out
    }

    /// The derivative in the nodes of a function with the derivatives
    /// `at_points` in the points.
    fn nodal_derivative(&self, mut at_points: Vec<Array1<f64>>) -> Vec<Array1<f64>> {
        if let Some(twist) = self.twist()
            && let Some(end) = at_points.pop()
            && let Some(first) = at_points.first_mut()
        {
            *first += &twist.t().dot(&end);
        }
        at_points
    }

    /// The part of the potential in the second variation of the action, from
    /// the products of its Hessians with [`Self::point_displacements`].
    pub(crate) fn potential_response(&self, products: Vec<Array1<f64>>) -> Vec<Array1<f64>> {
        let last = self.nodes;
        let halved = self.twist().is_some();
        let weighted = products
            .into_iter()
            .enumerate()
            .map(|(p, product)| {
                let share = if halved && (p == 0 || p == last) {
                    0.5
                } else {
                    1.0
                };
                product * (share * self.step())
            })
            .collect();
        self.nodal_derivative(weighted)
    }

    /// Action and gradient of `path`; `native` has the surface at
    /// [`Self::points`].
    pub fn evaluate(
        &self,
        path: &[Array1<f64>],
        native: &[PotentialEvaluation],
    ) -> Result<RingEvaluation, SaddleError> {
        let points = self.points(path)?;
        if native.len() != points.len() {
            return Err(SaddleError::Shape(format!(
                "{} values of the surface for the {} points of a ring",
                native.len(),
                points.len()
            )));
        }
        let mut actions = Vec::with_capacity(self.links());
        let mut at_points = vec![Array1::zeros(self.dimension()); points.len()];
        for i in 0..self.links() {
            let (left, right) = (self.point_of(i), self.point_of(i + 1));
            let link = self.reference.evaluate(
                points[left].view(),
                points[right].view(),
                &native[left],
                &native[right],
                self.energy_shift,
            )?;
            actions.push(link.action);
            at_points[left] += &link.left_gradient;
            at_points[right] += &link.right_gradient;
        }
        let mut gradient = self.nodal_derivative(at_points);
        if self.closure == RingClosure::Reflected {
            for g in &mut gradient {
                *g *= 0.5;
            }
        }
        Ok(RingEvaluation {
            action: exact_sum_f64(&actions),
            gradient,
        })
    }

    /// The symmetric parts of the Hessians at [`Self::points`].
    fn symmetric_hessians(
        &self,
        hessians: &[Array2<f64>],
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        let points = self.point_count();
        if hessians.len() != points {
            return Err(SaddleError::Shape(format!(
                "{} Hessians for the {points} points of a ring",
                hessians.len()
            )));
        }
        hessians
            .iter()
            .map(|hessian| symmetric_part(hessian.view(), "Hessian on a ring"))
            .collect()
    }

    /// The links of the fluctuations about a path of the whole ring, from the
    /// symmetric parts of the Hessians at [`Self::points`]: those of a model
    /// are symmetric to its rounding only. With [`Self::twist`] the links are
    /// the [`CyclicChain`](crate::CyclicChain) of a determinant.
    pub fn fluctuation_links(
        &self,
        hessians: &[Array2<f64>],
    ) -> Result<Vec<GaussianSegment>, SaddleError> {
        let hessians = self.symmetric_hessians(hessians)?;
        (0..self.links())
            .map(|i| {
                self.reference.quadratic(
                    hessians[self.point_of(i)].view(),
                    hessians[self.point_of(i + 1)].view(),
                )
            })
            .collect()
    }

    /// The links whose closed chain is the derivative of
    /// [`RingEvaluation::gradient`]. A reflected ring moves both copies of a
    /// node together. What is left of the link between the copies of an end
    /// acts on that end alone, so the last link here couples nothing.
    pub(crate) fn stored_links(
        &self,
        hessians: &[Array2<f64>],
    ) -> Result<Vec<GaussianSegment>, SaddleError> {
        if self.closure != RingClosure::Reflected {
            return self.fluctuation_links(hessians);
        }
        let hessians = self.symmetric_hessians(hessians)?;
        let link = |left: usize, right: usize| {
            self.reference
                .quadratic(hessians[left].view(), hessians[right].view())
        };
        let turn = |end: usize| {
            link(end, end).map(|own| {
                let both = &own.a + own.right_endpoint() - &own.l - own.l.t();
                symmetrized(both.view()) * 0.5
            })
        };
        let last = self.nodes - 1;
        let mut links = (0..last)
            .map(|j| link(j, j + 1))
            .collect::<Result<Vec<_>, _>>()?;
        let d = self.dimension();
        links.push(GaussianSegment {
            a: turn(last)?,
            l: Array2::zeros((d, d)),
            log_det_l: 0.0,
            duration: self.step(),
            minimum_caustic_distance: f64::INFINITY,
            right_a: Some(turn(0)?),
        });
        Ok(links)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cyclic_chain::{CyclicChain, apply_links};
    use crate::path_search::{blocks, flat};
    use ndarray::{Axis, array};

    const BOTH: [ReferenceDiscretization; 2] = [
        ReferenceDiscretization::SymmetricResidual,
        ReferenceDiscretization::FrequencyFittedKinetic,
    ];

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    fn near(a: &[Array1<f64>], b: &[Array1<f64>], tolerance: f64) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(a, b)| (a - b).iter().all(|v| v.abs() <= tolerance))
    }

    fn curvature() -> Array2<f64> {
        array![[2.0, 0.3], [0.3, 5.0]]
    }

    /// A double well across the first coordinate with a coupled second one.
    fn surface(q: &Array1<f64>) -> PotentialEvaluation {
        let (x, y) = (q[0], q[1]);
        PotentialEvaluation {
            energy: 0.3 * x.powi(4) - x * x + 2.0 * y * y + 0.4 * x * x * y,
            gradient: array![
                1.2 * x.powi(3) - 2.0 * x + 0.8 * x * y,
                4.0 * y + 0.4 * x * x
            ],
        }
    }

    fn hessian(q: &Array1<f64>) -> Array2<f64> {
        let (x, y) = (q[0], q[1]);
        array![[3.6 * x * x - 2.0 + 0.8 * y, 0.8 * x], [0.8 * x, 4.0]]
    }

    fn closures() -> [RingClosure; 3] {
        let (s, c) = 0.7_f64.sin_cos();
        [
            RingClosure::Periodic,
            RingClosure::Image {
                twist: array![[c, -s], [s, c]],
                offset: array![0.2, -0.1],
            },
            RingClosure::Reflected,
        ]
    }

    fn uneven() -> Vec<Array1<f64>> {
        vec![
            array![0.3, -0.2],
            array![0.9, 0.1],
            array![-0.4, 0.3],
            array![0.1, -0.5],
        ]
    }

    fn measured(ring: &RingAction, path: &[Array1<f64>]) -> RingEvaluation {
        let native: Vec<_> = ring.points(path).unwrap().iter().map(surface).collect();
        ring.evaluate(path, &native).unwrap()
    }

    fn moved(path: &[Array1<f64>], along: &[Array1<f64>], step: f64) -> Vec<Array1<f64>> {
        path.iter()
            .zip(along)
            .map(|(q, v)| q + &(v * step))
            .collect()
    }

    /// The path from `-b / 2` to `b / 2` in a well of frequency `w` costs
    /// `w b^2 coth(w T / 2) / 4`, and moving both ends together changes
    /// nothing to first order.
    #[test]
    fn a_path_to_an_image_in_a_harmonic_well_is_exact_on_any_mesh() {
        let (w, duration, b) = (1.7_f64, 2.3, 0.8);
        let exact = w * b * b / 4.0 / (0.5 * w * duration).tanh();
        for nodes in [1, 2, 5] {
            let closure = RingClosure::Image {
                twist: array![[1.0]],
                offset: array![b],
            };
            let well = array![[w * w]];
            let ring = RingAction::new(well.view(), BOTH[0], duration, nodes, closure).unwrap();
            let path: Vec<_> = (0..nodes)
                .map(|j| {
                    let t = duration * (j as f64 / nodes as f64 - 0.5);
                    array![0.5 * b * (w * t).sinh() / (0.5 * w * duration).sinh()]
                })
                .collect();
            let native: Vec<_> = ring
                .points(&path)
                .unwrap()
                .iter()
                .map(|q| PotentialEvaluation {
                    energy: 0.5 * w * w * q[0] * q[0],
                    gradient: q * (w * w),
                })
                .collect();
            let state = ring.evaluate(&path, &native).unwrap();
            assert!(close(state.action, exact, 1e-14), "{nodes} nodes");
            assert!(near(&state.gradient, &vec![array![0.0]; nodes], 1e-14));
        }
    }

    #[test]
    fn gradients_and_links_differentiate_the_action_of_every_closure() {
        let path = uneven();
        let along: Vec<_> = (0..4)
            .map(|j| array![(j as f64 + 1.0).sin(), (2.0 * j as f64).cos()])
            .collect();
        for (closure, kind) in closures()
            .into_iter()
            .flat_map(|c| BOTH.map(|k| (c.clone(), k)))
        {
            let copies = if closure == RingClosure::Reflected {
                2.0
            } else {
                1.0
            };
            let ring = RingAction::new(curvature().view(), kind, 1.9, 4, closure.clone())
                .unwrap()
                .with_energy_shift(0.3)
                .unwrap();
            let step = 1e-5;
            let (up, down) = (
                measured(&ring, &moved(&path, &along, step)),
                measured(&ring, &moved(&path, &along, -step)),
            );
            let state = measured(&ring, &path);
            let slope = (up.action - down.action) / (2.0 * step);
            let found = copies * flat(&state.gradient).dot(&flat(&along));
            assert!(close(slope, found, 1e-8), "{closure:?} {kind:?}");
            // The second variation, by links and by Hessian products.
            let curving: Vec<_> = up
                .gradient
                .iter()
                .zip(&down.gradient)
                .map(|(up, down)| (up - down) / (2.0 * step))
                .collect();
            let points = ring.points(&path).unwrap();
            let hessians: Vec<_> = points.iter().map(hessian).collect();
            let column = flat(&along).insert_axis(Axis(1));
            let twist = ring.twist().map(|t| t.to_owned());
            let respond = |hessians: &[Array2<f64>]| {
                let links = ring.stored_links(hessians).unwrap();
                let out = apply_links(&links, twist.as_ref(), column.view());
                blocks(&out.column(0).to_owned(), 4)
            };
            assert!(near(&respond(&hessians), &curving, 1e-8), "{closure:?}");
            let products: Vec<_> = hessians
                .iter()
                .zip(ring.point_displacements(&along))
                .map(|(h, v)| h.dot(&v))
                .collect();
            let split = moved(
                &respond(&vec![Array2::zeros((2, 2)); points.len()]),
                &ring.potential_response(products),
                1.0,
            );
            assert!(near(&split, &curving, 1e-8), "{closure:?}");
        }
    }

    #[test]
    fn half_a_ring_has_the_action_and_the_even_motion_of_the_whole() {
        let path = uneven();
        for kind in BOTH {
            let ring = |nodes, closure| {
                RingAction::new(curvature().view(), kind, 1.9, nodes, closure).unwrap()
            };
            let (half, whole) = (
                ring(4, RingClosure::Reflected),
                ring(8, RingClosure::Periodic),
            );
            assert_eq!((half.links(), half.step()), (whole.links(), whole.step()));
            let unfolded = half.ring(&path).unwrap();
            assert_eq!(unfolded[..4], path[..]);
            assert_eq!(unfolded[4..], [3, 2, 1, 0].map(|j| path[j].clone()));
            let (stored, full) = (measured(&half, &path), measured(&whole, &unfolded));
            assert!(close(stored.action, full.action, 1e-14));
            assert!(near(
                &half.ring(&stored.gradient).unwrap(),
                &full.gradient,
                1e-13
            ));
            let hessians: Vec<_> = path.iter().map(hessian).collect();
            let all: Vec<_> = unfolded.iter().map(hessian).collect();
            let links = whole.fluctuation_links(&all).unwrap();
            assert_eq!(half.fluctuation_links(&hessians).unwrap(), links);
            let own = half.stored_links(&hessians).unwrap();
            let along = flat(&uneven()).insert_axis(Axis(1));
            let even = flat(&half.ring(&uneven()).unwrap()).insert_axis(Axis(1));
            let respond = |links: &[GaussianSegment], v: &Array2<f64>, nodes| {
                blocks(
                    &apply_links(links, None, v.view()).column(0).to_owned(),
                    nodes,
                )
            };
            let folded = half.ring(&respond(&own, &along, 4)).unwrap();
            assert!(near(&folded, &respond(&links, &even, 8), 1e-13));
            // The odd motions are the rest of the spectrum.
            let count = |links: &[GaussianSegment]| {
                let chain = CyclicChain::new(links, None, None).unwrap();
                chain.determinant().inertia
            };
            assert!(count(&own).negative <= count(&links).negative);
            assert_eq!(count(&own).positive + count(&own).negative, 8);
        }
    }

    /// A model adds its Hessian up from terms that are larger than the sum.
    #[test]
    fn a_ring_has_the_fluctuations_of_its_symmetric_hessians() {
        let hessians: Vec<_> = uneven().iter().map(hessian).collect();
        let skew = array![[0.0, 1e-8], [-1e-8, 0.0]];
        let odd: Vec<_> = hessians.iter().map(|own| own + &skew).collect();
        for closure in [RingClosure::Reflected, RingClosure::Periodic] {
            let ring = RingAction::new(curvature().view(), BOTH[0], 3.0, 4, closure).unwrap();
            let count = |hessians: &[Array2<f64>]| {
                let links = ring.fluctuation_links(hessians).unwrap();
                let chain = CyclicChain::new(&links, None, None).unwrap();
                chain.determinant().log_abs_det.unwrap()
            };
            assert!((count(&odd) - count(&hessians)).abs() < 1e-13);
            let own = ring.stored_links(&odd).unwrap();
            let even = ring.stored_links(&hessians).unwrap();
            for (own, even) in own.iter().zip(&even) {
                assert!((&own.a - &even.a).iter().all(|v| v.abs() < 1e-15));
            }
        }
    }

    #[test]
    fn a_symmetry_of_the_particles_closes_the_weighted_path() {
        // Two atoms in a plane change places and move by half a cell.
        let metric = MassMetric::coordinates(array![4.0, 4.0, 4.0, 4.0].view(), 4).unwrap();
        let origin = array![0.1, 0.2, 1.3, -0.4];
        let exchange = array![
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0]
        ];
        let shift = array![0.5, 0.0, 0.5, 0.0];
        let closure =
            RingClosure::image(&metric, origin.view(), exchange.view(), shift.view()).unwrap();
        let free = Array2::zeros((4, 4));
        let ring = RingAction::new(free.view(), BOTH[0], 1.0, 1, closure).unwrap();
        let x = array![0.3, 0.1, 1.0, -0.2];
        let points = ring.points(&[(&x - &origin) * 2.0]).unwrap();
        let image = exchange.dot(&x) + &shift;
        assert!(near(&points[1..], &[(image - &origin) * 2.0], 1e-15));
        // Exchanging unequal masses does not preserve the metric.
        let unequal = MassMetric::coordinates(array![1.0, 1.0, 4.0, 4.0].view(), 4).unwrap();
        let shift = shift.view();
        assert!(RingClosure::image(&unequal, origin.view(), exchange.view(), shift).is_err());
        assert!(
            RingClosure::image(
                &metric,
                origin.view(),
                exchange.view(),
                shift.slice(ndarray::s![..2])
            )
            .is_err()
        );
    }

    #[test]
    fn unusable_rings_are_refused() {
        let new = |duration, nodes, closure| {
            RingAction::new(curvature().view(), BOTH[0], duration, nodes, closure)
        };
        assert!(new(1.0, 0, RingClosure::Periodic).is_err());
        assert!(new(1.0, 1, RingClosure::Reflected).is_err());
        assert!(new(0.0, 4, RingClosure::Periodic).is_err());
        assert!(new(f64::NAN, 4, RingClosure::Periodic).is_err());
        for (twist, offset) in [
            (array![[1.0, 0.1], [0.0, 1.0]], array![0.0, 0.0]),
            (Array2::eye(3), array![0.0, 0.0]),
            (Array2::eye(2), array![0.0]),
            (Array2::eye(2), array![0.0, f64::INFINITY]),
        ] {
            assert!(new(1.0, 4, RingClosure::Image { twist, offset }).is_err());
        }
        let ring = new(1.0, 4, RingClosure::Periodic).unwrap();
        let path = uneven();
        let native: Vec<_> = path.iter().map(surface).collect();
        assert!(ring.evaluate(&path, &native[..3]).is_err());
        assert!(ring.evaluate(&path[..3], &native[..3]).is_err());
        assert!(ring.ring(&vec![array![0.0]; 4]).is_err());
        assert!(ring.points(&vec![array![0.0, f64::NAN]; 4]).is_err());
        assert!(ring.fluctuation_links(&[curvature()]).is_err());
        let skew = &curvature() + &array![[0.0, 1e-3], [-1e-3, 0.0]];
        assert!(ring.fluctuation_links(&vec![skew; 4]).is_err());
        assert!(ring.with_energy_shift(f64::NAN).is_err());
    }
}
