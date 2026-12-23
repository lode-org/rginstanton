//! Harmonic baths that leave the reaction coordinate alone.
//!
//! [`HarmonicReference`](crate::HarmonicReference) integrates a harmonic
//! potential `q^T K q / 2` exactly and leaves the rest of the surface to its
//! quadrature, so a stiff bath costs no extra images. `K` has to be positive
//! semidefinite, and the curvature `H` of a saddle is not. The functions here
//! take `K` from `H` and the reaction directions `V`, the columns of a matrix,
//! such that `K V = 0`. The reference then exerts no force on a displacement
//! along `V`, and a well at such a displacement stays at rest at every time
//! step.
//!
//! [`stationary_bath_reference`] makes the quadratic form of `H` stationary
//! over the reaction coordinates. That is the Schur complement
//!
//! ```text
//! K = H - H V (V^T H V)^-1 V^T H
//! ```
//!
//! which is positive semidefinite exactly when `V` carries every unstable
//! direction of `H` (Haynsworth, Linear Algebra Appl. 1, 73 (1968),
//! doi:10.1016/0024-3795(68)90050-5). It returns the bath of a surface whose
//! bath modes follow the reaction coordinate linearly, as in the example.
//!
//! [`bounded_stationary_bath_reference`] is the largest `K` with `K V = 0`
//! and `0 <= K <= H+`, where `H+` keeps the positive modes of `H`. That is
//! the shorted operator of `H+` (Anderson, SIAM J. Appl. Math. 20, 520
//! (1971), doi:10.1137/0120053; Anderson and Trapp, SIAM J. Appl. Math. 28,
//! 60 (1975), doi:10.1137/0128007).
//!
//! What the quadrature has to integrate is `H - K`. The bounded bath leaves
//! it no more unstable than the saddle. The stationary bath can leave it far
//! more unstable when `V` leans towards a stable mode of `H`: for
//! `H = diag(-4, 1, 25)` and `V = (1, 1.5, 0)` the lowest curvature of
//! `H - K` is -10.4, against -4 for the bounded bath.
//!
//! Both factor with a column-pivoted QR (Businger and Golub, Numer. Math. 7,
//! 269 (1965), doi:10.1007/BF01436084), so the result depends on the span of
//! the reaction directions only.
//!
//! # Examples
//!
//! ```
//! use ndarray::array;
//! use rginstanton::{SaddleError, stationary_bath_reference};
//!
//! // V(x, y) = (x^2 - 1)^2 + 8 (y - x / 2)^2 has its wells at +-(1, 1/2).
//! let saddle = array![[0.0, -8.0], [-8.0, 16.0]];
//! let reaction = array![[1.0], [0.5]];
//! let bath = stationary_bath_reference(saddle.view(), reaction.view())?;
//! let expected = array![[4.0, -8.0], [-8.0, 16.0]];
//! assert!((&bath - &expected).iter().all(|v| v.abs() < 1e-13));
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array2, ArrayView2, Axis, s};

use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::{exceeds, frobenius, require_symmetric, symmetrized};

/// Rounding of an eigenvalue of order `d` relative to the norm, per `d`.
const RESOLUTION: f64 = 128.0 * f64::EPSILON;

/// The orthogonal factor of a column-pivoted QR and the sizes of its pivots,
/// largest first.
fn pivoted_qr(matrix: ArrayView2<'_, f64>) -> (Array2<f64>, Vec<f64>) {
    let (rows, columns) = matrix.dim();
    // The factorization divides by the largest column norm.
    if frobenius(matrix) < columns as f64 * f64::MIN_POSITIVE {
        return (Array2::eye(rows), vec![0.0; rows.min(columns)]);
    }
    let factors = faer::Mat::from_fn(rows, columns, |i, j| matrix[(i, j)]).col_piv_qr();
    let (basis, triangle) = (factors.compute_Q(), factors.thin_R());
    let pivots = (0..triangle.nrows())
        .map(|j| triangle[(j, j)].abs())
        .collect();
    let basis = Array2::from_shape_fn((basis.nrows(), basis.ncols()), |(i, j)| basis[(i, j)]);
    (basis, pivots)
}

/// Curvature of a saddle and a frame adapted to its reaction directions.
struct Saddle {
    curvature: Array2<f64>,
    /// Orthogonal; the first `reactions` columns span the reaction directions.
    frame: Array2<f64>,
    reactions: usize,
    norm: f64,
}

impl Saddle {
    fn new(
        curvature: ArrayView2<'_, f64>,
        directions: ArrayView2<'_, f64>,
    ) -> Result<Self, SaddleError> {
        require_symmetric(curvature, "saddle curvature")?;
        let (dimension, reactions) = (curvature.nrows(), directions.ncols());
        if directions.nrows() != dimension || reactions == 0 || reactions > dimension {
            return Err(SaddleError::Shape(format!(
                "reaction directions are {} by {reactions} for a curvature of order {dimension}",
                directions.nrows()
            )));
        }
        if directions.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("reaction directions"));
        }
        let (frame, pivots) = pivoted_qr(directions);
        let floor = dimension as f64 * f64::EPSILON * pivots[0];
        if pivots.iter().filter(|&&pivot| pivot > floor).count() < reactions {
            return Err(SaddleError::Invalid(
                "reaction directions are linearly dependent".into(),
            ));
        }
        Ok(Self {
            curvature: symmetrized(curvature),
            frame,
            reactions,
            norm: frobenius(curvature),
        })
    }

    fn dimension(&self) -> usize {
        self.curvature.nrows()
    }

    /// Rounding of an eigenvalue of a matrix of this order and norm.
    fn rounding(&self, norm: f64) -> f64 {
        RESOLUTION * self.dimension() as f64 * norm
    }
}

/// `factor factor^T`, symmetric and positive semidefinite by construction.
fn gram(factor: ArrayView2<'_, f64>) -> Result<Array2<f64>, SaddleError> {
    let bath = factor.dot(&factor.t());
    if bath.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("bath curvature"));
    }
    Ok(bath)
}

/// The curvature left when the energy of the saddle is made stationary over
/// the reaction coordinates, `H - H V (V^T H V)^-1 V^T H`.
///
/// `directions` holds one reaction direction per column. The curvature has to
/// be negative definite along them and stable outside; anything else is
/// refused with [`SaddleError::Invalid`]. Free directions are allowed outside
/// and stay free.
pub fn stationary_bath_reference(
    curvature: ArrayView2<'_, f64>,
    directions: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, SaddleError> {
    let saddle = Saddle::new(curvature, directions)?;
    let (reaction, bath) = saddle.frame.view().split_at(Axis(1), saddle.reactions);
    let along = saddle.curvature.dot(&reaction);
    let (values, modes) = exact_eigh(symmetrized(reaction.t().dot(&along).view()).view())?;
    if exceeds(values[saddle.reactions - 1], -saddle.rounding(saddle.norm)) {
        return Err(SaddleError::Invalid(
            "the curvature is not negative definite along the reaction directions".into(),
        ));
    }
    let coupling = modes.t().dot(&along.t().dot(&bath));
    let response = coupling
        .t()
        .dot(&(&coupling / &values.view().insert_axis(Axis(1))));
    let complement = bath.t().dot(&saddle.curvature.dot(&bath)) - &response;
    if complement.is_empty() {
        return Ok(Array2::zeros(saddle.curvature.dim()));
    }
    let (values, modes) = exact_eigh(symmetrized(complement.view()).view())?;
    // The complement carries the rounding of both of its terms.
    if exceeds(
        -values[0],
        saddle.rounding(saddle.norm + frobenius(response.view())),
    ) {
        return Err(SaddleError::Invalid(
            "the curvature is unstable outside the reaction directions".into(),
        ));
    }
    let roots = values.mapv(|v| v.max(0.0).sqrt());
    gram((bath.dot(&modes) * roots.insert_axis(Axis(0))).view())
}

/// The largest curvature that vanishes along the reaction directions and is
/// nowhere above the positive part of the curvature of the saddle.
///
/// `directions` holds one reaction direction per column. They may contain
/// stable directions of the saddle, and unstable modes outside their span
/// stay out of the bath.
pub fn bounded_stationary_bath_reference(
    curvature: ArrayView2<'_, f64>,
    directions: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, SaddleError> {
    let saddle = Saddle::new(curvature, directions)?;
    let (values, modes) = exact_eigh(saddle.curvature.view())?;
    let floor = saddle.rounding(saddle.norm);
    let first = values.iter().take_while(|&&value| value <= floor).count();
    if first == saddle.dimension() {
        return Ok(Array2::zeros(saddle.curvature.dim()));
    }
    let roots = values.slice(s![first..]).mapv(f64::sqrt);
    let root = &modes.slice(s![.., first..]) * &roots.insert_axis(Axis(0));
    let reaction = saddle.frame.slice(s![.., ..saddle.reactions]);
    let (basis, pivots) = pivoted_qr(root.t().dot(&reaction).view());
    let floor = saddle.rounding(saddle.norm.sqrt());
    let removed = pivots.iter().filter(|&&pivot| pivot > floor).count();
    gram(root.dot(&basis.slice(s![.., removed..])).view())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CyclicChain, HarmonicReference, PotentialEvaluation};
    use ndarray::{Array1, array};

    fn distance(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        frobenius((a - b).view())
    }

    fn lowest(matrix: &Array2<f64>) -> f64 {
        exact_eigh(matrix.view()).unwrap().0[0]
    }

    /// Curvature diag(-4, 1, 25) and a reaction direction leaning towards its
    /// soft stable mode.
    fn curved() -> (Array2<f64>, Array2<f64>) {
        (
            Array2::from_diag(&array![-4.0, 1.0, 25.0]),
            array![[1.0], [1.5], [0.0]],
        )
    }

    /// Curvature of `(x^2 - 1)^2 + 9 (y - 1.5 x)^2 / 2 + 50 z^2` at the
    /// origin, with its wells at plus and minus the reaction direction.
    fn coupled() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
        let (stiffness, slope) = (9.0, 1.5);
        let bath = array![
            [stiffness * slope * slope, -stiffness * slope, 0.0],
            [-stiffness * slope, stiffness, 0.0],
            [0.0, 0.0, 100.0]
        ];
        let mut saddle = bath.clone();
        saddle[(0, 0)] -= 4.0;
        (saddle, array![[1.0], [slope], [0.0]], bath)
    }

    fn rotation(angle: f64) -> Array2<f64> {
        let (s, c) = angle.sin_cos();
        array![[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]
    }

    #[test]
    fn a_linearly_coupled_bath_is_recovered() {
        let (saddle, reaction, bath) = coupled();
        let found = stationary_bath_reference(saddle.view(), reaction.view()).unwrap();
        assert!(distance(&found, &bath) < 1e-13 * frobenius(bath.view()));
    }

    #[test]
    fn several_reaction_directions_are_eliminated_together() {
        // The complement of the leading block of this curvature is one
        // number, 5 - b^T a^-1 b.
        let saddle = array![[-2.0, 0.25, 0.3], [0.25, -3.0, -0.4], [0.3, -0.4, 5.0]];
        let determinant = 6.0 - 0.0625;
        let quadratic =
            (0.3 * (-3.0 * 0.3 + 0.25 * 0.4) - 0.4 * (-2.0 * -0.4 - 0.25 * 0.3)) / determinant;
        let mut expected = Array2::<f64>::zeros((3, 3));
        expected[(2, 2)] = 5.0 - quadratic;
        let directions = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
        let turn = rotation(0.37);
        let found = stationary_bath_reference(
            turn.dot(&saddle).dot(&turn.t()).view(),
            turn.dot(&directions)
                .dot(&array![[2.0, 0.4], [-0.3, 1.0]])
                .view(),
        )
        .unwrap();
        let expected = turn.dot(&expected).dot(&turn.t());
        assert!(distance(&found, &expected) < 1e-13 * 5.0);
        assert!(frobenius(found.dot(&turn.dot(&directions)).view()) < 1e-13);
        let all = Array2::<f64>::eye(2);
        let whole = stationary_bath_reference(saddle.slice(s![..2, ..2]), all.view()).unwrap();
        assert_eq!(whole, Array2::<f64>::zeros((2, 2)));
    }

    #[test]
    fn the_bounded_bath_is_the_shorted_positive_curvature() {
        let (saddle, reaction) = curved();
        let positive = Array2::from_diag(&array![0.0, 1.0, 25.0]);
        let bounded = bounded_stationary_bath_reference(saddle.view(), reaction.view()).unwrap();
        let stiff = Array2::from_diag(&array![0.0, 0.0, 25.0]);
        assert!(distance(&bounded, &stiff) < 1e-13);
        // A direction inside the unstable mode takes nothing from the bath.
        let along = array![[1.0], [0.0], [0.0]];
        let whole = bounded_stationary_bath_reference(saddle.view(), along.view()).unwrap();
        assert!(distance(&whole, &positive) < 1e-13);
        // The stationary bath rises above the positive curvature, and what it
        // leaves is more unstable than the saddle by the ratio in the module
        // documentation, |H v|^2 / (v^T H v) = -73 / 7.
        let stationary = stationary_bath_reference(saddle.view(), reaction.view()).unwrap();
        assert!(lowest(&(&positive - &stationary)) < -1.0);
        assert!((lowest(&(&saddle - &stationary)) + 73.0 / 7.0).abs() < 1e-12);
        assert!((lowest(&(&saddle - &bounded)) + 4.0).abs() < 1e-13);

        // With V^T H+ V invertible the shorted operator is a Schur complement
        // of H+, which is the least energy over the reaction coordinates.
        let (saddle, reaction, _) = coupled();
        let (values, modes) = exact_eigh(saddle.view()).unwrap();
        let positive = (&modes * &values.mapv(|v| v.max(0.0)).insert_axis(Axis(0))).dot(&modes.t());
        let along = positive.dot(&reaction);
        let expected = &positive - &(along.dot(&along.t()) / reaction.t().dot(&along)[(0, 0)]);
        let found = bounded_stationary_bath_reference(saddle.view(), reaction.view()).unwrap();
        assert!(distance(&found, &expected) < 1e-13 * frobenius(positive.view()));
        assert!(lowest(&found) > -1e-12);
        assert!(lowest(&(&positive - &found)) > -1e-12);
    }

    #[test]
    fn the_bounded_bath_depends_on_the_span_only() {
        let (saddle, _) = curved();
        let span = array![[1.0, 1.0], [1.5, 0.0], [0.0, 0.0]];
        let bath = bounded_stationary_bath_reference(saddle.view(), span.view()).unwrap();
        let mixed = span.dot(&array![[2.0, 0.3], [-0.4, 1.0]]);
        let found = bounded_stationary_bath_reference(saddle.view(), mixed.view()).unwrap();
        assert!(distance(&found, &bath) < 2e-13);
        let turn = rotation(0.37);
        let found = bounded_stationary_bath_reference(
            turn.dot(&saddle).dot(&turn.t()).view(),
            turn.dot(&span).view(),
        )
        .unwrap();
        assert!(distance(&found, &turn.dot(&bath).dot(&turn.t())) < 2e-13);
        // A saddle without a stable mode has no bath.
        let peak = Array2::from_diag(&array![-1.0, -2.0]);
        let along = array![[1.0], [0.0]];
        let none = bounded_stationary_bath_reference(peak.view(), along.view()).unwrap();
        assert_eq!(none, Array2::<f64>::zeros((2, 2)));
    }

    #[test]
    fn wells_on_the_reaction_line_rest_at_every_time_step() {
        let (saddle, reaction, _) = coupled();
        let rest = PotentialEvaluation {
            energy: 0.0,
            gradient: Array1::zeros(3),
        };
        for bath in [
            stationary_bath_reference(saddle.view(), reaction.view()).unwrap(),
            bounded_stationary_bath_reference(saddle.view(), reaction.view()).unwrap(),
        ] {
            for step in [0.1, 0.4, 1.0] {
                let reference = HarmonicReference::new(bath.view(), step).unwrap();
                for sign in [-1.0, 1.0] {
                    let well = &reaction.column(0) * sign;
                    let link = reference
                        .evaluate(well.view(), well.view(), &rest, &rest, 0.0)
                        .unwrap();
                    assert!(link.action.abs() < 1e-12, "{}", link.action);
                    let force = &link.left_gradient + &link.right_gradient;
                    assert!(force.iter().all(|v| v.abs() < 1e-12), "{force}");
                }
            }
        }
    }

    #[test]
    fn the_reaction_mode_of_a_ring_keeps_its_free_links() {
        // The bath does not act on the unstable mode, so its first Fourier
        // mode on n links has the curvature 4 sin^2(pi / n) / h^2 - 4 of a
        // free chain in the inverted well.
        let (saddle, reaction) = curved();
        let bath = bounded_stationary_bath_reference(saddle.view(), reaction.view()).unwrap();
        for links in [8, 16, 32] {
            let step = 3.2 / links as f64;
            let link = HarmonicReference::new(bath.view(), step)
                .unwrap()
                .quadratic(saddle.view(), saddle.view())
                .unwrap();
            let segments = vec![link; links];
            let ring = CyclicChain::new(&segments, None, None).unwrap();
            let angle = 2.0 * std::f64::consts::PI / links as f64;
            let mut mode = Array2::<f64>::zeros((3 * links, 1));
            for j in 0..links {
                mode[(3 * j, 0)] = (angle * j as f64).cos();
            }
            let curvature = (2.0 * (0.5 * angle).sin() / step).powi(2) - 4.0;
            let residual = ring.apply(mode.view()).unwrap() - &(&mode * (step * curvature));
            assert!(residual.iter().all(|v| v.abs() < 1e-13 / step), "{links}");
        }
    }

    #[test]
    fn unsuitable_saddles_are_refused() {
        let (saddle, reaction) = curved();
        let pair = array![[1.0, 2.0], [1.5, 3.0], [0.0, 0.0]];
        type Bath =
            fn(ArrayView2<'_, f64>, ArrayView2<'_, f64>) -> Result<Array2<f64>, SaddleError>;
        for bath in [
            stationary_bath_reference as Bath,
            bounded_stationary_bath_reference as Bath,
        ] {
            assert!(bath(saddle.view(), pair.view()).is_err());
            assert!(bath(saddle.view(), Array2::zeros((3, 1)).view()).is_err());
            assert!(bath(saddle.view(), Array2::zeros((3, 0)).view()).is_err());
            assert!(bath(saddle.view(), Array2::eye(2).view()).is_err());
            assert!(bath(saddle.view(), array![[1.0], [f64::NAN], [0.0]].view()).is_err());
            assert!(bath(array![[1.0, 2.0], [0.0, 1.0]].view(), Array2::eye(2).view()).is_err());
        }
        let message = |saddle: &Array2<f64>, directions: &Array2<f64>| {
            stationary_bath_reference(saddle.view(), directions.view())
                .unwrap_err()
                .to_string()
        };
        assert!(message(&Array2::eye(3), &reaction).contains("along the reaction"));
        let two = Array2::from_diag(&array![-4.0, 1.0, -0.5]);
        assert!(message(&two, &reaction).contains("outside the reaction"));
    }
}
