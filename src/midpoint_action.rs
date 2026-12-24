//! Classical action of one frozen quadratic potential.
//!
//! The potential on a mass-weighted segment is the value, gradient and
//! Hessian at its midpoint, held fixed for a duration `h`. The action is the
//! integral of `velocity^2 / 2 + V` along the classical path that joins the
//! two ends. For a positive curvature `lambda = omega^2` and a vanishing
//! gradient that path is the imaginary-time harmonic oscillator, whose
//! action is the exponent of Moriconi, arXiv:physics/0402069 (2004),
//! doi:10.48550/arXiv.physics/0402069, equation (8), with unit mass. A
//! constant gradient shifts the oscillator, and a negative curvature is the
//! same formula with `omega` continued to `i omega`, up to the first
//! Dirichlet caustic `omega h = pi`.
//!
//! `duration` is an imaginary time, `potential` an energy, `gradient` an
//! energy per mass-weighted length, `displacement` a mass-weighted length
//! and `hessian` a squared inverse time. The result is an action, energy
//! times imaginary time.

use ndarray::{ArrayView1, ArrayView2};

use crate::error::SaddleError;

/// Action of the frozen quadratic between ends separated by `displacement`.
pub fn midpoint_taylor_action(
    hessian: ArrayView2<'_, f64>,
    gradient: ArrayView1<'_, f64>,
    displacement: ArrayView1<'_, f64>,
    potential: f64,
    duration: f64,
) -> Result<f64, SaddleError> {
    let _ = (hessian, gradient, displacement, potential, duration);
    Err(SaddleError::Invalid(
        "the midpoint action is not computed".into(),
    ))
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::midpoint_taylor_action;

    /// Simpson integral of the classical Lagrangian on the exact path.
    fn quadrature(
        lambda: f64,
        gradient: f64,
        displacement: f64,
        potential: f64,
        duration: f64,
    ) -> f64 {
        let intervals = 65536;
        let mut sum = 0.0_f64;
        for i in 0..=intervals {
            let t = duration * (i as f64) / (intervals as f64) - duration / 2.0;
            let (position, velocity) = if lambda == 0.0 {
                (
                    displacement * t / duration
                        + gradient * (t * t - duration * duration / 4.0) / 2.0,
                    displacement / duration + gradient * t,
                )
            } else if lambda > 0.0 {
                let omega = lambda.sqrt();
                let position = displacement * (omega * t).sinh()
                    / (2.0 * (omega * duration / 2.0).sinh())
                    + gradient / lambda
                        * ((omega * t).cosh() / (omega * duration / 2.0).cosh() - 1.0);
                let velocity = displacement * omega * (omega * t).cosh()
                    / (2.0 * (omega * duration / 2.0).sinh())
                    + gradient / omega * (omega * t).sinh() / (omega * duration / 2.0).cosh();
                (position, velocity)
            } else {
                let omega = (-lambda).sqrt();
                let position = displacement * (omega * t).sin()
                    / (2.0 * (omega * duration / 2.0).sin())
                    + gradient / lambda
                        * ((omega * t).cos() / (omega * duration / 2.0).cos() - 1.0);
                let velocity = displacement * omega * (omega * t).cos()
                    / (2.0 * (omega * duration / 2.0).sin())
                    + gradient / omega * (omega * t).sin() / (omega * duration / 2.0).cos();
                (position, velocity)
            };
            let lagrangian = velocity * velocity / 2.0
                + potential
                + gradient * position
                + lambda * position * position / 2.0;
            let weight = if i == 0 || i == intervals {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += weight * lagrangian;
        }
        sum * duration / (3.0 * intervals as f64)
    }

    #[test]
    fn the_action_matches_the_classical_path() {
        // A free segment, a stiff stable mode, and a negative mode whose
        // duration sits just short of the first Dirichlet caustic.
        let cases = [
            (0.0, 0.7),
            (25.0, 0.1),
            (-1.0, std::f64::consts::PI - 1.0e-6),
        ];
        for (lambda, duration) in cases {
            let actual = midpoint_taylor_action(
                array![[lambda]].view(),
                array![0.31].view(),
                array![-0.8].view(),
                0.23,
                duration,
            )
            .unwrap();
            let expected = quadrature(lambda, 0.31, -0.8, 0.23, duration);
            eprintln!("midpoint lambda={lambda} h={duration} closed={actual} path={expected}");
            assert!(
                (actual - expected).abs() <= 2e-10,
                "lambda {lambda} duration {duration}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn an_orthogonal_change_of_frame_leaves_the_action() {
        let hessian = array![[0.7, 0.0], [0.0, -0.4]];
        let rotation = array![[0.8, -0.6], [0.6, 0.8]];
        let gradient = array![0.31, -0.22];
        let displacement = array![-0.8, 0.4];
        let plain = midpoint_taylor_action(
            hessian.view(),
            gradient.view(),
            displacement.view(),
            0.23,
            0.7,
        )
        .unwrap();
        let turned_hessian = rotation.dot(&hessian).dot(&rotation.t());
        let turned_gradient = rotation.dot(&gradient);
        let turned_displacement = rotation.dot(&displacement);
        let turned = midpoint_taylor_action(
            turned_hessian.view(),
            turned_gradient.view(),
            turned_displacement.view(),
            0.23,
            0.7,
        )
        .unwrap();
        eprintln!("midpoint frame plain={plain} turned={turned}");
        assert!((plain - turned).abs() <= 2e-13);
    }
}
