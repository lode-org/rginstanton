//! A one-dimensional Eckart barrier in reduced units.
use ndarray::{Array1,Array2,ArrayView1};
use rginstanton::{LinebConfig, LinebSession, LinebStatus, Masses, PointSurface, SaddleError};
struct Eckart;

impl PointSurface for Eckart {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let s = 1.0 / x[0].cosh();
        Ok((s * s, Array1::from_elem(1, -2.0 * s * s * x[0].tanh())))
    }
}


fn main() -> Result<(), SaddleError> {
    let turning = (1.0 / 0.25_f64).sqrt().acosh();
    let images = Array2::from_shape_fn((9, 1), |(i, _)| {
        let end = 0.5 * turning;
        -end + 2.0 * end * i as f64 / 8.0
    });
    let (_, config) = eckart_force_tolerance();
    let mut session = LinebSession::new(
        config,
        Masses::coordinates(Array1::ones(1).view())?,
        images,
        0.25,
    )
    ?;
    let report = session.run(&Eckart, 500)?;
    assert_eq!(report.status, LinebStatus::Converged);
    let path = session.path(&Eckart)?;
    println!("Action {}, temperature {}, solver calls {:?}",path.action,path.temperature,path.calls);
    Ok(())
}
