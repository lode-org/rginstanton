use crate::SaddleError;
use rgmin::Method;
pub(crate) use rgsaddle::BandSurface;

pub(crate) fn check_force_driven(method: &Method) -> Result<(), SaddleError> {
    match method {
        Method::Fire { .. }
        | Method::Lbfgs { .. }
        | Method::Bb
        | Method::QuickMin
        | Method::Ode12r => Ok(()),
        other => Err(SaddleError::Invalid(format!(
            "{other:?} tests the oracle value, which is not the potential of a \
             projected or inverted force; use FIRE, L-BFGS, BB, quick-min, or ODE12r"
        ))),
    }
}
