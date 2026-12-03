//! A path through frames, parametrized by arc length, and motion along it.
//!
//! [`ArcPath`] is the spline through ordered frames, such as the images of a
//! converged band. [`PathGeometry`] is the point, tangent and curvature at one
//! arc length. [`FixedEnergyTrajectory`] integrates the motion along the path
//! at a fixed total energy.

use ndarray::{Array1, Array2, ArrayView1};

use crate::band::BandSurface;
use crate::error::SaddleError;
use crate::mass_metric::MassMetric;
use crate::reparam::{Spline, SplineEnds};

/// One frame of a path, with its parameter.
///
/// The frames given to [`ArcPath::new`] must share one length, be finite,
/// and have strictly increasing [`PathFrame::arc`].
#[derive(Clone, Debug)]
pub struct PathFrame {
    /// Cartesian coordinates of the frame.
    pub positions: Array1<f64>,
    /// Path parameter of the frame. [`ArcPath::from_positions`] uses the
    /// summed chord lengths from the first frame.
    pub arc: f64,
}

/// Cubic-spline path `X(s)` through ordered frames.
///
/// [`ArcPath::geometry`] returns the point, tangent and curvature of the
/// path at any `s`. The PAFI estimators of rgflux
/// (`rgflux::pafi::cartesian::pafi_profile` and `zero_temperature_barrier`)
/// take the path and the values of `s` to sample.
///
/// Every coordinate is the not-a-knot cubic spline of the frames over
/// their [`PathFrame::arc`] values: the spline interpolation of NEB images
/// of Swinburne and Marinica (2018) and the default end condition of
/// scipy's `CubicSpline`, which their reference code uses. Two frames give
/// the straight line and three the parabola through them. `X`, `X'` and
/// `X''` are continuous, so the hyperplanes turn smoothly along the path
/// and the plane through a frame is the same from either side of it.
#[derive(Clone, Debug)]
pub struct ArcPath {
    spline: Spline,
}

/// Position and the first three parameter derivatives of a path, from
/// [`ArcPath::geometry`]. `rgflux::pafi::cartesian::average_hyperplane`
/// takes one of these as the plane it samples.
#[derive(Clone, Debug)]
pub struct PathGeometry {
    /// `X(s)`.
    pub positions: Array1<f64>,
    /// `X' = dX/ds`, the hyperplane normal before any center-of-mass part
    /// is removed.
    pub tangent: Array1<f64>,
    /// `X'' = d²X/ds²`.
    pub curvature: Array1<f64>,
    /// `d³X/ds³`, the third derivative of the cubic spline, constant on
    /// each segment. At an interior knot it is the value of the segment
    /// the spline selects there.
    pub jerk: Array1<f64>,
    /// `s`.
    pub arc: f64,
}

impl ArcPath {
    /// Build the path from ordered frames and their parameters.
    ///
    /// The parameter is the caller's: chord lengths, as
    /// [`ArcPath::from_positions`] takes, or any strictly increasing scale
    /// such as the normalized distance from the first frame. `dF/ds` and the
    /// arcs passed to the rgflux PAFI profile are in that parameter.
    ///
    /// Returns [`SaddleError::Invalid`] for fewer than two frames, for a
    /// parameter that does not strictly increase or is not finite, for
    /// neighboring frames that are equal, or for a singular spline system;
    /// and [`SaddleError::Shape`] for empty frames, frames of unequal length,
    /// or a coordinate that is not finite.
    pub fn new(frames: Vec<PathFrame>) -> Result<Self, SaddleError> {
        if frames.len() < 2 {
            return Err(SaddleError::Invalid(
                "a PAFI path needs at least two frames".into(),
            ));
        }
        let n = frames[0].positions.len();
        if n == 0 {
            return Err(SaddleError::Shape("PAFI path frame is empty".into()));
        }
        for (i, frame) in frames.iter().enumerate() {
            if frame.positions.len() != n || !frame.positions.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::Shape(
                    "PAFI path frames must share one finite length".into(),
                ));
            }
            if !frame.arc.is_finite() || (i > 0 && frame.arc <= frames[i - 1].arc) {
                return Err(SaddleError::Invalid(
                    "PAFI arc length must strictly increase".into(),
                ));
            }
            if i > 0 && frame.positions == frames[i - 1].positions {
                return Err(SaddleError::Invalid(
                    "neighboring PAFI frames must differ".into(),
                ));
            }
        }
        let arcs: Vec<f64> = frames.iter().map(|frame| frame.arc).collect();
        let mut values = Array2::zeros((frames.len(), n));
        for (mut row, frame) in values.outer_iter_mut().zip(&frames) {
            row.assign(&frame.positions);
        }
        let spline = Spline::fit(&arcs, &values)
            .ok_or_else(|| SaddleError::Invalid("the PAFI spline system is singular".into()))?;
        Ok(Self { spline })
    }

    /// The same curve traversed from the last frame, with the parameter
    /// `first + last - s`. Integrating it gives the reversal test of a
    /// profile: its forward barrier starts from the other end.
    pub fn reversed(&self) -> Result<Self, SaddleError> {
        let (first, last) = self.bounds();
        let values = self.spline.values();
        Self::new(
            self.spline
                .knots()
                .iter()
                .zip(values.outer_iter())
                .rev()
                .map(|(arc, positions)| PathFrame {
                    positions: positions.to_owned(),
                    arc: first + last - arc,
                })
                .collect(),
        )
    }

    /// Build the path from frames in order, reactant first, such as the
    /// images of a nudged elastic band.
    ///
    /// The parameter of each frame is the summed length of the straight
    /// chords from the first, `|x₁ - x₀|` and so on in the whole coordinate
    /// vector, so `s` has the length unit of the positions and `dF/ds` is an
    /// energy per length. The curve through the frames is the spline of
    /// [`ArcPath`], not the chords. Neighboring frames must be finite and
    /// distinct; otherwise this returns [`SaddleError::Invalid`], and
    /// [`SaddleError::Shape`] for frames of unequal length.
    pub fn from_positions(positions: &[Array1<f64>]) -> Result<Self, SaddleError> {
        if positions.len() < 2 {
            return Err(SaddleError::Invalid(
                "a PAFI path needs at least two frames".into(),
            ));
        }
        let mut arc = 0.0;
        let mut frames = Vec::with_capacity(positions.len());
        frames.push(PathFrame {
            positions: positions[0].clone(),
            arc,
        });
        for pair in positions.windows(2) {
            let step = pair[1]
                .iter()
                .zip(pair[0].iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            if !(step.is_finite() && step > 0.0) {
                return Err(SaddleError::Invalid(
                    "PAFI frames must be finite and distinct".into(),
                ));
            }
            arc += step;
            frames.push(PathFrame {
                positions: pair[1].clone(),
                arc,
            });
        }
        Self::new(frames)
    }

    /// Parameter of the first frame and of the last. [`ArcPath::geometry`]
    /// accepts this range.
    pub fn bounds(&self) -> (f64, f64) {
        let knots = self.spline.knots();
        (knots[0], knots[knots.len() - 1])
    }

    /// Parameter of every frame, in order. Passed to the rgflux PAFI
    /// profile it samples one hyperplane through each frame.
    pub fn arcs(&self) -> Vec<f64> {
        self.spline.knots().to_vec()
    }

    /// Spline geometry at `arc`, which must lie in [`ArcPath::bounds`]; a
    /// parameter outside it is [`SaddleError::Invalid`], and a `NaN` or
    /// infinite `arc` is [`SaddleError::NonFinite`].
    pub fn geometry(&self, arc: f64) -> Result<PathGeometry, SaddleError> {
        if !arc.is_finite() {
            return Err(SaddleError::NonFinite("PAFI arc"));
        }
        let (first, last) = self.bounds();
        if arc < first || arc > last {
            return Err(SaddleError::Invalid(format!(
                "PAFI coordinate {arc} is outside [{first}, {last}]"
            )));
        }
        let [positions, tangent, curvature, jerk] = self.spline.derivatives(arc);
        Ok(PathGeometry {
            positions,
            tangent,
            curvature,
            jerk,
            arc,
        })
    }
}

impl PathGeometry {
    /// Position, tangent, and curvature of `spline` at `arc`.
    ///
    /// The polyline geometry of [`ArcPath`] stays a chord. This reads the
    /// cubic [`Spline`] instead, which is the path a fixed-energy
    /// trajectory integrates.
    ///
    /// # Errors
    ///
    /// The errors of [`Spline::sample`].
    pub fn on_spline(spline: &Spline, arc: f64) -> Result<Self, SaddleError> {
        let sample = spline.sample(arc)?;
        // The third derivative is the one-sided value from `derivatives`,
        // the same segment `ArcPath::geometry` reads.
        let jerk = spline.derivatives(arc)[3].clone();
        Ok(Self {
            positions: sample.value,
            tangent: sample.first,
            curvature: sample.second,
            jerk,
            arc,
        })
    }
}

/// One sample of inverted-potential motion on a normalized path.
#[derive(Clone, Copy, Debug)]
pub struct TrajectoryPoint {
    /// Time from the left turning point.
    pub time: f64,
    /// Normalized arc coordinate.
    pub arc: f64,
    /// `d(arc)/dt`.
    pub velocity: f64,
}

/// Mass-weighted coordinates and normalized arc-length knots of a path.
///
/// Every check that needs only the positions and masses lives here, so a
/// caller can run them before any surface call.
fn mass_weighted_path(
    positions: &Array2<f64>,
    masses: ArrayView1<f64>,
) -> Result<(Array2<f64>, Vec<f64>, MassMetric), SaddleError> {
    let images = positions.nrows();
    let width = positions.ncols();
    if images < 2 || width == 0 {
        return Err(SaddleError::Shape(
            "a fixed-energy path needs at least two nonempty images".into(),
        ));
    }
    if masses.len() != width {
        return Err(SaddleError::Shape(
            "fixed-energy path masses must have one entry per coordinate".into(),
        ));
    }
    if !positions.iter().all(|value| value.is_finite()) {
        return Err(SaddleError::NonFinite("fixed-energy path positions"));
    }
    if !masses.iter().all(|mass| mass.is_finite()) {
        return Err(SaddleError::NonFinite("fixed-energy path masses"));
    }
    if !masses.iter().all(|mass| *mass > 0.0) {
        return Err(SaddleError::Invalid(
            "fixed-energy path masses must be positive".into(),
        ));
    }
    let metric = MassMetric::coordinates(masses, width)?;
    let coordinate = metric.weight_point_rows(positions.view())?;
    if !coordinate.iter().all(|value| value.is_finite()) {
        return Err(SaddleError::NonFinite("fixed-energy path positions"));
    }
    let mut knots = vec![0.0; images];
    for image in 1..images {
        let mut length2 = 0.0;
        for coordinate_index in 0..width {
            let step =
                coordinate[(image, coordinate_index)] - coordinate[(image - 1, coordinate_index)];
            length2 += step * step;
        }
        knots[image] = knots[image - 1] + length2.sqrt();
    }
    let total = knots[images - 1];
    if !total.is_finite() {
        return Err(SaddleError::NonFinite("fixed-energy path"));
    }
    if total <= 0.0 {
        return Err(SaddleError::Invalid(
            "fixed-energy path has zero arc length".into(),
        ));
    }
    for value in &mut knots {
        *value /= total;
    }
    Ok((coordinate, knots, metric))
}

/// Mass-weighted path and the parallel force along it.
///
/// Knots are the normalized polyline arc length of the mass-weighted
/// images. Both splines use [`SplineEnds::Natural`]. [`Self::half`] integrates
/// the constrained dynamics of `-V` in that normalized coordinate.
///
/// On a fixed-energy tunnelling path from [`crate::LineNebSession`]
/// this is the dynamics along the path that Ásgeirsson, Arnaldsson, and
/// Jónsson, J. Chem. Phys. 148, 102334 (2018), doi:10.1063/1.5007180,
/// use to find the temperature at which the path is an instanton.
#[derive(Clone, Debug)]
pub struct FixedEnergyTrajectory {
    coordinate: Spline,
    parallel_force: Spline,
}

impl FixedEnergyTrajectory {
    /// Spline images whose Cartesian gradients are already known.
    ///
    /// `positions` and `gradients` have one image per row.
    /// `masses` has one positive entry per coordinate.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when the arrays disagree or there are fewer
    /// than two images. [`SaddleError::NonFinite`] when a position,
    /// gradient, mass, mass-weighted coordinate, or parallel force is not
    /// finite. [`SaddleError::Invalid`] when a mass is not positive, when
    /// the mass-weighted path has no arc length, or when a tangent has no
    /// length, and the errors of [`Spline::new`].
    pub fn from_gradients(
        positions: &Array2<f64>,
        gradients: &Array2<f64>,
        masses: ArrayView1<f64>,
    ) -> Result<Self, SaddleError> {
        let (coordinate, knots, metric) = mass_weighted_path(positions, masses)?;
        let images = positions.nrows();
        let width = positions.ncols();
        if gradients.nrows() != images || gradients.ncols() != width {
            return Err(SaddleError::Shape(
                "fixed-energy path gradients and masses must match the images".into(),
            ));
        }
        if !gradients.iter().all(|value| value.is_finite()) {
            return Err(SaddleError::NonFinite("fixed-energy path gradients"));
        }
        let coordinate_spline = Spline::new(&knots, &coordinate, SplineEnds::Natural)?;
        let mut parallel = Array2::zeros((images, 1));
        for image in 0..images {
            let geometry = PathGeometry::on_spline(&coordinate_spline, knots[image])?;
            let mut tangent_norm2 = 0.0;
            let mut force = 0.0;
            for coordinate_index in 0..width {
                let direction = geometry.tangent[coordinate_index];
                tangent_norm2 += direction * direction;
                force += -gradients[(image, coordinate_index)] * direction
                    / metric.sqrt_at(coordinate_index);
            }
            if !tangent_norm2.is_finite() || !force.is_finite() {
                return Err(SaddleError::NonFinite("fixed-energy path parallel force"));
            }
            let speed = tangent_norm2.sqrt();
            if speed <= 0.0 {
                return Err(SaddleError::Invalid(
                    "fixed-energy path has a singular tangent".into(),
                ));
            }
            let parallel_force = force / speed;
            if !parallel_force.is_finite() {
                return Err(SaddleError::NonFinite("fixed-energy path parallel force"));
            }
            parallel[(image, 0)] = parallel_force;
        }
        Ok(Self {
            coordinate: coordinate_spline,
            parallel_force: Spline::new(&knots, &parallel, SplineEnds::Natural)?,
        })
    }

    /// Evaluate each image once, in order, and spline the path.
    ///
    /// The positions and masses are checked before the first surface
    /// call, so a surface is never evaluated on input that
    /// [`Self::from_gradients`] would refuse for its positions or masses.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `masses` does not have one entry per
    /// coordinate or there are fewer than two nonempty images.
    /// [`SaddleError::NonFinite`] when a position, a mass, or a
    /// mass-weighted coordinate is not finite. [`SaddleError::Invalid`]
    /// when a mass is not positive or the mass-weighted path has no arc
    /// length. All of these are returned before the surface is called.
    /// Then the errors of [`BandSurface::eval`] and
    /// [`Self::from_gradients`].
    pub fn from_images<S: BandSurface>(
        surface: &S,
        positions: &Array2<f64>,
        masses: ArrayView1<f64>,
    ) -> Result<Self, SaddleError> {
        mass_weighted_path(positions, masses)?;
        let images = positions.nrows();
        let width = positions.ncols();
        let mut gradients = Array2::zeros((images, width));
        for image in 0..images {
            let mut one = Array2::zeros((1, width));
            one.row_mut(0).assign(&positions.row(image));
            let mut energies = Array1::zeros(1);
            let mut gradient = Array2::zeros((1, width));
            surface.eval(one.view(), &mut energies, &mut gradient)?;
            gradients.row_mut(image).assign(&gradient.row(0));
        }
        Self::from_gradients(positions, &gradients, masses)
    }

    /// Mass-weighted coordinate spline. Knots lie in `[0, 1]`.
    pub fn coordinate(&self) -> &Spline {
        &self.coordinate
    }

    /// Parallel-force spline, one value per knot.
    pub fn parallel_force(&self) -> &Spline {
        &self.parallel_force
    }

    /// Acceleration of the normalized arc on the inverted potential.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when the coordinate tangent has no
    /// length, and the errors of [`Spline::sample`].
    pub fn acceleration(&self, arc: f64, velocity: f64) -> Result<f64, SaddleError> {
        let geometry = PathGeometry::on_spline(&self.coordinate, arc)?;
        let force = self.parallel_force.sample(arc)?.value[0];
        let metric = geometry.tangent.dot(&geometry.tangent);
        if !(metric.is_finite() && metric > 0.0) {
            return Err(SaddleError::Invalid(
                "path spline has a singular metric".into(),
            ));
        }
        let bend = geometry.tangent.dot(&geometry.curvature);
        Ok((-force * metric.sqrt() - bend * velocity * velocity) / metric)
    }

    /// Integrate from the left endpoint until the path ends or the
    /// velocity turns back. `time_step` is the fixed step of that
    /// integration. `max_steps` is how many of those steps may be taken.
    ///
    /// A proposal that reaches or passes the end knot is an integration
    /// event: the corrector acceleration is sampled at that knot, and the
    /// stored arc is the knot. No state past the knot is formed.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when `time_step` is not positive and
    /// finite, when a step stops advancing, and, with a message that
    /// starts `work budget exhausted`, when `max_steps` is used up. The
    /// errors of [`Self::acceleration`].
    pub fn half(
        &self,
        time_step: f64,
        max_steps: usize,
    ) -> Result<Vec<TrajectoryPoint>, SaddleError> {
        if !(time_step.is_finite() && time_step > 0.0) {
            return Err(SaddleError::Invalid(
                "fixed-energy trajectory step must be positive and finite".into(),
            ));
        }
        let mut trajectory = vec![TrajectoryPoint {
            time: 0.0,
            arc: 0.0,
            velocity: 0.0,
        }];
        let mut steps = 0usize;
        loop {
            if steps == max_steps {
                return Err(SaddleError::Invalid(
                    "work budget exhausted: fixed-energy trajectory used its step budget".into(),
                ));
            }
            steps += 1;
            let current = *trajectory.last().ok_or_else(|| {
                SaddleError::Solver("fixed-energy trajectory lost its initial point".into())
            })?;
            let a0 = self.acceleration(current.arc, current.velocity)?;
            let proposed_arc =
                current.arc + time_step * current.velocity + 0.5 * time_step.powi(2) * a0;
            let predicted_velocity = current.velocity + time_step * a0;
            if !(proposed_arc.is_finite() && predicted_velocity.is_finite()) {
                return Err(SaddleError::Invalid(format!(
                    "inverted-potential trajectory stopped at s={:.17e}, v={:.17e}, a={:.17e}",
                    current.arc, current.velocity, a0
                )));
            }
            if proposed_arc >= 1.0 {
                let a1 = self.acceleration(1.0, predicted_velocity)?;
                let proposed_velocity = current.velocity + 0.5 * time_step * (a0 + a1);
                let ds = proposed_arc - current.arc;
                if !(ds.is_finite() && ds > 0.0 && proposed_velocity.is_finite()) {
                    return Err(SaddleError::Invalid(format!(
                        "inverted-potential trajectory stopped at s={:.17e}, v={:.17e}, a={:.17e}",
                        current.arc, current.velocity, a0
                    )));
                }
                let fraction = (1.0 - current.arc) / ds;
                trajectory.push(TrajectoryPoint {
                    time: current.time + fraction * time_step,
                    arc: 1.0,
                    velocity: current.velocity + fraction * (proposed_velocity - current.velocity),
                });
                return Ok(trajectory);
            }
            let a1 = self.acceleration(proposed_arc, predicted_velocity)?;
            let proposed_velocity = current.velocity + 0.5 * time_step * (a0 + a1);
            let next_time = current.time + time_step;
            if current.velocity > 0.0 && proposed_velocity <= 0.0 {
                let fraction = current.velocity / (current.velocity - proposed_velocity);
                trajectory.push(TrajectoryPoint {
                    time: current.time + fraction * time_step,
                    arc: current.arc + fraction * (proposed_arc - current.arc),
                    velocity: 0.0,
                });
                return Ok(trajectory);
            }
            if !(proposed_arc > current.arc
                && proposed_velocity.is_finite()
                && next_time.is_finite())
            {
                return Err(SaddleError::Invalid(format!(
                    "inverted-potential trajectory stopped at s={:.17e}, v={:.17e}, a={:.17e}",
                    current.arc, current.velocity, a0
                )));
            }
            trajectory.push(TrajectoryPoint {
                time: next_time,
                arc: proposed_arc,
                velocity: proposed_velocity,
            });
        }
    }

    /// Round trip: twice the time [`Self::half`] takes to cross or turn.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::half`].
    pub fn period(&self, time_step: f64, max_steps: usize) -> Result<f64, SaddleError> {
        let trajectory = self.half(time_step, max_steps)?;
        let last = trajectory.last().ok_or_else(|| {
            SaddleError::Shape("fixed-energy trajectory produced no points".into())
        })?;
        Ok(2.0 * last.time)
    }
}

/// Cubic Hermite arc at `time` on a half-trajectory.
///
/// An exact node time returns that node's arc. Between nodes the
/// interpolant uses both endpoint velocities.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `trajectory` has fewer than two points.
pub fn arc_at_time(trajectory: &[TrajectoryPoint], time: f64) -> Result<f64, SaddleError> {
    if trajectory.len() < 2 {
        return Err(SaddleError::Shape(
            "arc interpolation needs two trajectory points".into(),
        ));
    }
    let index = match trajectory.binary_search_by(|point| point.time.total_cmp(&time)) {
        Ok(index) => return Ok(trajectory[index].arc),
        Err(index) => index.saturating_sub(1).min(trajectory.len() - 2),
    };
    let left = trajectory[index];
    let right = trajectory[index + 1];
    let h = right.time - left.time;
    let u = (time - left.time) / h;
    let h00 = 2.0 * u.powi(3) - 3.0 * u.powi(2) + 1.0;
    let h10 = u.powi(3) - 2.0 * u.powi(2) + u;
    let h01 = -2.0 * u.powi(3) + 3.0 * u.powi(2);
    let h11 = u.powi(3) - u.powi(2);
    Ok(h00 * left.arc + h10 * h * left.velocity + h01 * right.arc + h11 * h * right.velocity)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_straight_inverted_path_has_constant_acceleration() {
        let positions = array![[0.0], [1.0], [2.0]];
        let gradients = array![[2.0], [2.0], [2.0]];
        let path =
            FixedEnergyTrajectory::from_gradients(&positions, &gradients, array![1.0].view())
                .unwrap();
        let geometry = PathGeometry::on_spline(path.coordinate(), 0.5).unwrap();
        assert!((geometry.tangent[0] - 2.0).abs() < 1e-12);
        assert!(geometry.curvature[0].abs() < 1e-12);
        let acceleration = path.acceleration(0.25, 0.0).unwrap();
        assert!((acceleration - 1.0).abs() < 1e-12);
        let half = path.half(0.1, 10_000).unwrap();
        assert!((half.last().unwrap().arc - 1.0).abs() < 1e-12);
        assert!(matches!(
            path.half(0.1, 1),
            Err(SaddleError::Invalid(message)) if message.starts_with("work budget exhausted")
        ));
        let period = path.period(0.1, 10_000).unwrap();
        assert!((period - 2.0 * half.last().unwrap().time).abs() < 1e-15);
        let mid = arc_at_time(&half, 0.0).unwrap();
        assert_eq!(mid, 0.0);
    }

    #[test]
    fn from_gradients_rejects_non_finite_and_non_positive_input() {
        let positions = array![[0.0], [1.0]];
        let gradients = array![[1.0], [1.0]];
        let build = |positions: &Array2<f64>, gradients: &Array2<f64>, mass: f64| {
            FixedEnergyTrajectory::from_gradients(positions, gradients, array![mass].view())
        };

        let mut nan_positions = positions.clone();
        nan_positions[(0, 0)] = f64::NAN;
        assert!(matches!(
            build(&nan_positions, &gradients, 1.0),
            Err(SaddleError::NonFinite(_))
        ));

        let mut infinite_positions = positions.clone();
        infinite_positions[(1, 0)] = f64::INFINITY;
        assert!(matches!(
            build(&infinite_positions, &gradients, 1.0),
            Err(SaddleError::NonFinite(_))
        ));

        let mut nan_gradients = gradients.clone();
        nan_gradients[(0, 0)] = f64::NAN;
        assert!(matches!(
            build(&positions, &nan_gradients, 1.0),
            Err(SaddleError::NonFinite(_))
        ));

        let mut infinite_gradients = gradients.clone();
        infinite_gradients[(1, 0)] = f64::NEG_INFINITY;
        assert!(matches!(
            build(&positions, &infinite_gradients, 1.0),
            Err(SaddleError::NonFinite(_))
        ));

        assert!(matches!(
            build(&positions, &gradients, f64::NAN),
            Err(SaddleError::NonFinite(_))
        ));
        assert!(matches!(
            build(&positions, &gradients, f64::INFINITY),
            Err(SaddleError::NonFinite(_))
        ));
        assert!(matches!(
            build(&positions, &gradients, 0.0),
            Err(SaddleError::Invalid(_))
        ));
        assert!(matches!(
            build(&positions, &gradients, -1.0),
            Err(SaddleError::Invalid(_))
        ));
    }

    struct CountingSurface {
        calls: std::sync::atomic::AtomicUsize,
    }

    impl CountingSurface {
        fn new() -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl BandSurface for CountingSurface {
        fn eval(
            &self,
            positions: ndarray::ArrayView2<'_, f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            for (image, row) in positions.outer_iter().enumerate() {
                energies[image] = 0.5 * row.dot(&row);
                gradients.row_mut(image).assign(&row);
            }
            Ok(())
        }
    }

    #[test]
    fn from_images_evaluates_each_image_once_on_good_input() {
        let surface = CountingSurface::new();
        let positions = array![[0.0], [1.0], [2.0]];
        let path =
            FixedEnergyTrajectory::from_images(&surface, &positions, array![1.0].view()).unwrap();
        assert_eq!(surface.calls(), 3);
        let by_gradient =
            FixedEnergyTrajectory::from_gradients(&positions, &positions, array![1.0].view())
                .unwrap();
        assert_eq!(
            path.parallel_force().sample(0.5).unwrap().value,
            by_gradient.parallel_force().sample(0.5).unwrap().value
        );
    }

    #[test]
    fn unequal_mass_path_matches_direct_square_root_products() {
        let positions = array![[0.2, -0.5, 0.1], [0.7, 0.3, -0.4], [1.1, -0.2, 0.8]];
        let gradients = array![[0.3, -1.5, 0.25], [-0.4, 0.8, 0.1], [1.2, -0.3, -0.6]];
        let masses = array![1.0, 4.0, 9.0];
        let path =
            FixedEnergyTrajectory::from_gradients(&positions, &gradients, masses.view()).unwrap();
        let sqrt_mass = masses.mapv(f64::sqrt);
        let width = positions.ncols();
        for (image, knot) in path.coordinate().knots().iter().copied().enumerate() {
            let sample = path.coordinate().sample(knot).unwrap();
            for coordinate in 0..width {
                let expected = positions[(image, coordinate)] * sqrt_mass[coordinate];
                assert_eq!(
                    sample.value[coordinate].to_bits(),
                    expected.to_bits(),
                    "coordinate {coordinate} of image {image}"
                );
            }
            let geometry = PathGeometry::on_spline(path.coordinate(), knot).unwrap();
            let mut tangent_norm2 = 0.0;
            let mut force = 0.0;
            for coordinate in 0..width {
                let direction = geometry.tangent[coordinate];
                tangent_norm2 += direction * direction;
                force += -gradients[(image, coordinate)] * direction / sqrt_mass[coordinate];
            }
            let expected = force / tangent_norm2.sqrt();
            assert_eq!(
                path.parallel_force().sample(knot).unwrap().value[0].to_bits(),
                expected.to_bits(),
                "parallel force of image {image}"
            );
        }

        let unit = array![1.0, 1.0, 1.0];
        let unit_path =
            FixedEnergyTrajectory::from_gradients(&positions, &gradients, unit.view()).unwrap();
        for (image, knot) in unit_path.coordinate().knots().iter().copied().enumerate() {
            let sample = unit_path.coordinate().sample(knot).unwrap();
            for coordinate in 0..width {
                assert_eq!(
                    sample.value[coordinate].to_bits(),
                    positions[(image, coordinate)].to_bits()
                );
            }
        }
    }

    #[test]
    fn from_images_checks_positions_and_masses_before_the_surface() {
        let surface = CountingSurface::new();
        let good = array![[0.0, 0.0], [1.0, 0.0], [2.0, 0.5]];
        let masses = array![1.0, 2.0];
        let build = |positions: &Array2<f64>, masses: &Array1<f64>| {
            FixedEnergyTrajectory::from_images(&surface, positions, masses.view())
        };

        assert!(matches!(
            build(&array![[0.0, 0.0]], &masses),
            Err(SaddleError::Shape(_))
        ));
        assert!(matches!(
            build(&Array2::zeros((3, 0)), &Array1::zeros(0)),
            Err(SaddleError::Shape(_))
        ));
        assert!(matches!(
            build(&good, &array![1.0]),
            Err(SaddleError::Shape(_))
        ));
        assert!(matches!(
            build(&good, &array![1.0, 2.0, 3.0]),
            Err(SaddleError::Shape(_))
        ));

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut positions = good.clone();
            positions[(1, 1)] = bad;
            assert!(matches!(
                build(&positions, &masses),
                Err(SaddleError::NonFinite(_))
            ));
            assert!(matches!(
                build(&good, &array![1.0, bad]),
                Err(SaddleError::NonFinite(_))
            ));
        }

        for mass in [0.0, -1.0] {
            assert!(matches!(
                build(&good, &array![1.0, mass]),
                Err(SaddleError::Invalid(message)) if message.contains("positive")
            ));
        }

        let overflow = array![[0.0, 0.0], [f64::MAX, 0.0], [0.0, 0.0]];
        assert!(matches!(
            build(&overflow, &array![f64::MAX, 1.0]),
            Err(SaddleError::NonFinite(_))
        ));

        let coincident = array![[1.0, 1.0], [1.0, 1.0]];
        assert!(matches!(
            build(&coincident, &masses),
            Err(SaddleError::Invalid(message)) if message.contains("zero arc length")
        ));

        assert_eq!(surface.calls(), 0);
    }
}
