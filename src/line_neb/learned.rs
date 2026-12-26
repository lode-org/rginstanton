//! A fixed-energy band that moves on a model of its surface.

use std::sync::{Mutex, MutexGuard, PoisonError};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use super::interior::linear_rise;
use super::rule::norm;
use super::{
    EndpointBelowEnergy, InteriorRestoration, LineNebConfig, LineNebEvaluation, LineNebRule,
    LineNebSession, LineNebStatus, MeasuredBand, require_positive, segments, space_evenly, uneven,
};
use crate::checked;
use crate::learned_surface::{
    LearnedSurface, MODEL_TOLERANCE, PointRows, SurfaceVariance, same_point,
};
use crate::mass_metric::{MassMetric, MetricCovector};
use crate::orbit_check::refuse_wrong_band_forces;
use crate::{BandSurface, SaddleError};

/// Which images of a proposed band are measured.
///
/// Both ways are those of Koistinen, Dagbjartsdóttir, Ásgeirsson, Vehtari,
/// and Jónsson, J. Chem. Phys. 147, 152720 (2017), doi:10.1063/1.4986787,
/// for minimum-energy paths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum BandMeasurement {
    /// All of them. The search goes on from the band if it is better than the
    /// last one; if not, a shorter move is proposed with what was learned.
    #[default]
    AllImages,
    /// The given number of images, those with the least certain forces. The
    /// search goes on from the proposal. A band at rest is held where it is
    /// until all its images are measured, one round after the other, or at
    /// once when the model is certain to two standard deviations. A band that
    /// then turns out no better than the last one is given up.
    ///
    /// It needs a model with [`LearnedSurface::variances`], and pays when the
    /// number of evaluations counts rather than the wait for a batch.
    LeastKnown(usize),
}

/// Controls of [`optimize_learned_line_neb`].
///
/// Start from [`Self::default`] and chain the `with_*` setters. Lengths are
/// those of the mass-scaled chart.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LearnedBandOptions {
    /// Which images of a proposed band are measured.
    pub measurement: BandMeasurement,
    /// Rounds of a proposal and its measurement before the search gives up. A
    /// round of [`BandMeasurement::LeastKnown`] measures that many images.
    pub max_rounds: usize,
    /// Steps on the model for one proposal.
    pub max_model_steps: usize,
    /// Proposals of one round, each at most half as long as the one before. A
    /// move to a tenth of the way lowers a force by a tenth at best, so more
    /// than a few are no use.
    pub max_attempts: usize,
    /// Steps on the surface itself in a round without a better band.
    pub recovery_steps: usize,
    /// Longest move of an image in one proposal.
    pub max_displacement: f64,
    /// A proposal ends where an image is farther than this from every
    /// measured point, by [`LearnedSurface::distances`].
    pub max_distance: Option<f64>,
    /// Newton steps that bring the end images to the fixed energy on the
    /// surface, before every fit.
    pub max_endpoint_corrections: usize,
    /// Largest `|V - E|` of an end image of a converged band. The Newton steps
    /// aim at a fifth of it.
    pub endpoint_energy_tol: f64,
    /// Corrections of [`InteriorRestoration`] for a proposed band. They move an
    /// image no farther than the proposal may.
    pub max_interior_corrections: usize,
    /// Whether a band is better only if its largest force is smaller. Without
    /// this every band that leads through the barrier is.
    pub require_descent: bool,
}

impl Default for LearnedBandOptions {
    /// All images, 64 rounds of up to 4 proposals of at most 2000 steps and
    /// 0.1, 8 recovery steps, 12 endpoint corrections to 1e-6, 4 interior
    /// corrections, descent required and no limit on the distance. The lengths
    /// and the energy are values in units where `hbar = 1`.
    fn default() -> Self {
        Self {
            measurement: BandMeasurement::default(),
            max_rounds: 64,
            max_model_steps: 2000,
            max_attempts: 4,
            recovery_steps: 8,
            max_displacement: 0.1,
            max_distance: None,
            max_endpoint_corrections: 12,
            endpoint_energy_tol: 1.0e-6,
            max_interior_corrections: 4,
            require_descent: true,
        }
    }
}

with_setters!(LearnedBandOptions {
    with_measurement => measurement: val BandMeasurement,
    with_max_rounds => max_rounds: val usize,
    with_max_model_steps => max_model_steps: val usize,
    with_max_attempts => max_attempts: val usize,
    with_recovery_steps => recovery_steps: val usize,
    with_max_displacement => max_displacement: val f64,
    with_max_distance => max_distance: opt f64,
    with_max_endpoint_corrections => max_endpoint_corrections: val usize,
    with_endpoint_energy_tol => endpoint_energy_tol: val f64,
    with_max_interior_corrections => max_interior_corrections: val usize,
    with_require_descent => require_descent: val bool,
});

impl LearnedBandOptions {
    fn check(&self) -> Result<(), SaddleError> {
        require_positive("proposal displacement", self.max_displacement)?;
        require_positive("endpoint energy tolerance", self.endpoint_energy_tol)?;
        if let Some(distance) = self.max_distance {
            require_positive("distance from the measured points", distance)?;
        }
        if self.measurement == BandMeasurement::LeastKnown(0) {
            return Err(SaddleError::Invalid(
                "LI-NEB must measure at least one image of a proposal".into(),
            ));
        }
        Ok(())
    }
}

/// Work done by [`optimize_learned_line_neb`]. The initial band is not
/// counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LearnedBandCounts {
    /// Rounds completed.
    pub rounds: usize,
    /// Surface calls.
    pub surface_calls: usize,
    /// Image rows passed to the surface.
    pub surface_rows: usize,
    /// Times the model was given new measurements.
    pub fits: usize,
    /// Image rows passed to the model.
    pub model_rows: usize,
}

/// A band with its values on the surface and its forces.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LearnedBandState {
    /// The last band of which every image was measured.
    pub band: MeasuredBand,
    /// Its forces, with the constants of [`LineNebConfig::scheduled`].
    pub evaluation: LineNebEvaluation,
    pub counts: LearnedBandCounts,
}

/// Why a search on a model ended.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LearnedBandStatus {
    /// The band is stationary on the surface, its ends have the fixed energy
    /// to [`LearnedBandOptions::endpoint_energy_tol`], and it leads through
    /// the barrier.
    Converged,
    /// The band is stationary, but [`LineNebEvaluation::enters_barrier`] does
    /// not hold: it starts on the far side of a well.
    OutsideBarrier,
    /// [`LearnedBandOptions::max_rounds`] were not enough.
    RoundLimit,
    /// Neither the model nor a step on the surface leads on from the band. The
    /// text is the error of [`LineNebSession::step`].
    Stuck(String),
}

/// Outcome of [`optimize_learned_line_neb`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LearnedBand {
    pub state: LearnedBandState,
    pub status: LearnedBandStatus,
}

impl LearnedBand {
    pub fn converged(&self) -> bool {
        self.status == LearnedBandStatus::Converged
    }
}

/// Find the band of `config` with fewer evaluations of `surface` than a
/// [`LineNebSession`] needs.
///
/// Each round gives `model` all new measurements, moves the band to rest on
/// it with a [`LineNebSession`], and measures the surface on the way there, in
/// one of the ways of [`BandMeasurement`]. The end images are brought to the
/// fixed energy by Newton steps on the surface itself, so the error of the
/// model does not enter the contour. All images of the band that is returned
/// were measured, and only those values decide on convergence.
///
/// `initial` is a band above the fixed energy with its values on the surface.
/// A model that needs data to start is fitted to
/// [`MeasuredBand::samples`] first. `observe` sees every band of which all
/// images were measured.
///
/// The end images move under the search itself, so
/// [`LineNebConfig::endpoint_below_energy`] is not used.
///
/// A round takes [`LearnedBandOptions::recovery_steps`] on the surface itself
/// when the model does not know the forces of the last band to half of the
/// largest one, and when no proposal is better. A model whose noise is larger
/// than the tolerance therefore costs evaluations, but it does not keep the
/// search from its end.
///
/// # Errors
///
/// The errors of [`LineNebConfig::evaluate`] for the initial band, of both
/// surfaces and of [`LearnedSurface::learn`]. [`SaddleError::Invalid`] for
/// options that are not positive, for an end image without a gradient, for a
/// model without the variances or distances that the options need, and when a
/// converged band's forces do not match its energies (adding that the band
/// needs more images when the fitted scale is positive and only one to three
/// images sit in the upper half of its barrier).
///
/// # Examples
///
/// ```
/// use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
/// use rginstanton::{
///     BandSurface, LearnedBandOptions, LearnedSurface, LineNebConfig, MeasuredBand, PointSurface,
///     SaddleError, optimize_learned_line_neb,
/// };
///
/// /// `V = (x^2 - 1)^2 + y^2`.
/// struct DoubleWell;
/// impl PointSurface for DoubleWell {
///     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
///         let well = x[0] * x[0] - 1.0;
///         Ok((well * well + x[1] * x[1], array![4.0 * x[0] * well, 2.0 * x[1]]))
///     }
/// }
/// impl BandSurface for DoubleWell {
///     fn eval(
///         &self,
///         positions: ArrayView2<f64>,
///         energies: &mut Array1<f64>,
///         gradients: &mut Array2<f64>,
///     ) -> Result<(), SaddleError> {
///         for (i, x) in positions.rows().into_iter().enumerate() {
///             let (energy, gradient) = PointSurface::eval(self, x)?;
///             energies[i] = energy;
///             gradients.row_mut(i).assign(&gradient);
///         }
///         Ok(())
///     }
/// }
/// // The best model there is: it has nothing to learn.
/// impl LearnedSurface for DoubleWell {
///     fn learn(
///         &self,
///         _: ArrayView2<f64>,
///         _: &[(f64, Array1<f64>)],
///         _: ArrayView2<f64>,
///     ) -> Result<(), SaddleError> {
///         Ok(())
///     }
/// }
///
/// let config = LineNebConfig::default().with_energy(0.25).with_force_tol(1e-4);
/// let bowed = Array2::from_shape_fn((9, 2), |(j, c)| {
///     let s = j as f64 / 4.0 - 1.0;
///     [0.6 * s, 0.2 * (1.0 - s * s)][c]
/// });
/// let start = MeasuredBand::measure(&DoubleWell, bowed)?;
/// let options = LearnedBandOptions::default();
/// let found =
///     optimize_learned_line_neb(&config, start, &DoubleWell, &DoubleWell, &options, |_| ())?;
/// assert!(found.converged());
/// // The turning points are at x^2 = 1/2 on the axis.
/// assert!((found.state.band.positions[(8, 0)] - 0.5_f64.sqrt()).abs() < 1e-5);
/// assert!(found.state.counts.surface_rows < 100);
/// # Ok::<(), SaddleError>(())
/// ```
pub fn optimize_learned_line_neb<S: BandSurface, M: LearnedSurface + ?Sized>(
    config: &LineNebConfig,
    initial: MeasuredBand,
    surface: &S,
    model: &M,
    options: &LearnedBandOptions,
    observe: impl FnMut(&LearnedBandState),
) -> Result<LearnedBand, SaddleError> {
    options.check()?;
    let config = config
        .clone()
        .with_endpoint_below_energy(EndpointBelowEnergy::Restrained);
    let (metric, _) = config.chart_of(&initial)?;
    let recorder = Recorder {
        surface,
        record: Mutex::default(),
    };
    recorder.record().push(&initial);
    let mut on_model = config.clone();
    on_model.force_tol *= MODEL_TOLERANCE;
    if let LineNebRule::Smoothed(controls) = &mut on_model.rule {
        controls.transverse_sum_tol *= MODEL_TOLERANCE;
    }
    let mut search = Search {
        config,
        on_model,
        options,
        metric,
        surface: recorder,
        model,
        rows: PointRows::new(model),
        images: initial.positions.nrows(),
        rounds: 0,
        fits: 0,
        session: None,
        refusals: Vec::new(),
        observe,
    };
    match options.measurement {
        BandMeasurement::AllImages => search.whole_bands(initial),
        BandMeasurement::LeastKnown(count) => search.single_images(initial, count),
    }
}

/// Everything that was measured, one entry per row.
#[derive(Default)]
struct Record {
    points: Vec<Array1<f64>>,
    values: Vec<(f64, Array1<f64>)>,
    calls: usize,
    /// Rows the model has been given.
    learned: usize,
}

impl Record {
    fn push(&mut self, band: &MeasuredBand) {
        self.points
            .extend(band.positions.rows().into_iter().map(|row| row.to_owned()));
        self.values.extend(band.samples());
    }

    fn find(&self, point: ArrayView1<'_, f64>) -> Option<&(f64, Array1<f64>)> {
        let row = self
            .points
            .iter()
            .position(|other| same_point(other.view(), point))?;
        Some(&self.values[row])
    }
}

/// A surface and the record of its values.
struct Recorder<'a, S> {
    surface: &'a S,
    record: Mutex<Record>,
}

impl<S> Recorder<'_, S> {
    fn record(&self) -> MutexGuard<'_, Record> {
        self.record.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<S: BandSurface> BandSurface for Recorder<'_, S> {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        checked::eval_band(self.surface, positions, energies, gradients)?;
        let mut record = self.record();
        record.calls += 1;
        record.push(&MeasuredBand {
            positions: positions.to_owned(),
            energies: energies.clone(),
            gradients: gradients.clone(),
        });
        Ok(())
    }
}

struct Search<'a, S, M: ?Sized, F> {
    config: LineNebConfig,
    /// The same with tighter tolerances, for the steps on the model.
    on_model: LineNebConfig,
    options: &'a LearnedBandOptions,
    metric: MassMetric,
    surface: Recorder<'a, S>,
    model: &'a M,
    rows: PointRows<'a, M>,
    /// Images of the band.
    images: usize,
    rounds: usize,
    fits: usize,
    /// The steps on the surface since the last band that came from the model.
    session: Option<LineNebSession>,
    /// Why the surface refused a step, one entry for each round in a row that
    /// gave no new band.
    refusals: Vec<String>,
    observe: F,
}

impl<S, M, F> Search<'_, S, M, F>
where
    S: BandSurface,
    M: LearnedSurface + ?Sized,
    F: FnMut(&LearnedBandState),
{
    /// See [`BandMeasurement::AllImages`].
    fn whole_bands(&mut self, initial: MeasuredBand) -> Result<LearnedBand, SaddleError> {
        let mut state = self.assess(initial)?;
        loop {
            if let Some(status) = self.verdict(&state)? {
                return Ok(LearnedBand { state, status });
            }
            self.rounds += 1;
            let band = match self.better_band(&state)? {
                Some(band) => band,
                None => self.recover(&state.band)?,
            };
            state = self.assess(band)?;
        }
    }

    /// See [`BandMeasurement::LeastKnown`].
    fn single_images(
        &mut self,
        initial: MeasuredBand,
        count: usize,
    ) -> Result<LearnedBand, SaddleError> {
        let mut state = self.assess(initial)?;
        let mut path = state.band.positions.clone();
        loop {
            if let Some(status) = self.verdict(&state)? {
                return Ok(LearnedBand { state, status });
            }
            self.rounds += 1;
            self.learn(path.view())?;
            path = match self.next_path(&state, path, count)? {
                NextPath::Moving(path) => path,
                NextPath::Ended(band) => {
                    let found = band.map(|band| self.assess(band)).transpose()?;
                    state = match found {
                        Some(found) if self.is_better(&found.evaluation, &state.evaluation) => {
                            self.restart();
                            found
                        }
                        _ => {
                            let band = self.recover(&state.band)?;
                            self.assess(band)?
                        }
                    };
                    state.band.positions.clone()
                }
            };
            state.counts = self.counts();
        }
    }

    /// One round of [`Self::single_images`] after the last complete band
    /// `last`.
    fn next_path(
        &self,
        last: &LearnedBandState,
        path: Array2<f64>,
        count: usize,
    ) -> Result<NextPath, SaddleError> {
        let config = self.config.scheduled(&last.band)?;
        let mut known = self.known(path)?;
        let mut forces = admissible(config.evaluate(&known.band))?;
        if forces.is_none() {
            // The model has learned that this path leaves the barrier.
            known = self.known(last.band.positions.clone())?;
            forces = Some(last.evaluation.clone());
        }
        let before = known.band.clone();
        if let Some(moving) = forces.as_ref().filter(|forces| !config.accepts(forces)) {
            let Some(next) = self.next_band(&config, &known.band, moving)? else {
                return Ok(NextPath::Ended(self.completed(&config, known)?));
            };
            known = self.known(next)?;
            forces = admissible(config.evaluate(&known.band))?;
        }
        let errors = self.force_errors(&config, &known)?;
        let resting = forces.as_ref().filter(|forces| config.accepts(forces));
        let certain = resting.is_some_and(|forces| {
            let sizes = known.guessed.iter().map(|&j| norm(forces.force.row(j)));
            sizes
                .zip(&errors)
                .all(|(size, error)| size + 2.0 * error <= config.force_tol)
        });
        let asked = if certain {
            Vec::new()
        } else {
            self.least_known(&known, &errors, count)?
        };
        if asked.is_empty() && (resting.is_some() || known.guessed.is_empty()) {
            return Ok(NextPath::Ended(self.completed(&config, known)?));
        }
        let mut band = known.band;
        self.measure(&mut band, &asked)?;
        let radius = self.options.max_displacement;
        let inside = forces.is_some()
            && self.restored(&self.surface, &config, &before, &mut band, radius)?;
        Ok(NextPath::Moving(if inside {
            band.positions
        } else {
            before.positions
        }))
    }

    /// The band with its ends on the fixed energy, and its forces.
    fn assess(&mut self, mut band: MeasuredBand) -> Result<LearnedBandState, SaddleError> {
        self.correct_ends(&mut band)?;
        let state = LearnedBandState {
            evaluation: self.config.scheduled(&band)?.evaluate(&band)?,
            band,
            counts: self.counts(),
        };
        (self.observe)(&state);
        Ok(state)
    }

    /// Whether a measured band is better than the last one.
    fn is_better(&self, forces: &LineNebEvaluation, last: &LineNebEvaluation) -> bool {
        forces.enters_barrier
            && (!self.options.require_descent
                || largest_row(&forces.force) < largest_row(&last.force))
    }

    /// Forget the steps on the surface: the model has led on.
    fn restart(&mut self) {
        self.session = None;
        self.refusals.clear();
    }

    fn verdict(&self, state: &LearnedBandState) -> Result<Option<LearnedBandStatus>, SaddleError> {
        let forces = &state.evaluation;
        if self.config.accepts(forces)
            && forces.endpoint_energy_error <= self.options.endpoint_energy_tol
        {
            refuse_wrong_band_forces(&state.band)?;
            return Ok(Some(if forces.enters_barrier {
                LearnedBandStatus::Converged
            } else {
                LearnedBandStatus::OutsideBarrier
            }));
        }
        // After the first refusal the model learns what the step has measured.
        if let [_, .., why] = self.refusals.as_slice() {
            return Ok(Some(LearnedBandStatus::Stuck(why.clone())));
        }
        Ok((self.rounds >= self.options.max_rounds).then_some(LearnedBandStatus::RoundLimit))
    }

    fn counts(&self) -> LearnedBandCounts {
        let record = self.surface.record();
        LearnedBandCounts {
            rounds: self.rounds,
            surface_calls: record.calls,
            surface_rows: record.points.len() - self.images,
            fits: self.fits,
            model_rows: self.rows.rows(),
        }
    }

    /// Give the model what it does not have yet.
    fn learn(&mut self, focus: ArrayView2<'_, f64>) -> Result<(), SaddleError> {
        let mut record = self.surface.record();
        let first = record.learned;
        if first < record.points.len() {
            let points = crate::path_search::stacked(&record.points[first..]);
            self.model
                .learn(points.view(), &record.values[first..], focus)?;
            record.learned = record.points.len();
            self.fits += 1;
        }
        Ok(())
    }

    /// Newton steps along the gradients of the end images to the fixed energy.
    fn correct_ends(&self, band: &mut MeasuredBand) -> Result<(), SaddleError> {
        let last = band.positions.nrows() - 1;
        let energy = self.config.energy;
        for _ in 0..self.options.max_endpoint_corrections {
            let off: Vec<usize> = [0, last]
                .into_iter()
                .filter(|&j| {
                    (band.energies[j] - energy).abs() >= 0.2 * self.options.endpoint_energy_tol
                })
                .collect();
            if off.is_empty() {
                break;
            }
            let mut probes = Array2::zeros((off.len(), band.positions.ncols()));
            for (mut probe, &j) in probes.rows_mut().into_iter().zip(&off) {
                let point = linear_rise(
                    &self.metric,
                    band,
                    j,
                    energy - band.energies[j],
                    self.options.max_displacement,
                )?;
                let Some(point) = point else {
                    return Err(SaddleError::Invalid(format!(
                        "LI-NEB end image {j} has no gradient to follow to the fixed energy"
                    )));
                };
                probe.assign(&point);
            }
            let moved = MeasuredBand::measure(&self.surface, probes)?;
            band.replace(&off, &moved);
        }
        Ok(())
    }

    /// Where the band comes to rest on the model, or the last band before an
    /// image leaves the barrier or the neighbourhood of what was measured. No
    /// image moves by more than `radius`, but for one that has to climb back
    /// into the barrier.
    fn propose(
        &self,
        config: &LineNebConfig,
        source: &MeasuredBand,
        radius: f64,
    ) -> Result<Array2<f64>, SaddleError> {
        let from = &source.positions;
        let mut session = LineNebSession::new(self.on_model.clone(), from.clone())?;
        for _ in 0..self.options.max_model_steps {
            match admissible(session.checked_step(&self.rows, |_| Ok(())))? {
                Some(report) if report.status == LineNebStatus::Running => (),
                _ => break,
            }
            if let Some(limit) = self.options.max_distance
                && self
                    .distances(session.positions().view())?
                    .iter()
                    .any(|d| *d > limit)
            {
                break;
            }
        }
        let end = session.positions();
        let longest = self.longest_move(from.view(), end.view())?;
        if longest <= radius {
            return Ok(end);
        }
        let mut q = self
            .metric
            .weight_point_rows((from + &((&end - from) * (radius / longest))).view())?;
        if self.config.rule == LineNebRule::EqualArc && uneven(q.view())? {
            space_evenly(&mut q)?;
        }
        // The straight way there may lead out of the barrier.
        let positions = self.metric.unweight_point_rows(q.view())?;
        let mut band = MeasuredBand::measure(&self.rows, positions)?;
        self.restored(&self.rows, config, source, &mut band, radius)?;
        Ok(band.positions)
    }

    /// Largest distance between two images of the same number.
    fn longest_move(
        &self,
        from: ArrayView2<'_, f64>,
        to: ArrayView2<'_, f64>,
    ) -> Result<f64, SaddleError> {
        let moves = self.metric.weight_point_rows((&to - &from).view())?;
        Ok(largest_row(&moves))
    }

    fn least_move(&self, positions: ArrayView2<'_, f64>) -> Result<f64, SaddleError> {
        let q = self.metric.weight_point_rows(positions)?;
        let (_, lengths) = segments(q.view())?;
        Ok(LEAST_MOVE_FRACTION * lengths.sum())
    }

    fn distances(&self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>, SaddleError> {
        let distances = checked::distances(self.model, points)?.ok_or_else(|| {
            SaddleError::Invalid(
                "the model of an LI-NEB band has no lengths to measure `max_distance` in".into(),
            )
        })?;
        if distances.iter().any(|d| d.is_nan()) {
            return Err(SaddleError::NonFinite("LI-NEB model distances"));
        }
        Ok(distances)
    }

    /// A measured band that is better than `state`, if one of the attempts
    /// finds it.
    fn better_band(
        &mut self,
        state: &LearnedBandState,
    ) -> Result<Option<MeasuredBand>, SaddleError> {
        let config = self.config.scheduled(&state.band)?;
        let from = &state.band.positions;
        let least = self.least_move(from.view())?;
        let mut radius = self.options.max_displacement;
        for _ in 0..self.options.max_attempts {
            self.learn(from.view())?;
            if !self.resolves(&config, &state.band, &state.evaluation)? {
                break;
            }
            let proposal = self.propose(&config, &state.band, radius)?;
            let length = self.longest_move(from.view(), proposal.view())?;
            if length <= least {
                break;
            }
            let mut band = MeasuredBand::measure(&self.surface, proposal)?;
            if self.restored(&self.surface, &config, &state.band, &mut band, radius)?
                && self.longest_move(from.view(), band.positions.view())? > least
                && let Some(forces) = admissible(config.evaluate(&band))?
                && self.is_better(&forces, &state.evaluation)
            {
                self.restart();
                return Ok(Some(band));
            }
            radius = 0.5 * radius.min(length);
        }
        Ok(None)
    }

    /// Bring interior images of `band` that lie below the fixed energy back
    /// into the barrier, each by at most `radius`. Returns whether they are
    /// all inside, which smoothed forces do not ask for.
    fn restored(
        &self,
        surface: &impl BandSurface,
        config: &LineNebConfig,
        source: &MeasuredBand,
        band: &mut MeasuredBand,
        radius: f64,
    ) -> Result<bool, SaddleError> {
        if config.rule.smoothed().is_some() {
            return Ok(true);
        }
        let restoration = InteriorRestoration {
            max_step: radius,
            max_corrections: self.options.max_interior_corrections,
            energy_tol: self.options.endpoint_energy_tol,
        };
        let restored = restoration.restore(
            surface,
            &self.metric,
            config.energy,
            source.energies.view(),
            band,
        )?;
        Ok(restored.feasible)
    }

    /// The next band of a search that measures single images, `None` when the
    /// model does not lead on from `band`.
    fn next_band(
        &self,
        config: &LineNebConfig,
        band: &MeasuredBand,
        forces: &LineNebEvaluation,
    ) -> Result<Option<Array2<f64>>, SaddleError> {
        if !self.resolves(config, band, forces)? {
            return Ok(None);
        }
        let from = &band.positions;
        let next = self.propose(config, band, self.options.max_displacement)?;
        let moved = self.longest_move(from.view(), next.view())? > self.least_move(from.view())?;
        Ok(moved.then_some(next))
    }

    /// Whether the model knows the forces of a band to half of the largest one.
    ///
    /// The measured values of the band were given to the model. It misses them
    /// where its noise is larger than what is left of the forces, or where it
    /// cannot take their shape, and then a step on it leads nowhere.
    fn resolves(
        &self,
        config: &LineNebConfig,
        band: &MeasuredBand,
        forces: &LineNebEvaluation,
    ) -> Result<bool, SaddleError> {
        let told = MeasuredBand::measure(&self.rows, band.positions.clone())?;
        let Some(told) = admissible(config.evaluate(&told))? else {
            return Ok(false);
        };
        let error = largest_row(&(&told.force - &forces.force));
        Ok(error <= 0.5 * largest_row(&forces.force))
    }

    /// The band after some steps on the surface itself. Rounds of them without
    /// a band from the model in between are one session.
    fn recover(&mut self, band: &MeasuredBand) -> Result<MeasuredBand, SaddleError> {
        let mut session = match self.session.take() {
            Some(session) => session,
            None => LineNebSession::new(self.config.clone(), band.positions.clone())?,
        };
        session.resume(band)?;
        let mut last = band.clone();
        for _ in 0..self.options.recovery_steps {
            // An error of the step ends the round, and wrong forces end the search.
            match session.checked_step(&self.surface, |_| Ok(())) {
                Ok(report) => {
                    self.refusals.clear();
                    if let Some(held) = &session.held {
                        last = held.clone();
                    }
                    if report.status == LineNebStatus::Converged {
                        refuse_wrong_band_forces(&last)?;
                        break;
                    }
                }
                Err(SaddleError::Invalid(why) | SaddleError::Stalled(why)) => {
                    self.refusals.push(why);
                    return Ok(last);
                }
                Err(error) => return Err(error),
            }
        }
        self.session = Some(session);
        Ok(last)
    }

    /// The values that were measured at the images of a path, and those of the
    /// model where there are none.
    fn known(&self, positions: Array2<f64>) -> Result<PartlyMeasured, SaddleError> {
        let mut band = MeasuredBand::measure(&self.rows, positions)?;
        let mut guessed = Vec::new();
        let record = self.surface.record();
        for j in 0..band.positions.nrows() {
            match record.find(band.positions.row(j)) {
                Some((energy, gradient)) => {
                    band.energies[j] = *energy;
                    band.gradients.row_mut(j).assign(gradient);
                }
                None => guessed.push(j),
            }
        }
        Ok(PartlyMeasured { band, guessed })
    }

    fn measure(&self, band: &mut MeasuredBand, images: &[usize]) -> Result<(), SaddleError> {
        if !images.is_empty() {
            let points = band.positions.select(Axis(0), images);
            let measured = MeasuredBand::measure(&self.surface, points)?;
            band.replace(images, &measured);
        }
        Ok(())
    }

    /// The band with all its images measured, `None` when that shows that it
    /// leaves the barrier.
    fn completed(
        &self,
        config: &LineNebConfig,
        known: PartlyMeasured,
    ) -> Result<Option<MeasuredBand>, SaddleError> {
        let PartlyMeasured { mut band, guessed } = known;
        self.measure(&mut band, &guessed)?;
        let inside = admissible(config.evaluate(&band))?.is_some();
        Ok(inside.then_some(band))
    }

    /// At most `count` of the images that were not measured, the least certain
    /// first, without those close to a measured point.
    fn least_known(
        &self,
        known: &PartlyMeasured,
        errors: &[f64],
        count: usize,
    ) -> Result<Vec<usize>, SaddleError> {
        let mut images: Vec<(usize, f64)> = known
            .guessed
            .iter()
            .copied()
            .zip(errors.iter().copied())
            .collect();
        if let Some(limit) = self.options.max_distance {
            let distances = self.distances(known.band.positions.view())?;
            images.retain(|&(j, _)| distances[j] > limit);
        }
        images.sort_by(|a, b| b.1.total_cmp(&a.1));
        images.truncate(count);
        Ok(images.into_iter().map(|(j, _)| j).collect())
    }

    /// Standard deviations of the forces on the images that were not measured.
    fn force_errors(
        &self,
        config: &LineNebConfig,
        known: &PartlyMeasured,
    ) -> Result<Vec<f64>, SaddleError> {
        let (band, guessed) = (&known.band, &known.guessed);
        if guessed.is_empty() {
            return Ok(Vec::new());
        }
        let points = band.positions.select(Axis(0), guessed);
        let Some(variance) = checked::variances(self.model, points.view())? else {
            return Err(SaddleError::Invalid(
                "the model of an LI-NEB band must know its variances to choose an image".into(),
            ));
        };
        let SurfaceVariance {
            energies,
            gradients,
        } = variance;
        if energies.iter().chain(&gradients).any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("LI-NEB model variances"));
        }
        let q = self.metric.weight_point_rows(band.positions.view())?;
        let (_, lengths) = segments(q.view())?;
        let last = q.nrows() - 1;
        // Only the sizes of the rows are used, not their sign.
        let deviations = self
            .metric
            .weight_force_rows(gradients.mapv(|v| v.max(0.0).sqrt()).view())?;
        guessed
            .iter()
            .enumerate()
            .map(|(row, &j)| {
                let slope = self
                    .metric
                    .weight_covector(MetricCovector::new(band.gradients.row(j)))?;
                let (slope, slope_error) = (norm(slope.view()), norm(deviations.row(row)));
                let energy_error = energies[row].max(0.0).sqrt();
                let gap = band.energies[j] - config.energy;
                if j == 0 || j == last {
                    let (link, kappa) = if j == 0 {
                        (lengths[0], config.endpoint_kappa)
                    } else {
                        let kappa = config.endpoint_kappa_last.unwrap_or(config.endpoint_kappa);
                        (lengths[last - 1], kappa)
                    };
                    // Largest change of the direction of the gradient, which
                    // both parts of the force follow.
                    let turn = if slope > slope_error {
                        2.0 * slope_error / (slope - slope_error)
                    } else {
                        f64::INFINITY
                    };
                    return Ok((2.0 * config.spring_k * link + kappa * gap.abs()) * turn
                        + kappa * energy_error);
                }
                let gap = config
                    .rule
                    .smoothed()
                    .map_or(gap, |controls| gap.max(controls.gap_cutoff));
                // The potential part of the action force is
                // l g / (hbar sqrt(2 (V - E))) with l the mean length of the
                // links.
                Ok(if gap > 0.0 {
                    0.5 * (lengths[j - 1] + lengths[j])
                        / (config.reduced_planck * (2.0 * gap).sqrt())
                        * (slope_error + slope * energy_error / (2.0 * gap))
                } else {
                    f64::INFINITY
                })
            })
            .collect()
    }
}

/// What a round that measures single images leads to.
enum NextPath {
    /// The path goes on.
    Moving(Array2<f64>),
    /// The path came to rest or the model does not lead on, and all its images
    /// were measured. Nothing when that shows that it leaves the barrier.
    Ended(Option<MeasuredBand>),
}

/// A band with the values of the model on the images that were not measured.
struct PartlyMeasured {
    band: MeasuredBand,
    guessed: Vec<usize>,
}

const LEAST_MOVE_FRACTION: f64 = 1.0e-12;

fn largest_row(rows: &Array2<f64>) -> f64 {
    rows.rows().into_iter().map(norm).fold(0.0, f64::max)
}

/// `None` when the band has left the domain of its action.
fn admissible<T>(result: Result<T, SaddleError>) -> Result<Option<T>, SaddleError> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(SaddleError::Invalid(_) | SaddleError::Stalled(_)) => Ok(None),
        Err(error) => Err(error),
    }
}
