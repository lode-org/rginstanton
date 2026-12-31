//! Loops and rings that are found on a model of their surface, against those
//! of a search on the surface itself.

use std::f64::consts::PI;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array};
use rginstanton::{
    ArcSearch, ArcSearchOptions, ArcState, ArcTailAction, CalibratedModel, LearnedPathOptions,
    LearnedSurface, MassMetric, ModelledSurface, PathConstraints, PathSearchCounts,
    PathSearchStatus, PathSurface, PointSurface, PotentialEvaluation, ReferenceDiscretization,
    RingAction, RingAmplitudeOptions, RingAmplitudeSearch, RingClosure, RingSearch,
    RingSearchOptions, SaddleError, SurfaceVariance, WeightedSurface, optimize_arc,
    optimize_learned_arc, optimize_learned_ring, optimize_ring, optimize_ring_amplitude,
};

#[path = "common/gaussian_process.rs"]
mod gaussian_process;
#[path = "common/saddle.rs"]
mod saddle;
use gaussian_process::GaussianProcess;
use saddle::Saddle;

const BEND: f64 = 0.3;
const PERIOD: f64 = 150.0;
const ARC: f64 = 24.0;
const NODES: usize = 49;

fn process() -> GaussianProcess {
    GaussianProcess::new(0.0, 1.0, 1.0, 1e-12)
}

fn metric(saddle: &Saddle) -> MassMetric {
    MassMetric::coordinates(saddle.masses.view(), 2).unwrap()
}

/// `surface` in mass-scaled coordinates around the well.
fn weighted<'a, S>(surface: &'a S, saddle: &Saddle) -> WeightedSurface<'a, S> {
    WeightedSurface::new(surface, &metric(saddle), Array1::zeros(2).view(), 0.0).unwrap()
}

/// The surface alone, with the points asked of it.
struct Counted<'a> {
    surface: &'a Saddle,
    rows: AtomicUsize,
    batches: AtomicUsize,
}

impl<'a> Counted<'a> {
    fn new(surface: &'a Saddle) -> Self {
        Self {
            surface,
            rows: AtomicUsize::new(0),
            batches: AtomicUsize::new(0),
        }
    }

    /// The counts of a search are what it asked, and the values along its path
    /// are those of `exact`, the surface in the coordinates of the path.
    fn verify(
        &self,
        exact: &impl PointSurface,
        counts: PathSearchCounts,
        points: &[Array1<f64>],
        native: &[PotentialEvaluation],
    ) {
        assert_eq!(counts.evaluations, self.rows.load(Relaxed));
        assert_eq!(counts.batches, self.batches.load(Relaxed));
        assert_eq!(points.len(), native.len());
        for (point, value) in points.iter().zip(native) {
            // A value may be that of a point some last digits away.
            let (energy, gradient) = exact.eval(point.view()).unwrap();
            assert!((energy - value.energy).abs() < 1e-13);
            assert!((gradient - &value.gradient).iter().all(|v| v.abs() < 1e-12));
        }
    }
}

impl PointSurface for Counted<'_> {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        PointSurface::eval(self.surface, x)
    }

    fn eval_batch(&self, x: ArrayView2<'_, f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        self.rows.fetch_add(x.nrows(), Relaxed);
        self.batches.fetch_add(1, Relaxed);
        x.rows().into_iter().map(|x| self.eval(x)).collect()
    }
}

/// A surface in the place of a model. It learns nothing, and it is sure of
/// itself or does not say.
struct Stubborn {
    surface: Saddle,
    sure: bool,
    /// Points of every lesson, and points it should be good at after it.
    lessons: Mutex<Vec<[usize; 2]>>,
}

impl Stubborn {
    fn new(surface: Saddle) -> Self {
        Self {
            surface,
            sure: true,
            lessons: Mutex::default(),
        }
    }

    /// Well and barrier of the true surface, but the barrier is 30 per cent
    /// lower and closer, and the valley bends less.
    fn poor() -> Self {
        Self::new(Saddle::on(0.25, |u| {
            [
                0.5 * u * u * (1.0 - 1.2 * u),
                u - 1.8 * u * u,
                1.0 - 3.6 * u,
            ]
        }))
    }

    /// The well alone. Only the path at rest in it is stationary.
    fn harmonic() -> Self {
        Self::new(Saddle::on(BEND, |u| [0.5 * u * u, u, 1.0]))
    }
}

impl PointSurface for Stubborn {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        PointSurface::eval(&self.surface, x)
    }
}

impl PathSurface for Stubborn {
    fn search_hessians(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        self.surface.search_hessians(points)
    }
}

impl LearnedSurface for Stubborn {
    fn learn(
        &self,
        points: ArrayView2<'_, f64>,
        _: &[(f64, Array1<f64>)],
        focus: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        let mut lessons = self.lessons.lock().unwrap();
        lessons.push([points.nrows(), focus.nrows()]);
        Ok(())
    }

    fn variances(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Option<SurfaceVariance>, SaddleError> {
        Ok(self.sure.then(|| SurfaceVariance {
            energies: Array1::zeros(points.nrows()),
            gradients: Array2::zeros(points.raw_dim()),
        }))
    }
}

/// `sech^2(t / 2 w)` along the path of the bounce at the times `t`, and as much
/// of it to the side as `aside` says.
fn bounce(saddle: &Saddle, times: &[f64], width: f64, aside: f64) -> Vec<Array1<f64>> {
    let surface = weighted(saddle, saddle);
    let last = (times.len() - 1) as f64;
    let height = |t: f64| (0.5 * t / width).cosh().powi(-2);
    let x = saddle.band(times.len(), |s| {
        let u = height(times[(s * last).round() as usize]);
        [u, aside * u]
    });
    x.rows()
        .into_iter()
        .map(|x| surface.coordinates(x))
        .collect()
}

/// The plane through `path` across its motion, which fixes its place in time.
fn phase(path: &[Array1<f64>]) -> PathConstraints {
    let last = path.len() - 1;
    let velocity: Vec<_> = (0..=last)
        .map(|j| match j {
            0 => Array1::zeros(2),
            j if j == last => Array1::zeros(2),
            j => &path[j + 1] - &path[j - 1],
        })
        .collect();
    let velocity: Array1<f64> = velocity.iter().flatten().copied().collect();
    let normal = (&velocity / velocity.dot(&velocity).sqrt()).insert_axis(Axis(1));
    let flat: Array1<f64> = path.iter().flatten().copied().collect();
    let target = normal.t().dot(&flat);
    PathConstraints::new(normal, target).unwrap()
}

/// The two ends of an arc at `radius` along the soft direction of the well.
fn cuts(saddle: &Saddle, radius: f64) -> PathConstraints {
    let soft = saddle.well().1;
    let mut normals = Array2::zeros((2 * NODES, 2));
    for c in 0..2 {
        normals[(c, 0)] = soft[c];
        normals[(2 * (NODES - 1) + c, 1)] = soft[c];
    }
    PathConstraints::new(normals, array![radius, radius]).unwrap()
}

fn arc_times(arc: f64) -> Vec<f64> {
    (0..NODES)
        .map(|j| arc * (j as f64 / (NODES - 1) as f64 - 0.5))
        .collect()
}

fn arc_action(saddle: &Saddle) -> ArcTailAction {
    let shares = vec![1.0 / (NODES - 1) as f64; NODES - 1];
    ArcTailAction::new(saddle.well().0.view(), PERIOD, 0.05, shares).unwrap()
}

fn separation(a: &[Array1<f64>], b: &[Array1<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).dot(&(a - b)).sqrt())
        .fold(0.0, f64::max)
}

/// What one search on a loop starts from.
struct Loop {
    arc: f64,
    start: Vec<Array1<f64>>,
    planes: PathConstraints,
    options: ArcSearchOptions,
}

impl Loop {
    /// A loop at fixed times, held in its place by its phase.
    fn fixed(saddle: &Saddle, width: f64) -> Self {
        let start = bounce(saddle, &arc_times(ARC), width, 0.1);
        Self {
            arc: ARC,
            planes: phase(&bounce(saddle, &arc_times(ARC), 1.0, 0.0)),
            start,
            options: ArcSearchOptions::fixed_duration().with_force_tolerance(1e-8),
        }
    }

    /// The loop on the surface itself, with its Hessians.
    fn direct(&self, saddle: &Saddle) -> ArcSearch {
        let surface = weighted(saddle, saddle);
        let found = optimize_arc(
            &arc_action(saddle),
            &self.start,
            self.arc,
            &self.planes,
            &surface,
            &self.options,
            |_| (),
        )
        .unwrap();
        assert!(found.converged(), "{:?}", found.status);
        found
    }

    fn on<S: PointSurface, M: LearnedSurface + PathSurface>(
        &self,
        saddle: &Saddle,
        surface: &ModelledSurface<'_, S, M>,
        options: &LearnedPathOptions<ArcSearchOptions>,
        observe: impl FnMut(&ArcState),
    ) -> Result<ArcSearch, SaddleError> {
        optimize_learned_arc(
            &arc_action(saddle),
            &self.start,
            self.arc,
            &self.planes,
            surface,
            options,
            observe,
        )
    }

    /// The loop with `model`, checked against the surface and its counters.
    fn learned<M: LearnedSurface + PathSurface>(
        &self,
        saddle: &Saddle,
        model: &M,
        options: &LearnedPathOptions<ArcSearchOptions>,
    ) -> ArcSearch {
        self.checked(saddle, &weighted(model, saddle), options)
    }

    /// The same with the curvature of the well in the model.
    fn informed<M: LearnedSurface + PathSurface>(
        &self,
        saddle: &Saddle,
        model: &M,
        options: &LearnedPathOptions<ArcSearchOptions>,
    ) -> ArcSearch {
        let (model, rest) = (weighted(model, saddle), (0.0, Array1::zeros(2)));
        let model = CalibratedModel::new(&model, Array1::zeros(2), rest, saddle.well().0);
        self.checked(saddle, &model.unwrap(), options)
    }

    fn checked(
        &self,
        saddle: &Saddle,
        model: &(impl LearnedSurface + PathSurface),
        options: &LearnedPathOptions<ArcSearchOptions>,
    ) -> ArcSearch {
        let counted = Counted::new(saddle);
        let exact = weighted(&counted, saddle);
        let surface = ModelledSurface::new(&exact, model);
        let found = self.on(saddle, &surface, options, |_| ()).unwrap();
        let state = &found.state;
        counted.verify(&exact, state.counts, &state.path, &state.native);
        found
    }
}

/// What one search on a ring starts from.
struct Ring {
    action: RingAction,
    start: Vec<Array1<f64>>,
    phase: Option<PathConstraints>,
    options: RingSearchOptions,
}

impl Ring {
    fn new(saddle: &Saddle, nodes: usize, closure: RingClosure, width: f64) -> Self {
        let whole = closure == RingClosure::Periodic;
        let (free, kind) = (saddle.well().0, ReferenceDiscretization::default());
        let action = RingAction::new(free.view(), kind, 30.0, nodes, closure).unwrap();
        let middle = if whole { 0.5 * nodes as f64 } else { 0.0 };
        let times: Vec<_> = (0..nodes)
            .map(|j| action.step() * (j as f64 + 0.5 - middle))
            .collect();
        Self {
            start: bounce(saddle, &times, width, 0.1),
            phase: whole.then(|| phase(&bounce(saddle, &times, 1.0, 0.0))),
            action,
            options: RingSearchOptions::default().with_force_tolerance(1e-8),
        }
    }

    /// The path on the surface itself.
    fn direct(&self, saddle: &Saddle) -> RingSearch {
        let surface = weighted(saddle, saddle);
        let (action, options) = (&self.action, &self.options);
        let planes = self.phase.as_ref();
        let found = optimize_ring(action, &self.start, planes, &surface, options, |_| ()).unwrap();
        assert!(found.converged(), "{:?}", found.status);
        assert_ne!(&found.ring, action);
        found
    }

    fn learned<M: LearnedSurface + PathSurface>(
        &self,
        saddle: &Saddle,
        model: &M,
        options: &LearnedPathOptions<RingSearchOptions>,
    ) -> RingSearch {
        let counted = Counted::new(saddle);
        let (exact, model) = (weighted(&counted, saddle), weighted(model, saddle));
        let surface = ModelledSurface::new(&exact, &model);
        let planes = self.phase.as_ref();
        let found =
            optimize_learned_ring(&self.action, &self.start, planes, &surface, options, |_| ())
                .unwrap();
        let state = &found.state;
        let points = self.action.points(&state.path).unwrap();
        counted.verify(&exact, state.counts, &points, &state.native);
        found
    }
}

#[test]
fn the_curvatures_of_the_surfaces_are_slopes_of_their_gradients() {
    let saddle = Saddle::with_well(BEND);
    let process = process();
    let points = array![[0.1, 0.2], [0.5, -0.3], [0.7, 0.4]];
    let values = saddle.eval_batch(points.view()).unwrap();
    process
        .learn(points.view(), &values, points.view())
        .unwrap();
    fn check(surface: &impl PathSurface) {
        let (x, step) = (array![0.41, -0.13], 1e-5);
        let hessian = &surface
            .search_hessians(x.view().insert_axis(Axis(0)))
            .unwrap()[0];
        for c in 0..2 {
            let gradient = |step: f64| {
                let mut moved = x.clone();
                moved[c] += step;
                surface.eval(moved.view()).unwrap().1
            };
            let column = (gradient(step) - gradient(-step)) / (2.0 * step);
            let error = &column - &hessian.column(c);
            assert!(error.iter().all(|v| v.abs() < 1e-8), "{error}");
        }
    }
    check(&saddle);
    check(&process);
    // The curvature of the well is that at the origin.
    let surface = weighted(&saddle, &saddle);
    let well = &surface
        .search_hessians(Array2::zeros((1, 2)).view())
        .unwrap()[0];
    assert!((well - &saddle.well().0).iter().all(|v| v.abs() < 1e-14));
}

#[test]
fn a_gaussian_process_finds_the_loop_of_the_surface() {
    let saddle = Saddle::with_well(BEND);
    let plain = || Loop::fixed(&saddle, 1.2);
    let with = |change: fn(ArcSearchOptions) -> ArcSearchOptions| Loop {
        options: change(plain().options),
        ..plain()
    };
    let free = Loop {
        arc: 9.0,
        start: bounce(&saddle, &arc_times(9.0), 1.0, 0.1),
        planes: cuts(&saddle, 0.02),
        options: ArcSearchOptions::free_duration()
            .with_full_stationarity(false)
            .with_force_tolerance(1e-8)
            .with_energy_tolerance(1e-10),
    };
    for (name, case) in [
        ("fixed", plain()),
        ("reflected", with(|o| o.with_reflection_even(true))),
        ("corrected", with(|o| o.with_force_gradient(true))),
        ("free", free),
    ] {
        let direct = case.direct(&saddle);
        let options = LearnedPathOptions::new(case.options);
        for found in [
            case.learned(&saddle, &process(), &options),
            case.informed(&saddle, &process(), &options),
        ] {
            assert!(found.converged(), "{name} {:?}", found.status);
            let apart = separation(&found.state.path, &direct.state.path);
            assert!(apart < 1e-6, "{name} {apart}");
            let change = found.state.evaluation.action - direct.state.evaluation.action;
            assert!(change.abs() < 1e-12, "{change}");
            let longer = found.state.arc_duration - direct.state.arc_duration;
            assert!(longer.abs() < 1e-6, "{longer}");
            // The direct search has a Hessian for every node of every step.
            let (counts, reference) = (found.state.counts, direct.state.counts);
            assert!(counts.evaluations < reference.evaluations + reference.search_hessians);
        }
    }
}

#[test]
fn a_gaussian_process_finds_the_ring_of_the_surface() {
    let saddle = Saddle::with_well(BEND);
    let mut actions = Vec::new();
    for (name, closure, nodes) in [
        ("half", RingClosure::Reflected, 60),
        ("whole", RingClosure::Periodic, 120),
    ] {
        let case = Ring::new(&saddle, nodes, closure, 1.2);
        let direct = case.direct(&saddle);
        let options = LearnedPathOptions::new(case.options);
        let found = case.learned(&saddle, &process(), &options);
        assert!(found.converged(), "{name} {:?}", found.status);
        let apart = separation(&found.state.path, &direct.state.path);
        assert!(apart < 1e-6, "{name} {apart}");
        assert_eq!(found.ring, direct.ring);
        let change = found.state.evaluation.action - direct.state.evaluation.action;
        assert!(change.abs() < 1e-12, "{change}");
        actions.push(found.state.evaluation.action);
    }
    assert!((actions[0] - actions[1]).abs() < 1e-12, "{actions:?}");
}

/// The model has the well right and the barrier wrong, and does not learn.
#[test]
fn a_wrong_model_costs_rounds_and_not_the_result() {
    let saddle = Saddle::with_well(BEND);
    let case = Loop::fixed(&saddle, 1.2);
    let direct = case.direct(&saddle);
    let options = LearnedPathOptions::new(case.options);
    let good = case.learned(&saddle, &process(), &options);
    let slow = case.learned(&saddle, &Stubborn::poor(), &options);
    assert!(slow.converged(), "{:?}", slow.status);
    assert!(slow.state.counts.steps > good.state.counts.steps);
    let apart = separation(&slow.state.path, &direct.state.path);
    assert!(apart < 1e-6, "{apart}");
    let case = Ring::new(&saddle, 60, RingClosure::Reflected, 1.2);
    let direct = case.direct(&saddle);
    let options = LearnedPathOptions::new(case.options);
    let slow = case.learned(&saddle, &Stubborn::poor(), &options);
    assert!(slow.converged(), "{:?}", slow.status);
    let apart = separation(&slow.state.path, &direct.state.path);
    assert!(apart < 1e-6, "{apart}");
}

/// The operator of a broad seed has more than one negative direction.
#[test]
fn a_broad_seed_reaches_the_loop_on_the_model() {
    let saddle = Saddle::with_well(BEND);
    let near = Loop::fixed(&saddle, 1.0).direct(&saddle);
    let [plain, shifted] = [false, true].map(|index_one| {
        let mut case = Loop::fixed(&saddle, 3.0);
        case.options = case.options.with_index_one(index_one);
        let options = LearnedPathOptions::new(case.options);
        case.learned(&saddle, &process(), &options)
    });
    assert!(plain.converged(), "{:?}", plain.status);
    let apart = separation(&plain.state.path, &near.state.path);
    assert!(apart < 1e-6, "{apart}");
    // A search on a model shifts in any case.
    assert_eq!(plain, shifted);
}

/// The process learns one path and knows nothing across it, where it finds
/// negative directions that the surface does not have. A search that would
/// contract the loop for them ends in the well.
#[test]
fn a_model_that_is_wrong_across_the_path_does_not_lose_the_loop() {
    let saddle = Saddle::with_well(BEND);
    let near = Loop::fixed(&saddle, 1.0).direct(&saddle);
    for aside in [0.1, 0.3] {
        let mut case = Loop::fixed(&saddle, 1.0);
        case.start = bounce(&saddle, &arc_times(ARC), 0.6, aside);
        case.start.iter_mut().for_each(|q| *q *= 0.7);
        let options = LearnedPathOptions::new(case.options);
        for found in [
            case.learned(&saddle, &process(), &options),
            case.informed(&saddle, &process(), &options),
        ] {
            assert!(found.converged(), "{:?}", found.status);
            let apart = separation(&found.state.path, &near.state.path);
            assert!(apart < 1e-6, "{apart}");
        }
    }
}

/// The steps of a model without a barrier lead away from the bounce. Each
/// refused path is taught with the last good one, and the next proposal goes a
/// quarter of its way.
#[test]
fn refused_paths_are_lessons_and_shorten_the_way() {
    let saddle = Saddle::with_well(BEND);
    let case = Loop::fixed(&saddle, 1.0);
    let bounce = case.direct(&saddle).state.path;
    // A little too high. The slope makes every node a point of its own.
    let start = (0..NODES).map(|j| &bounce[j] * (1.02 + 1e-4 * j as f64));
    let case = Loop {
        start: start.collect(),
        ..case
    };
    let counted = Counted::new(&saddle);
    let harmonic = Stubborn::harmonic();
    let (exact, model) = (weighted(&counted, &saddle), weighted(&harmonic, &saddle));
    let surface = ModelledSurface::new(&exact, &model);
    let options = LearnedPathOptions::new(case.options).with_proposals(5);
    let found = case.on(&saddle, &surface, &options, |_| ()).unwrap();
    assert_eq!(found.status, PathSearchStatus::NoDescent);
    let state = &found.state;
    counted.verify(&exact, state.counts, &state.path, &state.native);
    assert_eq!((state.counts.steps, state.counts.batches), (0, 6));
    assert_eq!(state.counts.evaluations, 6 * NODES);
    let points = surface.measured().0;
    let away: Vec<f64> = (1..6)
        .map(|batch| {
            (0..NODES)
                .map(|j| {
                    let step = &points.row(batch * NODES + j) - &state.path[j];
                    step.dot(&step).sqrt()
                })
                .fold(0.0, f64::max)
        })
        .collect();
    assert!(away[0] <= options.radius * (1.0 + 1e-12));
    for pair in away.windows(2) {
        assert!((pair[1] / pair[0] - 0.25).abs() < 1e-9, "{away:?}");
    }
    let mut lessons = vec![[NODES, 2 * NODES]; 5];
    lessons[0] = [NODES, NODES];
    assert_eq!(*harmonic.lessons.lock().unwrap(), lessons);
}

#[test]
fn a_search_is_taken_up_where_it_ended() {
    let saddle = Saddle::with_well(BEND);
    let case = Loop::fixed(&saddle, 1.2);
    let options = LearnedPathOptions::new(case.options);
    let whole = case.learned(&saddle, &process(), &options);
    let exact = weighted(&saddle, &saddle);
    let processes = [process(), process()];
    let models = [0, 1].map(|k| weighted(&processes[k], &saddle));
    let surface = ModelledSurface::new(&exact, &models[0]);
    let short = options.with_search(case.options.with_maximum_iterations(1));
    let mut seen = Vec::new();
    let first = case
        .on(&saddle, &surface, &short, |state| {
            seen.push((state.counts, state.residuals));
        })
        .unwrap();
    assert_eq!(first.status, PathSearchStatus::IterationLimit);
    assert_eq!(seen.len(), 2);
    assert_eq!((seen[0].0.steps, seen[1].0.steps), (0, 1));
    assert_eq!(seen[1], (first.state.counts, first.state.residuals));
    // Another process, with nothing but the values.
    let (points, values) = surface.measured();
    let surface = ModelledSurface::new(&exact, &models[1]);
    surface.remember(points.view(), &values).unwrap();
    let case = Loop {
        start: first.state.path,
        ..case
    };
    let mut asked = Vec::new();
    let rest = case
        .on(&saddle, &surface, &options, |state| {
            asked.push(state.counts.evaluations);
        })
        .unwrap();
    assert!(rest.converged(), "{:?}", rest.status);
    // The path it starts from is known.
    assert_eq!(asked[0], 0);
    assert!(separation(&rest.state.path, &whole.state.path) < 1e-6);
}

#[test]
fn single_nodes_are_measured_before_a_path() {
    let saddle = Saddle::with_well(BEND);
    let case = Loop::fixed(&saddle, 1.2);
    let options = LearnedPathOptions::new(case.options);
    let plain = case.learned(&saddle, &process(), &options);
    for (batches, nodes) in [(1, 1), (2, 2), (4, 1), (4, 4)] {
        let asking = options
            .with_learning_batches(batches)
            .with_learning_batch(nodes);
        let found = case.learned(&saddle, &process(), &asking);
        assert!(found.converged(), "{:?}", found.status);
        assert!(separation(&found.state.path, &plain.state.path) < 1e-6);
    }
    // A model that is sure of itself has nothing to ask.
    let asking = options.with_learning_batches(4);
    let sure = case.learned(&saddle, &Stubborn::poor(), &asking);
    let plain = case.learned(&saddle, &Stubborn::poor(), &options);
    assert_eq!(sure, plain);
    // One that does not say cannot be asked.
    let silent = Stubborn {
        sure: false,
        ..Stubborn::poor()
    };
    let (exact, model) = (weighted(&saddle, &saddle), weighted(&silent, &saddle));
    let surface = ModelledSurface::new(&exact, &model);
    let refused = case.on(&saddle, &surface, &asking, |_| ());
    assert!(matches!(refused, Err(SaddleError::Invalid(_))));
}

/// Just below the crossover temperature the orbit is small, and the curvature
/// that sets the steps comes from the model.
#[test]
fn a_model_finds_an_orbit_of_small_amplitude() {
    let nodes = 40;
    let barrier = |u: f64| {
        let square = u * u;
        [
            square * (0.25 * square - 0.5),
            u * (square - 1.0),
            3.0 * square - 1.0,
        ]
    };
    let saddle = Saddle::on(BEND, barrier);
    let (free, kind) = (Array2::zeros((2, 2)), ReferenceDiscretization::default());
    let ring = RingAction::new(free.view(), kind, 6.4, nodes, RingClosure::Reflected).unwrap();
    let soft = saddle.well().1;
    let swing = |j: usize| ((j as f64 + 0.5) * PI / nodes as f64).cos();
    let size = (0.5 * nodes as f64).sqrt();
    let start: Vec<_> = (0..nodes).map(|j| &soft * (0.05 * swing(j))).collect();
    let normal = Array2::from_shape_fn((2 * nodes, 1), |(i, _)| soft[i % 2] * swing(i / 2) / size);
    let planes = PathConstraints::new(normal, array![0.05 * size]).unwrap();
    let options = RingAmplitudeOptions::default();
    let exact = weighted(&saddle, &saddle);
    let direct = optimize_ring_amplitude(&ring, &start, &planes, &exact, &options, |_| ()).unwrap();
    assert!(direct.converged(), "{:?}", direct.status);
    let process = process();
    let model = weighted(&process, &saddle);
    let surface = ModelledSurface::new(&exact, &model);
    let found = optimize_ring_amplitude(&ring, &start, &planes, &surface, &options, |_| ());
    let found = found.unwrap();
    assert!(found.converged(), "{:?}", found.status);
    let amplitude = |search: &RingAmplitudeSearch| search.samples[search.selected].amplitude / size;
    assert!((amplitude(&found) - amplitude(&direct)).abs() < 1e-6);
    let apart = separation(&found.solution().path, &direct.solution().path);
    assert!(apart < 1e-6, "{apart}");
    assert!(amplitude(&found) > 0.1);
}

#[test]
fn unusable_searches_on_a_model_are_refused() {
    let saddle = Saddle::with_well(BEND);
    let (exact, poor) = (weighted(&saddle, &saddle), Stubborn::poor());
    let model = weighted(&poor, &saddle);
    let surface = ModelledSurface::new(&exact, &model);
    let case = Loop::fixed(&saddle, 1.0);
    let good = LearnedPathOptions::new(case.options);
    for options in [
        good.with_radius(0.0),
        good.with_radius(f64::NAN),
        good.with_radius(f64::INFINITY),
        good.with_model_iterations(0),
        good.with_proposals(0),
        good.with_learning_batch(0),
        good.with_search(case.options.with_maximum_displacement(1.0)),
        good.with_search(case.options.with_force_tolerance(0.0)),
    ] {
        let refused = case.on(&saddle, &surface, &options, |_| ());
        assert!(
            matches!(refused, Err(SaddleError::Invalid(_))),
            "{options:?}"
        );
    }
    let ring = Ring::new(&saddle, 10, RingClosure::Reflected, 1.0);
    let good = LearnedPathOptions::new(ring.options);
    for options in [
        good.with_radius(-1.0),
        good.with_search(ring.options.with_refine_above(0.5)),
        good.with_search(ring.options.with_maximum_displacement(1.0)),
    ] {
        let (action, start) = (&ring.action, &ring.start);
        let refused = optimize_learned_ring(action, start, None, &surface, &options, |_| ());
        assert!(
            matches!(refused, Err(SaddleError::Invalid(_))),
            "{options:?}"
        );
    }
    assert_eq!(surface.evaluations(), 0);
}
