//! A surface that hands back arrays of another size gets an error that names
//! the array and both sizes, whichever search asks it.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rginstanton::{
    BandSurface, CalibratedModel, FixedEnergySeed, FixedEnergyTrajectory, LearnedSurface,
    LineNebConfig, LineNebSession, LinebConfig, LinebSession, MassMetric, Masses, MeasuredBand,
    ModelledSurface, PathSurface, PointSurface, SaddleError, SurfaceVariance, WeightedSurface,
    fixed_energy_mep_seed,
};

/// `1 - x^2 / 2 + y^2 / 2`, with so many entries more or less than were asked.
#[derive(Clone, Copy, Default)]
struct Barrier {
    points: isize,
    components: isize,
    products: isize,
    hessians: isize,
    order: isize,
    modes: isize,
    energy_variances: isize,
    gradient_variances: isize,
    distances: isize,
}

const RIGHT: Barrier = Barrier {
    points: 0,
    components: 0,
    products: 0,
    hessians: 0,
    order: 0,
    modes: 0,
    energy_variances: 0,
    gradient_variances: 0,
    distances: 0,
};

fn off(size: usize, by: isize) -> usize {
    size.checked_add_signed(by).unwrap()
}

impl Barrier {
    fn value(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let gradient = |c| [-x[0], x[1], 0.0][c];
        (
            1.0 - 0.5 * x[0] * x[0] + 0.5 * x[1] * x[1],
            Array1::from_shape_fn(off(2, self.components), gradient),
        )
    }
}

impl PointSurface for Barrier {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok(self.value(x))
    }

    fn eval_batch(&self, points: ArrayView2<f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        let n = points.nrows();
        Ok((0..off(n, self.points))
            .map(|row| self.value(points.row(row % n)))
            .collect())
    }

    fn hessian_vector(
        &self,
        _: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let product = |c| [-v[0], v[1], 0.0][c];
        Ok(Some(Array1::from_shape_fn(off(2, self.products), product)))
    }

    fn excluded_modes(&self, _: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        let components = off(2, self.modes);
        Ok(Array2::zeros((components.min(1), components)))
    }
}

impl BandSurface for Barrier {
    fn eval(
        &self,
        x: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let n = x.nrows();
        *energies = Array1::from_shape_fn(off(n, self.points), |i| self.value(x.row(i % n)).0);
        *gradients = Array2::from_shape_fn((off(n, self.order), off(2, self.components)), |at| {
            self.value(x.row(at.0 % n)).1[at.1]
        });
        Ok(())
    }
}

impl PathSurface for Barrier {
    fn search_hessians(&self, x: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(vec![
            Array2::eye(off(2, self.order));
            off(x.nrows(), self.hessians)
        ])
    }
}

impl LearnedSurface for Barrier {
    fn learn(
        &self,
        _: ArrayView2<'_, f64>,
        _: &[(f64, Array1<f64>)],
        _: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        Ok(())
    }

    fn variances(&self, x: ArrayView2<'_, f64>) -> Result<Option<SurfaceVariance>, SaddleError> {
        Ok(Some(SurfaceVariance {
            energies: Array1::ones(off(x.nrows(), self.energy_variances)),
            gradients: Array2::ones((x.nrows(), off(2, self.gradient_variances))),
        }))
    }

    fn covariance(&self, x: ArrayView2<'_, f64>) -> Result<Option<Array2<f64>>, SaddleError> {
        Ok(Some(Array2::eye(off(3 * x.nrows(), self.order))))
    }

    fn distances(&self, x: ArrayView2<'_, f64>) -> Result<Option<Array1<f64>>, SaddleError> {
        Ok(Some(Array1::ones(off(x.nrows(), self.distances))))
    }
}

/// The message of a refusal for the shape, and of nothing else.
fn refusal<T>(result: Result<T, SaddleError>) -> String {
    match result {
        Err(SaddleError::Shape(message)) => message,
        Err(other) => panic!("another error: {other}"),
        Ok(_) => panic!("accepted"),
    }
}

fn band() -> Array2<f64> {
    Array2::from_shape_fn((5, 2), |(i, c)| [-1.2 + 0.6 * i as f64, 0.1][c])
}

/// The ways a band can come back wrong, and what is said about them.
fn wrong_bands() -> Vec<(Barrier, &'static str)> {
    let energies = |points| Barrier { points, ..RIGHT };
    let rows = |order| Barrier { order, ..RIGHT };
    let columns = |components| Barrier {
        components,
        ..RIGHT
    };
    vec![
        (
            energies(-1),
            "surface energies of a band: expected 5 values, received 4",
        ),
        (
            energies(1),
            "surface energies of a band: expected 5 values, received 6",
        ),
        (
            rows(-1),
            "surface gradients of a band: expected 5 by 2 values, received 4 by 2",
        ),
        (
            rows(1),
            "surface gradients of a band: expected 5 by 2 values, received 6 by 2",
        ),
        (
            columns(-1),
            "surface gradients of a band: expected 5 by 2 values, received 5 by 1",
        ),
        (
            columns(1),
            "surface gradients of a band: expected 5 by 2 values, received 5 by 3",
        ),
    ]
}

#[test]
fn a_line_neb_step_refuses_a_band_of_another_size_and_goes_on_after_it() {
    let config = LineNebConfig::default()
        .with_energy(0.2)
        .with_masses(array![1.0, 1.0]);
    for (surface, expected) in wrong_bands() {
        let mut session = LineNebSession::new(config.clone(), band()).unwrap();
        assert_eq!(refusal(session.step(&surface)), expected);
        assert_eq!(refusal(MeasuredBand::measure(&surface, band())), expected);
        assert_eq!(session.positions(), band());

        let mut other = LineNebSession::new(config.clone(), band()).unwrap();
        let action = session.step(&RIGHT).unwrap().action;
        assert_eq!(action, other.step(&RIGHT).unwrap().action);
        assert_eq!(session.positions(), other.positions());
    }
}

#[test]
fn one_image_at_a_time_is_checked_too() {
    let masses = array![1.0, 1.0];
    let narrow = Barrier {
        components: -1,
        ..RIGHT
    };
    let expected = "surface gradients of a band: expected 1 by 2 values, received 1 by 1";
    // `ndarray` would stretch the one column over both coordinates.
    let path = FixedEnergyTrajectory::from_images(&narrow, &band(), masses.view());
    assert_eq!(refusal(path), expected);

    let seed = FixedEnergySeed::default()
        .with_saddle_energy(1.0)
        .with_target_energy(0.5);
    let descend = |surface: &Barrier| {
        fixed_energy_mep_seed(
            surface,
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
            masses.view(),
            seed,
        )
    };
    assert!(descend(&RIGHT).is_ok());
    assert_eq!(refusal(descend(&narrow)), expected);
    let two = Barrier { points: 1, ..RIGHT };
    assert_eq!(
        refusal(descend(&two)),
        "surface energies of a band: expected 1 values, received 2"
    );
}

#[test]
fn the_fixed_energy_solver_refuses_a_batch_of_another_size() {
    let session = || {
        let masses = Masses::coordinates(array![1.0, 1.0].view()).unwrap();
        LinebSession::new(LinebConfig::new(1e-3, 1e-3), masses, band(), 0.2).unwrap()
    };
    assert!(session().step(&RIGHT).is_ok());
    for (surface, expected) in [
        (
            Barrier { points: 1, ..RIGHT },
            "surface energies and gradients of a batch: expected 5 points, received 6",
        ),
        (
            Barrier {
                components: -1,
                ..RIGHT
            },
            "surface gradient",
        ),
    ] {
        let message = refusal(session().step(&surface));
        assert!(message.starts_with(expected), "{message}");
    }
}

#[test]
fn every_wrapper_refuses_what_its_surface_or_model_gets_wrong() {
    let metric = MassMetric::unit(2).unwrap();
    let origin = array![0.0, 0.0];
    let x = array![[0.1, 0.2], [0.3, 0.4]];
    let (one, v) = (x.row(0), array![1.0, 0.0]);

    let weighted = |surface: &Barrier, ask: &dyn Fn(&WeightedSurface<'_, Barrier>) -> String| {
        ask(&WeightedSurface::new(surface, &metric, origin.view(), 0.0).unwrap())
    };
    let batch = |points| {
        weighted(&Barrier { points, ..RIGHT }, &|s| {
            refusal(s.eval_batch(x.view()))
        })
    };
    let about = "surface energies and gradients of a batch: expected 2 points, received";
    assert_eq!(batch(-1), format!("{about} 1"));
    assert_eq!(batch(1), format!("{about} 3"));

    let wrong = Barrier {
        components: -1,
        products: -1,
        hessians: 1,
        order: 1,
        modes: 1,
        energy_variances: 1,
        distances: 1,
        ..RIGHT
    };
    for (ask, expected) in [
        (
            (&|s: &WeightedSurface<'_, Barrier>| refusal(s.eval(one)))
                as &dyn Fn(&WeightedSurface<'_, Barrier>) -> String,
            "surface gradient: expected 2 components, received 1",
        ),
        (
            &|s| refusal(s.eval_batch(x.view())),
            "surface gradient at point 0 of a batch: expected 2 components, received 1",
        ),
        (
            &|s| refusal(s.hessian_vector(one, v.view())),
            "Hessian-vector product of a surface: expected 2 components, received 1",
        ),
        (
            &|s| refusal(s.excluded_modes(one)),
            "excluded modes of a surface: expected 2 components, received 3",
        ),
        (
            &|s| refusal(s.search_hessians(x.view())),
            "search Hessians of a surface: expected 2 matrices, received 3",
        ),
        (
            &|s| refusal(s.variances(x.view())),
            "energy variances of a model: expected 2 values, received 3",
        ),
        (
            &|s| refusal(s.covariance(x.view())),
            "covariance of the energies and gradients at 2 points in 2 coordinates: \
             expected 6 by 6 values, received 7 by 7",
        ),
        (
            &|s| refusal(s.distances(x.view())),
            "distances of a model: expected 2 values, received 3",
        ),
    ] {
        assert_eq!(weighted(&wrong, ask), expected);
    }
    let no_modes = Barrier { modes: -2, ..RIGHT };
    weighted(&no_modes, &|s| {
        assert_eq!(s.excluded_modes(one).unwrap().dim(), (0, 2));
        String::new()
    });
    let wide = Barrier {
        order: 1,
        gradient_variances: 1,
        ..RIGHT
    };
    assert_eq!(
        weighted(&wide, &|s| refusal(s.search_hessians(x.view()))),
        "search Hessian at point 0: expected 2 by 2 values, received 3 by 3"
    );
    assert_eq!(
        weighted(&wide, &|s| refusal(s.variances(x.view()))),
        "gradient variances of a model: expected 2 by 2 values, received 2 by 3"
    );

    let more = Barrier { points: 1, ..RIGHT };
    let calibrated = CalibratedModel::new(
        &more,
        origin.clone(),
        (1.0, Array1::zeros(2)),
        Array2::eye(2),
    )
    .unwrap();
    assert_eq!(
        refusal(calibrated.eval_batch(x.view())),
        format!("{about} 3")
    );
    let modelled = ModelledSurface::new(&more, &RIGHT);
    assert_eq!(refusal(modelled.eval_batch(x.view())), format!("{about} 3"));
}
