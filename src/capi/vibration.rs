//! C ABI for the levels of anharmonic vibrations.

use std::ffi::c_void;
use std::ptr;
use std::slice;

use ndarray::{Array1, ArrayView1, ArrayView2};

use super::stencil::{clear_last_error, fail, set_last_error};
use super::{
    RGINSTANTON_INVALID_PARAMETER, RGINSTANTON_NULL_REPORT, RGINSTANTON_NULL_SURFACE,
    RGINSTANTON_OK,
};
use crate::SaddleError;
use crate::vibration::{
    Coordinate, LogPartition, Vibration, VibrationGrid, VibrationLevel, VibrationLevels,
    VibrationOptions, VibrationPotential, VibrationStates,
};

pub const RGINSTANTON_COORDINATE_LINE: i32 = 0;
pub const RGINSTANTON_COORDINATE_PERIODIC: i32 = 1;
pub const RGINSTANTON_COORDINATE_PLANE: i32 = 2;

/// One coordinate of a vibration (ABI 1.0).
///
/// Field order matches `rginstanton_coordinate_t` in `include/rginstanton.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RginstantonCoordinate {
    /// [`RGINSTANTON_COORDINATE_LINE`], [`RGINSTANTON_COORDINATE_PERIODIC`] or
    /// [`RGINSTANTON_COORDINATE_PLANE`].
    pub kind: i32,
    /// Lower end, which is zero for a plane.
    pub from: f64,
    /// Upper end, or the radius of a plane.
    pub to: f64,
    /// Mass, or moment of inertia of an angle.
    pub mass: f64,
}

/// The energies of `n_places` places, `n_coordinates` numbers each, row-major.
pub type RginstantonPotentialFn = extern "C" fn(*mut c_void, i64, i64, *const f64, *mut f64) -> i32;

/// [`VibrationOptions`] for C (ABI 1.0). Start from
/// [`rginstanton_vibration_options_default`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RginstantonVibrationOptions {
    /// Zero takes the default of [`VibrationOptions::tolerance`].
    pub tolerance: f64,
    /// [`VibrationOptions::end_width`].
    pub end_width: f64,
    /// [`VibrationOptions::end_error`].
    pub end_error: f64,
    /// [`VibrationOptions::end_weight`].
    pub end_weight: f64,
    /// [`VibrationOptions::max_points`].
    pub max_points: i64,
    /// [`VibrationOptions::max_levels`].
    pub max_levels: i64,
    /// [`VibrationOptions::dense_points`].
    pub dense_points: i64,
    /// Nonzero keeps the waves of the levels.
    pub states: i32,
}

/// Coordinates and potential of a vibration (ABI 1.0).
///
/// The potential is `potential`, or without it the `energies` at the points of the
/// grid with `counts`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RginstantonVibration {
    /// Number of coordinates, one to three.
    pub n_coordinates: i64,
    /// The coordinates.
    pub coordinates: *const RginstantonCoordinate,
    /// Planck's constant over `2 pi`.
    pub hbar: f64,
    /// Options, or null for the defaults.
    pub options: *const RginstantonVibrationOptions,
    /// Potential at places that are chosen here, or null.
    pub potential: Option<RginstantonPotentialFn>,
    /// Passed to `potential`.
    pub user: *mut c_void,
    /// Number of points of each coordinate, or null.
    pub counts: *const i64,
    /// Energy at each point of this grid, or null.
    pub energies: *const f64,
}

/// [`VibrationLevel`] for C (ABI 1.0).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RginstantonVibrationLevel {
    /// [`VibrationLevel::energy`].
    pub energy: f64,
    /// [`VibrationLevel::error`].
    pub error: f64,
    /// [`VibrationLevel::range_error`].
    pub range_error: f64,
    /// [`VibrationLevel::momentum`].
    pub momentum: i64,
    /// [`VibrationLevel::degeneracy`].
    pub degeneracy: i64,
}

/// [`LogPartition`] for C (ABI 1.0).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RginstantonLogPartition {
    /// [`LogPartition::value`].
    pub value: f64,
    /// [`LogPartition::error`].
    pub error: f64,
    /// [`LogPartition::ground`].
    pub ground: RginstantonVibrationLevel,
    /// [`LogPartition::states`].
    pub states: i64,
    /// [`LogPartition::end_weight`].
    pub end_weight: f64,
    /// [`LogPartition::evaluations`].
    pub evaluations: i64,
}

/// Levels that a request found. C has a pointer to it only.
pub struct RginstantonVibrationLevels(VibrationLevels);

/// Density of a partition function on its grid. C has a pointer to it only.
pub struct RginstantonVibrationDensity {
    counts: Vec<usize>,
    values: Array1<f64>,
}

fn as_i64(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn count(value: i64, what: &str) -> Result<usize, SaddleError> {
    usize::try_from(value)
        .map_err(|_| SaddleError::Invalid(format!("{what} has to be zero or more, not {value}")))
}

fn status(result: Result<(), SaddleError>) -> i32 {
    match result {
        Ok(()) => RGINSTANTON_OK,
        Err(error) => fail(&error),
    }
}

fn null(what: &str) -> i32 {
    set_last_error(&format!("{what} is null"));
    RGINSTANTON_NULL_REPORT
}

impl From<&VibrationLevel> for RginstantonVibrationLevel {
    fn from(own: &VibrationLevel) -> Self {
        Self {
            energy: own.energy,
            error: own.error,
            range_error: own.range_error,
            momentum: as_i64(own.momentum),
            degeneracy: as_i64(own.degeneracy),
        }
    }
}

fn options_from_c(own: &RginstantonVibrationOptions) -> Result<VibrationOptions, SaddleError> {
    Ok(VibrationOptions::default()
        .with_tolerance((own.tolerance != 0.0).then_some(own.tolerance))
        .with_end_width(own.end_width)
        .with_end_error(own.end_error)
        .with_end_weight(own.end_weight)
        .with_max_points(count(own.max_points, "max_points")?)
        .with_max_levels(count(own.max_levels, "max_levels")?)
        .with_dense_points(count(own.dense_points, "dense_points")?)
        .with_states(own.states != 0))
}

unsafe fn coordinates_from_c(
    n_coordinates: i64,
    coordinates: *const RginstantonCoordinate,
) -> Result<Vec<Coordinate>, SaddleError> {
    let number = count(n_coordinates, "the number of coordinates")?;
    if coordinates.is_null() || !(1..=3).contains(&number) {
        return Err(SaddleError::Invalid(
            "a vibration needs one to three coordinates".into(),
        ));
    }
    // SAFETY: the caller gives this number of coordinates.
    unsafe { slice::from_raw_parts(coordinates, number) }
        .iter()
        .map(|own| match own.kind {
            RGINSTANTON_COORDINATE_LINE => Ok(Coordinate::line(own.from, own.to, own.mass)),
            RGINSTANTON_COORDINATE_PERIODIC => Ok(Coordinate::periodic(own.from, own.to, own.mass)),
            RGINSTANTON_COORDINATE_PLANE if own.from == 0.0 => {
                Ok(Coordinate::plane(own.to, own.mass))
            }
            RGINSTANTON_COORDINATE_PLANE => Err(SaddleError::Invalid(format!(
                "a plane goes from zero to its radius, not from {}",
                own.from
            ))),
            other => Err(SaddleError::Invalid(format!(
                "there is no kind {other} of a coordinate"
            ))),
        })
        .collect()
}

unsafe fn counts_from_c(counts: *const i64, number: usize) -> Result<Vec<usize>, SaddleError> {
    // SAFETY: the caller gives one count for each coordinate.
    unsafe { slice::from_raw_parts(counts, number) }
        .iter()
        .map(|own| count(*own, "a number of points"))
        .collect()
}

/// Runs `with` on the vibration and its potential.
unsafe fn run<T>(
    own: *const RginstantonVibration,
    states: Option<bool>,
    with: impl FnOnce(&Vibration, VibrationPotential<'_>) -> Result<T, SaddleError>,
) -> Result<T, i32> {
    clear_last_error();
    if own.is_null() {
        set_last_error("the vibration is null");
        return Err(RGINSTANTON_INVALID_PARAMETER);
    }
    // SAFETY: the pointers of the vibration are valid for the call.
    unsafe {
        let own = &*own;
        let coordinates =
            coordinates_from_c(own.n_coordinates, own.coordinates).map_err(|error| fail(&error))?;
        let mut options = match own.options.as_ref() {
            Some(options) => options_from_c(options).map_err(|error| fail(&error))?,
            None => VibrationOptions::default(),
        };
        if let Some(states) = states {
            options.states = states;
        }
        let vibration = Vibration::new(&coordinates, own.hbar)
            .map_err(|error| fail(&error))?
            .with_options(options);
        let result = if let Some(potential) = own.potential {
            let mut of = |places: ArrayView2<f64>| {
                let mut energies = Array1::from_elem(places.nrows(), f64::NAN);
                let places = places.as_standard_layout();
                let rc = potential(
                    own.user,
                    as_i64(places.nrows()),
                    as_i64(places.ncols()),
                    places.as_ptr(),
                    energies.as_mut_ptr(),
                );
                if rc != 0 {
                    return Err(SaddleError::Surface(format!("host callback rc={rc}")));
                }
                Ok(energies)
            };
            with(&vibration, VibrationPotential::Function(&mut of))
        } else {
            if own.counts.is_null() || own.energies.is_null() {
                set_last_error("a vibration needs a potential, or counts with energies");
                return Err(RGINSTANTON_NULL_SURFACE);
            }
            let counts =
                counts_from_c(own.counts, coordinates.len()).map_err(|error| fail(&error))?;
            let number = VibrationGrid::new(&coordinates, &counts)
                .map_err(|error| fail(&error))?
                .len();
            let potential = VibrationPotential::Values {
                counts: &counts,
                energies: slice::from_raw_parts(own.energies, number),
            };
            with(&vibration, potential)
        };
        result.map_err(|error| fail(&error))
    }
}

/// Fill `out` with the default options (ABI 1.0).
///
/// # Safety
/// `out` must be a valid writable pointer or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_options_default(
    out: *mut RginstantonVibrationOptions,
) -> i32 {
    if out.is_null() {
        return RGINSTANTON_INVALID_PARAMETER;
    }
    let own = VibrationOptions::default();
    // SAFETY: non-null writable options.
    unsafe {
        *out = RginstantonVibrationOptions {
            tolerance: own.tolerance.unwrap_or(0.0),
            end_width: own.end_width,
            end_error: own.end_error,
            end_weight: own.end_weight,
            max_points: as_i64(own.max_points),
            max_levels: as_i64(own.max_levels),
            dense_points: as_i64(own.dense_points),
            states: i32::from(own.states),
        };
    }
    RGINSTANTON_OK
}

unsafe fn levels(
    vibration: *const RginstantonVibration,
    out: *mut *mut RginstantonVibrationLevels,
    with: impl FnOnce(&Vibration, VibrationPotential<'_>) -> Result<VibrationLevels, SaddleError>,
) -> i32 {
    if out.is_null() {
        return null("the output of the levels");
    }
    // SAFETY: a writable output and a vibration that is valid for the call.
    unsafe {
        *out = ptr::null_mut();
        match run(vibration, None, with) {
            Ok(found) => {
                *out = Box::into_raw(Box::new(RginstantonVibrationLevels(found)));
                RGINSTANTON_OK
            }
            Err(status) => status,
        }
    }
}

/// The levels of the lowest `count` states, as [`Vibration::lowest`] gives them
/// (ABI 1.0). Free them with [`rginstanton_vibration_levels_free`].
///
/// # Safety
/// The pointers of `vibration` must be valid for the call, and `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_lowest(
    vibration: *const RginstantonVibration,
    count: i64,
    out: *mut *mut RginstantonVibrationLevels,
) -> i32 {
    // SAFETY: as this function.
    unsafe {
        levels(vibration, out, |own, potential| {
            own.lowest(potential, self::count(count, "the number of levels")?)
        })
    }
}

/// All levels below `energy`, as [`Vibration::below`] gives them (ABI 1.0). Free them
/// with [`rginstanton_vibration_levels_free`].
///
/// # Safety
/// The pointers of `vibration` must be valid for the call, and `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_below(
    vibration: *const RginstantonVibration,
    energy: f64,
    out: *mut *mut RginstantonVibrationLevels,
) -> i32 {
    // SAFETY: as this function.
    unsafe {
        levels(vibration, out, |own, potential| {
            own.below(potential, energy)
        })
    }
}

/// Free levels. Null is allowed.
///
/// # Safety
/// `levels` must come from this library and must not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_levels_free(
    levels: *mut RginstantonVibrationLevels,
) {
    if !levels.is_null() {
        // SAFETY: it came from `Box::into_raw`.
        drop(unsafe { Box::from_raw(levels) });
    }
}

/// Number of levels, or zero for null.
///
/// # Safety
/// `levels` must come from this library or be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_levels_len(
    levels: *const RginstantonVibrationLevels,
) -> i64 {
    // SAFETY: valid or null.
    unsafe { levels.as_ref() }.map_or(0, |own| as_i64(own.0.levels.len()))
}

/// Number of points of the last grid, or zero for null.
///
/// # Safety
/// `levels` must come from this library or be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_levels_points(
    levels: *const RginstantonVibrationLevels,
) -> i64 {
    // SAFETY: valid or null.
    unsafe { levels.as_ref() }.map_or(0, |own| as_i64(own.0.counts.iter().product()))
}

/// Places where the potential was taken, or zero for null.
///
/// # Safety
/// `levels` must come from this library or be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_levels_evaluations(
    levels: *const RginstantonVibrationLevels,
) -> i64 {
    // SAFETY: valid or null.
    unsafe { levels.as_ref() }.map_or(0, |own| as_i64(own.0.evaluations))
}

/// Copy the levels in ascending order.
///
/// # Safety
/// `out` must hold as many levels as [`rginstanton_vibration_levels_len`] tells.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_levels_copy(
    levels: *const RginstantonVibrationLevels,
    out: *mut RginstantonVibrationLevel,
) -> i32 {
    // SAFETY: valid or null, and a large enough output.
    unsafe {
        let Some(own) = levels.as_ref().filter(|_| !out.is_null()) else {
            return null("the levels or their output");
        };
        for (place, level) in own.0.levels.iter().enumerate() {
            *out.add(place) = level.into();
        }
    }
    RGINSTANTON_OK
}

/// Copy the number of points of each coordinate of the last grid.
///
/// # Safety
/// `counts` must hold a number for each coordinate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_levels_counts(
    levels: *const RginstantonVibrationLevels,
    counts: *mut i64,
) -> i32 {
    // SAFETY: valid or null, and a large enough output.
    unsafe {
        let Some(own) = levels.as_ref().filter(|_| !counts.is_null()) else {
            return null("the levels or the output of the counts");
        };
        for (axis, count) in own.0.counts.iter().enumerate() {
            *counts.add(axis) = as_i64(*count);
        }
    }
    RGINSTANTON_OK
}

fn states(own: &RginstantonVibrationLevels) -> Result<&VibrationStates, SaddleError> {
    (own.0.states.as_ref()).ok_or_else(|| {
        SaddleError::Invalid("the levels have no waves: set states in their options".into())
    })
}

/// Copy the waves at the points of the last grid, a row for each point and a column
/// for each level.
///
/// # Safety
/// `out` must hold the number of points times the number of levels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_levels_waves(
    levels: *const RginstantonVibrationLevels,
    out: *mut f64,
) -> i32 {
    clear_last_error();
    // SAFETY: valid or null, and a large enough output.
    unsafe {
        let Some(own) = levels.as_ref().filter(|_| !out.is_null()) else {
            return null("the levels or the output of the waves");
        };
        status(states(own).map(|states| {
            for (place, value) in states.waves().iter().enumerate() {
                *out.add(place) = *value;
            }
        }))
    }
}

/// The waves at `n_places` other places, as [`VibrationStates::at`] gives them.
///
/// # Safety
/// `places` must hold `n_places` rows with a number for each coordinate, and `out`
/// `n_places` rows with a number for each level.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_levels_waves_at(
    levels: *const RginstantonVibrationLevels,
    n_places: i64,
    places: *const f64,
    out: *mut f64,
) -> i32 {
    clear_last_error();
    // SAFETY: valid or null, and buffers of these sizes.
    unsafe {
        let Some(own) = levels
            .as_ref()
            .filter(|_| !places.is_null() && !out.is_null())
        else {
            return null("the levels, the places or the output of the waves");
        };
        let copied = || {
            let states = states(own)?;
            let shape = (count(n_places, "the number of places")?, own.0.counts.len());
            let places = ArrayView2::from_shape(
                shape,
                slice::from_raw_parts(places, shape.0.saturating_mul(shape.1)),
            )
            .map_err(|error| SaddleError::Shape(error.to_string()))?;
            for (place, value) in states.at(places)?.iter().enumerate() {
                *out.add(place) = *value;
            }
            Ok(())
        };
        status(copied())
    }
}

/// The elements between the states of two results on one grid, as
/// [`VibrationStates::elements`] gives them. A null `diagonal` gives the overlaps.
///
/// # Safety
/// `diagonal` must be null or hold a value for each point of the grid, and `out` a row for
/// each level of `levels` with a number for each level of `others`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_levels_elements(
    levels: *const RginstantonVibrationLevels,
    others: *const RginstantonVibrationLevels,
    diagonal: *const f64,
    out: *mut f64,
) -> i32 {
    clear_last_error();
    // SAFETY: valid or null, and buffers of these sizes.
    unsafe {
        let (Some(own), Some(others), false) = (levels.as_ref(), others.as_ref(), out.is_null())
        else {
            return null("the levels or the output of the elements");
        };
        let copied = || {
            let own = states(own)?;
            let diagonal = (!diagonal.is_null())
                .then(|| ArrayView1::from(slice::from_raw_parts(diagonal, own.grid().len())));
            for (place, value) in (own.elements(states(others)?, diagonal)?.iter()).enumerate() {
                *out.add(place) = *value;
            }
            Ok(())
        };
        status(copied())
    }
}

/// `ln Q` of all levels at a temperature, as [`Vibration::log_partition`] gives it
/// (ABI 1.0).
///
/// A `density` that is not null receives the density on the last grid. Free it with
/// [`rginstanton_vibration_density_free`].
///
/// # Safety
/// The pointers of `vibration` must be valid for the call, `out` writable, and `density`
/// writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_log_partition(
    vibration: *const RginstantonVibration,
    temperature: f64,
    boltzmann: f64,
    out: *mut RginstantonLogPartition,
    density: *mut *mut RginstantonVibrationDensity,
) -> i32 {
    if out.is_null() {
        return null("the output of the partition function");
    }
    // SAFETY: writable outputs and a vibration that is valid for the call.
    unsafe {
        if let Some(density) = density.as_mut() {
            *density = ptr::null_mut();
        }
        let found = run(vibration, Some(!density.is_null()), |own, potential| {
            own.log_partition(potential, temperature, boltzmann)
        });
        let found: LogPartition = match found {
            Ok(found) => found,
            Err(status) => return status,
        };
        *out = RginstantonLogPartition {
            value: found.value,
            error: found.error,
            ground: (&found.ground).into(),
            states: as_i64(found.states),
            end_weight: found.end_weight,
            evaluations: as_i64(found.evaluations),
        };
        if let (Some(density), Some(values)) = (density.as_mut(), found.density) {
            *density = Box::into_raw(Box::new(RginstantonVibrationDensity {
                counts: found.grid.counts(),
                values,
            }));
        }
    }
    RGINSTANTON_OK
}

/// Number of points of a density, or zero for null.
///
/// # Safety
/// `density` must come from this library or be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_density_points(
    density: *const RginstantonVibrationDensity,
) -> i64 {
    // SAFETY: valid or null.
    unsafe { density.as_ref() }.map_or(0, |own| as_i64(own.values.len()))
}

/// Copy a density and the number of points of each coordinate of its grid. Either output
/// can be null.
///
/// # Safety
/// `counts` must be null or hold a number for each coordinate, and `values` null or one for
/// each point.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_density_copy(
    density: *const RginstantonVibrationDensity,
    counts: *mut i64,
    values: *mut f64,
) -> i32 {
    // SAFETY: valid or null, and large enough outputs.
    unsafe {
        let Some(own) = density.as_ref() else {
            return null("the density");
        };
        if !counts.is_null() {
            for (axis, count) in own.counts.iter().enumerate() {
                *counts.add(axis) = as_i64(*count);
            }
        }
        if !values.is_null() {
            for (place, value) in own.values.iter().enumerate() {
                *values.add(place) = *value;
            }
        }
    }
    RGINSTANTON_OK
}

/// Free a density. Null is allowed.
///
/// # Safety
/// `density` must come from this library and must not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_density_free(
    density: *mut RginstantonVibrationDensity,
) {
    if !density.is_null() {
        // SAFETY: it came from `Box::into_raw`.
        drop(unsafe { Box::from_raw(density) });
    }
}

/// Points and weights of a product grid, as [`VibrationGrid`] has them (ABI 1.0). Either
/// output can be null.
///
/// # Safety
/// `coordinates` and `counts` must hold `n_coordinates` values. `points` must be null or
/// hold a row with a number for each coordinate for each point, and `weights` null or one
/// number for each point, where the number of points is the product of `counts`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_grid(
    n_coordinates: i64,
    coordinates: *const RginstantonCoordinate,
    counts: *const i64,
    points: *mut f64,
    weights: *mut f64,
) -> i32 {
    clear_last_error();
    if counts.is_null() {
        return null("the number of points of each coordinate");
    }
    // SAFETY: buffers of these sizes.
    unsafe {
        let filled = || {
            let coordinates = coordinates_from_c(n_coordinates, coordinates)?;
            let grid =
                VibrationGrid::new(&coordinates, &counts_from_c(counts, coordinates.len())?)?;
            if !points.is_null() {
                for (place, value) in grid.points().iter().enumerate() {
                    *points.add(place) = *value;
                }
            }
            if !weights.is_null() {
                for (place, value) in grid.weights().iter().enumerate() {
                    *weights.add(place) = *value;
                }
            }
            Ok(())
        };
        status(filled())
    }
}

/// Kinetic energy between the points of one coordinate, as [`VibrationGrid::kinetic`]
/// gives it (ABI 1.0).
///
/// # Safety
/// `coordinate` must be valid and `out` hold `count` rows of `count` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_kinetic(
    coordinate: *const RginstantonCoordinate,
    count: i64,
    momentum: i64,
    hbar: f64,
    out: *mut f64,
) -> i32 {
    // SAFETY: as this function.
    unsafe {
        matrix(coordinate, count, out, |grid| {
            grid.kinetic(0, self::count(momentum, "an angular momentum")?, hbar)
        })
    }
}

/// First derivative between the points of one coordinate, as
/// [`VibrationGrid::derivative`] gives it (ABI 1.0).
///
/// # Safety
/// `coordinate` must be valid and `out` hold `count` rows of `count` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_vibration_derivative(
    coordinate: *const RginstantonCoordinate,
    count: i64,
    out: *mut f64,
) -> i32 {
    // SAFETY: as this function.
    unsafe { matrix(coordinate, count, out, |grid| grid.derivative(0)) }
}

unsafe fn matrix(
    coordinate: *const RginstantonCoordinate,
    count: i64,
    out: *mut f64,
    of: impl FnOnce(&VibrationGrid) -> Result<ndarray::Array2<f64>, SaddleError>,
) -> i32 {
    clear_last_error();
    if out.is_null() {
        return null("the output of the matrix");
    }
    // SAFETY: one coordinate, and a square output.
    unsafe {
        let filled = || {
            let coordinates = coordinates_from_c(1, coordinate)?;
            let count = self::count(count, "a number of points")?;
            let grid = VibrationGrid::new(&coordinates, &[count])?;
            for (place, value) in of(&grid)?.iter().enumerate() {
                *out.add(place) = *value;
            }
            Ok(())
        };
        status(filled())
    }
}
