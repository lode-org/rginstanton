//! The text format of the reference values and the comparison with them.
use std::collections::BTreeMap;

use ndarray::{Array1, Array2};
use rginstanton::Inertia;

/// What one reference program wrote, by key.
pub struct Reference(BTreeMap<&'static str, Array2<f64>>);

impl Reference {
    pub fn parse(text: &'static str) -> Self {
        let line = |line: &'static str| {
            let mut fields = line.split(' ');
            let key = fields.next().unwrap();
            let rows = fields.next().unwrap().parse().unwrap();
            let columns = fields.next().unwrap().parse().unwrap();
            let entries = fields.map(|v| v.parse().unwrap()).collect();
            let value = Array2::from_shape_vec((rows, columns), entries).unwrap();
            (key, value)
        };
        Self(text.lines().map(line).collect())
    }

    pub fn has(&self, key: &str) -> bool {
        self.0.contains_key(key)
    }

    pub fn matrix(&self, key: &str) -> Array2<f64> {
        let found = self.0.get(key);
        found.unwrap_or_else(|| panic!("no value {key}")).clone()
    }

    /// The entries row by row.
    pub fn vector(&self, key: &str) -> Array1<f64> {
        self.matrix(key).into_iter().collect()
    }

    pub fn number(&self, key: &str) -> f64 {
        let value = self.matrix(key);
        assert_eq!(value.dim(), (1, 1), "{key} is not one number");
        value[(0, 0)]
    }

    /// One vector per row.
    pub fn rows(&self, key: &str) -> Vec<Array1<f64>> {
        self.matrix(key)
            .rows()
            .into_iter()
            .map(|r| r.to_owned())
            .collect()
    }
}

/// Whether `found` has the signs of the value `KEY.inertia`.
pub fn check_inertia(values: &Reference, key: &str, found: Inertia) {
    let found = [found.positive, found.negative, found.zero].map(|n| n as f64);
    let expected = values.vector(&format!("{key}.inertia"));
    assert_eq!(found.as_slice(), expected.as_slice().unwrap(), "{key}");
}

/// Compares one unit with its reference values and reports the largest
/// difference it met.
pub struct Unit<'a> {
    name: &'static str,
    values: &'a Reference,
    tolerance: f64,
    count: usize,
    largest: f64,
    place: String,
}

impl<'a> Unit<'a> {
    pub fn new(name: &'static str, values: &'a Reference, tolerance: f64) -> Self {
        Self {
            name,
            values,
            tolerance,
            count: 0,
            largest: 0.0,
            place: String::new(),
        }
    }

    pub fn values(&self) -> &'a Reference {
        self.values
    }

    /// Every entry of `actual` against the value `key`, in units of the
    /// value's largest entry.
    pub fn check<'v>(&mut self, key: &str, actual: impl IntoIterator<Item = &'v f64>) {
        let expected = self.values.matrix(key);
        let scale = expected.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        self.within(key, actual, scale);
    }

    pub fn number(&mut self, key: &str, actual: f64) {
        self.check(key, &[actual]);
    }

    /// The logarithm `key` of a determinant, weight or rate. The difference of
    /// two logarithms is the relative difference of what they stand for, also
    /// where they pass through zero.
    pub fn logarithm(&mut self, key: &str, actual: f64) {
        self.within(key, &[actual], 1.0);
    }

    /// As [`Self::check`], up to the sign of the whole vector.
    pub fn direction(&mut self, key: &str, actual: &Array1<f64>) {
        let sign = actual.dot(&self.values.vector(key)).signum();
        self.check(key, &(actual * sign));
    }

    /// As [`Self::check`], in units of `scale`.
    pub fn within<'v>(&mut self, key: &str, actual: impl IntoIterator<Item = &'v f64>, scale: f64) {
        self.compare(key, actual, |_| scale);
    }

    /// As [`Self::check`], each entry in units of itself.
    pub fn each<'v>(&mut self, key: &str, actual: impl IntoIterator<Item = &'v f64>) {
        self.compare(key, actual, f64::abs);
    }

    fn compare<'v>(
        &mut self,
        key: &str,
        actual: impl IntoIterator<Item = &'v f64>,
        scale: impl Fn(f64) -> f64,
    ) {
        let expected = self.values.vector(key);
        let actual: Vec<f64> = actual.into_iter().copied().collect();
        assert_eq!(actual.len(), expected.len(), "{key} has another length");
        let relative = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| {
                if a == b {
                    0.0
                } else {
                    (a - b).abs() / scale(*b)
                }
            })
            .fold(0.0_f64, |a, v| if v.is_nan() { v } else { a.max(v) });
        assert!(
            relative <= self.tolerance,
            "{}: {key} differs by {relative:e}\n{actual:?}\n{expected:?}",
            self.name
        );
        self.count += actual.len();
        if relative > self.largest {
            self.largest = relative;
            self.place = key.into();
        }
    }
}

impl Drop for Unit<'_> {
    fn drop(&mut self) {
        println!(
            "{}: {} values, largest relative difference {:.1e} ({})",
            self.name, self.count, self.largest, self.place
        );
    }
}
