//! How the prefactor of a rate changes while its ring relaxes.
//!
//! A band that meets its tolerance still leaves a force on the replicas. The
//! Newton step `x = −A⁻¹ ∇S` takes the ring from there to the orbit of its
//! temperature. A soft vibration, such as the bend of a nearly straight
//! molecule, moves far on this step, and its curvature is then another one.
//!
//! The Hessians on the moved ring are not known. Those along the path tell how
//! fast the curvature changes with distance, and the inverse of the fluctuation
//! operator tells which directions are soft enough for that to matter. Only along
//! these is the surface asked again.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use rgsafemath_core::{expm1_certified, ln_certified, ln1p_certified};

use super::mass::Masses;
use crate::checked;
use crate::cyclic_chain::CyclicChain;
use crate::eigensolve::exact_eigh;
use crate::error::SaddleError;
use crate::gaussian_segment::GaussianSegment;
use crate::minmode::PointSurface;
use crate::path_search::check_difference;

/// Expected change of `ln k` that is worth evaluations of the surface, and that
/// of a single direction. Both are upper estimates.
const WORTH: f64 = 0.2;
const WORTH_EACH: f64 = 0.05;

/// Length of the difference along a direction, over the quantum width of the
/// replica there, and its bounds over the length of the path. Along a soft
/// direction noise in the forces matters most, and there it is long.
const STEP: f64 = 0.3;
const STEP_RANGE: [f64; 2] = [3e-3, 0.05];

/// Longest move of a replica, over the length of the path. A longer Newton step
/// says little about where the orbit is.
const REACH: f64 = 0.2;

/// Parts of the way from one turning point to the other at which the curvature
/// is measured.
const PARTS: usize = 2;

/// The ring that a rate is taken from, in mass-weighted coordinates.
pub(super) struct Ring<'a, S> {
    pub(super) surface: &'a S,
    pub(super) masses: &'a Masses,
    /// One replica a row.
    pub(super) beads: &'a Array2<f64>,
    pub(super) kappa: f64,
    /// `β_N κ`, which turns the inverse of the operator into squared widths.
    pub(super) stiffness: f64,
    /// The Hessians of the replicas, in units of the spring.
    pub(super) hessians: Vec<Array2<f64>>,
    pub(super) gauges: &'a [Array1<f64>],
    /// The gradient of the action in units of the spring.
    pub(super) force: &'a Array2<f64>,
}

/// The loop of springs with these Hessians, on the complement of the gauges.
pub(super) fn links(hessians: &[Array2<f64>]) -> Vec<GaussianSegment> {
    let end = |bead: usize| {
        let mut half = &hessians[bead % hessians.len()] * 0.5;
        half.diag_mut().mapv_inplace(|value| value + 1.0);
        half
    };
    (0..hessians.len())
        .map(|bead| GaussianSegment {
            a: end(bead),
            l: Array2::eye(hessians[bead].nrows()),
            log_det_l: 0.0,
            duration: 1.0,
            minimum_caustic_distance: f64::INFINITY,
            right_a: Some(end(bead + 1)),
        })
        .collect()
}

pub(super) fn columns(gauges: &[Array1<f64>]) -> Option<Array2<f64>> {
    let views: Vec<_> = gauges.iter().map(|gauge| gauge.view()).collect();
    ndarray::stack(Axis(1), &views).ok()
}

fn length(v: ArrayView1<'_, f64>) -> f64 {
    v.dot(&v).sqrt()
}

/// The sum of the squared links.
fn stretch(beads: &Array2<f64>) -> f64 {
    let count = beads.nrows();
    let link = |j: usize| &beads.row(j) - &beads.row((j + count - 1) % count);
    (0..count).map(|j| link(j).pow2().sum()).sum()
}

/// Directions at a replica, the softest first, the diagonal of the inverse operator
/// along each, and the lengths of the differences along them.
struct Soft {
    directions: Array2<f64>,
    widths: Vec<f64>,
    steps: Vec<f64>,
}

/// Noise in the measured curvatures. A Hessian is symmetric, and what is not
/// tells the noise of a force.
#[derive(Default)]
struct Noise {
    asymmetry: f64,
    expected: f64,
    carried: f64,
}

impl Noise {
    /// Column `k` of `within` is a difference over `steps[k]`. `weight` is the
    /// number of replicas that take this block.
    fn add(&mut self, within: &Array2<f64>, widths: &[f64], steps: &[f64], weight: f64) {
        for (k, column) in within.columns().into_iter().enumerate() {
            let own = steps[k].powi(-2);
            self.carried += (0.5 * weight * widths[k]).powi(2) * own;
            for l in 0..k {
                self.asymmetry += (column[l] - within[(k, l)]).powi(2);
                self.expected += own + steps[l].powi(-2);
            }
        }
    }

    /// Standard deviation that it gives the change of `ln k`.
    fn of_the_change(&self) -> f64 {
        if self.expected > 0.0 {
            (self.asymmetry / self.expected * self.carried).sqrt()
        } else {
            0.0
        }
    }
}

/// The Hessians after a step of the ring, one a replica.
struct Curvature {
    hessians: Vec<Array2<f64>>,
    noise: Noise,
}

impl<S: PointSurface> Ring<'_, S> {
    /// The chain of `links`, which are those of the ring, and the diagonal blocks
    /// of its inverse. `None` where the fluctuations do not resolve them.
    pub(super) fn inverse<'l>(
        &self,
        links: &'l [GaussianSegment],
    ) -> Option<(CyclicChain<'l>, Vec<Array2<f64>>)> {
        let normals = columns(self.gauges)?;
        let chain = CyclicChain::new(links, None, Some(normals.view())).ok()?;
        let widths = chain.inverse_diagonal_blocks().ok()?;
        Some((chain, widths))
    }

    /// Size of the change of `ln k` when every Hessian loses `excess`. `None`
    /// where the fluctuations do not resolve it.
    #[cfg(any(test, feature = "lineb-interpolated-hessian"))]
    pub(super) fn without(&self, chain: &CyclicChain<'_>, excess: &Array2<f64>) -> Option<f64> {
        let hessians: Vec<_> = self.hessians.iter().map(|h| h - excess).collect();
        let links = links(&hessians);
        let normals = columns(self.gauges)?;
        let there = CyclicChain::new(&links, None, Some(normals.view())).ok()?;
        let (there, here) = (there.determinant(), chain.determinant());
        let change = there.log_abs_det? - here.log_abs_det?;
        Some(0.5 * change.abs()).filter(|change| change.is_finite())
    }

    /// Size of the change of `ln k` without that of the action, when the ring
    /// relaxes, less the standard deviation that noise in the forces gives it.
    /// `gauges_at` gives the flat directions of the moved ring. `None` where the
    /// fluctuations do not resolve it, the ring shrinks to a point, or the surface
    /// has no forces beside the path.
    pub(super) fn change(
        &self,
        (chain, widths): (&CyclicChain<'_>, &[Array2<f64>]),
        gauges_at: impl Fn(&Array2<f64>) -> Result<Vec<Array1<f64>>, SaddleError>,
    ) -> Result<Option<f64>, SaddleError> {
        let (count, dof) = self.beads.dim();
        let source = self.force.to_shape((count * dof, 1));
        let source = source.map_err(|e| SaddleError::Shape(e.to_string()))?;
        let Ok(moved) = chain.solve(source.view()) else {
            return Ok(None);
        };
        let mut moved = -moved
            .values
            .to_shape((count, dof))
            .map_err(|e| SaddleError::Shape(e.to_string()))?
            .to_owned();
        let far = |moved: &Array2<f64>| {
            let each = moved.outer_iter().map(length);
            each.fold(0.0_f64, f64::max)
        };
        let extent: f64 = self.links_of_the_path().iter().sum();
        let share = (REACH * extent / far(&moved)).min(1.0);
        moved *= share;

        let beads = self.beads + &moved;
        let left = stretch(&beads);
        if left <= 0.0 {
            return Ok(None);
        }
        let velocity = ln_certified(left / stretch(self.beads)) / share;
        let Some(soft) = self.soft_directions(widths, &moved, share)? else {
            return Ok(Some(0.5 * velocity.abs()));
        };
        let Some(Curvature { hessians, noise }) = self.curvature_after(&moved, &soft)? else {
            return Ok(None);
        };
        let there = links(&hessians);
        let gauges = gauges_at(&beads);
        let Some(normals) = gauges.ok().and_then(|gauges| columns(&gauges)) else {
            return Ok(None);
        };
        let Ok(relaxed) = CyclicChain::new(&there, None, Some(normals.view())) else {
            return Ok(None);
        };
        let (Some(before), Some(after)) = (
            chain.determinant().log_abs_det,
            relaxed.determinant().log_abs_det,
        ) else {
            return Ok(None);
        };
        let grown = after - before;
        let clear = (grown.abs() - 2.0 * noise.of_the_change()).max(0.0);
        // A step that was cut goes on with the same change of the curvature, not
        // of its logarithm, which would be far too much for a group that turns.
        let grown = ln1p_certified(expm1_certified(clear) / share).copysign(grown);
        Ok(Some(0.5 * (velocity - grown).abs()))
    }

    /// Lengths of the links from one turning point to the other.
    fn links_of_the_path(&self) -> Vec<f64> {
        (0..self.beads.nrows() / 2)
            .map(|j| length((&self.beads.row(j + 1) - &self.beads.row(j)).view()))
            .collect()
    }

    /// The directions at each replica along which its curvature has to be known
    /// after the step `moved`, a `share` of the whole one. `widths` are the
    /// diagonal blocks of the inverse operator. `None` where the change can't
    /// matter.
    fn soft_directions(
        &self,
        widths: &[Array2<f64>],
        moved: &Array2<f64>,
        share: f64,
    ) -> Result<Option<Vec<Soft>>, SaddleError> {
        let (count, dof) = self.beads.dim();
        let links = self.links_of_the_path();
        let extent: f64 = links.iter().sum();
        // How fast the curvature changes with the distance along the path. Links
        // next to a turning point are short and lose it in the noise.
        let quickest = (0..links.len())
            .filter(|j| links[*j] > 0.1 * extent / links.len() as f64)
            .map(|j| {
                let change = &self.hessians[j + 1] - &self.hessians[j];
                change.pow2().sum().sqrt() / links[j]
            })
            .fold(0.0, f64::max);
        let [shortest, longest] = STEP_RANGE.map(|bound| bound * extent);
        let mut soft = Vec::with_capacity(count);
        let mut worth = vec![0.0; dof];
        for (width, moved) in widths.iter().zip(moved.outer_iter()) {
            let (values, vectors) = exact_eigh(width.view())?;
            let mut order: Vec<usize> = (0..dof).collect();
            order.sort_by(|a, b| values[*b].abs().total_cmp(&values[*a].abs()));
            let widths: Vec<f64> = order.iter().map(|k| values[*k].abs()).collect();
            for (worth, width) in worth.iter_mut().zip(&widths) {
                *worth += 0.5 * quickest * length(moved) * width;
            }
            let steps = widths
                .iter()
                .map(|width| (STEP * (width / self.stiffness).sqrt()).clamp(shortest, longest))
                .collect();
            soft.push(Soft {
                directions: vectors.select(Axis(1), &order),
                widths,
                steps,
            });
        }
        let all: f64 = worth.iter().sum();
        if all.is_nan() || all < WORTH * share {
            return Ok(None);
        }
        let enough = |own: &&f64| **own > WORTH_EACH * share;
        let asked = worth.iter().filter(enough).count();
        for soft in &mut soft {
            soft.directions = soft.directions.slice(s![.., ..asked]).to_owned();
        }
        Ok(Some(soft))
    }

    /// The Hessians after the step `moved`. `None` where
    /// the surface has no forces beside the path.
    fn curvature_after(
        &self,
        moved: &Array2<f64>,
        soft: &[Soft],
    ) -> Result<Option<Curvature>, SaddleError> {
        let count = self.beads.nrows();
        let half = count / 2;
        let mut at: Vec<usize> = (0..half).step_by(half.div_ceil(PARTS)).collect();
        at.push(half);
        let mut changes = Vec::with_capacity(at.len());
        let mut noise = Noise::default();
        for (i, &j) in at.iter().enumerate() {
            let Soft {
                directions,
                widths,
                steps,
            } = &soft[j];
            // The same differences at both places leave out their own error.
            let here = self.beads.row(j).to_owned();
            let there = &here + &moved.row(j);
            let (Ok(here), Ok(there)) = (
                self.products(&here, directions.view(), steps),
                self.products(&there, directions.view(), steps),
            ) else {
                return Ok(None);
            };
            let columns = (there - here) / self.kappa;
            let within = directions.t().dot(&columns);
            let weight = (0..count).map(|bead| self.part(bead, i, &at)).sum();
            noise.add(&within, widths, steps, weight);
            let within = (&within + &within.t()) * 0.5;
            let half = columns.dot(&directions.t());
            changes.push(&half + &half.t() - directions.dot(&within).dot(&directions.t()));
        }
        let hessians = (0..count).map(|bead| {
            let mut hessian = self.hessians[bead].clone();
            for (i, change) in changes.iter().enumerate() {
                hessian.scaled_add(self.part(bead, i, &at), change);
            }
            hessian
        });
        Ok(Some(Curvature {
            hessians: hessians.collect(),
            noise,
        }))
    }

    /// The part of the curvature measured at the replica `at[i]` that `bead` takes.
    fn part(&self, bead: usize, i: usize, at: &[usize]) -> f64 {
        let bead = bead.min(self.beads.nrows() - bead);
        let from = |other: usize| {
            let (own, other) = (at[i] as f64, at[other] as f64);
            (bead as f64 - other) / (own - other)
        };
        if i > 0 && (at[i - 1]..=at[i]).contains(&bead) {
            from(i - 1)
        } else if i + 1 < at.len() && (at[i]..at[i + 1]).contains(&bead) {
            from(i + 1)
        } else {
            0.0
        }
    }

    /// The mass-weighted Hessian at `place` times the columns of `directions`.
    fn products(
        &self,
        place: &Array1<f64>,
        directions: ArrayView2<'_, f64>,
        steps: &[f64],
    ) -> Result<Array2<f64>, SaddleError> {
        let cartesian = self.masses.to_cartesian(place.view())?;
        let mut out = Array2::zeros(directions.dim());
        let mut probes = Array2::zeros((0, place.len()));
        let mut unknown = Vec::new();
        for (k, direction) in directions.columns().into_iter().enumerate() {
            let along = self.masses.to_cartesian(direction)?;
            if let Some(product) =
                checked::hessian_vector(self.surface, cartesian.view(), along.view())?
            {
                let force = self.masses.weighted_force(product.view())?;
                out.column_mut(k).assign(&-force);
                continue;
            }
            unknown.push(k);
            check_difference(cartesian.iter(), steps[k], 1)?;
            for step in [steps[k], -steps[k]] {
                let probe = &cartesian + &(&along * step);
                probes
                    .push_row(probe.view())
                    .map_err(|e| SaddleError::Shape(e.to_string()))?;
            }
        }
        if probes.is_empty() {
            return Ok(out);
        }
        let measured = checked::eval_batch(self.surface, probes.view())?;
        for (k, pair) in unknown.into_iter().zip(measured.as_chunks::<2>().0) {
            let turned = (&pair[1].1 - &pair[0].1) / (2.0 * steps[k]);
            let force = self.masses.weighted_force(turned.view())?;
            out.column_mut(k).assign(&force);
        }
        if out.iter().any(|value| !value.is_finite()) {
            return Err(SaddleError::NonFinite("curvature beside the path"));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoForces;

    impl PointSurface for NoForces {
        fn eval(&self, _: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Err(SaddleError::Surface("no forces".into()))
        }
    }

    /// Where every replica has the same curvature, the ring grows by a tenth on
    /// its way to the orbit, and the prefactor with it.
    #[test]
    fn a_ring_that_grows_changes_the_prefactor_without_a_change_of_curvature() {
        const BEADS: usize = 16;
        let turn = |j: usize| std::f64::consts::TAU * j as f64 / BEADS as f64;
        let beads = Array2::from_shape_fn((BEADS, 1), |(j, _)| turn(j).cos());
        let along = Array1::from_shape_fn(BEADS, |j| turn(j).sin() / (0.5 * BEADS as f64).sqrt());
        let curvature = 0.3;
        let stiffness = 2.0 - 2.0 * turn(1).cos() + curvature;
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        let ring = Ring {
            surface: &NoForces,
            masses: &masses,
            beads: &beads,
            kappa: 1.0,
            stiffness: 1.0,
            hessians: vec![Array2::from_elem((1, 1), curvature); BEADS],
            gauges: &[along],
            force: &(&beads * (-0.1 * stiffness)),
        };
        let links = links(&ring.hessians);
        let (chain, widths) = ring.inverse(&links).unwrap();
        let change = ring.change((&chain, &widths), |_| Ok(Vec::new()));
        let change = change.unwrap().unwrap();
        assert!((change - 1.1_f64.ln()).abs() < 1e-12, "{change}");
    }

    /// A path around a circle is long enough for a step that takes all of it to the
    /// center. No orbit is left there to compare with. The circle is so small that
    /// what rounding leaves of the links has no square.
    #[test]
    fn a_ring_that_shrinks_to_a_point_has_no_prefactor_to_compare_with() {
        const BEADS: usize = 16;
        let turn = |j: usize| std::f64::consts::TAU * j.min(BEADS - j) as f64 / 8.0;
        let circle = |j: usize| [turn(j).cos(), turn(j).sin()];
        let beads = Array2::from_shape_fn((BEADS, 2), |(j, k)| 1e-150 * circle(j)[k]);
        let along = Array1::from_shape_fn(2 * BEADS, |i| {
            let (j, back) = (i / 2, if i / 2 > BEADS / 2 { -0.25 } else { 0.25 });
            let still = j % (BEADS / 2) == 0;
            let [x, y] = circle(j);
            if still { 0.0 } else { back * [-y, x][i % 2] }
        });
        let along = &along / along.dot(&along).sqrt();
        let curvature = 0.3;
        let force = Array2::from_shape_fn((BEADS, 2), |(j, k)| {
            let beside = beads[((j + 1) % BEADS, k)] + beads[((j + BEADS - 1) % BEADS, k)];
            (2.0 + curvature) * beads[(j, k)] - beside
        });
        let masses = Masses::coordinates(Array1::ones(2).view()).unwrap();
        let ring = Ring {
            surface: &NoForces,
            masses: &masses,
            beads: &beads,
            kappa: 1.0,
            stiffness: 1.0,
            hessians: vec![Array2::eye(2) * curvature; BEADS],
            gauges: &[along],
            force: &force,
        };
        let links = links(&ring.hessians);
        let (chain, widths) = ring.inverse(&links).unwrap();
        let change = ring.change((&chain, &widths), |_| Ok(Vec::new()));
        assert_eq!(change.unwrap(), None);
    }
}
