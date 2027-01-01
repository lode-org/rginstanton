//! How the prefactor of a rate changes while its ring relaxes.
//!
//! A band that meets its tolerance still leaves a force on the replicas. The
//! Newton step `x = −A⁻¹ ∇S` takes the ring from there to the orbit of its
//! temperature. A soft vibration, such as the bend of a nearly straight
//! molecule, moves far on this step, and its curvature is then another one. What
//! a second step changes tells how the later ones go on. A step that is long
//! against the path says little about where the orbit is, and nothing is told
//! then.
//!
//! The Hessians on the moved ring are not known. Those along the path tell how
//! fast the curvature changes with distance, and the inverse of the fluctuation
//! operator tells which directions are soft enough for that to matter. Only along
//! these is the surface asked again.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use rgsafemath_core::ln_certified;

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

/// The way of a ring to the orbit of its temperature.
#[derive(Debug, PartialEq)]
pub(super) enum Way {
    /// Too long for the curvature here to tell where it ends.
    Far,
    /// Sizes of changes of `ln k`.
    Near {
        /// By the prefactor in the first Newton step.
        first: f64,
        /// By the prefactor in the second one.
        second: f64,
        /// By the action in the second one.
        action: f64,
    },
}

/// The step that takes the gradient `force` of the action away.
fn newton_step(
    chain: &CyclicChain<'_>,
    force: &Array2<f64>,
) -> Result<Option<Array2<f64>>, SaddleError> {
    let shape = |e: ndarray::ShapeError| SaddleError::Shape(e.to_string());
    let source = force.to_shape((force.len(), 1)).map_err(shape)?;
    let Ok(moved) = chain.solve(source.view()) else {
        return Ok(None);
    };
    let moved = -moved
        .values
        .to_shape(force.dim())
        .map_err(shape)?
        .to_owned();
    Ok(Some(moved).filter(is_finite))
}

fn is_finite(rows: &Array2<f64>) -> bool {
    rows.iter().all(|value| value.is_finite())
}

/// Takes the part of `force` along the columns of `gauges` out, one replica a row.
fn take_out(force: &mut Array2<f64>, gauges: ArrayView2<'_, f64>) {
    for gauge in gauges.columns() {
        let along: f64 = gauge.iter().zip(force.iter()).map(|(g, f)| g * f).sum();
        for (f, g) in force.iter_mut().zip(gauge) {
            *f -= along * g;
        }
    }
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
    pub(super) fn without(&self, chain: &CyclicChain<'_>, excess: &Array2<f64>) -> Option<f64> {
        let hessians: Vec<_> = self.hessians.iter().map(|h| h - excess).collect();
        let links = links(&hessians);
        let normals = columns(self.gauges)?;
        let there = CyclicChain::new(&links, None, Some(normals.view())).ok()?;
        let (there, here) = (there.determinant(), chain.determinant());
        let change = there.log_abs_det? - here.log_abs_det?;
        Some(0.5 * change.abs()).filter(|change| change.is_finite())
    }

    /// What the first two Newton steps of the ring to its orbit change `ln k` by,
    /// less the standard deviation that noise in the forces gives it. `shown` is
    /// that of `ln k` by the noise that the Hessians show. `gauges_at` gives the
    /// flat directions of a moved ring. `None` where the fluctuations do not
    /// resolve it, the ring shrinks to a point, or the surface has no forces
    /// beside the path.
    pub(super) fn way(
        &self,
        (chain, widths): (&CyclicChain<'_>, &[Array2<f64>]),
        shown: f64,
        gauges_at: impl Fn(&Array2<f64>) -> Result<Vec<Array1<f64>>, SaddleError>,
    ) -> Result<Option<Way>, SaddleError> {
        let extent: f64 = self.links_of_the_path().iter().sum();
        let is_far = |moved: &Array2<f64>| {
            let each = moved.outer_iter().map(length);
            each.fold(0.0_f64, f64::max) > REACH * extent
        };
        let Some(moved) = newton_step(chain, self.force)? else {
            return Ok(None);
        };
        if is_far(&moved) {
            return Ok(Some(Way::Far));
        }
        let beads = self.beads + &moved;
        let Some(stretched) = self.stretched(&beads) else {
            return Ok(None);
        };
        let Some(soft) = self.soft_directions(widths, &moved)? else {
            return Ok(Some(Way::Near {
                first: 0.5 * stretched.abs(),
                second: 0.0,
                action: 0.0,
            }));
        };
        let Some(here) = self.curvature(self.beads, &soft)? else {
            return Ok(None);
        };
        let moved_to = |beads: &Array2<f64>| -> Result<Option<(Curvature, Array2<f64>)>, _> {
            let Some(there) = self.curvature(beads, &soft)? else {
                return Ok(None);
            };
            let gauges = gauges_at(beads).ok().and_then(|gauges| columns(&gauges));
            Ok(gauges.map(|gauges| (self.changed(&here, &there, &soft), gauges)))
        };
        // A long step makes the differences uneven without any noise. They are no
        // noisier than the Hessians, whose step is no longer, but each stands for
        // several replicas and two of them make a change.
        let several = self.beads.nrows() as f64 / self.measured_at().len() as f64;
        let most = 2.0 * shown * (2.0 * several).sqrt();
        let change = |to: &CyclicChain<'_>, noise: &Noise, stretched: f64| {
            let grown = to.determinant().log_abs_det? - chain.determinant().log_abs_det?;
            let noise = noise.of_the_change().min(most);
            let clear = (grown.abs() - 2.0 * noise).max(0.0);
            Some(0.5 * (stretched - clear.copysign(grown)))
        };

        let Some((after, gauges)) = moved_to(&beads)? else {
            return Ok(None);
        };
        let there = links(&after.hessians);
        let Ok(there) = CyclicChain::new(&there, None, Some(gauges.view())) else {
            return Ok(None);
        };
        let Some(first) = change(&there, &after.noise, stretched) else {
            return Ok(None);
        };
        let Some(mut force) = self.force_at(&beads)? else {
            return Ok(None);
        };
        take_out(&mut force, gauges.view());
        let Some(next) = newton_step(&there, &force)? else {
            return Ok(None);
        };
        let action = 0.5 * self.stiffness * (&force * &next).sum();
        let moved = moved + next;
        if is_far(&moved) {
            return Ok(Some(Way::Far));
        }

        let beads = self.beads + &moved;
        let (Some(stretched), Some((after, gauges))) = (self.stretched(&beads), moved_to(&beads)?)
        else {
            return Ok(None);
        };
        let there = links(&after.hessians);
        let Ok(there) = CyclicChain::new(&there, None, Some(gauges.view())) else {
            return Ok(None);
        };
        let Some(both) = change(&there, &after.noise, stretched) else {
            return Ok(None);
        };
        Ok(Some(Way::Near {
            first: first.abs(),
            second: (both - first).abs(),
            action: action.abs(),
        }))
    }

    /// The change of the logarithm of the squared links. `None` at a point.
    fn stretched(&self, beads: &Array2<f64>) -> Option<f64> {
        let left = stretch(beads);
        (left > 0.0).then(|| ln_certified(left / stretch(self.beads)))
    }

    /// The gradient of the action at `beads`, in units of the spring. `None` where the
    /// surface has no forces there.
    fn force_at(&self, beads: &Array2<f64>) -> Result<Option<Array2<f64>>, SaddleError> {
        let (count, dof) = beads.dim();
        let mut places = Array2::zeros((count / 2 + 1, dof));
        for (mut place, bead) in places.outer_iter_mut().zip(beads.outer_iter()) {
            place.assign(&self.masses.to_cartesian(bead)?);
        }
        let Ok(measured) = checked::eval_batch(self.surface, places.view()) else {
            return Ok(None);
        };
        let mut force = Array2::zeros((count, dof));
        for (bead, mut row) in force.outer_iter_mut().enumerate() {
            let near = &beads.row((bead + 1) % count) + &beads.row((bead + count - 1) % count);
            let gradient = measured[bead.min(count - bead)].1.view();
            let pull = self.masses.weighted_force(gradient)?;
            row.assign(&(&beads.row(bead) * 2.0 - near - pull / self.kappa));
        }
        Ok(Some(force).filter(is_finite))
    }

    /// Lengths of the links from one turning point to the other.
    fn links_of_the_path(&self) -> Vec<f64> {
        (0..self.beads.nrows() / 2)
            .map(|j| length((&self.beads.row(j + 1) - &self.beads.row(j)).view()))
            .collect()
    }

    /// The directions at each replica along which its curvature has to be known
    /// after the step `moved`. `widths` are the diagonal blocks of the inverse
    /// operator. `None` where the change can't matter.
    fn soft_directions(
        &self,
        widths: &[Array2<f64>],
        moved: &Array2<f64>,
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
        if all.is_nan() || all < WORTH {
            return Ok(None);
        }
        let enough = |own: &&f64| **own > WORTH_EACH;
        let asked = worth.iter().filter(enough).count();
        for soft in &mut soft {
            soft.directions = soft.directions.slice(s![.., ..asked]).to_owned();
        }
        Ok(Some(soft))
    }

    /// The distinct replicas at which the curvature is measured.
    fn measured_at(&self) -> Vec<usize> {
        let half = self.beads.nrows() / 2;
        let mut at: Vec<usize> = (0..half).step_by(half.div_ceil(PARTS)).collect();
        at.push(half);
        at
    }

    /// The Hessians at these replicas of `beads` times the soft directions. `None`
    /// where the surface has no forces there.
    fn curvature(
        &self,
        beads: &Array2<f64>,
        soft: &[Soft],
    ) -> Result<Option<Vec<Array2<f64>>>, SaddleError> {
        let mut found = Vec::new();
        for j in self.measured_at() {
            let Ok(products) = self.products(
                &beads.row(j).to_owned(),
                soft[j].directions.view(),
                &soft[j].steps,
            ) else {
                return Ok(None);
            };
            found.push(products);
        }
        Ok(Some(found))
    }

    /// The Hessians of the ring with what the products with the soft directions change.
    fn changed(&self, before: &[Array2<f64>], after: &[Array2<f64>], soft: &[Soft]) -> Curvature {
        let count = self.beads.nrows();
        let at = self.measured_at();
        let mut changes = Vec::with_capacity(at.len());
        let mut noise = Noise::default();
        for (i, &j) in at.iter().enumerate() {
            let Soft {
                directions,
                widths,
                steps,
            } = &soft[j];
            // The same differences at both places leave out their own error.
            let columns = (&after[i] - &before[i]) / self.kappa;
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
        Curvature {
            hessians: hessians.collect(),
            noise,
        }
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
        let change = ring.way((&chain, &widths), 0.0, |_| Ok(Vec::new()));
        let Some(Way::Near { first, second, .. }) = change.unwrap() else {
            panic!("no way to the orbit");
        };
        assert!((first - 1.1_f64.ln()).abs() < 1e-12, "{first}");
        assert_eq!(second, 0.0);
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
        let change = ring.way((&chain, &widths), 0.0, |_| Ok(Vec::new()));
        assert_eq!(change.unwrap(), None);
    }

    /// Two directions that mix off the path. A difference of `exact` forces over a
    /// long step sees less of it along one than along the other, as noise would do.
    struct Mixing {
        exact: bool,
    }

    impl Mixing {
        const SOFT: f64 = 0.05;
        const WAVES: f64 = 15.0;
    }

    impl PointSurface for Mixing {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (x, y) = (q[1], q[2]);
            let orbit = 2.0 * (std::f64::consts::TAU / 16.0).cos() - 2.0;
            let phase = Self::WAVES * x;
            let gradient = vec![
                orbit * q[0],
                Self::SOFT * x + 0.1 * (1.0 - phase.cos()) * y,
                Self::SOFT * y + 0.1 * (x - phase.sin() / Self::WAVES),
            ];
            Ok((0.0, Array1::from(gradient)))
        }

        fn hessian_vector(
            &self,
            q: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            let phase = Self::WAVES * q[1];
            let mixed = 0.1 * (1.0 - phase.cos());
            let own = Self::SOFT + 0.1 * Self::WAVES * phase.sin() * q[2];
            let product = vec![
                0.3 * v[0],
                own * v[1] + mixed * v[2],
                mixed * v[1] + Self::SOFT * v[2],
            ];
            Ok(self.exact.then(|| Array1::from(product)))
        }
    }

    #[test]
    fn a_long_step_is_no_noise_where_the_hessians_show_none() {
        const BEADS: usize = 16;
        let turn = |j: usize| std::f64::consts::TAU * j as f64 / BEADS as f64;
        let place = |j: usize, k: usize| if k == 0 { turn(j).cos() } else { 0.0 };
        let beads = Array2::from_shape_fn((BEADS, 3), |(j, k)| place(j, k));
        let along = Array1::from_shape_fn(3 * BEADS, |i| match i % 3 {
            0 => turn(i / 3).sin() / (0.5 * BEADS as f64).sqrt(),
            _ => 0.0,
        });
        let masses = Masses::coordinates(Array1::ones(3).view()).unwrap();
        let hessian = |j: usize| {
            let soft = Mixing::SOFT + 0.02 * turn(j).cos().powi(2);
            Array2::from_diag(&Array1::from(vec![0.3, soft, soft]))
        };
        let pull = |k: usize| if k == 0 { 0.0 } else { -0.1 * Mixing::SOFT };
        let first = |exact: bool, shown: f64| {
            let ring = Ring {
                surface: &Mixing { exact },
                masses: &masses,
                beads: &beads,
                kappa: 1.0,
                stiffness: 1.0,
                hessians: (0..BEADS).map(hessian).collect(),
                gauges: std::slice::from_ref(&along),
                force: &Array2::from_shape_fn((BEADS, 3), |(_, k)| pull(k)),
            };
            let links = links(&ring.hessians);
            let (chain, widths) = ring.inverse(&links).unwrap();
            let way = ring.way((&chain, &widths), shown, |_| Ok(vec![along.clone()]));
            match way.unwrap() {
                Some(Way::Near { first, .. }) => first,
                way => panic!("{way:?}"),
            }
        };
        let right = first(true, f64::INFINITY);
        let [none, little, much] = [0.0, 0.02, 10.0].map(|shown| first(false, shown));
        assert!(
            right > none && none > little && little > much && none > much + 0.2,
            "{right}, {none}, {little}, {much}"
        );
    }
}
