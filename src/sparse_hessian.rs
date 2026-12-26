use crate::SaddleError;
#[cfg(not(feature = "faer"))]
use crate::exact_eigh;
#[cfg(not(feature = "faer"))]
use ndarray::Array2;
use ndarray::{Array1, ArrayView1};
use rgmin::vecops::axpy;
use rgsafemath_core::sin_certified;
const DOT_CHUNK: usize = 4096;
const DOT_SERIAL_BELOW: usize = 65536;
/// Below [`DOT_SERIAL_BELOW`] the sum is one serial pass. At that length
/// and above, each [`DOT_CHUNK`] partial is computed on its own and the
/// partials are added in chunk index order. The bits match at one thread
/// and at many.
fn fixed_dot(x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
    let n = x.len();
    if n < DOT_SERIAL_BELOW {
        return serial_dot(x, y);
    }
    let partials = chunk_partials(x, y);
    rgsafemath_core::sum2(&partials)
}

fn serial_dot(x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
    if let (Some(xs), Some(ys)) = (x.as_slice(), y.as_slice()) {
        return rgsafemath_core::dot2(xs, ys);
    }
    let mut acc = rgsafemath_core::Sum2::new();
    for i in 0..x.len() {
        acc.add_prod(x[i], y[i]);
    }
    acc.value()
}

fn chunk_partials(x: ArrayView1<f64>, y: ArrayView1<f64>) -> Vec<f64> {
    let starts: Vec<usize> = (0..x.len()).step_by(DOT_CHUNK).collect();
    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        starts
            .into_par_iter()
            .map(|start| chunk_dot(x, y, start))
            .collect()
    }
    #[cfg(not(feature = "par"))]
    {
        starts
            .into_iter()
            .map(|start| chunk_dot(x, y, start))
            .collect()
    }
}

fn chunk_dot(x: ArrayView1<f64>, y: ArrayView1<f64>, start: usize) -> f64 {
    let end = (start + DOT_CHUNK).min(x.len());
    if let (Some(xs), Some(ys)) = (x.as_slice(), y.as_slice()) {
        return rgsafemath_core::dot2(&xs[start..end], &ys[start..end]);
    }
    let mut acc = rgsafemath_core::Sum2::new();
    for i in start..end {
        acc.add_prod(x[i], y[i]);
    }
    acc.value()
}

/// Every eigenvalue of a symmetric operator of size `n`, ascending:
/// the Lanczos algorithm with full reorthogonalization run
/// for all `n` steps. The thick restart there sizes its cycle for a few
/// wanted pairs and cannot return all of them. Memory is `n²`.
pub(crate) fn lanczos_spectrum(
    apply: impl Fn(ArrayView1<f64>) -> Array1<f64>,
    n: usize,
) -> Result<Array1<f64>, SaddleError> {
    if n == 0 {
        return Err(SaddleError::Invalid(
            "the Lanczos spectrum needs a non-empty operator".into(),
        ));
    }
    let projection = lanczos_projection(&apply, n)?;
    if projection.diagonal.len() != n {
        return Err(SaddleError::Solver("incomplete Lanczos spectrum".into()));
    }
    #[cfg(feature = "faer")]
    {
        use faer::diag::{DiagMut, DiagRef};
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::{evd::tridiagonal_self_adjoint_evd, temp_mat_scratch};

        // The values-only QR iteration needs two real work columns.
        let mut storage = MemBuffer::new(temp_mat_scratch::<f64>(n, 1).array(2));
        let mut values = vec![0.0; n];
        tridiagonal_self_adjoint_evd(
            DiagRef::from_slice(&projection.diagonal),
            DiagRef::from_slice(&projection.off_diagonal),
            DiagMut::from_slice_mut(&mut values),
            None,
            faer::Par::Seq,
            MemStack::new(&mut storage),
            Default::default(),
        )
        .map_err(|_| SaddleError::Solver("tridiagonal spectrum did not converge".into()))?;
        Ok(Array1::from(values))
    }
    #[cfg(not(feature = "faer"))]
    {
        Ok(exact_eigh(projection.matrix().view())?.0)
    }
}
struct LanczosProjection {
    diagonal: Vec<f64>,
    off_diagonal: Vec<f64>,
}

impl LanczosProjection {
    #[cfg(not(feature = "faer"))]
    fn matrix(&self) -> Array2<f64> {
        let mut matrix = Array2::from_diag(&ArrayView1::from(self.diagonal.as_slice()));
        for (j, &beta) in self.off_diagonal.iter().enumerate() {
            matrix[(j, j + 1)] = beta;
            matrix[(j + 1, j)] = beta;
        }
        matrix
    }
}

fn lanczos_projection(
    apply: &impl Fn(ArrayView1<f64>) -> Array1<f64>,
    n: usize,
) -> Result<LanczosProjection, SaddleError> {
    let m = n;
    let mut basis: Vec<Array1<f64>> = Vec::with_capacity(m);
    basis.push(lanczos_start(n));
    let mut diagonal = Vec::with_capacity(m);
    let mut off_diagonal = Vec::with_capacity(m - 1);
    for j in 0..m {
        let mut w = apply(basis[j].view());
        if w.len() != n {
            return Err(SaddleError::Shape("Hessian action length changed".into()));
        }
        let alpha = reorthogonalise(&mut w, &basis[..=j]);
        diagonal.push(alpha);
        if j + 1 == m {
            break;
        }
        let beta = fixed_dot(w.view(), w.view()).sqrt();
        if beta <= 1e-12 * (1.0 + alpha.abs()) {
            match orthogonal_direction(&basis[..=j], n) {
                Some(next) => {
                    off_diagonal.push(0.0);
                    basis.push(next);
                }
                None => break,
            }
        } else {
            w.mapv_inplace(|a| a / beta);
            off_diagonal.push(beta);
            basis.push(w);
        }
    }
    Ok(LanczosProjection {
        diagonal,
        off_diagonal,
    })
}

fn orthogonalize_against(w: &mut Array1<f64>, basis: &[Array1<f64>]) {
    if basis.is_empty() {
        return;
    }
    for _pass in 0..2 {
        for q in basis {
            let coeff = fixed_dot(w.view(), q.view());
            axpy(-coeff, q.view(), w);
        }
    }
}

fn orthogonal_direction_excluding(
    basis: &[Array1<f64>],
    locked: &[Array1<f64>],
    n: usize,
) -> Option<Array1<f64>> {
    for seed in 0..n {
        let mut w = Array1::zeros(n);
        w[seed] = 1.0;
        orthogonalize_against(&mut w, locked);
        orthogonalize_against(&mut w, basis);
        let norm = fixed_dot(w.view(), w.view()).sqrt();
        if norm > 1e-12 {
            w.mapv_inplace(|value| value / norm);
            return Some(w);
        }
    }
    None
}

fn reorthogonalise(w: &mut Array1<f64>, basis: &[Array1<f64>]) -> f64 {
    let last = basis.len() - 1;
    let mut alpha = 0.0;
    for _pass in 0..2 {
        for (i, q) in basis.iter().enumerate() {
            let c = fixed_dot(w.view(), q.view());
            if i == last {
                alpha += c;
            }
            axpy(-c, q.view(), w);
        }
    }
    alpha
}

fn orthogonal_direction(basis: &[Array1<f64>], n: usize) -> Option<Array1<f64>> {
    orthogonal_direction_excluding(basis, &[], n)
}

fn lanczos_start(n: usize) -> Array1<f64> {
    let mut v = Array1::zeros(n);
    if n == 0 {
        return v;
    }
    for i in 0..n {
        let t = (i as f64) * 0.618_033_988_749_894_9 + 0.125;
        v[i] = sin_certified(t);
    }
    let scale = fixed_dot(v.view(), v.view()).sqrt();
    if scale > 0.0 {
        v.mapv_inplace(|a| a / scale);
    } else {
        v[0] = 1.0;
    }
    v
}
