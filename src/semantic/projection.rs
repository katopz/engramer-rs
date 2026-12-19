//! Identity-regularized semantic alignment and cosine hard-negative mining.
//!
//! Port of upstream Engramer ver.0.03 `projection.py`. Documented deviations
//! per the port law: the Python `save_pretrained`/`from_pretrained` safetensors
//! lane lives in [`super::persistence`] under the `tensors` feature with the
//! same format string but non-interchangeable bytes, and the tiny-ridge branch
//! of [`SemanticProjection::fit`] replaces `numpy.linalg.svd` with the
//! equivalent symmetric eigendecomposition of the smaller Gram matrix (both
//! compute the Tikhonov minimizer `V diag(1/(lambda + ridge)) V^T B`; the
//! upstream fixtures pin agreement at 1e-6 in `tests/projection.rs`).

/// Gaussian elimination with partial pivoting for `A X = B` in place.
/// `a` is n x n row-major; `b` holds m right-hand columns of length n.
fn solve_columns(a: &mut [f64], b: &mut [f64], n: usize, m: usize) -> Result<(), String> {
    for k in 0..n {
        let pivot = (k..n)
            .map(|i| (a[i * n + k].abs(), i))
            .max_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal))
            .map_or(0., |(v, _)| v);
        if !pivot.is_finite() || pivot == 0. {
            return Err("singular system".into());
        }
        let row = (k..n).find(|&i| a[i * n + k].abs() == pivot).unwrap_or(k);
        if row != k {
            for j in 0..n {
                a.swap(k * n + j, row * n + j);
            }
            for j in 0..m {
                b.swap(k * m + j, row * m + j);
            }
        }
        let d = a[k * n + k];
        for i in k + 1..n {
            let f = a[i * n + k] / d;
            if f == 0. {
                continue;
            }
            for j in k..n {
                a[i * n + j] -= f * a[k * n + j];
            }
            for j in 0..m {
                b[i * m + j] -= f * b[k * m + j];
            }
        }
    }
    for i in (0..n).rev() {
        let d = a[i * n + i];
        for j in 0..m {
            let mut x = b[i * m + j];
            for k in i + 1..n {
                x -= a[i * n + k] * b[k * m + j];
            }
            b[i * m + j] = x / d;
        }
    }
    Ok(())
}

/// Cyclic Jacobi eigendecomposition of a symmetric n x n row-major matrix.
/// Returns eigenvalues (ascending-unsorted) and eigenvectors stored as
/// columns: `v[i * n + j]` is row i of eigenvector j.
fn jacobi(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v = vec![0.; n * n];
    for i in 0..n {
        v[i * n + i] = 1.;
    }
    let eps = f64::EPSILON * a.iter().map(|x| x.abs()).sum::<f64>().max(1.) * n as f64;
    for _ in 0..100 {
        let mut off = 0.;
        for i in 0..n {
            for j in i + 1..n {
                off += a[i * n + j] * a[i * n + j];
            }
        }
        if off <= eps {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() <= eps {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2. * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.).sqrt());
                let c = 1. / (t * t + 1.).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

/// Map row embeddings to canonical embeddings and normalize for cosine
/// retrieval. The matrix is row-major f32.
pub struct SemanticProjection {
    matrix: Vec<f32>,
    dim: usize,
}

impl SemanticProjection {
    /// Wrap a square matrix. Must be finite and representable in float32.
    pub fn new(matrix: &[Vec<f64>]) -> Result<Self, String> {
        let d = matrix.len();
        if d == 0 || matrix.iter().any(|r| r.len() != d) {
            return Err("projection must be a square matrix".into());
        }
        let mut flat = Vec::with_capacity(d * d);
        for row in matrix {
            for &x in row {
                if !x.is_finite() || x.abs() > f32::MAX as f64 {
                    return Err(
                        "projection must be a square matrix representable in float32".into(),
                    );
                }
                flat.push(x as f32);
            }
        }
        Ok(Self {
            matrix: flat,
            dim: d,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Row-major matrix as f64 rows.
    pub fn matrix(&self) -> Vec<Vec<f64>> {
        (0..self.dim)
            .map(|i| {
                (0..self.dim)
                    .map(|j| f64::from(self.matrix[i * self.dim + j]))
                    .collect()
            })
            .collect()
    }

    fn validate(x: &[Vec<f64>], allow_empty: bool) -> Result<usize, String> {
        let width = x.first().map_or(0, Vec::len);
        if x.iter().any(|r| r.len() != width) || width == 0 {
            return Err("expected a real matrix with positive width".into());
        }
        if !allow_empty && x.is_empty() {
            return Err("expected at least one row".into());
        }
        if x.iter().flatten().any(|v| !v.is_finite()) {
            return Err("matrix must contain only finite values".into());
        }
        Ok(width)
    }

    /// Rescale each row by its maximum absolute value, then to unit length.
    /// A zero row stays zero unless `require_nonzero`.
    fn normalize(rows: &mut [Vec<f64>], require_nonzero: bool) -> Result<(), String> {
        for row in rows {
            let scale = row.iter().fold(0f64, |a, &x| a.max(x.abs()));
            if require_nonzero && scale == 0. {
                return Err("cosine similarity requires nonzero vectors".into());
            }
            let inv = if scale == 0. { 1. } else { 1. / scale };
            for x in row.iter_mut() {
                *x *= inv;
            }
            let length = row.iter().map(|x| x * x).sum::<f64>().sqrt();
            let inv = if length == 0. { 1. } else { 1. / length };
            for x in row.iter_mut() {
                *x *= inv;
            }
        }
        Ok(())
    }

    /// Minimize `||X W - Y||^2_F + ridge ||W - I||^2_F` on aligned pairs.
    pub fn fit(x: &[Vec<f64>], y: &[Vec<f64>], ridge: f64) -> Result<Self, String> {
        let d = Self::validate(x, false)?;
        if Self::validate(y, false)? != d || x.len() != y.len() {
            return Err("X and Y must have identical shapes".into());
        }
        if !ridge.is_finite() || ridge <= 0. {
            return Err("ridge must be finite and positive".into());
        }
        let rows = x.len();
        // Solve for the residual W - I: min_d ||X d - (Y - X)||^2 + ridge ||d||^2.
        let residual: Vec<Vec<f64>> = y
            .iter()
            .zip(x)
            .map(|(a, b)| a.iter().zip(b).map(|(&u, &v)| u - v).collect())
            .collect();
        let delta = if ridge <= f64::EPSILON * rows.max(d) as f64 * Self::energy(x) {
            // Near rank-deficient Gram: eigendecompose the smaller Gram so a
            // tiny ridge is not lost to rounding (upstream: an SVD solve).
            if d <= rows {
                Self::solve_stable_feature(x, &residual, ridge, d)?
            } else {
                Self::solve_stable_sample(x, &residual, ridge, rows)?
            }
        } else if rows < d {
            Self::solve_sample(x, &residual, ridge, rows, d)?
        } else {
            Self::solve_feature(x, &residual, ridge, d)?
        };
        let mut wide = vec![vec![0.; d]; d];
        for (i, row) in delta.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                wide[i][j] += v;
            }
            wide[i][i] += 1.;
        }
        Self::new(&wide)
    }

    fn energy(x: &[Vec<f64>]) -> f64 {
        x.iter().flatten().map(|&v| v * v).sum()
    }

    /// `delta = (X^T X + ridge I)^-1 X^T R` through a d x d solve.
    fn solve_feature(
        x: &[Vec<f64>],
        r: &[Vec<f64>],
        ridge: f64,
        d: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        let cols = r.first().map_or(0, Vec::len);
        let mut a = vec![0f64; d * d];
        let mut b = vec![0f64; d * cols];
        for (i, xi) in x.iter().enumerate() {
            for (p, &u) in xi.iter().enumerate() {
                for (q, &v) in xi.iter().enumerate() {
                    a[p * d + q] += u * v;
                }
                for (j, rj) in r[i].iter().enumerate() {
                    b[p * cols + j] += u * rj;
                }
            }
        }
        for i in 0..d {
            a[i * d + i] += ridge;
        }
        solve_columns(&mut a, &mut b, d, cols)?;
        Ok((0..d)
            .map(|p| b[p * cols..(p + 1) * cols].to_vec())
            .collect())
    }

    /// `delta = X^T (X X^T + ridge I)^-1 R` through a rows x rows solve.
    fn solve_sample(
        x: &[Vec<f64>],
        r: &[Vec<f64>],
        ridge: f64,
        rows: usize,
        d: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        let cols = r.first().map_or(0, Vec::len);
        let mut a = vec![0f64; rows * rows];
        for (i, xi) in x.iter().enumerate() {
            for (j, xj) in x.iter().enumerate() {
                a[i * rows + j] = xi.iter().zip(xj).map(|(&u, &v)| u * v).sum();
            }
            a[i * rows + i] += ridge;
        }
        let mut b = Vec::with_capacity(rows * cols);
        for row in r {
            b.extend_from_slice(row);
        }
        solve_columns(&mut a, &mut b, rows, cols)?;
        let mut delta = vec![0f64; d * cols];
        for (i, xi) in x.iter().enumerate() {
            for (p, &u) in xi.iter().enumerate() {
                for (j, z) in b[i * cols..(i + 1) * cols].iter().enumerate() {
                    delta[p * cols + j] += u * z;
                }
            }
        }
        Ok((0..d)
            .map(|p| delta[p * cols..(p + 1) * cols].to_vec())
            .collect())
    }

    /// Eigendecomposition path, feature space. `V diag(1/(l + ridge)) V^T X^T R`
    /// equals the upstream SVD form (module docs).
    fn solve_stable_feature(
        x: &[Vec<f64>],
        r: &[Vec<f64>],
        ridge: f64,
        d: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        let mut g = vec![0f64; d * d];
        let cols = r.first().map_or(0, Vec::len);
        let mut bt = vec![0f64; d * cols];
        for (i, xi) in x.iter().enumerate() {
            for (p, &u) in xi.iter().enumerate() {
                for (q, &v) in xi.iter().enumerate() {
                    g[p * d + q] += u * v;
                }
                for (j, rj) in r[i].iter().enumerate() {
                    bt[p * cols + j] += u * rj;
                }
            }
        }
        let (values, v) = jacobi(&g, d);
        Ok(Self::eigen_apply(&v, &values, &bt, ridge, d, cols))
    }

    /// Eigendecomposition path, sample space: `delta = X^T U diag(1/(mu + ridge)) U^T R`.
    fn solve_stable_sample(
        x: &[Vec<f64>],
        r: &[Vec<f64>],
        ridge: f64,
        rows: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        let d = x.first().map_or(0, Vec::len);
        let cols = r.first().map_or(0, Vec::len);
        let mut g = vec![0f64; rows * rows];
        for (i, xi) in x.iter().enumerate() {
            for (j, xj) in x.iter().enumerate() {
                g[i * rows + j] = xi.iter().zip(xj).map(|(&u, &v)| u * v).sum();
            }
        }
        let (values, u) = jacobi(&g, rows);
        let z = Self::eigen_apply(&u, &values, &Self::r_flat(r), ridge, rows, cols);
        let mut delta = vec![0f64; d * cols];
        for (i, xi) in x.iter().enumerate() {
            for (p, &scale) in xi.iter().enumerate() {
                for (j, zj) in z[i].iter().enumerate() {
                    delta[p * cols + j] += scale * zj;
                }
            }
        }
        Ok((0..d)
            .map(|p| delta[p * cols..(p + 1) * cols].to_vec())
            .collect())
    }

    fn r_flat(r: &[Vec<f64>]) -> Vec<f64> {
        let mut flat = Vec::with_capacity(r.len() * r.first().map_or(0, Vec::len));
        for row in r {
            flat.extend_from_slice(row);
        }
        flat
    }

    /// `out = V diag(1/(lambda + ridge)) V^T b` with V stored column-wise.
    fn eigen_apply(
        v: &[f64],
        values: &[f64],
        b: &[f64],
        ridge: f64,
        n: usize,
        cols: usize,
    ) -> Vec<Vec<f64>> {
        // tmp = V^T b, then scale by 1/(lambda + ridge), then map back through V.
        let mut tmp = vec![0f64; n * cols];
        for (i, row) in b.chunks_exact(cols).enumerate() {
            for (j, &x) in row.iter().enumerate() {
                for p in 0..n {
                    tmp[p * cols + j] += v[i * n + p] * x;
                }
            }
        }
        for p in 0..n {
            let inv = 1. / (values[p] + ridge);
            for slot in &mut tmp[p * cols..(p + 1) * cols] {
                *slot *= inv;
            }
        }
        let mut out = vec![0f64; n * cols];
        for (i, row) in tmp.chunks_exact(cols).enumerate() {
            for (j, &x) in row.iter().enumerate() {
                for p in 0..n {
                    out[p * cols + j] += v[i * n + p] * x;
                }
            }
        }
        (0..n)
            .map(|i| out[i * cols..(i + 1) * cols].to_vec())
            .collect()
    }

    /// Return normalized f32 rows. A zero result stays zero.
    pub fn apply(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f32>>, String> {
        if x.is_empty() {
            return Ok(Vec::new());
        }
        let width = Self::validate(x, true)?;
        if width != self.dim {
            return Err("input width differs from projection width".into());
        }
        let mut out: Vec<Vec<f64>> = x
            .iter()
            .map(|row| {
                let mut projected = vec![0f64; self.dim];
                for (k, &v) in row.iter().enumerate() {
                    for (j, slot) in projected.iter_mut().enumerate() {
                        *slot += v * f64::from(self.matrix[k * self.dim + j]);
                    }
                }
                projected
            })
            .collect();
        Self::normalize(&mut out, false)?;
        Ok(out
            .iter()
            .map(|row| row.iter().map(|&v| v as f32).collect())
            .collect())
    }
}

/// Select up to `k` distinct negative row indices by maximum cosine to any
/// positive. Equal scores preserve input order. Keep the cosine workspace
/// bounded even for a large pool or many positives.
pub fn mine_hard_negatives(
    positives: &[Vec<f64>],
    negatives: &[Vec<f64>],
    k: usize,
) -> Result<Vec<usize>, String> {
    let width = SemanticProjection::validate(positives, false)?;
    if negatives.is_empty() {
        // A shape (0, width) negative pool yields no candidates.
        return Ok(Vec::new());
    }
    if SemanticProjection::validate(negatives, true)? != width {
        return Err("positive and negative widths must match".into());
    }
    let mut p = positives.to_vec();
    SemanticProjection::normalize(&mut p, true)?;
    let mut scores = vec![f64::NEG_INFINITY; negatives.len()];
    for (start, block) in negatives.chunks(1024).enumerate() {
        let mut unit = block.to_vec();
        SemanticProjection::normalize(&mut unit, true)?;
        for (i, row) in unit.iter().enumerate() {
            let mut best = f64::NEG_INFINITY;
            for chunk in p.chunks(512) {
                let block_best = chunk
                    .iter()
                    .map(|pos| row.iter().zip(pos).map(|(&a, &b)| a * b).sum::<f64>())
                    .fold(f64::NEG_INFINITY, f64::max);
                best = best.max(block_best);
            }
            scores[start * 1024 + i] = best;
        }
    }
    let mut order: Vec<usize> = (0..negatives.len()).collect();
    order.sort_by(|&a, &b| {
        let (sa, sb) = (scores[a].clamp(-1., 1.), scores[b].clamp(-1., 1.));
        sb.partial_cmp(&sa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order.truncate(k);
    Ok(order)
}
