//! Closed-form distillation from captured output-head inputs.
//! The host model supplies the activations and installs the fitted factors.
use nalgebra::linalg::SVD;
pub use nalgebra::{DMatrix, DVector};

#[cfg(feature = "tensors")]
mod export;
#[cfg(feature = "tensors")]
pub use export::PeftAdapter;

/// Apply as `X * A.transpose() * B.transpose()`, with unit LoRA scaling.
/// Scatter the rows of B into their original vocabulary positions if the
/// calibration targets contain only selected token columns.
#[derive(Debug)]
pub struct Factors {
    /// Rank by hidden width.
    pub a: DMatrix<f32>,
    /// Target count by rank.
    pub b: DMatrix<f32>,
    /// Relative Frobenius error on the calibration rows before f32 rounding.
    pub relative_error: f64,
}

fn valid(matrix: &DMatrix<f64>) -> bool {
    !matrix.is_empty() && matrix.iter().all(|x| x.is_finite())
}

/// Fit rank-constrained ridge regression. Each row of X is a frozen hidden
/// vector and the corresponding row of Y contains desired logit deltas.
/// Optional protection rows penalize changes on disjoint control prompts
/// with the specified nonnegative weight.
pub fn fit(
    x: &DMatrix<f64>,
    y: &DMatrix<f64>,
    rank: usize,
    ridge: f64,
    protection: Option<(&DMatrix<f64>, f64)>,
) -> Result<Factors, &'static str> {
    if !valid(x) || !valid(y) || x.nrows() != y.nrows() || rank == 0 {
        return Err("invalid calibration rows or rank");
    }
    let penalty = ridge * x.norm_squared() / x.nrows() as f64;
    if !penalty.is_finite() || penalty <= 0.0 || !y.norm().is_finite() || y.norm() == 0.0 {
        return Err("expected positive ridge and finite nonzero calibration norms");
    }
    let design = match protection {
        Some((z, weight))
            if !valid(z) || z.ncols() != x.ncols() || !weight.is_finite() || weight < 0.0 =>
        {
            return Err("invalid protection inputs");
        }
        Some((z, weight)) if weight > 0.0 => {
            let mut stacked = x.clone().insert_rows(x.nrows(), z.nrows(), 0.0);
            stacked.rows_mut(x.nrows(), z.nrows()).copy_from(z);
            stacked
                .rows_mut(x.nrows(), z.nrows())
                .scale_mut(weight.sqrt());
            stacked
        }
        _ => x.clone(),
    };
    if !valid(&design) {
        return Err("protection rows overflowed");
    }
    let svd = SVD::try_new(design, true, true, 1e-14, 10000).ok_or("design SVD failed")?;
    // Control targets are all zero, so only the first rows of U contribute.
    let mut t = svd.u.unwrap().rows(0, x.nrows()).transpose() * y;
    let mut vt = svd.v_t.unwrap();
    for (i, s) in svd.singular_values.iter().enumerate() {
        let scale = s.hypot(penalty.sqrt()).recip();
        t.row_mut(i).scale_mut(s * scale);
        vt.row_mut(i).scale_mut(scale);
    }
    if !valid(&t) || t.norm() == 0.0 {
        return Err("no usable target projection");
    }
    // The leading left singular vectors of T span the same subspace as
    // the leading eigenvectors of T Tᵀ, without squaring its condition number.
    let k = rank.min(t.nrows()).min(t.ncols());
    let basis = SVD::try_new(t.clone(), true, false, 1e-14, 10000)
        .ok_or("target SVD failed")?
        .u
        .unwrap();
    let q = basis.columns(0, k);
    let a = q.transpose() * vt;
    let b = t.transpose() * q;
    let relative_error = ((x * a.transpose()) * b.transpose() - y).norm() / y.norm();
    let a = a.cast::<f32>();
    let b = b.cast::<f32>();
    if !relative_error.is_finite()
        || a.iter().chain(b.iter()).any(|v| !v.is_finite())
        || b.iter().all(|&v| v == 0.0)
    {
        return Err("unrepresentable factors");
    }
    Ok(Factors {
        a,
        b,
        relative_error,
    })
}

/// Estimate a hidden-state correction from selected output-head rows and
/// their desired logit deltas. Add this vector at the matching position.
/// Intervening decoder layers may change the resulting logit effect.
pub fn hidden_delta(
    head: &DMatrix<f64>,
    deltas: &DVector<f64>,
    strength: f64,
    ridge: f64,
) -> Result<DVector<f64>, &'static str> {
    if !valid(head)
        || head.nrows() != deltas.len()
        || deltas.iter().any(|v| !v.is_finite())
        || !strength.is_finite()
        || strength < 0.0
        || !ridge.is_finite()
        || ridge <= 0.0
    {
        return Err("invalid hidden correction inputs");
    }
    let mut gram = head * head.transpose();
    let penalty = ridge * (gram.trace() / head.nrows() as f64).max(1e-12);
    for i in 0..gram.nrows() {
        gram[(i, i)] += penalty;
    }
    if !valid(&gram) {
        return Err("nonfinite regularized Gram matrix");
    }
    let solution = gram
        .cholesky()
        .ok_or("singular regularized Gram matrix")?
        .solve(deltas);
    let result = (head.transpose() * solution) * strength;
    if result.iter().all(|v| v.is_finite()) {
        Ok(result)
    } else {
        Err("nonfinite correction")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ridge_and_protection() {
        let x = DMatrix::identity(2, 2);
        let y = DMatrix::from_diagonal(&DVector::from_vec(vec![4.0, 2.0]));
        let controls = DMatrix::from_row_slice(1, 2, &[1., 0.]);
        let f = fit(&x, &y, 8, 1., Some((&controls, 2.))).unwrap();
        assert!((&f.b * &f.a - DMatrix::identity(2, 2)).norm() < 1e-6);
        assert!((f.relative_error - 0.5_f64.sqrt()).abs() < 1e-10);
        let f = fit(&x, &y, 1, 1., None).unwrap();
        assert_eq!(f.a.nrows(), 1);
        assert!(
            (&f.b * &f.a - DMatrix::from_diagonal(&DVector::from_vec(vec![2., 0.]))).norm() < 1e-6
        );
        assert!(fit(&x, &y, 1, 0., None).is_err());
    }

    #[test]
    fn repeated_head_rows() {
        let head = DMatrix::from_row_slice(2, 3, &[1., 0., 0., 1., 0., 0.]);
        let delta = hidden_delta(&head, &DVector::from_element(2, 3.), 0.5, 1.).unwrap();
        assert!((delta - DVector::from_vec(vec![1., 0., 0.])).norm() < 1e-10);
    }
}
