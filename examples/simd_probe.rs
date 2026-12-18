//! Local AArch64 probe. Run with cargo run --release --example simd_probe.
//! Times only the inner reductions, including query normalization per element.
#[cfg(not(target_arch = "aarch64"))]
fn main() {
    eprintln!("Requires AArch64 NEON");
    std::process::exit(2);
}

#[cfg(target_arch = "aarch64")]
fn main() {
    probe::run()
}

#[cfg(target_arch = "aarch64")]
mod probe {
    use std::{arch::aarch64::*, hint::black_box, time::Instant};

    #[inline(never)]
    fn dot(a: &[f32], b: &[f32], norm: f32) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * (y / norm)).sum()
    }

    #[inline(never)]
    fn dot_neon(a: &[f32], b: &[f32], norm: f32) -> f32 {
        let n = a.len().min(b.len());
        let (aa, at) = a[..n].as_chunks::<4>();
        let (bb, bt) = b[..n].as_chunks::<4>();
        let mut s = -0.0;
        // SAFETY: run checks NEON support. Each load reads four valid floats.
        unsafe {
            let divisor = vdupq_n_f32(norm);
            for (x, y) in aa.iter().zip(bb) {
                let z = vmulq_f32(
                    vld1q_f32(x.as_ptr()),
                    vdivq_f32(vld1q_f32(y.as_ptr()), divisor),
                );
                s += vgetq_lane_f32::<0>(z);
                s += vgetq_lane_f32::<1>(z);
                s += vgetq_lane_f32::<2>(z);
                s += vgetq_lane_f32::<3>(z);
            }
        }
        at.iter()
            .zip(bt)
            .fold(s, |sum, (x, y)| sum + x * (y / norm))
    }

    type Bin = (u32, f64);
    #[inline(never)]
    fn mass(f: &[Bin], m: f64, l: f64) -> f64 {
        f.iter().map(|&(_, x)| m.clamp(x - l, x + l)).sum()
    }

    #[inline(never)]
    fn mass_neon(f: &[Bin], m: f64, l: f64) -> f64 {
        let (pairs, tail) = f.as_chunks::<2>();
        let mut s = -0.0;
        // SAFETY: run checks NEON support. Gather frequencies from tuples
        // without assuming a tuple field order or reading padding.
        unsafe {
            let penalty = vdupq_n_f64(l);
            let mid = vdupq_n_f64(m);
            for pair in pairs {
                let x = vld1q_f64([pair[0].1, pair[1].1].as_ptr());
                let z = vminq_f64(vmaxq_f64(mid, vsubq_f64(x, penalty)), vaddq_f64(x, penalty));
                s += vgetq_lane_f64::<0>(z);
                s += vgetq_lane_f64::<1>(z);
            }
        }
        tail.iter()
            .fold(s, |sum, &(_, x)| sum + m.clamp(x - l, x + l))
    }

    fn measure<T: Copy>(n: usize, mut f: impl FnMut() -> T) -> f64 {
        let reps = 2_000_000 / n;
        let start = Instant::now();
        for _ in 0..reps {
            black_box(f());
        }
        let elapsed = start.elapsed().as_nanos();
        assert!(elapsed > 0);
        elapsed as f64 / reps as f64
    }

    fn compare<T: Copy>(kernel: &str, n: usize, arms: [impl Fn() -> T; 2]) {
        let mut rows = [[0.0_f64; 15]; 3];
        for i in 0..16 {
            let mut t = [0.; 2];
            for j in [i % 2, 1 - i % 2] {
                t[j] = measure(n, &arms[j]);
            }
            if i > 0 {
                for (row, value) in rows.iter_mut().zip([t[0], t[1], t[0] / t[1]]) {
                    row[i - 1] = value;
                }
            }
        }
        let [s, v, r] = rows.map(|mut a| {
            a.sort_unstable_by(f64::total_cmp);
            a[7]
        });
        println!("{kernel} n={n} scalar_ns={s:.3} neon_ns={v:.3} median_paired_ratio={r:.3}");
    }

    pub fn run() {
        assert!(std::arch::is_aarch64_feature_detected!("neon"));
        let mut seed = 42_u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 / 2147483648.0
        };
        let mut a: Vec<_> = (0..1537).map(|_| sample()).collect();
        let b: Vec<_> = (0..1537).map(|_| sample()).collect();
        let an = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut a {
            *x /= an;
        }
        let f: Vec<_> = (0..1537)
            .map(|i| (i, f64::from(sample().abs()) + 0.001))
            .collect();
        for n in (0..=65).chain([127, 128, 129, 383, 384, 385, 768, 1024, 1537]) {
            let (a, b) = (&a[..n], &b[..n]);
            let norm = b
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(f32::MIN_POSITIVE);
            let total = f[..n]
                .iter()
                .map(|p| p.1)
                .sum::<f64>()
                .max(f64::MIN_POSITIVE);
            let bins: Vec<_> = f[..n].iter().map(|&(i, x)| (i, x / total)).collect();
            let m = 1. / n.max(1) as f64;
            let l = m * 0.2;
            assert_eq!(dot(a, b, norm).to_bits(), dot_neon(a, b, norm).to_bits());
            for x in [0.0, m / 2., m, 2. * m, 1.] {
                assert_eq!(
                    mass(&bins, x, l).to_bits(),
                    mass_neon(&bins, x, l).to_bits()
                );
            }
            if !cfg!(debug_assertions) && [8, 32, 384, 385, 768, 1537].contains(&n) {
                compare(
                    "dot",
                    n,
                    [dot, dot_neon]
                        .map(|op| move || op(black_box(a), black_box(b), black_box(norm))),
                );
                let slice = bins.as_slice();
                compare(
                    "mass",
                    n,
                    [mass, mass_neon]
                        .map(|op| move || op(black_box(slice), black_box(m), black_box(l))),
                );
            }
        }
        println!("Bitwise checks passed");
    }
}
