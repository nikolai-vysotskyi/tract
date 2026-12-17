use std::time::Instant;
use tract_data::half::f16;
use tract_linalg::dyn_quant::{DynQuantScratch, StaticQuantGemm};
use tract_linalg::routines::gelu_approx_f16;

fn verify_single(
    w: &[i8],
    s: &[f32],
    b: &[f32],
    inv: &[f32],
    x: &[f16],
    y: &[f16],
    m: usize,
    k: usize,
    n: usize,
) -> f32 {
    let mut maxerr = 0.0f32;
    for mi in 0..m {
        for j in 0..n.min(33) {
            let mut acc = 0i32;
            for kk in 0..k {
                let q = (x[kk * n + j].to_f32() * inv[kk]).round_ties_even().clamp(-128.0, 127.0)
                    as i32;
                acc += w[mi * k + kk] as i32 * q;
            }
            let want = acc as f32 * s[mi] + b[mi];
            let got = y[mi * n + j].to_f32();
            maxerr = maxerr.max((got - want).abs());
        }
    }
    maxerr
}

fn verify_pair(
    w1: &[i8],
    s1: &[f32],
    b1: &[f32],
    inv1: &[f32],
    w2: &[i8],
    s2: &[f32],
    b2: &[f32],
    inv2: &[f32],
    x: &[f16],
    y: &[f16],
    m1: usize,
    k1: usize,
    m2: usize,
    k2: usize,
    n: usize,
) -> f32 {
    let mut maxerr = 0.0f32;
    let mut mid = vec![f16::from_f32(0.0); m1];
    for j in 0..n.min(9) {
        for mi in 0..m1 {
            let mut acc = 0i32;
            for kk in 0..k1 {
                let q = (x[kk * n + j].to_f32() * inv1[kk]).round_ties_even().clamp(-128.0, 127.0)
                    as i32;
                acc += w1[mi * k1 + kk] as i32 * q;
            }
            mid[mi] = f16::from_f32(acc as f32 * s1[mi] + b1[mi]);
        }
        gelu_approx_f16(&mut mid).unwrap();
        for mi in 0..m2 {
            let mut acc = 0i32;
            for kk in 0..k2 {
                let q = (mid[kk].to_f32() * inv2[kk]).round_ties_even().clamp(-128.0, 127.0) as i32;
                acc += w2[mi * k2 + kk] as i32 * q;
            }
            let want = acc as f32 * s2[mi] + b2[mi];
            let got = y[mi * n + j].to_f32();
            maxerr = maxerr.max((got - want).abs());
        }
    }
    maxerr
}

fn main() {
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let cases: Vec<(usize, usize, usize, usize, usize)> = vec![
        // m1, k1, m2(0=single), k2, n
        (64, 32, 32, 64, 20736), // Conv_67 -> Conv_79 (pair, uses m1=64,k1=32,m2=32)
        (32, 64, 0, 0, 20736),
        (64, 32, 0, 0, 20736),
        (96, 48, 48, 96, 5184),
        (48, 96, 0, 0, 5184),
        (96, 48, 0, 0, 5184),
        (128, 64, 64, 128, 1296),
        (320, 160, 160, 320, 324),
        (64, 32, 0, 0, 5184),
    ];
    for (m1, k1, m2, k2, n) in cases {
        let w1: Vec<i8> = (0..m1 * k1).map(|_| (rnd() * 254.0 - 127.0) as i8).collect();
        let s1: Vec<f32> = (0..m1).map(|_| 0.01 + rnd() * 0.01).collect();
        let b1: Vec<f32> = (0..m1).map(|_| rnd() - 0.5).collect();
        let inv1: Vec<f32> = (0..k1).map(|_| 0.5 + rnd()).collect();
        let g1 = StaticQuantGemm::new(&w1, m1, k1, s1.clone(), b1.clone()).unwrap();
        let x: Vec<f16> = (0..k1 * n).map(|_| f16::from_f32(rnd() * 4.0 - 2.0)).collect();
        let mut sc = DynQuantScratch::default();
        if m2 == 0 {
            let mut y = vec![f16::from_f32(0.0); m1 * n];
            g1.run_static_f16(&mut sc, &x, n, n, &mut y, n, 0, &inv1, &vec![0.0; k1]).unwrap();
            let iters = 30;
            let t = Instant::now();
            for _ in 0..iters {
                g1.run_static_f16(&mut sc, &x, n, n, &mut y, n, 0, &inv1, &vec![0.0; k1]).unwrap();
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!(
                "single m={m1} k={k1} n={n} kernel={} {:.3} ms {:.1} GMAC/s",
                g1.kernel_name(),
                ms,
                (m1 * k1 * n) as f64 / (ms * 1e6)
            );
            let verr = verify_single(&w1, &s1, &b1, &inv1, &x, &y, m1, k1, n);
            println!("   verify maxerr {verr:.5}");
            let phases =
                g1.time_static_phases(&x, n, n, &mut y, n, &inv1, &vec![0.0; k1], 20).unwrap();
            let verr2 = verify_single(&w1, &s1, &b1, &inv1, &x, &y, m1, k1, n);
            for (name, ns) in phases {
                println!("   {name:10} {:.3} ms (err after {verr2:.5})", ns / 1e6);
            }
        } else {
            let w2: Vec<i8> = (0..m2 * k2).map(|_| (rnd() * 254.0 - 127.0) as i8).collect();
            let s2: Vec<f32> = (0..m2).map(|_| 0.01 + rnd() * 0.01).collect();
            let b2: Vec<f32> = (0..m2).map(|_| rnd() - 0.5).collect();
            let inv2: Vec<f32> = (0..k2).map(|_| 0.5 + rnd()).collect();
            let g2 = StaticQuantGemm::new(&w2, m2, k2, s2.clone(), b2.clone()).unwrap();
            let mut y = vec![f16::from_f32(0.0); m2 * n];
            let mut sc2 = DynQuantScratch::default();
            g1.run_static_pair_f16(
                &g2,
                &mut sc,
                &mut sc2,
                &x,
                n,
                n,
                &mut y,
                n,
                0,
                &inv1,
                &vec![0.0; k1],
                &inv2,
                &vec![0.0; k2],
                true,
            )
            .unwrap();
            let iters = 30;
            let t = Instant::now();
            for _ in 0..iters {
                g1.run_static_pair_f16(
                    &g2,
                    &mut sc,
                    &mut sc2,
                    &x,
                    n,
                    n,
                    &mut y,
                    n,
                    0,
                    &inv1,
                    &vec![0.0; k1],
                    &inv2,
                    &vec![0.0; k2],
                    true,
                )
                .unwrap();
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let mac = (m1 * k1 + m2 * k2) * n;
            println!(
                "pair m1={m1} k1={k1} m2={m2} k2={k2} n={n} kernel={} {:.3} ms {:.1} GMAC/s",
                g1.kernel_name(),
                ms,
                mac as f64 / (ms * 1e6)
            );
            let verr =
                verify_pair(&w1, &s1, &b1, &inv1, &w2, &s2, &b2, &inv2, &x, &y, m1, k1, m2, k2, n);
            println!("   pair verify maxerr {verr:.5}");
            // no gelu
            let t = Instant::now();
            for _ in 0..iters {
                g1.run_static_pair_f16(
                    &g2,
                    &mut sc,
                    &mut sc2,
                    &x,
                    n,
                    n,
                    &mut y,
                    n,
                    0,
                    &inv1,
                    &vec![0.0; k1],
                    &inv2,
                    &vec![0.0; k2],
                    false,
                )
                .unwrap();
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("  no-gelu {:.3} ms", ms);
        }
    }
}
