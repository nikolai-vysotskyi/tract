use std::time::Instant;
use tract_data::half::f16;
use tract_linalg::dyn_quant::{DynQuantScratch, StaticQuantGemm};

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
        (64, 32, 32, 64, 20736),   // Conv_67 -> Conv_79 (pair, uses m1=64,k1=32,m2=32)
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
        let g1 = StaticQuantGemm::new(&w1, m1, k1, s1, b1).unwrap();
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
            println!("single m={m1} k={k1} n={n} kernel={} {:.3} ms {:.1} GMAC/s", g1.kernel_name(), ms, (m1*k1*n) as f64 / (ms*1e6));
            for (name, ns) in g1.time_static_phases(&x, n, n, &mut y, n, &inv1, &vec![0.0; k1], 20).unwrap() {
                println!("   {name:10} {:.3} ms", ns / 1e6);
            }
        } else {
            let w2: Vec<i8> = (0..m2 * k2).map(|_| (rnd() * 254.0 - 127.0) as i8).collect();
            let s2: Vec<f32> = (0..m2).map(|_| 0.01 + rnd() * 0.01).collect();
            let b2: Vec<f32> = (0..m2).map(|_| rnd() - 0.5).collect();
            let inv2: Vec<f32> = (0..k2).map(|_| 0.5 + rnd()).collect();
            let g2 = StaticQuantGemm::new(&w2, m2, k2, s2, b2).unwrap();
            let mut y = vec![f16::from_f32(0.0); m2 * n];
            let mut sc2 = DynQuantScratch::default();
            g1.run_static_pair_f16(&g2, &mut sc, &mut sc2, &x, n, n, &mut y, n, 0, &inv1, &vec![0.0;k1], &inv2, &vec![0.0;k2], true).unwrap();
            let iters = 30;
            let t = Instant::now();
            for _ in 0..iters {
                g1.run_static_pair_f16(&g2, &mut sc, &mut sc2, &x, n, n, &mut y, n, 0, &inv1, &vec![0.0;k1], &inv2, &vec![0.0;k2], true).unwrap();
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let mac = (m1*k1 + m2*k2) * n;
            println!("pair m1={m1} k1={k1} m2={m2} k2={k2} n={n} kernel={} {:.3} ms {:.1} GMAC/s", g1.kernel_name(), ms, mac as f64 / (ms*1e6));
            // no gelu
            let t = Instant::now();
            for _ in 0..iters {
                g1.run_static_pair_f16(&g2, &mut sc, &mut sc2, &x, n, n, &mut y, n, 0, &inv1, &vec![0.0;k1], &inv2, &vec![0.0;k2], false).unwrap();
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("  no-gelu {:.3} ms", ms);
        }
    }
}
