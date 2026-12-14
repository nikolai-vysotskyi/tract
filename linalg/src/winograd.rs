//! Winograd F(4,3) transforms for 3x3, stride 1, dilation 1 convolutions in f32.
//!
//! A tile of 4x4 outputs is computed from a 6x6 input window: the window goes through
//! `B^T d B`, the 36 resulting points are multiplied by the kernel's `G g G^T` in one
//! `[out, in] x [in, tiles]` matrix product each, and the products go through `A^T m A`.
//! The two data transforms live here, together with the kernel transform. On aarch64 they run
//! four tiles to a NEON vector.
//!
//! Layouts: the transformed input `V` is `[36, channels, tiles]`, the product `M` is
//! `[36, out_channels, tiles]` and the transformed kernel `U` is `[36, out_channels, in_channels]`,
//! with tiles in row-major order, [`Geometry::tiles_w`] per tile row.

use std::ops::{Add, Mul, Sub};

/// Points of a transformed tile.
pub const POINTS: usize = 36;

/// Output rows and columns a tile covers.
pub const TILE: usize = 4;

#[cfg(target_arch = "aarch64")]
const LANES: usize = 4;
#[cfg(not(target_arch = "aarch64"))]
const LANES: usize = 1;

/// Shape of one convolution plane: input size, padding before the input, output size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Geometry {
    pub in_h: usize,
    pub in_w: usize,
    pub pad_h: usize,
    pub pad_w: usize,
    pub out_h: usize,
    pub out_w: usize,
}

impl Geometry {
    /// Tile rows.
    pub fn tiles_h(&self) -> usize {
        self.out_h.div_ceil(TILE)
    }

    /// Tiles per row as the transforms of this host lay them out: the row's tile count rounded
    /// up to what one vector holds, the extra tiles being transformed zeros.
    pub fn tiles_w(&self) -> usize {
        self.tiles_w_for(LANES)
    }

    /// Tiles of a plane, the last dimension of `V` and `M`.
    pub fn tiles(&self) -> usize {
        self.tiles_h() * self.tiles_w()
    }

    fn tiles_w_for(&self, lanes: usize) -> usize {
        self.out_w.div_ceil(TILE).next_multiple_of(lanes)
    }

    fn plane_h(&self) -> usize {
        TILE * self.tiles_h() + 2
    }

    fn plane_w(&self, lanes: usize) -> usize {
        TILE * self.tiles_w_for(lanes) + 4
    }
}

trait Lane: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<f32, Output = Self> {
    const N: usize;
    unsafe fn load(p: *const f32) -> Self;
    unsafe fn store(self, p: *mut f32);
    /// The six columns of a window row, for each of the `N` consecutive tiles at `p`.
    unsafe fn load_columns(p: *const f32) -> [Self; 6];
    /// The four outputs of a tile row, for each of the `N` consecutive tiles.
    unsafe fn store_row(row: [Self; 4], p: *mut f32);
    fn splat(x: f32) -> Self;
}

impl Lane for f32 {
    const N: usize = 1;
    unsafe fn load(p: *const f32) -> Self {
        unsafe { *p }
    }
    unsafe fn store(self, p: *mut f32) {
        unsafe { *p = self }
    }
    unsafe fn load_columns(p: *const f32) -> [Self; 6] {
        unsafe { std::array::from_fn(|i| *p.add(i)) }
    }
    unsafe fn store_row(row: [Self; 4], p: *mut f32) {
        unsafe { row.iter().enumerate().for_each(|(i, v)| *p.add(i) = *v) }
    }
    fn splat(x: f32) -> Self {
        x
    }
}

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct V4(std::arch::aarch64::float32x4_t);

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Lane, V4};
    use std::arch::aarch64::*;
    use std::ops::{Add, Mul, Sub};

    impl Add for V4 {
        type Output = V4;
        fn add(self, o: V4) -> V4 {
            V4(unsafe { vaddq_f32(self.0, o.0) })
        }
    }
    impl Sub for V4 {
        type Output = V4;
        fn sub(self, o: V4) -> V4 {
            V4(unsafe { vsubq_f32(self.0, o.0) })
        }
    }
    impl Mul<f32> for V4 {
        type Output = V4;
        fn mul(self, o: f32) -> V4 {
            V4(unsafe { vmulq_n_f32(self.0, o) })
        }
    }

    impl Lane for V4 {
        const N: usize = 4;
        unsafe fn load(p: *const f32) -> Self {
            V4(unsafe { vld1q_f32(p) })
        }
        unsafe fn store(self, p: *mut f32) {
            unsafe { vst1q_f32(p, self.0) }
        }
        unsafe fn load_columns(p: *const f32) -> [Self; 6] {
            unsafe {
                let (a, b) = (vld4q_f32(p), vld4q_f32(p.add(4)));
                [V4(a.0), V4(a.1), V4(a.2), V4(a.3), V4(b.0), V4(b.1)]
            }
        }
        unsafe fn store_row(row: [Self; 4], p: *mut f32) {
            unsafe { vst4q_f32(p, float32x4x4_t(row[0].0, row[1].0, row[2].0, row[3].0)) }
        }
        fn splat(x: f32) -> Self {
            V4(unsafe { vdupq_n_f32(x) })
        }
    }
}

#[cfg(target_arch = "aarch64")]
type Native = V4;
#[cfg(not(target_arch = "aarch64"))]
type Native = f32;

fn input_1d<L: Lane>(x: [L; 6]) -> [L; 6] {
    [
        x[0] * 4.0 - x[2] * 5.0 + x[4],
        (x[1] + x[2]) * -4.0 + x[3] + x[4],
        (x[1] - x[2]) * 4.0 - x[3] + x[4],
        (x[1] - x[3]) * -2.0 - x[2] + x[4],
        (x[1] - x[3]) * 2.0 - x[2] + x[4],
        x[1] * 4.0 - x[3] * 5.0 + x[5],
    ]
}

fn output_1d<L: Lane>(m: [L; 6]) -> [L; 4] {
    let (s1, d1, s2, d2) = (m[1] + m[2], m[1] - m[2], m[3] + m[4], m[3] - m[4]);
    [m[0] + s1 + s2, d1 + d2 * 2.0, s1 + s2 * 4.0, d1 + d2 * 8.0 + m[5]]
}

fn g(k: [f32; 3]) -> [f32; 6] {
    [
        k[0] / 4.0,
        -(k[0] + k[1] + k[2]) / 6.0,
        -(k[0] - k[1] + k[2]) / 6.0,
        k[0] / 24.0 + k[1] / 12.0 + k[2] / 6.0,
        k[0] / 24.0 - k[1] / 12.0 + k[2] / 6.0,
        k[2],
    ]
}

fn columns<L: Lane, const R: usize, const C: usize, const O: usize>(
    d: [[L; C]; R],
    f: impl Fn([L; R]) -> [L; O],
) -> [[L; C]; O] {
    let mut out = [[d[0][0]; C]; O];
    for c in 0..C {
        let col = f(std::array::from_fn(|r| d[r][c]));
        for (o, v) in col.into_iter().enumerate() {
            out[o][c] = v;
        }
    }
    out
}

/// `G g G^T` of every `[3, 3]` kernel of `kernel`, laid out `[o][i][3][3]`, as `U`:
/// `[36, o, i]`.
pub fn transform_kernel(kernel: &[f32], o: usize, i: usize) -> Vec<f32> {
    assert_eq!(kernel.len(), o * i * 9);
    let mut u = vec![0f32; POINTS * o * i];
    for (oi, k) in kernel.as_chunks::<9>().0.iter().enumerate() {
        let rows: [[f32; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| k[3 * r + c]));
        let cols = columns(rows, g);
        for (r, row) in cols.iter().enumerate() {
            for (c, v) in g(*row).into_iter().enumerate() {
                u[(6 * r + c) * o * i + oi] = v;
            }
        }
    }
    u
}

/// The input transform `V`, `[36, channels, tiles]`, of `input`, `[channels, in_h, in_w]`.
/// Everything outside the input reads as zero.
pub fn transform_input(input: &[f32], channels: usize, geo: &Geometry, v: &mut [f32]) {
    input_with::<Native>(input, channels, geo, v)
}

fn input_with<L: Lane>(input: &[f32], channels: usize, geo: &Geometry, v: &mut [f32]) {
    let (in_h, in_w) = (geo.in_h, geo.in_w);
    let (tiles_h, tiles_w) = (geo.tiles_h(), geo.tiles_w_for(L::N));
    let tiles = tiles_h * tiles_w;
    let (plane_h, plane_w) = (geo.plane_h(), geo.plane_w(L::N));
    assert_eq!(input.len(), channels * in_h * in_w);
    assert_eq!(v.len(), POINTS * channels * tiles);
    let rows = in_h.min(plane_h.saturating_sub(geo.pad_h));
    let cols = in_w.min(plane_w.saturating_sub(geo.pad_w));
    let mut plane = vec![0f32; plane_h * plane_w];
    for (c, src) in input.chunks_exact(in_h * in_w).enumerate() {
        for y in 0..rows {
            let dst = (y + geo.pad_h) * plane_w + geo.pad_w;
            plane[dst..dst + cols].copy_from_slice(&src[y * in_w..][..cols]);
        }
        for ty in 0..tiles_h {
            for tx in (0..tiles_w).step_by(L::N) {
                // SAFETY: the window reads rows `4 ty..4 ty + 6` and columns up to
                // `4 (tx + N - 1) + 4 + 4 N`, inside the plane by its dimensions; the stores
                // stay in the tile row of `V`, `tx + N <= tiles_w`.
                unsafe {
                    let base = plane.as_ptr().add(TILE * ty * plane_w + TILE * tx);
                    let d: [[L; 6]; 6] =
                        std::array::from_fn(|i| L::load_columns(base.add(i * plane_w)));
                    let t = columns(d, input_1d);
                    let t: [[L; 6]; 6] = std::array::from_fn(|r| input_1d(t[r]));
                    let at = v.as_mut_ptr().add(c * tiles + ty * tiles_w + tx);
                    for (p, point) in t.iter().flatten().enumerate() {
                        point.store(at.add(p * channels * tiles));
                    }
                }
            }
        }
    }
}

/// The output of `M`, `[36, channels, tiles]`, plus `bias` per channel, as
/// `[channels, out_h, out_w]` in `y`.
pub fn transform_output(m: &[f32], bias: &[f32], channels: usize, geo: &Geometry, y: &mut [f32]) {
    output_with::<Native>(m, bias, channels, geo, y)
}

fn output_with<L: Lane>(m: &[f32], bias: &[f32], channels: usize, geo: &Geometry, y: &mut [f32]) {
    let (out_h, out_w) = (geo.out_h, geo.out_w);
    let (tiles_h, tiles_w) = (geo.tiles_h(), geo.tiles_w_for(L::N));
    let tiles = tiles_h * tiles_w;
    assert_eq!(m.len(), POINTS * channels * tiles);
    assert_eq!(bias.len(), channels);
    assert_eq!(y.len(), channels * out_h * out_w);
    for (c, dst) in y.chunks_exact_mut(out_h * out_w).enumerate() {
        let bias = L::splat(bias[c]);
        for ty in 0..tiles_h {
            for tx in (0..tiles_w).step_by(L::N) {
                let mut stage = [0f32; TILE * TILE * 4];
                // SAFETY: the loads stay in the tile row of `M`, `tx + N <= tiles_w`; a store
                // writes `4 N` values of a row, in `dst` when the group lies inside the output
                // and in `stage` otherwise.
                unsafe {
                    let at = m.as_ptr().add(c * tiles + ty * tiles_w + tx);
                    let mp: [[L; 6]; 6] = std::array::from_fn(|r| {
                        std::array::from_fn(|k| L::load(at.add((6 * r + k) * channels * tiles)))
                    });
                    let t = columns(mp, output_1d);
                    let o: [[L; 4]; 4] = std::array::from_fn(|r| output_1d(t[r]).map(|v| v + bias));
                    let (x0, row0) = (TILE * tx, TILE * ty);
                    let inside = row0 + TILE <= out_h && x0 + TILE * L::N <= out_w;
                    for (i, row) in o.iter().enumerate() {
                        let target = if inside {
                            dst.as_mut_ptr().add((row0 + i) * out_w + x0)
                        } else {
                            stage.as_mut_ptr().add(i * TILE * L::N)
                        };
                        L::store_row(*row, target);
                    }
                    if !inside {
                        for i in 0..TILE.min(out_h.saturating_sub(row0)) {
                            let n = (TILE * L::N).min(out_w.saturating_sub(x0));
                            dst[(row0 + i) * out_w + x0..][..n]
                                .copy_from_slice(&stage[i * TILE * L::N..][..n]);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(len: usize, seed: usize) -> Vec<f32> {
        (0..len).map(|i| (((i + seed) * 7919 % 211) as f32 - 105.) / 50.).collect()
    }

    fn direct(
        input: &[f32],
        kernel: &[f32],
        bias: &[f32],
        (ci, co): (usize, usize),
        geo: &Geometry,
    ) -> Vec<f32> {
        let mut y = vec![0f32; co * geo.out_h * geo.out_w];
        for o in 0..co {
            for r in 0..geo.out_h {
                for c in 0..geo.out_w {
                    let mut sum = bias[o];
                    for i in 0..ci {
                        for a in 0..3 {
                            for b in 0..3 {
                                let (yy, xx) =
                                    ((r + a) as isize - geo.pad_h as isize, (c + b) as isize);
                                let xx = xx - geo.pad_w as isize;
                                if yy < 0 || xx < 0 || yy >= geo.in_h as isize {
                                    continue;
                                }
                                if xx >= geo.in_w as isize {
                                    continue;
                                }
                                sum += kernel[((o * ci + i) * 3 + a) * 3 + b]
                                    * input[(i * geo.in_h + yy as usize) * geo.in_w + xx as usize];
                            }
                        }
                    }
                    y[(o * geo.out_h + r) * geo.out_w + c] = sum;
                }
            }
        }
        y
    }

    fn winograd<L: Lane>(
        input: &[f32],
        kernel: &[f32],
        bias: &[f32],
        (ci, co): (usize, usize),
        geo: &Geometry,
    ) -> Vec<f32> {
        let tiles = geo.tiles_h() * geo.tiles_w_for(L::N);
        let u = transform_kernel(kernel, co, ci);
        let mut v = vec![0f32; POINTS * ci * tiles];
        input_with::<L>(input, ci, geo, &mut v);
        let mut m = vec![0f32; POINTS * co * tiles];
        for p in 0..POINTS {
            for o in 0..co {
                for t in 0..tiles {
                    m[(p * co + o) * tiles + t] = (0..ci)
                        .map(|i| u[(p * co + o) * ci + i] * v[(p * ci + i) * tiles + t])
                        .sum();
                }
            }
        }
        let mut y = vec![f32::NAN; co * geo.out_h * geo.out_w];
        output_with::<L>(&m, bias, co, geo, &mut y);
        y
    }

    fn check<L: Lane>(in_h: usize, in_w: usize, pad: usize, ci: usize, co: usize) {
        let geo = Geometry {
            in_h,
            in_w,
            pad_h: pad,
            pad_w: pad,
            out_h: in_h + 2 * pad - 2,
            out_w: in_w + 2 * pad - 2,
        };
        let input = pattern(ci * in_h * in_w, 1);
        let kernel = pattern(co * ci * 9, 2);
        let bias = pattern(co, 3);
        let want = direct(&input, &kernel, &bias, (ci, co), &geo);
        let got = winograd::<L>(&input, &kernel, &bias, (ci, co), &geo);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let tol = 1e-4 * (1. + w.abs());
            assert!((g - w).abs() <= tol, "{in_h}x{in_w} pad {pad} at {i}: got {g}, want {w}");
        }
    }

    fn sweep<L: Lane>() {
        for (h, w) in [(3, 3), (4, 4), (5, 7), (6, 6), (9, 17), (13, 5), (16, 33), (24, 24)] {
            for pad in 0..=2 {
                check::<L>(h, w, pad, 5, 3);
            }
        }
        check::<L>(36, 36, 1, 17, 24);
    }

    #[test]
    fn scalar_matches_direct() {
        sweep::<f32>();
    }

    #[test]
    fn native_matches_direct() {
        sweep::<Native>();
    }
}
