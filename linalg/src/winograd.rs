//! Winograd F(4,3) transforms for 3x3, stride 1, dilation 1 convolutions in f32.
//!
//! A tile of 4x4 outputs is computed from a 6x6 input window: the window goes through
//! `B^T d B`, the 36 resulting points are multiplied by the kernel's `G g G^T` in one
//! `[out, in] x [in, tiles]` matrix product each, and the products go through `A^T m A`.
//! The two data transforms live here, together with the kernel transform. On aarch64 they run
//! four tiles to a NEON vector. [`crate::winograd_conv`] drives them.
//!
//! The transformed kernel `U` is `[36, out_channels, in_channels]`. Tiles are in row-major order,
//! [`Geometry::tiles_w`] per tile row.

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
}

pub(crate) trait Lane:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<f32, Output = Self>
{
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
pub(crate) struct V4(std::arch::aarch64::float32x4_t);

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
pub(crate) type Native = V4;
#[cfg(not(target_arch = "aarch64"))]
pub(crate) type Native = f32;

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

/// Transforms the six-by-six windows of `L::N` neighbouring tiles starting at `base`, `stride`
/// floats between window rows: point `6 r + c` of the result holds that point of each tile.
///
/// # Safety
/// The window rows must be readable up to `4 L::N + 4` floats.
pub(crate) unsafe fn input_tile<L: Lane>(base: *const f32, stride: usize) -> [[L; 6]; 6] {
    unsafe {
        let d: [[L; 6]; 6] = std::array::from_fn(|i| L::load_columns(base.add(i * stride)));
        let t = columns(d, input_1d);
        std::array::from_fn(|r| input_1d(t[r]))
    }
}

/// Transforms `L::N` neighbouring tiles of products, point `6 r + c` in `m[r][c]`, and adds `bias`.
pub(crate) fn output_tile<L: Lane>(m: [[L; 6]; 6], bias: L) -> [[L; 4]; 4] {
    let t = columns(m, output_1d);
    std::array::from_fn(|r| output_1d(t[r]).map(|v| v + bias))
}

/// Writes the output tiles `o` of tile row `ty` starting at tile `tx` into the `[out_h, out_w]`
/// plane at `dst`, leaving out whatever lies beyond the plane.
///
/// # Safety
/// `dst` must point to `geo.out_h * geo.out_w` writable floats.
pub(crate) unsafe fn store_tile<L: Lane>(
    o: [[L; 4]; 4],
    dst: *mut f32,
    geo: &Geometry,
    (ty, tx): (usize, usize),
) {
    let (out_h, out_w) = (geo.out_h, geo.out_w);
    let (x0, row0) = (TILE * tx, TILE * ty);
    let inside = row0 + TILE <= out_h && x0 + TILE * L::N <= out_w;
    let mut stage = [0f32; TILE * TILE * 4];
    unsafe {
        for (i, row) in o.iter().enumerate() {
            let target = if inside {
                dst.add((row0 + i) * out_w + x0)
            } else {
                stage.as_mut_ptr().add(i * TILE * L::N)
            };
            L::store_row(*row, target);
        }
        if !inside {
            for i in 0..TILE.min(out_h.saturating_sub(row0)) {
                let n = (TILE * L::N).min(out_w.saturating_sub(x0));
                std::ptr::copy_nonoverlapping(
                    stage.as_ptr().add(i * TILE * L::N),
                    dst.add((row0 + i) * out_w + x0),
                    n,
                );
            }
        }
    }
}
