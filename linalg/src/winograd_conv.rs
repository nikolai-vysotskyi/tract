//! Cache-blocked Winograd F(4,3) convolution, f32.
//!
//! Tiles are processed in blocks small enough for the transformed input and the products of a
//! block to stay in cache. For each block the input transform writes straight into the packed
//! right-hand panels of a matrix kernel, one operand per transform point, the kernel multiplies
//! each against the matching pre-packed `U`, and the output transform reads the products back.

use std::cell::RefCell;

use tract_data::internal::*;

use crate::frame::mmm::{
    AsInputValue, FusedSpec, MMMInputFormat, MMMInputValue, MatMatMul, MmmDispatch, OutputStore,
    PackedExoticFact, Query, ScratchSpace,
};
use crate::pack::PackedFormat;
use crate::winograd::{
    Geometry, Lane, Native, POINTS, TILE, input_tile, output_tile, store_tile, transform_kernel,
};

const PAD_FLOATS: usize = 16;

/// A 3x3, stride 1, dilation 1 convolution with constant kernel and bias, on one image.
#[derive(Debug)]
pub struct WinogradConv {
    geo: Geometry,
    ci: usize,
    co: usize,
    mmm: Box<dyn MatMatMul>,
    packing: usize,
    b_format: PackedFormat,
    u: Vec<Box<dyn MMMInputValue>>,
    bias: Vec<f32>,
    block: usize,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct Panels {
    addr: usize,
    panel_bytes: usize,
    mn: usize,
    fact: PackedExoticFact,
}

impl std::fmt::Display for Panels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Winograd panels {}", self.fact)
    }
}

impl MMMInputValue for Panels {
    fn format(&self) -> &dyn MMMInputFormat {
        &*self.fact.format
    }
    fn scratch_panel_buffer_layout(&self) -> Option<std::alloc::Layout> {
        None
    }
    fn panel_bytes(&self, i: usize, _buffer: Option<*mut u8>) -> TractResult<*const u8> {
        Ok((self.addr + i * self.panel_bytes) as *const u8)
    }
    fn mn(&self) -> usize {
        self.mn
    }
    fn k(&self) -> usize {
        self.fact.k
    }
    fn exotic_fact(&self) -> &dyn ExoticFact {
        &self.fact
    }
    fn extract_at_mn_f16(&self, _mn: usize, _slice: &mut [f16]) -> TractResult<()> {
        bail!("Winograd panels are not extractable")
    }
    fn extract_at_mn_f32(&self, _mn: usize, _slice: &mut [f32]) -> TractResult<()> {
        bail!("Winograd panels are not extractable")
    }
}

#[derive(Default)]
struct Work {
    v: Vec<f32>,
    m: Vec<f32>,
    scratch: Option<Box<dyn ScratchSpace>>,
}

thread_local! {
    static WORK: RefCell<Work> = RefCell::new(Work::default());
}

fn aligned(buffer: &mut Vec<f32>, len: usize, alignment_bytes: usize) -> *mut f32 {
    let slack = alignment_bytes.max(64) / 4;
    if buffer.len() < len + slack {
        *buffer = vec![0f32; len + slack];
    }
    let skip = buffer.as_ptr().align_offset(slack * 4);
    buffer[skip..].as_mut_ptr()
}

impl WinogradConv {
    /// A convolution of `[ci, in_h, in_w]` by `kernel` (`[co, ci, 3, 3]`) plus `bias` (`[co]`),
    /// processing blocks of tiles whose transformed input and products take about `block_bytes`.
    pub fn new(
        kernel: &[f32],
        bias: &[f32],
        (ci, co): (usize, usize),
        geo: Geometry,
        block_bytes: usize,
    ) -> TractResult<Self> {
        ensure!(kernel.len() == co * ci * 9 && bias.len() == co);
        let tiles = geo.tiles();
        let query = Query {
            allow_extractor: false,
            ..Query::plain(f32::datum_type(), Some(co), Some(ci), Some(tiles))
        };
        let (mmm, packing, _) =
            MmmDispatch::native().pick(&query).context("No f32 matrix multiplication kernel")?;
        let (a_format, b_format) = &mmm.packings()[packing];
        let b_format = b_format
            .downcast_ref::<PackedFormat>()
            .filter(|f| f.dt == f32::datum_type())
            .context("The kernel does not take plain f32 panels")?
            .clone();
        let nr = mmm.nr();
        ensure!(nr % Native::N == 0, "Kernel {} is narrower than a transform vector", mmm.name());
        let u = transform_kernel(kernel, co, ci);
        let u = u
            .chunks_exact(co * ci)
            .map(|u| a_format.prepare_one(&Tensor::from_shape(&[co, ci], u)?, 1, 0))
            .collect::<TractResult<Vec<_>>>()?;
        let per_tile = 4 * POINTS * (ci + co);
        let block = (block_bytes / per_tile).max(1).next_multiple_of(nr);
        let block = block.min(tiles.next_multiple_of(nr));
        Ok(WinogradConv { geo, ci, co, mmm, packing, b_format, u, bias: bias.to_vec(), block })
    }

    /// Name of the matrix kernel the products run on.
    pub fn kernel_name(&self) -> &str {
        self.mmm.name()
    }

    /// Tiles per block.
    pub fn block(&self) -> usize {
        self.block
    }

    /// Fused multiply-adds of the products.
    pub fn fmas(&self) -> usize {
        POINTS * self.co * self.ci * self.geo.tiles()
    }

    /// Convolves `input` (`[ci, in_h, in_w]`) into `output` (`[co, out_h, out_w]`).
    pub fn run(&self, input: &[f32], output: &mut [f32]) -> TractResult<()> {
        let geo = &self.geo;
        ensure!(input.len() == self.ci * geo.in_h * geo.in_w);
        ensure!(output.len() == self.co * geo.out_h * geo.out_w);
        WORK.with(|work| self.run_with(&mut work.borrow_mut(), input, output))
    }

    fn run_with(&self, work: &mut Work, input: &[f32], output: &mut [f32]) -> TractResult<()> {
        let (nr, mr) = (self.mmm.nr(), self.mmm.mr());
        let panel_f32 = self.b_format.single_panel_len(self.ci);
        let point_f32 = (self.block / nr) * panel_f32 + PAD_FLOATS;
        let m_point = self.block + PAD_FLOATS;
        let v = aligned(&mut work.v, POINTS * point_f32, self.b_format.alignment());
        let m = aligned(&mut work.m, self.co * POINTS * m_point, 64);
        // SAFETY: the scratch space is only handed to the kernel that allocated or accepted it.
        unsafe {
            if !work.scratch.as_deref().is_some_and(|s| self.mmm.can_use_scratch_space(s)) {
                work.scratch = Some(self.mmm.allocate_scratch_space());
            }
        }
        let scratch = work.scratch.as_deref_mut().context("No scratch space")?;
        let fact = PackedExoticFact {
            format: Box::new(self.b_format.clone()),
            mn: self.block.to_dim(),
            k: self.ci,
        };
        let panels: Vec<Panels> = (0..POINTS)
            .map(|p| Panels {
                addr: v as usize + 4 * p * point_f32,
                panel_bytes: 4 * panel_f32,
                mn: self.block,
                fact: fact.clone(),
            })
            .collect();
        let row_byte_stride = (4 * POINTS * m_point) as isize;
        let store = |p: usize| OutputStore {
            // SAFETY: point `p` of the products is inside the `m` allocation.
            ptr: unsafe { m.add(p * m_point) } as *mut u8,
            row_byte_stride,
            col_byte_stride: 4,
            panel_row_byte_stride: row_byte_stride * mr as isize,
            panel_col_byte_stride: 4 * nr as isize,
            item_size: 4,
            item_count: self.co * POINTS * m_point,
            datum_type: f32::datum_type(),
            ker_item_size: 4,
        };
        let tiles = self.geo.tiles();
        for t0 in (0..tiles).step_by(self.block) {
            let count = self.block.min(tiles - t0);
            // SAFETY: `v` holds `POINTS * point_f32` floats and `count <= block` tiles are
            // written to panels of `panel_f32` floats, `point_f32` apart.
            unsafe { self.input_block(input, v, (t0, count), (point_f32, panel_f32)) };
            for p in 0..POINTS {
                let specs = [
                    FusedSpec::AddMatMul {
                        a: AsInputValue::Borrowed(&*self.u[p]),
                        b: AsInputValue::Borrowed(&panels[p]),
                        packing: self.packing,
                    },
                    FusedSpec::Store(store(p)),
                ];
                // SAFETY: `a` is `co x ci`, `b` holds `block >= n` columns of `ci` rows, and the
                // store covers `co x n` floats of the point's slice of `m`.
                unsafe {
                    self.mmm.run_with_scratch_space(
                        self.co,
                        count.next_multiple_of(nr),
                        &mut *scratch,
                        &specs,
                    )?
                };
            }
            // SAFETY: the products of the block are in `m`.
            unsafe { self.output_block(m, m_point, (t0, count), output) };
        }
        Ok(())
    }

    unsafe fn input_block(
        &self,
        input: &[f32],
        v: *mut f32,
        (t0, count): (usize, usize),
        (point_f32, panel_f32): (usize, usize),
    ) {
        let geo = &self.geo;
        let nr = self.mmm.nr();
        let tiles_w = geo.tiles_w();
        let width = TILE * Native::N + 4;
        let (in_h, in_w) = (geo.in_h as isize, geo.in_w as isize);
        let mut stage = [0f32; 6 * (TILE * 4 + 4)];
        for c in 0..self.ci {
            let plane = &input[c * geo.in_h * geo.in_w..][..geo.in_h * geo.in_w];
            for g in (0..count).step_by(Native::N) {
                let t = t0 + g;
                let y0 = (TILE * (t / tiles_w)) as isize - geo.pad_h as isize;
                let x0 = (TILE * (t % tiles_w)) as isize - geo.pad_w as isize;
                let interior = y0 >= 0 && x0 >= 0 && y0 + 6 <= in_h && x0 + width as isize <= in_w;
                // SAFETY: an interior window lies inside `plane`; the stage is `6 x width`.
                unsafe {
                    let tile = if interior {
                        input_tile::<Native>(plane.as_ptr().offset(y0 * in_w + x0), geo.in_w)
                    } else {
                        stage.fill(0.);
                        for r in 0..6isize {
                            let y = y0 + r;
                            let (xs, xe) = (x0.max(0), (x0 + width as isize).min(in_w));
                            if y >= 0 && y < in_h && xs < xe {
                                std::ptr::copy_nonoverlapping(
                                    plane.as_ptr().offset(y * in_w + xs),
                                    stage.as_mut_ptr().offset(r * width as isize + xs - x0),
                                    (xe - xs) as usize,
                                );
                            }
                        }
                        input_tile::<Native>(stage.as_ptr(), width)
                    };
                    let dst = v.add((g / nr) * panel_f32 + c * nr + g % nr);
                    for (p, point) in tile.iter().flatten().enumerate() {
                        point.store(dst.add(p * point_f32));
                    }
                }
            }
        }
    }

    unsafe fn output_block(
        &self,
        m: *const f32,
        m_point: usize,
        (t0, count): (usize, usize),
        output: &mut [f32],
    ) {
        let geo = &self.geo;
        let tiles_w = geo.tiles_w();
        let plane = geo.out_h * geo.out_w;
        for (c, bias) in self.bias.iter().enumerate() {
            let bias = Native::splat(*bias);
            let dst = output[c * plane..][..plane].as_mut_ptr();
            for g in (0..count).step_by(Native::N) {
                let t = t0 + g;
                // SAFETY: the loads stay in row `c` of `m`, `g + N <= block`.
                unsafe {
                    let at = m.add(c * POINTS * m_point + g);
                    let products: [[Native; 6]; 6] = std::array::from_fn(|r| {
                        std::array::from_fn(|k| Native::load(at.add((6 * r + k) * m_point)))
                    });
                    store_tile(output_tile(products, bias), dst, geo, (t / tiles_w, t % tiles_w));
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
                                let yy = (r + a) as isize - geo.pad_h as isize;
                                let xx = (c + b) as isize - geo.pad_w as isize;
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

    fn check(in_h: usize, in_w: usize, pad: usize, (ci, co): (usize, usize), block_bytes: usize) {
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
        let conv = WinogradConv::new(&kernel, &bias, (ci, co), geo, block_bytes).unwrap();
        let mut got = vec![f32::NAN; want.len()];
        conv.run(&input, &mut got).unwrap();
        let err: f32 = got.iter().zip(&want).map(|(g, w)| (g - w).powi(2)).sum();
        let norm: f32 = want.iter().map(|w| w.powi(2)).sum();
        assert!(
            (err / norm).sqrt() < 2e-5,
            "{in_h}x{in_w} pad {pad} {}: rel_l2 {}",
            conv.kernel_name(),
            (err / norm).sqrt()
        );
    }

    #[test]
    fn matches_direct() {
        for (h, w) in [(3, 3), (4, 4), (5, 7), (6, 6), (9, 17), (13, 5), (16, 33), (24, 24)] {
            for pad in 0..=2 {
                check(h, w, pad, (5, 3), 1 << 20);
            }
        }
        check(36, 36, 1, (17, 24), 1 << 20);
    }

    #[test]
    fn matches_direct_in_many_blocks() {
        check(40, 52, 1, (17, 24), 1);
        check(40, 52, 1, (33, 20), 64 << 10);
        check(20, 20, 1, (96, 24), 1);
    }
}
