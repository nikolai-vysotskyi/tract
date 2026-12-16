//! F16 two-tap linear resampling over the trailing `(height, width)` planes.
//!
//! Every height tap pair is blended once per input column into an F32 row per plane, then each
//! output row is gathered from a short window of that row through NEON table registers and
//! narrowed straight into f16.

use std::arch::aarch64::*;

use tract_data::half::f16;

use crate::resample::ResamplePlan;

struct Group {
    base: usize,
    i0lo: uint8x16_t,
    i0hi: uint8x16_t,
    i1lo: uint8x16_t,
    i1hi: uint8x16_t,
}

struct Groups {
    groups: Vec<Group>,
    table_regs: usize,
    full_w: usize,
}

fn build_groups(plan: &ResamplePlan) -> Option<Groups> {
    let full = plan.w_out / 8;
    if full == 0 {
        return None;
    }
    let mut spans = Vec::with_capacity(full);
    for group in 0..full {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for column in &plan.columns[group * 8..group * 8 + 8] {
            lo = lo.min(column.first).min(column.second);
            hi = hi.max(column.first).max(column.second);
        }
        let span = hi - lo + 1;
        if span > 16 {
            return None;
        }
        spans.push((lo, span));
    }
    let table_regs = if spans.iter().all(|(_, span)| *span <= 12) { 3 } else { 4 };
    let mut groups = Vec::with_capacity(full);
    for (group, &(base, _)) in spans.iter().enumerate() {
        let mut indices = [[0u8; 16]; 4];
        for (slot, start, tap) in [(0, 0, false), (1, 4, false), (2, 0, true), (3, 4, true)] {
            for j in 0..4 {
                let column = plan.columns[group * 8 + start + j];
                let index = if tap { column.second } else { column.first };
                let relative = index - base;
                for byte in 0..4 {
                    indices[slot][j * 4 + byte] = (relative * 4 + byte) as u8;
                }
            }
        }
        let group = unsafe {
            Group {
                base,
                i0lo: vld1q_u8(indices[0].as_ptr()),
                i0hi: vld1q_u8(indices[1].as_ptr()),
                i1lo: vld1q_u8(indices[2].as_ptr()),
                i1hi: vld1q_u8(indices[3].as_ptr()),
            }
        };
        groups.push(group);
    }
    Some(Groups { groups, table_regs, full_w: full * 8 })
}

#[inline(always)]
unsafe fn blend2(w0: float32x4_t, w1: float32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t {
    unsafe {
        let wa = vfmaq_f32(vdupq_n_f32(0.0), w0, a);
        let vb = vmulq_f32(w1, b);
        vaddq_f32(wa, vb)
    }
}

#[inline(always)]
unsafe fn blend1(w0: float32x4_t, a: float32x4_t) -> float32x4_t {
    unsafe { vfmaq_f32(vdupq_n_f32(0.0), w0, a) }
}

#[allow(clippy::too_many_arguments)]
fn vertical_row(
    src: *const u16,
    ra: usize,
    rb: usize,
    single: bool,
    w0: f32,
    w1: f32,
    w_in: usize,
    mid: *mut f32,
) {
    let vw0 = unsafe { vdupq_n_f32(w0) };
    let vw1 = unsafe { vdupq_n_f32(w1) };
    let mut x = 0usize;
    while x + 8 <= w_in {
        unsafe {
            let ha = vreinterpretq_f16_u16(vld1q_u16(src.add(ra + x)));
            let a_lo = vcvt_f32_f16(vget_low_f16(ha));
            let a_hi = vcvt_high_f32_f16(ha);
            let (lo, hi) = if single {
                (blend1(vw0, a_lo), blend1(vw0, a_hi))
            } else {
                let hb = vreinterpretq_f16_u16(vld1q_u16(src.add(rb + x)));
                (
                    blend2(vw0, vw1, a_lo, vcvt_f32_f16(vget_low_f16(hb))),
                    blend2(vw0, vw1, a_hi, vcvt_high_f32_f16(hb)),
                )
            };
            vst1q_f32(mid.add(x), lo);
            vst1q_f32(mid.add(x + 4), hi);
        }
        x += 8;
    }
    while x + 4 <= w_in {
        unsafe {
            let ha = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src.add(ra + x))));
            let lo = if single {
                blend1(vw0, ha)
            } else {
                let hb = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src.add(rb + x))));
                blend2(vw0, vw1, ha, hb)
            };
            vst1q_f32(mid.add(x), lo);
        }
        x += 4;
    }
    while x < w_in {
        unsafe {
            let a = f16::from_bits(*src.add(ra + x)).to_f32();
            let v = if single {
                0.0 + w0 * a
            } else {
                let b = f16::from_bits(*src.add(rb + x)).to_f32();
                0.0 + w0 * a + w1 * b
            };
            *mid.add(x) = v;
        }
        x += 1;
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn plane_chunk<const CHUNK: usize>(
    input: &[f16],
    output: &mut [f16],
    plan: &ResamplePlan,
    groups: &Groups,
    w0v: &[f32],
    w1v: &[f32],
    first_plane: usize,
) {
    let (h_in, w_in, h_out, w_out) = (plan.h_in, plan.w_in, plan.h_out, plan.w_out);
    let plane_in = h_in * w_in;
    let plane_out = h_out * w_out;
    let mid_stride = w_in + 16;
    let mut mids = vec![0f32; CHUNK * mid_stride];
    let src_planes: [*const u16; 4] = std::array::from_fn(|i| {
        if i < CHUNK {
            unsafe { input.as_ptr().add((first_plane + i) * plane_in) as *const u16 }
        } else {
            std::ptr::null()
        }
    });
    let dst_planes: [*mut u16; 4] = std::array::from_fn(|i| {
        if i < CHUNK {
            unsafe { output.as_mut_ptr().add((first_plane + i) * plane_out) as *mut u16 }
        } else {
            std::ptr::null_mut()
        }
    });
    let mid_base = mids.as_mut_ptr();
    let w0p = w0v.as_ptr();
    let w1p = w1v.as_ptr();
    let columns = plan.columns.as_ptr();
    for y in 0..h_out {
        let w0 = unsafe { *plan.row_first_weight.get_unchecked(y) };
        let row_a = unsafe { *plan.row_first.get_unchecked(y) };
        let (row_b, w1, single) = match unsafe { *plan.row_second.get_unchecked(y) } {
            Some((row_b, w1)) => (row_b, w1, false),
            None => (row_a, 0.0, true),
        };
        let ra = row_a * w_in;
        let rb = row_b * w_in;
        for plane in 0..CHUNK {
            let src = unsafe { *src_planes.get_unchecked(plane) };
            let mid = unsafe { mid_base.add(plane * mid_stride) };
            vertical_row(src, ra, rb, single, w0, w1, w_in, mid);
        }
        for (group_index, group) in groups.groups.iter().enumerate() {
            let ox = group_index * 8;
            let (w0lo, w0hi, w1lo, w1hi) = unsafe {
                (
                    vld1q_f32(w0p.add(ox)),
                    vld1q_f32(w0p.add(ox + 4)),
                    vld1q_f32(w1p.add(ox)),
                    vld1q_f32(w1p.add(ox + 4)),
                )
            };
            for plane in 0..CHUNK {
                unsafe {
                    let dst = *dst_planes.get_unchecked(plane);
                    let base = mid_base.add(plane * mid_stride + group.base) as *const u8;
                    let (a0, a1, a2, a3) = if groups.table_regs == 3 {
                        let table = uint8x16x3_t(
                            vld1q_u8(base),
                            vld1q_u8(base.add(16)),
                            vld1q_u8(base.add(32)),
                        );
                        (
                            vreinterpretq_f32_u8(vqtbl3q_u8(table, group.i0lo)),
                            vreinterpretq_f32_u8(vqtbl3q_u8(table, group.i1lo)),
                            vreinterpretq_f32_u8(vqtbl3q_u8(table, group.i0hi)),
                            vreinterpretq_f32_u8(vqtbl3q_u8(table, group.i1hi)),
                        )
                    } else {
                        let table = uint8x16x4_t(
                            vld1q_u8(base),
                            vld1q_u8(base.add(16)),
                            vld1q_u8(base.add(32)),
                            vld1q_u8(base.add(48)),
                        );
                        (
                            vreinterpretq_f32_u8(vqtbl4q_u8(table, group.i0lo)),
                            vreinterpretq_f32_u8(vqtbl4q_u8(table, group.i1lo)),
                            vreinterpretq_f32_u8(vqtbl4q_u8(table, group.i0hi)),
                            vreinterpretq_f32_u8(vqtbl4q_u8(table, group.i1hi)),
                        )
                    };
                    let olo = blend2(w0lo, w1lo, a0, a1);
                    let ohi = blend2(w0hi, w1hi, a2, a3);
                    let narrowed = vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(olo), ohi));
                    vst1q_u16(dst.add(y * w_out + ox), narrowed);
                }
            }
        }
        let mut ox = groups.full_w;
        while ox < w_out {
            unsafe {
                let column = *columns.add(ox);
                for plane in 0..CHUNK {
                    let mid = mid_base.add(plane * mid_stride);
                    let a = *mid.add(column.first);
                    let b = *mid.add(column.second);
                    let value = 0.0 + column.first_weight * a + column.second_weight * b;
                    let dst = *dst_planes.get_unchecked(plane);
                    *dst.add(y * w_out + ox) = f16::from_f32(value).to_bits();
                }
            }
            ox += 1;
        }
    }
}

/// Resamples f16 planes along height then width; returns `false` when the plan is not supported
/// by this kernel.
pub(crate) fn resample_two_tap_f16(input: &[f16], output: &mut [f16], plan: &ResamplePlan) -> bool {
    if !crate::resample::plan_is_valid(plan, input.len(), output.len()) {
        return false;
    }
    let Some(groups) = build_groups(plan) else {
        return false;
    };
    let padded = (plan.w_out + 7) & !7;
    let mut w0v = vec![0f32; padded];
    let mut w1v = vec![0f32; padded];
    for (x, column) in plan.columns.iter().enumerate() {
        w0v[x] = column.first_weight;
        w1v[x] = column.second_weight;
    }
    let planes = input.len() / (plan.h_in * plan.w_in);
    let mut first = 0;
    while first < planes {
        let chunk = (planes - first).min(4);
        unsafe {
            match chunk {
                1 => plane_chunk::<1>(input, output, plan, &groups, &w0v, &w1v, first),
                2 => plane_chunk::<2>(input, output, plan, &groups, &w0v, &w1v, first),
                3 => plane_chunk::<3>(input, output, plan, &groups, &w0v, &w1v, first),
                _ => plane_chunk::<4>(input, output, plan, &groups, &w0v, &w1v, first),
            }
        }
        first += chunk;
    }
    true
}
