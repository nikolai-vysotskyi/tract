//! Fused aarch64 dot-product path for dynamic-quantised matrices.
//!
//! Activations are ranged, quantised and packed eight pixels at a time into a stack-sized
//! K4 panel, then each output channel panel runs the SDOT tile loop and applies dequantisation,
//! bias, activation and binary epilogue in registers before storing the float output. Chained
//! layers keep their intermediate tile in a small stack buffer and accumulate the next layer's
//! column ranges during the first epilogue, so no i32 tile or full-size packed activation buffer
//! is materialised.

use std::arch::aarch64::*;
use std::ptr;

use tract_data::internal::f16;
use tract_data::internal::*;

use crate::mmm::EagerPackedInput;
use crate::pack::PackedI8K4;

use super::DynQuantElem;
use super::DynQuantGemm;
use super::MatrixLayout;
use super::PostAct;
use super::PostBin;
use super::PostOp;

const LANES: usize = 8;

#[derive(Clone, Copy)]
struct PanelParams {
    qs: [f32; LANES],
    zp: [f32; LANES],
    sx: [f32; LANES],
    c1: [f32; LANES],
    c2: [f32; LANES],
}

impl PanelParams {
    fn from_ranges(lo: [f32; LANES], hi: [f32; LANES]) -> Self {
        let mut p = PanelParams {
            qs: [0.0; LANES],
            zp: [0.0; LANES],
            sx: [0.0; LANES],
            c1: [0.0; LANES],
            c2: [0.0; LANES],
        };
        for j in 0..LANES {
            let mut lo = lo[j];
            let mut hi = hi[j];
            if hi == lo {
                lo = lo.min(0.0);
                hi = hi.max(0.0);
            }
            if hi > lo {
                let qs = 255.0 / (hi - lo);
                p.qs[j] = qs;
                p.zp[j] = (-lo * qs).round() - 128.0;
                p.sx[j] = (hi - lo) / 255.0;
                p.c2[j] = p.sx[j] * p.zp[j];
            }
        }
        p
    }

    fn set_sums(&mut self, sums: [i32; LANES], k: usize) {
        for j in 0..LANES {
            self.c1[j] = self.sx[j] * (sums[j] as f32 - k as f32 * self.zp[j]);
        }
    }
}

fn ready() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
        && std::arch::is_aarch64_feature_detected!("fp16")
}

fn weights8(gemm: &DynQuantGemm) -> Option<(*const u8, usize)> {
    let weights = gemm.weights_as_b.as_deref()?;
    let eager = weights.downcast_ref::<EagerPackedInput>()?;
    let fmt = eager.fact.format.downcast_ref::<PackedI8K4>()?;
    if fmt.r != 8 || eager.fact.k != gemm.k || eager.mn != gemm.m {
        return None;
    }
    let kblocks = gemm.k.div_ceil(4);
    let panel_bytes = kblocks * 32;
    if eager.panel_bytes != panel_bytes || eager.packed.len() < gemm.m.div_ceil(8) * panel_bytes {
        return None;
    }
    Some((eager.packed.as_ptr() as *const u8, panel_bytes))
}

pub(super) fn eligible_single<T: DynQuantElem>(
    gemm: &DynQuantGemm,
    x_layout: MatrixLayout,
    y_layout: MatrixLayout,
) -> bool {
    if T::FUSED_KIND == 0
        || !ready()
        || gemm.k == 0
        || gemm.m == 0
        || x_layout.col_stride != 1
        || y_layout.col_stride != 1
        || gemm.weights_as_b.is_none()
    {
        return false;
    }
    let _ = std::marker::PhantomData::<T>;
    weights8(gemm).is_some()
}

pub(super) fn eligible_chain<T: DynQuantElem>(
    first: &DynQuantGemm,
    second: &DynQuantGemm,
    x_layout: MatrixLayout,
    y_layout: MatrixLayout,
) -> bool {
    if T::FUSED_KIND == 0
        || !ready()
        || first.k == 0
        || first.m == 0
        || second.m == 0
        || second.k != first.m
        || x_layout.col_stride != 1
        || y_layout.col_stride != 1
    {
        return false;
    }
    let _ = std::marker::PhantomData::<T>;
    weights8(first).is_some() && weights8(second).is_some()
}

trait FusedElem: DynQuantElem {
    #[allow(clippy::too_many_arguments)]
    unsafe fn epi_final(
        acc_lo: int32x4_t,
        acc_hi: int32x4_t,
        row: usize,
        scale: f32,
        offset: f32,
        zero_term: f32,
        bias: f32,
        col: &PanelParams,
        dst: *mut Self,
        valid: usize,
        scalar_from: usize,
        post: &PostOp<'_, Self>,
        other_row: *const Self,
    );

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn epi_mid(
        acc_lo: int32x4_t,
        acc_hi: int32x4_t,
        scale: f32,
        offset: f32,
        zero_term: f32,
        bias: f32,
        col: &PanelParams,
        dst: *mut Self,
        act: PostAct,
        valid: usize,
        scalar_from: usize,
        lo0: float32x4_t,
        lo1: float32x4_t,
        hi0: float32x4_t,
        hi1: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t);
}

#[inline(always)]
fn dequant_scalar(
    acc: i32,
    scale: f32,
    offset: f32,
    zero_term: f32,
    bias: f32,
    sx: f32,
    c1: f32,
    c2: f32,
) -> f32 {
    acc as f32 * (scale * sx) + (offset * c1 - zero_term * c2) + bias
}

#[inline(always)]
fn apply_act_scalar(mut v: f32, act: PostAct) -> f32 {
    match act {
        PostAct::None => {}
        PostAct::HardSwish => {
            let r = (v + 3.0).clamp(0.0, 6.0);
            v = v * r * (1.0 / 6.0);
        }
        PostAct::HardSigmoid { alpha, beta, lo, hi } => {
            v = (v * alpha + beta).clamp(lo, hi);
        }
    }
    v
}

#[inline(always)]
fn apply_post_scalar_value<T: DynQuantElem>(
    mut v: f32,
    row: usize,
    post: &PostOp<'_, T>,
    other: Option<T>,
) -> f32 {
    if let Some(scale) = post.row_scale {
        v *= scale[row];
    }
    if let Some(shift) = post.row_shift {
        v += shift[row];
    }
    v = apply_act_scalar(v, post.act);
    if let Some(other) = other {
        let o = other.to_f32();
        match post.bin {
            PostBin::None => {}
            PostBin::Add => v += o,
            PostBin::Mul => v *= o,
        }
    }
    v
}

#[inline(always)]
fn f16_hardswish_scalar(v: f16) -> f16 {
    let three = f16::from_f32(3.0);
    let six = f16::from_f32(6.0);
    let inv6 = f16::from_f32(1.0 / 6.0);
    let relu6 = ((v + three).min(six)).max(f16::ZERO);
    v * (relu6 * inv6)
}

#[inline(always)]
unsafe fn store_all<T: Copy>(dst: *mut T, vals: &[T; 8]) {
    unsafe {
        for l in 0..8 {
            *dst.add(l) = vals[l];
        }
    }
}

#[inline(always)]
unsafe fn minmax_from_f32(
    vals: &[f32; 8],
    lo0: float32x4_t,
    lo1: float32x4_t,
    hi0: float32x4_t,
    hi1: float32x4_t,
) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
    unsafe {
        let y0 = vld1q_f32(vals.as_ptr());
        let y1 = vld1q_f32(vals.as_ptr().add(4));
        (vminq_f32(lo0, y0), vminq_f32(lo1, y1), vmaxq_f32(hi0, y0), vmaxq_f32(hi1, y1))
    }
}

#[inline(always)]
fn scalar_from(kind: u8, n: usize, j0: usize, valid: usize) -> usize {
    if kind == 1 {
        let n4 = n / 4 * 4;
        n4.saturating_sub(j0).min(valid)
    } else if valid == 8 {
        8
    } else {
        0
    }
}

#[inline(always)]
fn dequant_vec(
    acc: int32x4_t,
    sx: float32x4_t,
    c1: float32x4_t,
    c2: float32x4_t,
    scale: f32,
    offset: f32,
    zero_term: f32,
    bias: f32,
) -> float32x4_t {
    unsafe { super::neon::dequant_4(acc, sx, c1, c2, scale, offset, zero_term, bias) }
}

#[inline(always)]
unsafe fn apply_act_f32(
    act: PostAct,
    lo: float32x4_t,
    hi: float32x4_t,
) -> (float32x4_t, float32x4_t) {
    unsafe {
        match act {
            PostAct::None => (lo, hi),
            PostAct::HardSwish => {
                (super::neon::hardswish_vec4(lo), super::neon::hardswish_vec4(hi))
            }
            PostAct::HardSigmoid { alpha, beta, lo: minv, hi: maxv } => {
                let f = |v: float32x4_t| {
                    vminq_f32(
                        vmaxq_f32(
                            vaddq_f32(vmulq_n_f32(v, alpha), vdupq_n_f32(beta)),
                            vdupq_n_f32(minv),
                        ),
                        vdupq_n_f32(maxv),
                    )
                };
                (f(lo), f(hi))
            }
        }
    }
}

#[inline(always)]
unsafe fn store_tail<T: Copy>(dst: *mut T, vals: &[T; 8], valid: usize) {
    unsafe {
        for j in 0..valid {
            *dst.add(j) = vals[j];
        }
    }
}

impl FusedElem for f32 {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn epi_final(
        acc_lo: int32x4_t,
        acc_hi: int32x4_t,
        row: usize,
        scale: f32,
        offset: f32,
        zero_term: f32,
        bias: f32,
        col: &PanelParams,
        dst: *mut Self,
        valid: usize,
        scalar_from: usize,
        post: &PostOp<'_, Self>,
        other_row: *const Self,
    ) {
        unsafe {
            let sx_lo = vld1q_f32(col.sx.as_ptr());
            let sx_hi = vld1q_f32(col.sx.as_ptr().add(4));
            let c1_lo = vld1q_f32(col.c1.as_ptr());
            let c1_hi = vld1q_f32(col.c1.as_ptr().add(4));
            let c2_lo = vld1q_f32(col.c2.as_ptr());
            let c2_hi = vld1q_f32(col.c2.as_ptr().add(4));
            let mut ylo = dequant_vec(acc_lo, sx_lo, c1_lo, c2_lo, scale, offset, zero_term, bias);
            let mut yhi = dequant_vec(acc_hi, sx_hi, c1_hi, c2_hi, scale, offset, zero_term, bias);
            if let Some(rs) = post.row_scale {
                let s = rs[row];
                ylo = vmulq_n_f32(ylo, s);
                yhi = vmulq_n_f32(yhi, s);
            }
            if let Some(rs) = post.row_shift {
                let s = vdupq_n_f32(rs[row]);
                ylo = vaddq_f32(ylo, s);
                yhi = vaddq_f32(yhi, s);
            }
            let (a, b) = apply_act_f32(post.act, ylo, yhi);
            ylo = a;
            yhi = b;
            if post.other.is_some() {
                let mut obuf = [0f32; 8];
                let op = if valid < 8 {
                    for j in 0..valid {
                        obuf[j] = *other_row.add(j);
                    }
                    obuf.as_ptr()
                } else {
                    other_row
                };
                let o0 = vld1q_f32(op);
                let o1 = vld1q_f32(op.add(4));
                match post.bin {
                    PostBin::None => {}
                    PostBin::Add => {
                        ylo = vaddq_f32(ylo, o0);
                        yhi = vaddq_f32(yhi, o1);
                    }
                    PostBin::Mul => {
                        ylo = vmulq_f32(ylo, o0);
                        yhi = vmulq_f32(yhi, o1);
                    }
                }
            }
            if valid == 8 && scalar_from >= 8 {
                vst1q_f32(dst, ylo);
                vst1q_f32(dst.add(4), yhi);
                return;
            }
            let mut tmp = [0f32; 8];
            vst1q_f32(tmp.as_mut_ptr(), ylo);
            vst1q_f32(tmp.as_mut_ptr().add(4), yhi);
            if scalar_from < valid {
                let mut acc = [0i32; 8];
                vst1q_s32(acc.as_mut_ptr(), acc_lo);
                vst1q_s32(acc.as_mut_ptr().add(4), acc_hi);
                for l in scalar_from..valid {
                    let v = dequant_scalar(
                        acc[l], scale, offset, zero_term, bias, col.sx[l], col.c1[l], col.c2[l],
                    );
                    let ov = if post.other.is_some() { Some(*other_row.add(l)) } else { None };
                    tmp[l] = apply_post_scalar_value(v, row, post, ov);
                }
            }
            store_tail(dst, &tmp, valid);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn epi_mid(
        acc_lo: int32x4_t,
        acc_hi: int32x4_t,
        scale: f32,
        offset: f32,
        zero_term: f32,
        bias: f32,
        col: &PanelParams,
        dst: *mut Self,
        act: PostAct,
        valid: usize,
        scalar_from: usize,
        lo0: float32x4_t,
        lo1: float32x4_t,
        hi0: float32x4_t,
        hi1: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        unsafe {
            let sx_lo = vld1q_f32(col.sx.as_ptr());
            let sx_hi = vld1q_f32(col.sx.as_ptr().add(4));
            let c1_lo = vld1q_f32(col.c1.as_ptr());
            let c1_hi = vld1q_f32(col.c1.as_ptr().add(4));
            let c2_lo = vld1q_f32(col.c2.as_ptr());
            let c2_hi = vld1q_f32(col.c2.as_ptr().add(4));
            let dlo = dequant_vec(acc_lo, sx_lo, c1_lo, c2_lo, scale, offset, zero_term, bias);
            let dhi = dequant_vec(acc_hi, sx_hi, c1_hi, c2_hi, scale, offset, zero_term, bias);
            let (ylo, yhi) = apply_act_f32(act, dlo, dhi);
            if scalar_from < valid {
                let mut tmp = [0f32; 8];
                vst1q_f32(tmp.as_mut_ptr(), ylo);
                vst1q_f32(tmp.as_mut_ptr().add(4), yhi);
                let mut acc = [0i32; 8];
                vst1q_s32(acc.as_mut_ptr(), acc_lo);
                vst1q_s32(acc.as_mut_ptr().add(4), acc_hi);
                for l in scalar_from..valid {
                    let v = dequant_scalar(
                        acc[l], scale, offset, zero_term, bias, col.sx[l], col.c1[l], col.c2[l],
                    );
                    tmp[l] = apply_act_scalar(v, act);
                }
                store_all(dst, &tmp);
                minmax_from_f32(&tmp, lo0, lo1, hi0, hi1)
            } else {
                vst1q_f32(dst, ylo);
                vst1q_f32(dst.add(4), yhi);
                (vminq_f32(lo0, ylo), vminq_f32(lo1, yhi), vmaxq_f32(hi0, ylo), vmaxq_f32(hi1, yhi))
            }
        }
    }
}

impl FusedElem for f16 {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "fp16")]
    unsafe fn epi_final(
        acc_lo: int32x4_t,
        acc_hi: int32x4_t,
        row: usize,
        scale: f32,
        offset: f32,
        zero_term: f32,
        bias: f32,
        col: &PanelParams,
        dst: *mut Self,
        valid: usize,
        scalar_from: usize,
        post: &PostOp<'_, Self>,
        other_row: *const Self,
    ) {
        unsafe {
            let sx_lo = vld1q_f32(col.sx.as_ptr());
            let sx_hi = vld1q_f32(col.sx.as_ptr().add(4));
            let c1_lo = vld1q_f32(col.c1.as_ptr());
            let c1_hi = vld1q_f32(col.c1.as_ptr().add(4));
            let c2_lo = vld1q_f32(col.c2.as_ptr());
            let c2_hi = vld1q_f32(col.c2.as_ptr().add(4));
            let dlo = dequant_vec(acc_lo, sx_lo, c1_lo, c2_lo, scale, offset, zero_term, bias);
            let dhi = dequant_vec(acc_hi, sx_hi, c1_hi, c2_hi, scale, offset, zero_term, bias);
            let mut obuf = [f16::ZERO; 8];
            let op = if post.other.is_some() {
                if valid < 8 {
                    for j in 0..valid {
                        obuf[j] = *other_row.add(j);
                    }
                    obuf.as_ptr()
                } else {
                    other_row
                }
            } else {
                ptr::null()
            };
            let plain = post.is_none();
            let hs_only = !plain
                && post.row_scale.is_none()
                && post.row_shift.is_none()
                && post.bin == PostBin::None
                && post.other.is_none()
                && post.act == PostAct::HardSwish;
            let add_only = !plain
                && post.act == PostAct::None
                && post.row_scale.is_none()
                && post.row_shift.is_none()
                && post.bin == PostBin::Add
                && post.other.is_some();
            let hs_add = !plain
                && post.act == PostAct::HardSwish
                && post.row_scale.is_none()
                && post.row_shift.is_none()
                && post.bin == PostBin::Add
                && post.other.is_some();
            let native = plain || hs_only || add_only || hs_add;
            let h = if native {
                let mut h = super::neon_f16::narrow(dlo, dhi);
                if hs_only || hs_add {
                    h = f16_hardswish8(h);
                }
                if add_only || hs_add {
                    h = f16_add8(h, vld1q_u16(op as *const u16));
                }
                h
            } else {
                let mut ylo = dlo;
                let mut yhi = dhi;
                if let Some(rs) = post.row_scale {
                    let s = rs[row];
                    ylo = vmulq_n_f32(ylo, s);
                    yhi = vmulq_n_f32(yhi, s);
                }
                if let Some(rs) = post.row_shift {
                    let s = vdupq_n_f32(rs[row]);
                    ylo = vaddq_f32(ylo, s);
                    yhi = vaddq_f32(yhi, s);
                }
                let (a, b) = apply_act_f32(post.act, ylo, yhi);
                ylo = a;
                yhi = b;
                if post.other.is_some() {
                    let (o0, o1) = <f16 as DynQuantElem>::load8_f32(op);
                    match post.bin {
                        PostBin::None => {}
                        PostBin::Add => {
                            ylo = vaddq_f32(ylo, o0);
                            yhi = vaddq_f32(yhi, o1);
                        }
                        PostBin::Mul => {
                            ylo = vmulq_f32(ylo, o0);
                            yhi = vmulq_f32(yhi, o1);
                        }
                    }
                }
                super::neon_f16::narrow(ylo, yhi)
            };
            if valid == 8 && scalar_from >= 8 {
                vst1q_u16(dst as *mut u16, h);
                return;
            }
            let mut tmp = [f16::ZERO; 8];
            vst1q_u16(tmp.as_mut_ptr() as *mut u16, h);
            if scalar_from < valid {
                let mut acc = [0i32; 8];
                vst1q_s32(acc.as_mut_ptr(), acc_lo);
                vst1q_s32(acc.as_mut_ptr().add(4), acc_hi);
                for l in scalar_from..valid {
                    let v = dequant_scalar(
                        acc[l], scale, offset, zero_term, bias, col.sx[l], col.c1[l], col.c2[l],
                    );
                    tmp[l] = if native {
                        let mut v16 = f16::from_f32(v);
                        if hs_only || hs_add {
                            v16 = f16_hardswish_scalar(v16);
                        }
                        if add_only || hs_add {
                            v16 = v16 + *other_row.add(l);
                        }
                        v16
                    } else {
                        let ov = if post.other.is_some() { Some(*other_row.add(l)) } else { None };
                        f16::from_f32(apply_post_scalar_value(v, row, post, ov))
                    };
                }
            }
            store_tail(dst, &tmp, valid);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "fp16")]
    unsafe fn epi_mid(
        acc_lo: int32x4_t,
        acc_hi: int32x4_t,
        scale: f32,
        offset: f32,
        zero_term: f32,
        bias: f32,
        col: &PanelParams,
        dst: *mut Self,
        act: PostAct,
        valid: usize,
        scalar_from: usize,
        lo0: float32x4_t,
        lo1: float32x4_t,
        hi0: float32x4_t,
        hi1: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        unsafe {
            let sx_lo = vld1q_f32(col.sx.as_ptr());
            let sx_hi = vld1q_f32(col.sx.as_ptr().add(4));
            let c1_lo = vld1q_f32(col.c1.as_ptr());
            let c1_hi = vld1q_f32(col.c1.as_ptr().add(4));
            let c2_lo = vld1q_f32(col.c2.as_ptr());
            let c2_hi = vld1q_f32(col.c2.as_ptr().add(4));
            let dlo = dequant_vec(acc_lo, sx_lo, c1_lo, c2_lo, scale, offset, zero_term, bias);
            let dhi = dequant_vec(acc_hi, sx_hi, c1_hi, c2_hi, scale, offset, zero_term, bias);
            let h = match act {
                PostAct::None => super::neon_f16::narrow(dlo, dhi),
                PostAct::HardSwish => f16_hardswish8(super::neon_f16::narrow(dlo, dhi)),
                PostAct::HardSigmoid { .. } => {
                    let (a, b) = apply_act_f32(act, dlo, dhi);
                    super::neon_f16::narrow(a, b)
                }
            };
            if scalar_from < valid {
                let mut tmp = [f16::ZERO; 8];
                vst1q_u16(tmp.as_mut_ptr() as *mut u16, h);
                let mut acc = [0i32; 8];
                vst1q_s32(acc.as_mut_ptr(), acc_lo);
                vst1q_s32(acc.as_mut_ptr().add(4), acc_hi);
                for l in scalar_from..valid {
                    let v = dequant_scalar(
                        acc[l], scale, offset, zero_term, bias, col.sx[l], col.c1[l], col.c2[l],
                    );
                    tmp[l] = match act {
                        PostAct::None => f16::from_f32(v),
                        PostAct::HardSwish => f16_hardswish_scalar(f16::from_f32(v)),
                        PostAct::HardSigmoid { .. } => f16::from_f32(apply_act_scalar(v, act)),
                    };
                }
                store_all(dst, &tmp);
                let mut fv = [0f32; 8];
                for l in 0..8 {
                    fv[l] = tmp[l].to_f32();
                }
                minmax_from_f32(&fv, lo0, lo1, hi0, hi1)
            } else {
                vst1q_u16(dst as *mut u16, h);
                let (y0, y1) = super::neon_f16::widen(h);
                (vminq_f32(lo0, y0), vminq_f32(lo1, y1), vmaxq_f32(hi0, y0), vmaxq_f32(hi1, y1))
            }
        }
    }
}

#[inline]
#[target_feature(enable = "fp16")]
unsafe fn f16_hardswish8(h: uint16x8_t) -> uint16x8_t {
    unsafe {
        let three = vdupq_n_u16(f16::from_f32(3.0).to_bits());
        let six = vdupq_n_u16(f16::from_f32(6.0).to_bits());
        let inv6 = vdupq_n_u16(f16::from_f32(1.0 / 6.0).to_bits());
        let zero = vdupq_n_u16(0);
        let out: uint16x8_t;
        std::arch::asm!(
            "fadd {r:v}.8h, {x:v}.8h, {three:v}.8h",
            "fmin {r:v}.8h, {r:v}.8h, {six:v}.8h",
            "fmax {r:v}.8h, {r:v}.8h, {zero:v}.8h",
            "fmul {r:v}.8h, {r:v}.8h, {inv6:v}.8h",
            "fmul {out:v}.8h, {r:v}.8h, {x:v}.8h",
            x = in(vreg) h,
            three = in(vreg) three,
            six = in(vreg) six,
            inv6 = in(vreg) inv6,
            zero = in(vreg) zero,
            r = out(vreg) _,
            out = out(vreg) out,
            options(pure, nomem, nostack),
        );
        out
    }
}

#[inline]
#[target_feature(enable = "fp16")]
unsafe fn f16_add8(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
    unsafe {
        let out: uint16x8_t;
        std::arch::asm!(
            "fadd {out:v}.8h, {a:v}.8h, {b:v}.8h",
            a = in(vreg) a,
            b = in(vreg) b,
            out = out(vreg) out,
            options(pure, nomem, nostack),
        );
        out
    }
}

#[inline(always)]
unsafe fn measure_panel8<T: DynQuantElem>(
    x: &[T],
    row_stride: usize,
    first: usize,
    k: usize,
    valid: usize,
) -> ([f32; LANES], [f32; LANES]) {
    if valid == LANES {
        T::panel_min_max_8(x, row_stride, first, k)
    } else {
        let (mut lo, mut hi) = ([f32::INFINITY; LANES], [f32::NEG_INFINITY; LANES]);
        for r in 0..k {
            let base = r * row_stride + first;
            for j in 0..valid {
                let v = x[base + j].to_f32();
                lo[j] = lo[j].min(v);
                hi[j] = hi[j].max(v);
            }
        }
        for j in valid..LANES {
            lo[j] = 0.0;
            hi[j] = 0.0;
        }
        (lo, hi)
    }
}

#[inline(always)]
unsafe fn quantize_panel8<T: DynQuantElem>(
    x: &[T],
    row_stride: usize,
    first: usize,
    k: usize,
    valid: usize,
    p: &PanelParams,
    panel: &mut [i8],
) {
    let total = k.div_ceil(4) * 32;
    if valid < LANES {
        panel[..total].fill(0);
        for kk in 0..k {
            let dst = &mut panel[(kk / 4) * 32 + kk % 4..];
            let row = kk * row_stride + first;
            for lm in 0..valid {
                dst[lm * 4] = super::quantize(x[row + lm], p.qs[lm], p.zp[lm]);
            }
        }
        return;
    }
    T::quantize_panel_8(x, row_stride, first, k, &p.qs, &p.zp, panel);
    if k % 4 != 0 {
        let kb = k / 4;
        panel[kb * 32..(kb + 1) * 32].fill(0);
        for kk in kb * 4..k {
            let dst = &mut panel[(kk / 4) * 32 + kk % 4..];
            let row = kk * row_stride + first;
            for lm in 0..LANES {
                dst[lm * 4] = super::quantize(x[row + lm], p.qs[lm], p.zp[lm]);
            }
        }
    }
}

#[inline(always)]
unsafe fn panel_sums(panel: &[i8]) -> [i32; LANES] {
    unsafe {
        let bytes = std::slice::from_raw_parts(panel.as_ptr() as *const u8, panel.len());
        super::neon::panel_sums_8(bytes)
    }
}

macro_rules! dot8_epilogue {
    ($act:expr, $w:expr, $kblocks:expr, $epi:ident) => {{
        let act = $act;
        let w = $w;
        let kblocks = $kblocks;
        let mut c0 = unsafe { vdupq_n_s32(0) };
        let mut c1 = c0;
        let mut c2 = c0;
        let mut c3 = c0;
        let mut c4 = c0;
        let mut c5 = c0;
        let mut c6 = c0;
        let mut c7 = c0;
        let mut c8 = c0;
        let mut c9 = c0;
        let mut c10 = c0;
        let mut c11 = c0;
        let mut c12 = c0;
        let mut c13 = c0;
        let mut c14 = c0;
        let mut c15 = c0;
        let mut kb = 0;
        while kb < kblocks {
            unsafe {
                let off = kb * 32;
                let a0 = vld1q_s8(act.add(off));
                let a1 = vld1q_s8(act.add(off + 16));
                let w0 = vld1q_s8(w.add(off));
                let w1 = vld1q_s8(w.add(off + 16));
                c0 = vdotq_laneq_s32(c0, a0, w0, 0);
                c1 = vdotq_laneq_s32(c1, a1, w0, 0);
                c2 = vdotq_laneq_s32(c2, a0, w0, 1);
                c3 = vdotq_laneq_s32(c3, a1, w0, 1);
                c4 = vdotq_laneq_s32(c4, a0, w0, 2);
                c5 = vdotq_laneq_s32(c5, a1, w0, 2);
                c6 = vdotq_laneq_s32(c6, a0, w0, 3);
                c7 = vdotq_laneq_s32(c7, a1, w0, 3);
                c8 = vdotq_laneq_s32(c8, a0, w1, 0);
                c9 = vdotq_laneq_s32(c9, a1, w1, 0);
                c10 = vdotq_laneq_s32(c10, a0, w1, 1);
                c11 = vdotq_laneq_s32(c11, a1, w1, 1);
                c12 = vdotq_laneq_s32(c12, a0, w1, 2);
                c13 = vdotq_laneq_s32(c13, a1, w1, 2);
                c14 = vdotq_laneq_s32(c14, a0, w1, 3);
                c15 = vdotq_laneq_s32(c15, a1, w1, 3);
            }
            kb += 1;
        }
        $epi!(0, c0, c1);
        $epi!(1, c2, c3);
        $epi!(2, c4, c5);
        $epi!(3, c6, c7);
        $epi!(4, c8, c9);
        $epi!(5, c10, c11);
        $epi!(6, c12, c13);
        $epi!(7, c14, c15);
    }};
}

#[target_feature(enable = "dotprod,fp16")]
unsafe fn run_single_inner<T: FusedElem>(
    gemm: &DynQuantGemm,
    weights: *const u8,
    panel_bytes: usize,
    x: &[T],
    x_layout: MatrixLayout,
    n: usize,
    y: &mut [T],
    y_layout: MatrixLayout,
    post: &PostOp<'_, T>,
) {
    unsafe {
        let (m, k) = (gemm.m, gemm.k);
        let kblocks = k.div_ceil(4);
        let m_panels = m.div_ceil(8);
        let x_stride = x_layout.row_stride;
        let y_stride = y_layout.row_stride;
        let other_base = post.other.map_or(ptr::null(), |o| o.as_ptr());
        let mut act = vec![0i8; kblocks * 32];
        let x_ptr = x.as_ptr();
        let y_ptr = y.as_mut_ptr();
        let scale = gemm.scale.as_ptr();
        let offset = gemm.offset.as_ptr();
        let zero_term = gemm.zero_term.as_ptr();
        let bias = gemm.bias.as_ptr();
        for j0 in (0..n).step_by(LANES) {
            let valid = (n - j0).min(LANES);
            let scalar_from = scalar_from(T::FUSED_KIND, n, j0, valid);
            let (lo, hi) = measure_panel8(&x[..], x_stride, j0, k, valid);
            let mut params = PanelParams::from_ranges(lo, hi);
            let x_slice = std::slice::from_raw_parts(x_ptr, x.len());
            quantize_panel8(x_slice, x_stride, j0, k, valid, &params, &mut act);
            if gemm.has_offset {
                params.set_sums(panel_sums(&act), k);
            }
            for mp in 0..m_panels {
                let row0 = mp * 8;
                let w = weights.add(mp * panel_bytes) as *const i8;
                macro_rules! epi {
                    ($c:expr, $lo:ident, $hi:ident) => {{
                        let row = row0 + $c;
                        if row < m {
                            let dst = y_ptr.add(row * y_stride + j0);
                            let other_row = if post.other.is_some() {
                                other_base.add(row * y_stride + j0)
                            } else {
                                ptr::null()
                            };
                            T::epi_final(
                                $lo,
                                $hi,
                                row,
                                *scale.add(row),
                                *offset.add(row),
                                *zero_term.add(row),
                                *bias.add(row),
                                &params,
                                dst,
                                valid,
                                scalar_from,
                                post,
                                other_row,
                            );
                        }
                    }};
                }
                dot8_epilogue!(act.as_ptr(), w, kblocks, epi);
            }
        }
    }
}

#[target_feature(enable = "dotprod,fp16")]
unsafe fn run_chain_inner<T: FusedElem>(
    first: &DynQuantGemm,
    second: &DynQuantGemm,
    weights1: *const u8,
    panel_bytes1: usize,
    weights2: *const u8,
    panel_bytes2: usize,
    x: &[T],
    x_layout: MatrixLayout,
    n: usize,
    y: &mut [T],
    y_layout: MatrixLayout,
    mid_act: PostAct,
    post: &PostOp<'_, T>,
) {
    unsafe {
        let (m1, k1) = (first.m, first.k);
        let m2 = second.m;
        let kblocks1 = k1.div_ceil(4);
        let kblocks2 = m1.div_ceil(4);
        let m1_panels = m1.div_ceil(8);
        let m2_panels = m2.div_ceil(8);
        let x_stride = x_layout.row_stride;
        let y_stride = y_layout.row_stride;
        let other_base = post.other.map_or(ptr::null(), |o| o.as_ptr());
        let mut act1 = vec![0i8; kblocks1 * 32];
        let mut act2 = vec![0i8; kblocks2 * 32];
        let mut mid = vec![T::from_f32(0.0); m1 * LANES];
        let y_ptr = y.as_mut_ptr();
        let x_ptr = x.as_ptr();
        let mid_ptr = mid.as_mut_ptr();
        for j0 in (0..n).step_by(LANES) {
            let valid = (n - j0).min(LANES);
            let scalar_from = scalar_from(T::FUSED_KIND, n, j0, valid);
            let x_slice = std::slice::from_raw_parts(x_ptr, x.len());
            let (lo, hi) = measure_panel8(x_slice, x_stride, j0, k1, valid);
            let mut p1 = PanelParams::from_ranges(lo, hi);
            quantize_panel8(x_slice, x_stride, j0, k1, valid, &p1, &mut act1);
            if first.has_offset {
                p1.set_sums(panel_sums(&act1), k1);
            }
            let mut lo0 = vdupq_n_f32(f32::INFINITY);
            let mut lo1 = vdupq_n_f32(f32::INFINITY);
            let mut hi0 = vdupq_n_f32(f32::NEG_INFINITY);
            let mut hi1 = vdupq_n_f32(f32::NEG_INFINITY);
            for mp in 0..m1_panels {
                let row0 = mp * 8;
                let w = weights1.add(mp * panel_bytes1) as *const i8;
                macro_rules! epi1 {
                    ($c:expr, $alo:ident, $ahi:ident) => {{
                        let row = row0 + $c;
                        if row < m1 {
                            let dst = mid_ptr.add(row * LANES);
                            let next = T::epi_mid(
                                $alo,
                                $ahi,
                                *first.scale.as_ptr().add(row),
                                *first.offset.as_ptr().add(row),
                                *first.zero_term.as_ptr().add(row),
                                *first.bias.as_ptr().add(row),
                                &p1,
                                dst,
                                mid_act,
                                valid,
                                scalar_from,
                                lo0,
                                lo1,
                                hi0,
                                hi1,
                            );
                            lo0 = next.0;
                            lo1 = next.1;
                            hi0 = next.2;
                            hi1 = next.3;
                        }
                    }};
                }
                dot8_epilogue!(act1.as_ptr(), w, kblocks1, epi1);
            }
            let mut lo_arr = [0f32; LANES];
            let mut hi_arr = [0f32; LANES];
            vst1q_f32(lo_arr.as_mut_ptr(), lo0);
            vst1q_f32(lo_arr.as_mut_ptr().add(4), lo1);
            vst1q_f32(hi_arr.as_mut_ptr(), hi0);
            vst1q_f32(hi_arr.as_mut_ptr().add(4), hi1);
            let mut p2 = PanelParams::from_ranges(lo_arr, hi_arr);
            let mid_slice = std::slice::from_raw_parts(mid_ptr, mid.len());
            quantize_panel8(mid_slice, LANES, 0, m1, LANES, &p2, &mut act2);
            if second.has_offset {
                p2.set_sums(panel_sums(&act2), m1);
            }
            for mp in 0..m2_panels {
                let row0 = mp * 8;
                let w = weights2.add(mp * panel_bytes2) as *const i8;
                macro_rules! epi2 {
                    ($c:expr, $alo:ident, $ahi:ident) => {{
                        let row = row0 + $c;
                        if row < m2 {
                            let dst = y_ptr.add(row * y_stride + j0);
                            let other_row = if post.other.is_some() {
                                other_base.add(row * y_stride + j0)
                            } else {
                                ptr::null()
                            };
                            T::epi_final(
                                $alo,
                                $ahi,
                                row,
                                *second.scale.as_ptr().add(row),
                                *second.offset.as_ptr().add(row),
                                *second.zero_term.as_ptr().add(row),
                                *second.bias.as_ptr().add(row),
                                &p2,
                                dst,
                                valid,
                                scalar_from,
                                post,
                                other_row,
                            );
                        }
                    }};
                }
                dot8_epilogue!(act2.as_ptr(), w, kblocks2, epi2);
            }
        }
    }
}

pub(super) fn run_single<T: DynQuantElem>(
    gemm: &DynQuantGemm,
    x: &[T],
    x_layout: MatrixLayout,
    n: usize,
    y: &mut [T],
    y_layout: MatrixLayout,
    post: &PostOp<'_, T>,
) -> TractResult<()> {
    let (weights, panel_bytes) = weights8(gemm).context("no fused weights")?;
    match T::FUSED_KIND {
        1 => {
            let x32: &[f32] =
                unsafe { std::slice::from_raw_parts(x.as_ptr() as *const f32, x.len()) };
            let y32: &mut [f32] =
                unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut f32, y.len()) };
            let post32 = PostOp::<f32> {
                row_scale: post.row_scale,
                row_shift: post.row_shift,
                act: post.act,
                bin: post.bin,
                other: post.other.map(|o| unsafe {
                    std::slice::from_raw_parts(o.as_ptr() as *const f32, o.len())
                }),
            };
            unsafe {
                run_single_inner::<f32>(
                    gemm,
                    weights,
                    panel_bytes,
                    x32,
                    x_layout,
                    n,
                    y32,
                    y_layout,
                    &post32,
                );
            }
        }
        2 => {
            let x16: &[f16] =
                unsafe { std::slice::from_raw_parts(x.as_ptr() as *const f16, x.len()) };
            let y16: &mut [f16] =
                unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut f16, y.len()) };
            let post16 = PostOp::<f16> {
                row_scale: post.row_scale,
                row_shift: post.row_shift,
                act: post.act,
                bin: post.bin,
                other: post.other.map(|o| unsafe {
                    std::slice::from_raw_parts(o.as_ptr() as *const f16, o.len())
                }),
            };
            unsafe {
                run_single_inner::<f16>(
                    gemm,
                    weights,
                    panel_bytes,
                    x16,
                    x_layout,
                    n,
                    y16,
                    y_layout,
                    &post16,
                );
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn run_chain<T: DynQuantElem>(
    first: &DynQuantGemm,
    second: &DynQuantGemm,
    x: &[T],
    x_layout: MatrixLayout,
    n: usize,
    y: &mut [T],
    y_layout: MatrixLayout,
    mid_act: PostAct,
    post: &PostOp<'_, T>,
) -> TractResult<()> {
    let (w1, pb1) = weights8(first).context("no fused weights")?;
    let (w2, pb2) = weights8(second).context("no fused weights")?;
    match T::FUSED_KIND {
        1 => {
            let x32: &[f32] =
                unsafe { std::slice::from_raw_parts(x.as_ptr() as *const f32, x.len()) };
            let y32: &mut [f32] =
                unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut f32, y.len()) };
            let post32 = PostOp::<f32> {
                row_scale: post.row_scale,
                row_shift: post.row_shift,
                act: post.act,
                bin: post.bin,
                other: post.other.map(|o| unsafe {
                    std::slice::from_raw_parts(o.as_ptr() as *const f32, o.len())
                }),
            };
            unsafe {
                run_chain_inner::<f32>(
                    first, second, w1, pb1, w2, pb2, x32, x_layout, n, y32, y_layout, mid_act,
                    &post32,
                );
            }
        }
        2 => {
            let x16: &[f16] =
                unsafe { std::slice::from_raw_parts(x.as_ptr() as *const f16, x.len()) };
            let y16: &mut [f16] =
                unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut f16, y.len()) };
            let post16 = PostOp::<f16> {
                row_scale: post.row_scale,
                row_shift: post.row_shift,
                act: post.act,
                bin: post.bin,
                other: post.other.map(|o| unsafe {
                    std::slice::from_raw_parts(o.as_ptr() as *const f16, o.len())
                }),
            };
            unsafe {
                run_chain_inner::<f16>(
                    first, second, w1, pb1, w2, pb2, x16, x_layout, n, y16, y_layout, mid_act,
                    &post16,
                );
            }
        }
        _ => {}
    }
    Ok(())
}
