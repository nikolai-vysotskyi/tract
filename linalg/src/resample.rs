//! Two-tap separable resampling over f16 tensors.

use tract_data::half::f16;

/// One output column of a two-tap linear resample: the two input columns it reads and their
/// weights.
#[derive(Clone, Copy, Debug)]
pub struct ResampleColumn {
    pub first: usize,
    pub second: usize,
    pub first_weight: f32,
    pub second_weight: f32,
}

/// Resampling plan for the trailing `(height, width)` planes of a tensor.
pub struct ResamplePlan<'a> {
    pub h_in: usize,
    pub w_in: usize,
    pub h_out: usize,
    pub w_out: usize,
    pub row_first: &'a [usize],
    pub row_second: &'a [Option<(usize, f32)>],
    pub row_first_weight: &'a [f32],
    pub columns: &'a [ResampleColumn],
}

/// Resamples f16 planes along height then width, computing in F32 and narrowing once at the end.
/// Returns `false` without touching `output` when the plan is not one this kernel handles or the
/// target has no NEON kernel; callers then use their portable path.
pub fn resample_two_tap_f16(input: &[f16], output: &mut [f16], plan: &ResamplePlan) -> bool {
    #[cfg(all(target_arch = "aarch64", not(feature = "no_fp16")))]
    {
        crate::arm64::arm64fp16::resample::resample_two_tap_f16(input, output, plan)
    }
    #[cfg(not(all(target_arch = "aarch64", not(feature = "no_fp16"))))]
    {
        let _ = (input, output, plan);
        false
    }
}

#[cfg(all(target_arch = "aarch64", not(feature = "no_fp16")))]
pub(crate) fn plan_is_valid(plan: &ResamplePlan, input_len: usize, output_len: usize) -> bool {
    let (h_in, w_in, h_out, w_out) = (plan.h_in, plan.w_in, plan.h_out, plan.w_out);
    if h_in == 0 || w_in == 0 || h_out == 0 || w_out == 0 || w_in > isize::MAX as usize / 64 {
        return false;
    }
    let Some(plane_in) = h_in.checked_mul(w_in) else { return false };
    let Some(plane_out) = h_out.checked_mul(w_out) else { return false };
    if input_len % plane_in != 0 {
        return false;
    }
    let planes = input_len / plane_in;
    if output_len != planes.saturating_mul(plane_out) {
        return false;
    }
    if plan.row_first.len() != h_out
        || plan.row_second.len() != h_out
        || plan.row_first_weight.len() != h_out
        || plan.columns.len() != w_out
    {
        return false;
    }
    let rows_ok = plan.row_first.iter().zip(plan.row_second).all(|(&first, second)| {
        first < h_in
            && match second {
                Some((second, _)) => *second < h_in,
                None => true,
            }
    });
    let cols_ok = plan.columns.iter().all(|column| column.first < w_in && column.second < w_in);
    rows_ok && cols_ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn scalar_reference(
        input: &[f16],
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        row_first: &[usize],
        row_second: &[Option<(usize, f32)>],
        row_first_weight: &[f32],
        columns: &[ResampleColumn],
    ) -> Vec<f16> {
        let planes = input.len() / (h_in * w_in);
        let mut out = vec![f16::ZERO; planes * h_out * w_out];
        let mut mid = vec![0f32; w_in];
        for plane in 0..planes {
            let src = &input[plane * h_in * w_in..][..h_in * w_in];
            let dst = &mut out[plane * h_out * w_out..][..h_out * w_out];
            for y in 0..h_out {
                let a_row = row_first[y] * w_in;
                let w0 = row_first_weight[y];
                for x in 0..w_in {
                    let a = src[a_row + x].to_f32();
                    mid[x] = if let Some((second, w1)) = row_second[y] {
                        0.0 + w0 * a + w1 * src[second * w_in + x].to_f32()
                    } else {
                        0.0 + w0 * a
                    };
                }
                let dst = &mut dst[y * w_out..][..w_out];
                for (x, column) in columns.iter().enumerate() {
                    let a = mid[column.first];
                    let b = mid[column.second];
                    let value = 0.0 + column.first_weight * a + column.second_weight * b;
                    dst[x] = f16::from_f32(value);
                }
            }
        }
        out
    }

    type Rows = (Vec<usize>, Vec<Option<(usize, f32)>>, Vec<f32>);

    fn make_rows(h_in: usize, h_out: usize, single_some: bool) -> Rows {
        let mut first = Vec::new();
        let mut second = Vec::new();
        let mut weights = Vec::new();
        for y in 0..h_out {
            let pos = y * (h_in - 1) / h_out.max(1);
            let w0 = ((y * 37) % 101) as f32 / 101.0;
            first.push(pos);
            weights.push(w0);
            if single_some && pos + 1 < h_in && y % 3 != 0 {
                second.push(Some((pos + 1, 1.0 - w0)));
            } else {
                second.push(None);
            }
        }
        (first, second, weights)
    }

    fn make_columns(w_in: usize, w_out: usize) -> Vec<ResampleColumn> {
        let mut columns = Vec::new();
        for x in 0..w_out {
            let first = if w_out <= 1 { 0 } else { (x * (w_in - 1)) / (w_out - 1) };
            let second = (first + 1).min(w_in - 1);
            let w0 = ((x * 53) % 97) as f32 / 97.0;
            columns.push(ResampleColumn {
                first,
                second,
                first_weight: w0,
                second_weight: 1.0 - w0,
            });
        }
        columns
    }

    #[cfg(all(target_arch = "aarch64", not(feature = "no_fp16")))]
    fn check(h_in: usize, w_in: usize, h_out: usize, w_out: usize, planes: usize) {
        let mut state = 0x1234_5678u32;
        let input: Vec<f16> = (0..planes * h_in * w_in)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = (state >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0;
                f16::from_f32(v)
            })
            .collect();
        let (row_first, row_second, row_first_weight) = make_rows(h_in, h_out, true);
        let columns = make_columns(w_in, w_out);
        let plan = ResamplePlan {
            h_in,
            w_in,
            h_out,
            w_out,
            row_first: &row_first,
            row_second: &row_second,
            row_first_weight: &row_first_weight,
            columns: &columns,
        };
        let mut output = vec![f16::from_f32(123.0); planes * h_out * w_out];
        let done = resample_two_tap_f16(&input, &mut output, &plan);
        assert!(done, "kernel declined {h_in}x{w_in}->{h_out}x{w_out}");
        let reference = scalar_reference(
            &input,
            h_in,
            w_in,
            h_out,
            w_out,
            &row_first,
            &row_second,
            &row_first_weight,
            &columns,
        );
        for (i, (got, want)) in output.iter().zip(&reference).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{h_in}x{w_in}->{h_out}x{w_out} planes {planes} at {i}"
            );
        }
    }

    #[cfg(all(target_arch = "aarch64", not(feature = "no_fp16")))]
    #[test]
    fn two_tap_f16_matches_scalar_reference() {
        check(13, 17, 9, 11, 1);
        check(13, 17, 9, 11, 5);
        check(7, 40, 5, 24, 3);
        check(7, 40, 5, 31, 4);
        check(17, 64, 17, 64, 2);
        check(25, 80, 15, 52, 3);
        check(9, 33, 13, 19, 6);
        for planes in 1..=5 {
            check(11, 23, 8, 16, planes);
        }
    }

    #[cfg(all(target_arch = "aarch64", not(feature = "no_fp16")))]
    #[test]
    fn two_tap_f16_uses_single_row_taps() {
        let (h_in, w_in, h_out, w_out) = (9usize, 21usize, 7usize, 15usize);
        let planes = 2;
        let input: Vec<f16> =
            (0..planes * h_in * w_in).map(|i| f16::from_f32((i % 97) as f32 - 30.5)).collect();
        let (row_first, row_second, row_first_weight) = make_rows(h_in, h_out, false);
        let columns = make_columns(w_in, w_out);
        let plan = ResamplePlan {
            h_in,
            w_in,
            h_out,
            w_out,
            row_first: &row_first,
            row_second: &row_second,
            row_first_weight: &row_first_weight,
            columns: &columns,
        };
        let mut output = vec![f16::ZERO; planes * h_out * w_out];
        assert!(resample_two_tap_f16(&input, &mut output, &plan));
        let reference = scalar_reference(
            &input,
            h_in,
            w_in,
            h_out,
            w_out,
            &row_first,
            &row_second,
            &row_first_weight,
            &columns,
        );
        assert_eq!(
            output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            reference.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn two_tap_f16_declines_wide_column_span() {
        let (h_in, w_in, h_out, w_out) = (4usize, 64usize, 3usize, 8usize);
        let input = vec![f16::ZERO; h_in * w_in];
        let row_first = vec![0usize; h_out];
        let row_second = vec![None; h_out];
        let row_first_weight = vec![1.0f32; h_out];
        let mut columns = Vec::new();
        for x in 0..w_out {
            columns.push(ResampleColumn {
                first: x * 8,
                second: x * 8 + 1,
                first_weight: 0.5,
                second_weight: 0.5,
            });
        }
        let plan = ResamplePlan {
            h_in,
            w_in,
            h_out,
            w_out,
            row_first: &row_first,
            row_second: &row_second,
            row_first_weight: &row_first_weight,
            columns: &columns,
        };
        let mut output = vec![f16::from_f32(7.0); h_out * w_out];
        assert!(!resample_two_tap_f16(&input, &mut output, &plan));
        assert!(output.iter().all(|x| x.to_f32() == 7.0));
    }
}
