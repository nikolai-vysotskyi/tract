use std::cell::RefCell;
use std::sync::Arc;

use tract_data::half::f16;
use tract_linalg::dyn_quant::{DynQuantScratch, StaticQuantGemm};

use crate::internal::*;

thread_local! {
    static STATIC_SCRATCH: RefCell<Vec<DynQuantScratch>> = const { RefCell::new(Vec::new()) };
}

/// A 1x1 convolution whose activations are statically quantised per input channel and whose
/// weights are per-output-channel int8 with a per-row scale and bias. An optional second stage
/// shares the intermediate as `GELU(conv1(x))` without writing the full tensor.
#[derive(Clone, Debug)]
pub struct QuantConv1x1 {
    pub first: Arc<StaticQuantGemm>,
    pub second: Option<Arc<QuantConvStage>>,
    pub inv_a: Vec<f32>,
    pub zero_a: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct QuantConvStage {
    pub gemm: Arc<StaticQuantGemm>,
    pub inv_b: Vec<f32>,
    pub zero_b: Vec<f32>,
}

impl PartialEq for QuantConv1x1 {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.first, &other.first)
            && match (&self.second, &other.second) {
                (Some(a), Some(b)) => {
                    Arc::ptr_eq(&a.gemm, &b.gemm) && a.inv_b == b.inv_b && a.zero_b == b.zero_b
                }
                (None, None) => true,
                _ => false,
            }
            && self.inv_a == other.inv_a
            && self.zero_a == other.zero_a
    }
}
impl Eq for QuantConv1x1 {}

impl Op for QuantConv1x1 {
    fn name(&self) -> StaticName {
        "OptQuantConv1x1".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let second = match &self.second {
            Some(s) => format!(" -> gelu -> {}x{}", s.gemm.m(), s.gemm.k()),
            None => String::new(),
        };
        Ok(vec![format!(
            "static int8 1x1 conv {}x{}{} kernel={}",
            self.first.m(),
            self.first.k(),
            second,
            self.first.kernel_name()
        )])
    }

    op_as_typed_op!();
}

impl QuantConv1x1 {
    fn out_m(&self) -> usize {
        self.second.as_ref().map_or(self.first.m(), |s| s.gemm.m())
    }
}

impl EvalOp for QuantConv1x1 {
    not_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        ensure!(inputs.len() == 1, "OptQuantConv1x1 expects one input");
        let activation = &inputs[0];
        let in_dt = activation.datum_type();
        ensure!(
            in_dt == f16::datum_type() || in_dt == f32::datum_type(),
            "OptQuantConv1x1 takes f16 or f32, got {in_dt:?}"
        );
        let shape = activation.shape().to_vec();
        ensure!(shape.len() == 4, "OptQuantConv1x1 expects NCHW, got {shape:?}");
        ensure!(shape[0] == 1, "OptQuantConv1x1 expects batch 1, got {shape:?}");
        ensure!(shape[1] == self.first.k(), "unexpected input channels {shape:?}");
        let (h, w) = (shape[2], shape[3]);
        let n = h * w;
        let out_m = self.out_m();
        let out_shape = [1, out_m, h, w];
        let x_h;
        let x_slice: &[f16] = if in_dt == f16::datum_type() {
            let ram = activation.try_as_plain_ram()?;
            ram.as_slice::<f16>()?
        } else {
            x_h = activation.cast_to_dt(f16::datum_type())?.into_owned();
            let ram = x_h.try_as_plain_ram()?;
            ram.as_slice::<f16>()?
        };
        let mut out_f16 = unsafe { Tensor::uninitialized_dt(f16::datum_type(), &out_shape)? };
        let y = unsafe { out_f16.as_slice_mut_unchecked::<f16>() };
        let mut scratch1 = STATIC_SCRATCH.with_borrow_mut(|pool| pool.pop()).unwrap_or_default();
        let mut scratch2 = if self.second.is_some() {
            STATIC_SCRATCH.with_borrow_mut(|pool| pool.pop()).unwrap_or_default()
        } else {
            DynQuantScratch::default()
        };
        let result = if let Some(second) = &self.second {
            self.first.run_static_pair_f16(
                &second.gemm,
                &mut scratch1,
                &mut scratch2,
                x_slice,
                n,
                n,
                y,
                n,
                0,
                &self.inv_a,
                &self.zero_a,
                &second.inv_b,
                &second.zero_b,
                true,
            )
        } else {
            self.first.run_static_f16(
                &mut scratch1,
                x_slice,
                n,
                n,
                y,
                n,
                0,
                &self.inv_a,
                &self.zero_a,
            )
        };
        STATIC_SCRATCH.with_borrow_mut(|pool| pool.push(scratch1));
        if self.second.is_some() {
            STATIC_SCRATCH.with_borrow_mut(|pool| pool.push(scratch2));
        }
        result?;
        let out = if in_dt == f32::datum_type() {
            out_f16.cast_to_dt(f32::datum_type())?.into_owned()
        } else {
            out_f16
        };
        Ok(tvec!(out.into_tvalue()))
    }
}

impl TypedOp for QuantConv1x1 {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 1, "OptQuantConv1x1 expects one input");
        let input = inputs[0];
        ensure!(input.rank() == 4, "OptQuantConv1x1 expects NCHW input");
        let out_m = self.out_m().to_dim();
        let mut shape = input.shape.clone();
        shape.set(1, out_m);
        Ok(tvec!(input.datum_type.fact(shape)))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        let k = self.first.k();
        let mut macs = self.first.m() * k;
        if let Some(s) = &self.second {
            macs += s.gemm.m() * s.gemm.k();
        }
        let n: TDim = inputs[0].shape[2..].iter().cloned().product();
        Ok(tvec!((Cost::FMA(i8::datum_type()), n * macs.to_dim())))
    }

    as_op!();
}
