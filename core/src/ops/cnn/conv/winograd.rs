use crate::internal::*;
use tract_linalg::winograd::Geometry;
use tract_linalg::winograd_conv::WinogradConv as Plan;

/// Winograd F(4,3) 3x3 stride 1 convolution of an `[1, ci, h, w]` f32 image by a constant kernel
/// and bias, in cache-sized blocks of tiles. Built by [`super::Conv`] at codegen.
#[derive(Debug, Clone)]
pub struct WinogradConv {
    pub plan: Arc<Plan>,
    pub geo: Geometry,
    pub co: usize,
}

impl PartialEq for WinogradConv {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.plan, &other.plan)
    }
}

impl Eq for WinogradConv {}

impl std::hash::Hash for WinogradConv {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.plan).hash(state)
    }
}

impl Op for WinogradConv {
    fn name(&self) -> StaticName {
        "WinogradConv".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![
            format!("{:?}", self.geo),
            format!("{} tiles per block on {}", self.plan.block(), self.plan.kernel_name()),
        ])
    }

    op_as_typed_op!();
}

impl EvalOp for WinogradConv {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let mut y = Tensor::zero::<f32>(&[1, self.co, self.geo.out_h, self.geo.out_w])?;
        self.plan.run(
            input.try_as_plain_ram()?.as_slice::<f32>()?,
            y.try_as_plain_ram_mut()?.as_slice_mut()?,
        )?;
        Ok(tvec!(y.into_tvalue()))
    }
}

impl TypedOp for WinogradConv {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs[0].datum_type == f32::datum_type());
        Ok(tvec!(f32::fact([1, self.co, self.geo.out_h, self.geo.out_w])))
    }

    fn cost(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        Ok(tvec!((Cost::FMA(f32::datum_type()), self.plan.fmas().to_dim())))
    }

    as_op!();
}
