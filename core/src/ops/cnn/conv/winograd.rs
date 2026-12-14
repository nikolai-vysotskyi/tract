use crate::internal::*;
use tract_linalg::winograd::{Geometry, POINTS, transform_input, transform_output};

/// Winograd F(4,3) input transform of an `[1, channels, h, w]` f32 image, padding included, into
/// `[36, channels, tiles]`. Built by [`super::Conv`] at codegen.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct WinogradInput {
    pub geo: Geometry,
    pub channels: usize,
}

impl Op for WinogradInput {
    fn name(&self) -> StaticName {
        "WinogradInput".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("{:?}", self.geo)])
    }

    op_as_typed_op!();
}

impl EvalOp for WinogradInput {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let mut v = Tensor::zero::<f32>(&[POINTS, self.channels, self.geo.tiles()])?;
        let input = input.try_as_plain_ram()?;
        transform_input(
            input.as_slice::<f32>()?,
            self.channels,
            &self.geo,
            v.try_as_plain_ram_mut()?.as_slice_mut()?,
        );
        Ok(tvec!(v.into_tvalue()))
    }
}

impl TypedOp for WinogradInput {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs[0].datum_type == f32::datum_type());
        Ok(tvec!(f32::fact([POINTS, self.channels, self.geo.tiles()])))
    }

    as_op!();
}

/// Winograd F(4,3) output transform of `[36, channels, tiles]` products, plus a per-channel bias,
/// into an `[1, channels, out_h, out_w]` f32 image. Built by [`super::Conv`] at codegen.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct WinogradOutput {
    pub geo: Geometry,
    pub channels: usize,
}

impl Op for WinogradOutput {
    fn name(&self) -> StaticName {
        "WinogradOutput".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("{:?}", self.geo)])
    }

    op_as_typed_op!();
}

impl EvalOp for WinogradOutput {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (m, bias) = args_2!(inputs);
        let mut y = Tensor::zero::<f32>(&[1, self.channels, self.geo.out_h, self.geo.out_w])?;
        transform_output(
            m.try_as_plain_ram()?.as_slice::<f32>()?,
            bias.try_as_plain_ram()?.as_slice::<f32>()?,
            self.channels,
            &self.geo,
            y.try_as_plain_ram_mut()?.as_slice_mut()?,
        );
        Ok(tvec!(y.into_tvalue()))
    }
}

impl TypedOp for WinogradOutput {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 2 && inputs[0].datum_type == f32::datum_type());
        Ok(tvec!(f32::fact([1, self.channels, self.geo.out_h, self.geo.out_w])))
    }

    as_op!();
}
