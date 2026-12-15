# int8 recogniser graph/layout conversion (int8v3-graph lane)

`mkgraph.py` turns the float PP-OCR recogniser ONNX twins into the tract `DynQuantLinear` twins
(same weight grids as `_dqg.onnx`) and applies model-level graph passes:

- `--pool2conv`: `AveragePool` 2x2/stride 2/pads 0 (`count_include_pad` any) becomes a grouped
  `Conv` with a 0.25 weight per channel. tract lowers `OptSumPool` to a generic loop (0.32 ms on
  N1 lat1234 f16) while the depthwise Conv runs in 0.032 ms; arithmetic matches the original
  AveragePool in f16/f32 (400-crop Latin eval unchanged).
- `--fold-affine`: folds per-channel `Mul(scale) + Add(bias)` after a Conv into its weight rows and
  bias. Exact for weights on a per-row affine int8 grid; removes an `OptBinChain(Mul+Add)` in the
  head. In f16 it changes rounding enough to add 6 char edits over 400 crops (CER 0.996 -> 1.097 %),
  so it is only enabled in the mixed model, where the 12 float layers improve accuracy much more.
- `--float-convs`: leaves the listed Conv/MatMul layers float. The mixed recogniser keeps 12 layers
  where tract's f16 `OptMatMul` beats `DynQuantLinear` on N1 (early k=48/96 layers and Conv_148).
- `--hardswish`, `--gap-split`, `--head rowmajor`: evaluated, not used in the final models (see
  lane notes `scratchpad/ocr_rust/tract_issue/lanes/int8_graph.md`).

Models generated for the workspace live in `scratchpad/ocr_rust/northstar/models/int8_graph/`.
`make_models.sh MODELS_DIR OUT_DIR PYTHON` regenerates them from the float twins.

No tract core code is changed by this lane; N1 timings were taken with the int8v3b fat-LTO
`ns_bench` and the `tract_int8_v3b` CLI.
