# int8 recogniser graph/layout conversion (int8v3-mixed lane)

`mkgraph.py` turns the float PP-OCR recogniser ONNX twins into the tract `DynQuantLinear` twins
(same weight grids as `_dqg.onnx`) and applies model-level graph passes:

- `--pool2conv`: `AveragePool` 2x2/stride 2/pads 0 (`count_include_pad` any) becomes a grouped
  `Conv` with a 0.25 weight per channel. tract lowers `OptSumPool` to a generic loop (0.32 ms on
  N1 lat1234 f16) while the depthwise Conv runs in 0.032 ms; arithmetic matches the original
  AveragePool in f16/f32.
- `--resize2conv`: the input `Resize` linear half_pixel scale-0.5 on H becomes a grouped Conv
  2x1 stride (2,1) with 0.5 weights (output row i is the mean of input rows 2i, 2i+1). Replaces
  tract's f16 `Resize` (0.21 ms) with a 0.03 ms depthwise Conv (~0.18 ms f16/f32 win). Only
  applies when scales are [1,1,0.5,1] (Latin recogniser); the Cyrillic twin scales H by 2/3.
- `--fold-affine`: folds per-channel `Mul(scale) + Add(bias)` after a Conv into its weight rows and
  bias (and `--fold-scalar` also folds scalar SE hard-sigmoid Mul+Add). Exact for weights on a
  per-row affine int8 grid: scaling a row keeps it on the grid. `--fold-convs` restricts folding
  to named Conv nodes. The head fold removes two `OptBinChain(Mul+Add)` in f16.
- `--float-convs`: leaves the listed Conv/MatMul layers float. Final f16 selection keeps the 12
  early/medium layers where tract's f16 `OptMatMul` beats `DynQuantLinear` on N1, plus the two
  head FCs (Conv_148, Conv_175), Conv_132, Conv_76 and all six SE 1x1 convs (22 float, 5 DQL big
  layers remain). The all-int8 model is the f32/general model.
- `--hardswish`, `--gap-split`, `--head rowmajor`, `--drop-identity-shapes`: evaluated, not used
  in the final models (see lane notes `scratchpad/ocr_rust/tract_issue/lanes/int8_mixed.md`).

Models generated for the workspace live in `scratchpad/ocr_rust/northstar/models/int8_mixed/`.
`make_models.sh MODELS_DIR OUT_DIR PYTHON` regenerates the final pair (`..._graph_r.onnx` for
f32/general, `..._mixed_h3se6.onnx` for f16) plus the Cyrillic pool twin.

No tract core code is changed by this lane; N1 timings were taken with the int8v3b fat-LTO
`ns_bench` and the `tract_int8_v3b` CLI.
