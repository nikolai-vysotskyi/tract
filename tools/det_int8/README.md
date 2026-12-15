# Detector DynQuantLinear twins (lane det_int8)

`mkdet.py` converts 1x1 Convs of `northstar/models/det_g3d_T560_fp16.onnx` into `DynQuantLinear`
(per-column asymmetric activation quant inside the op; per-row symmetric or asymmetric i8 weights).
Depthwise/5x5/2x2/dense-3x3 convs, GELU, Resize, ReduceMean, MaxPool stay float/f16. Based on
`lanes/int8_graph/mkgraph.py`; the detector has no exact affine weight grids, so `--weight-quant sym`
(per-row max-abs/127) is the default and `asym` adds the 5th DQL input `w_offset`.

`make_models.sh [python-with-onnx]` writes into `northstar/models/det_int8/`:

| model | DQL layers | notes |
|---|---|---|
| `det_dqlall_sym.onnx` | 63 | all 1x1 convs, per-row symmetric weights |
| `det_dqlall_asym.onnx` | 63 | per-row asymmetric weights + w_offset (fixed q shift) |
| `det_dql4_fast.onnx` | 4 | only Conv_299/311/316/328 (k=160/320 layers that edge f16 OptMatMul on N1) |
| `det_foldmp.onnx` | 0 | graph opt: Pad(-10000)->MaxPool(2x2,s1) -> MaxPool pads [0,0,1,1], exact |
| `det_dql4_foldmp.onnx` | 4 | dql4 + foldmp |
| `det_dql_hires_float.onnx` | 54 | leaves the nine 144x144 layers float; accuracy candidate (simulated) |
| `det_dql_small_only.onnx` | 46 | DQL only on <=36x36 spatial + 1x1 SE; accuracy candidate (simulated) |

`sim_ort.py` / `sim_eval.py` run the detector in ONNX Runtime with the exact DQL float math (and static
Resize_33 sizes) for fast map-accuracy sweeps; `accuracy.py` compares ns_bench `.bin` map outputs.

Measured N1 results and accuracy tables are in `tract_issue/lanes/det_int8.md`. Short version: on the
current all-int8 build DQL is slower than f16 OptMatMul on N1 for all detector 1x1 layers except four
k=160/320 layers, because its per-element quant/pack/dequant overhead dominates the small-channel,
large-spatial shapes; f16 all-DQL is ~+33 % slower, f32 all-DQL is ~8 % faster than f32 float but f32
is ~2x slower than f16 overall. Accuracy: all-sym changes 0.3-1.0 % of pixels >0.35 (IoU 0.91-0.94);
dql4 / late low-res subsets stay within f16-vs-f32 map noise (max diff <0.12, >0.35 diff 0.02-0.08 %).
