#!/bin/bash
# Build the graph-optimised int8 recogniser twins (branch int8v3-mixed).
# usage: make_models.sh MODELS_DIR OUT_DIR [PYTHON]
#   MODELS_DIR holds rec_lat_student_p24hx_wo8pc.onnx / rec_cyr_student_cys1_wo8b64.onnx (float twins).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
M=${1:?models dir}
O=${2:?out dir}
PY=${3:-python3}
mkdir -p "$O"
# f16 layers where tract OptMatMul (PackedF16) beats DynQuantLinear on N1 lat1234
MIXED_FLOAT="Conv_22,Conv_25,Conv_30,Conv_33,Conv_38,Conv_41,Conv_57,Conv_60,Conv_65,Conv_68,Conv_73,Conv_148"
# + head FCs/t50/SE convs left float: better accuracy at the same f16 speed (see lane notes)
BEST_FLOAT="$MIXED_FLOAT,Conv_132,Conv_175,Conv_76,Conv_11,Conv_14,Conv_46,Conv_49,Conv_81,Conv_84"
# f32/general model: all 27 1x1 layers DynQuantLinear, stem Resize->Conv, AveragePool->Conv
"$PY" "$HERE/mkgraph.py" "$M/rec_lat_student_p24hx_wo8pc.onnx" "$O/rec_lat_student_p24hx_wo8pc_graph_r.onnx" --pool2conv --resize2conv
# f16 model: pool/resize Conv + affine fold + 22 float layers (best 400-crop accuracy)
"$PY" "$HERE/mkgraph.py" "$M/rec_lat_student_p24hx_wo8pc.onnx" "$O/rec_lat_student_p24hx_wo8pc_mixed_h3se6.onnx" --fold-affine --pool2conv --resize2conv --float-convs "$BEST_FLOAT"
# cyr twin: AveragePool->depthwise Conv (30 DQL layers unchanged; Resize scale 2/3 not handled)
"$PY" "$HERE/mkgraph.py" "$M/rec_cyr_student_cys1_wo8b64.onnx" "$O/rec_cyr_student_cys1_wo8b64_pool.onnx" --pool2conv
