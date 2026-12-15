#!/bin/bash
# Build the graph-optimised int8 recogniser twins (branch int8v3-graph).
# usage: make_models.sh MODELS_DIR OUT_DIR [PYTHON]
#   MODELS_DIR holds rec_lat_student_p24hx_wo8pc.onnx / rec_cyr_student_cys1_wo8b64.onnx (float twins).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
M=${1:?models dir}
O=${2:?out dir}
PY=${3:-python3}
mkdir -p "$O"
MIXED_FLOAT="Conv_22,Conv_25,Conv_30,Conv_33,Conv_38,Conv_41,Conv_57,Conv_60,Conv_65,Conv_68,Conv_73,Conv_148"
"$PY" "$HERE/mkgraph.py" "$M/rec_lat_student_p24hx_wo8pc.onnx" "$O/rec_lat_student_p24hx_wo8pc_graph.onnx" --pool2conv
"$PY" "$HERE/mkgraph.py" "$M/rec_lat_student_p24hx_wo8pc.onnx" "$O/rec_lat_student_p24hx_wo8pc_mixed.onnx" --fold-affine --pool2conv --float-convs "$MIXED_FLOAT"
"$PY" "$HERE/mkgraph.py" "$M/rec_cyr_student_cys1_wo8b64.onnx" "$O/rec_cyr_student_cys1_wo8b64_pool.onnx" --pool2conv
