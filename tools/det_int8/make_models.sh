#!/bin/bash
# Regenerate detector dynamic-int8 twins (and the Pad->MaxPool pad-fold graph opt) into northstar/models/det_int8/.
#   make_models.sh [python-with-onnx]
# Models:
#   det_dqlall_sym.onnx       all 63 1x1 convs -> DynQuantLinear, per-row symmetric i8 weights
#   det_dqlall_asym.onnx      all 63 1x1 convs -> DynQuantLinear, per-row asymmetric i8 weights (w_offset, input 5)
#   det_dql4_fast.onnx        only Conv_299/311/316/328 as DQL (the four layers where DQL edges f16 OptMatMul on N1)
#   det_foldmp.onnx           float model, Pad(-10000)->MaxPool rewritten to MaxPool pads [0,0,1,1] (bit-identical)
#   det_dql4_foldmp.onnx      dql4 + foldmp
#   det_dql_hires_float.onnx  DQL on 54 layers, the nine 144x144 layers stay float (sim accuracy candidate)
#   det_dql_small_only.onnx   DQL on 46 layers at <=36x36 spatial + 1x1 SE; 17 larger layers stay float (sim accuracy candidate)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
D=$HERE
while [ "$D" != "/" ] && [ ! -f "$D/northstar/models/det_g3d_T560_fp16.onnx" ]; do D=$(dirname "$D"); done
if [ ! -f "$D/northstar/models/det_g3d_T560_fp16.onnx" ]; then echo "northstar/models/det_g3d_T560_fp16.onnx not found above $HERE" >&2; exit 1; fi
PY=${1:-/Users/nikolai/PhpstormProjects/assetfeed/scratchpad/ocr_train/student/.venv/bin/python}
SRC="$D/northstar/models/det_g3d_T560_fp16.onnx"
O="$D/northstar/models/det_int8"
mkdir -p "$O"
FLOAT=$(cat "$HERE/dql4_float_list.txt")
"$PY" "$HERE/mkdet.py" "$SRC" "$O/det_dqlall_sym.onnx" --weight-quant sym
"$PY" "$HERE/mkdet.py" "$SRC" "$O/det_dqlall_asym.onnx" --weight-quant asym
"$PY" "$HERE/mkdet.py" "$SRC" "$O/det_dql4_fast.onnx" --weight-quant sym --float-convs "$FLOAT"
"$PY" "$HERE/mkdet.py" "$SRC" "$O/det_foldmp.onnx" --no-quant --fold-maxpool-pad
"$PY" "$HERE/mkdet.py" "$SRC" "$O/det_dql4_foldmp.onnx" --weight-quant sym --float-convs "$FLOAT" --fold-maxpool-pad
"$PY" "$HERE/mkdet.py" "$SRC" "$O/det_dql_hires_float.onnx" --weight-quant sym --float-convs "$(cat "$HERE/hires_float_list.txt")"
"$PY" "$HERE/mkdet.py" "$SRC" "$O/det_dql_small_only.onnx" --weight-quant sym --float-convs "$(cat "$HERE/small_only_float_list.txt")"
