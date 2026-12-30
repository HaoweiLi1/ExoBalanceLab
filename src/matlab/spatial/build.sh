#!/usr/bin/env bash
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
out="$1"
mkdir -p "$out"
: "${MATLAB_ROOT:?}" "${EXO_CUDA_INCLUDE:?}" "${EXO_NVRTC:?}"
python -m src.matlab.spatial.build_ptx "$src/eno.cu" "$out/eno.ptx"
g++ -std=c++17 -O2 -shared -fPIC -I"$MATLAB_ROOT/extern/include" -I"$EXO_CUDA_INCLUDE" "$src/spatial_mex.cpp" -L"$MATLAB_ROOT/bin/glnxa64" -lmex -lmx -lcuda -o "$out/spatial_mex.mexa64"
# Keep ToolboxLS intact. This experiment-local working directory overrides just
# the spatial term; its unmodified reference body is retained under an alias.
ref="$PWD/external/daphna/ToolboxLS/ToolboxLS/Kernel/ExplicitIntegration/Term/termLaxFriedrichs.m"
sed '1s/termLaxFriedrichs/reference_spatial/' "$ref" > "$out/reference_spatial.m"
sed '1s/spatial_term/termLaxFriedrichs/' "$src/spatial_term.m" > "$out/termLaxFriedrichs.m"
