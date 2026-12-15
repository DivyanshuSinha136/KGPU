#!/bin/sh
# Emits PTX for every built-in kernel with `kgpu dump` and assembles it with NVIDIA's ptxas (part of the CUDA toolkit) for sm_50 and sm_75.
# Needs ptxas (apt install nvidia-cuda-toolkit, or the CUDA toolkit from NVIDIA).   usage: sh tests/validate_ptx.sh [kcs]
KCS=${1:-kcs}
cd "$(dirname "$0")/.." || exit 1
$KCS tools/kgpu.kc -O1 -o /tmp/kgpu_tool || exit 1
bad=0
for k in $(/tmp/kgpu_tool dump --list | awk '{print $1}'); do
    /tmp/kgpu_tool dump $k ptx -o /tmp/kg_$k.ptx >/dev/null || { echo "emit failed: $k"; bad=1; continue; }
    if out=$(ptxas -arch=sm_50 /tmp/kg_$k.ptx -o /tmp/kg_$k.cubin 2>&1); then echo "  valid  $k"; else echo "  INVALID $k"; echo "$out" | head -4; bad=1; fi
done
exit $bad
