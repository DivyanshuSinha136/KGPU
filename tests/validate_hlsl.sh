#!/bin/sh
# Emits HLSL for every built-in kernel with `kgpu dump` and checks it with glslang's HLSL front end (parsing and type checking; it is not
# FXC, which the Direct3D 12 backend uses at run time).  Needs glslang-tools (apt install glslang-tools).   usage: sh tests/validate_hlsl.sh [kcs]
KCS=${1:-kcs}
cd "$(dirname "$0")/.." || exit 1
$KCS tools/kgpu.kc -O1 -o /tmp/kgpu_tool || exit 1
bad=0
for k in $(/tmp/kgpu_tool dump --list | awk '{print $1}'); do
    /tmp/kgpu_tool dump $k hlsl -o /tmp/kg_$k.hlsl >/dev/null || { echo "emit failed: $k"; bad=1; continue; }
    if out=$(glslangValidator -D -e main -S comp -V /tmp/kg_$k.hlsl -o /tmp/kg_$k.hlsl.spv 2>&1) && ! echo "$out" | grep -qi "error"; then echo "  valid  $k"; else echo "  INVALID $k"; echo "$out" | head -4; bad=1; fi
done
exit $bad
