#!/bin/sh
# Emits SPIR-V for every built-in kernel with `kgpu dump` and checks it with the Khronos validator (spirv-val), for Vulkan 1.0.
# Needs spirv-tools (apt install spirv-tools).   usage: sh tests/validate_spirv.sh [kcs]
KCS=${1:-kcs}
cd "$(dirname "$0")/.." || exit 1
$KCS tools/kgpu.kc -O1 -o /tmp/kgpu_tool || exit 1
bad=0
for k in $(/tmp/kgpu_tool dump --list | awk '{print $1}'); do
    /tmp/kgpu_tool dump $k spirv -o /tmp/kg_$k.spv >/dev/null || { echo "emit failed: $k"; bad=1; continue; }
    if spirv-val --target-env vulkan1.0 /tmp/kg_$k.spv; then echo "  valid  $k"; else echo "  INVALID $k"; bad=1; fi
done
exit $bad
