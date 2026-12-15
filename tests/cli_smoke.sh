#!/bin/sh
# Smoke test of the command line tool: build it, run every command, check exit codes and a few outputs.
#   sh tests/cli_smoke.sh            (from the package folder; needs kcs on the PATH)
set -u
cd "$(dirname "$0")/.."
BIN=${TMPDIR:-/tmp}/kgpu_cli_smoke
kcs build tools/kgpu.kc -O1 -o "$BIN" >/dev/null || { echo "FAIL build"; exit 1; }
fail=0
check() { # name expected_exit command...
    name=$1; want=$2; shift 2
    out=$("$@" 2>&1); got=$?
    if [ "$got" -ne "$want" ]; then echo "FAIL $name (exit $got, wanted $want)"; echo "$out" | head -5; fail=1; else echo "ok   $name"; fi
}
has() { # name pattern command...
    name=$1; pat=$2; shift 2
    "$@" 2>&1 | grep -q "$pat" && echo "ok   $name" || { echo "FAIL $name (no '$pat')"; fail=1; }
}
check version 0 "$BIN" version
check help 0 "$BIN" help
check help-selftest 0 "$BIN" help selftest
check info 0 "$BIN" info
has   info-json '"devices"' "$BIN" info --json
check info-verbose 0 "$BIN" info -v -d 0
check env 0 "$BIN" env
check doctor 0 "$BIN" doctor
check selftest-quick 0 "$BIN" selftest --quick
check selftest-only 0 "$BIN" selftest --quick -d 0 --only gemm,scan -q
has   selftest-json '"failed":0' "$BIN" selftest --quick --json --only atomics
check fuzz 0 "$BIN" fuzz -n 10
check fuzz-replay 0 "$BIN" fuzz --seed 12 -n 1
check compare 0 "$BIN" compare
check bench-csv 0 "$BIN" bench --quick --suite launch --reps 2 --csv
has   bench-json '"unit"' "$BIN" bench --suite launch --reps 2 --json
check profile 0 "$BIN" profile -d 0
check dump-hlsl 0 "$BIN" dump gemm hlsl
has   dump-hlsl-text "RWByteAddressBuffer b0" "$BIN" dump gemm hlsl
check d3d12-emulator-selftest 0 env KGPU_D3D12_EMU=1 "$BIN" selftest --quick -b d3d12 -q
check render-ppm 0 "$BIN" render -b cpu --scene spheres -W 32 -H 18 -o /tmp/kgpu_smoke.ppm -q
has   render-wrote-ppm "P6" head -c 2 /tmp/kgpu_smoke.ppm
check render-png 0 "$BIN" render -b cpu --scene cornell -W 24 -H 24 -o /tmp/kgpu_smoke.png -q
check dump-ptx 0 "$BIN" dump gemm ptx
has   dump-ptx-text ".visible .entry kg_gemm" "$BIN" dump gemm ptx
check cuda-emulator-selftest 0 env KGPU_CUDA_EMU=1 "$BIN" selftest --quick -b cuda -q
has   cuda-emulator-listed "cuda" env KGPU_CUDA_EMU=1 "$BIN" info -b cuda
check dump-list 0 "$BIN" dump --list
check dump-ir 0 "$BIN" dump gemm ir
check dump-opencl 0 "$BIN" dump sort_local opencl
check dump-spirv-needs-file 2 "$BIN" dump gemm spirv
check completion-bash 0 "$BIN" completion bash
check completion-ps 0 "$BIN" completion powershell
check unknown-command 2 "$BIN" nosuchcommand
check unknown-option 2 "$BIN" info --nosuchoption
check no-such-device 2 "$BIN" selftest -d nosuchdevice
check missing-value 2 "$BIN" selftest -d
check unknown-kernel 2 "$BIN" dump nosuchkernel ir
[ $fail -eq 0 ] && echo "cli smoke test: all passed" || echo "cli smoke test: FAILED"
exit $fail
