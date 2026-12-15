# Changelog

## 2.3.0 -- Direct3D 12 and the graphics engine
* New Direct3D 12 compute backend (`src/d3d12.kc`) for Windows: KGIR -> HLSL (`src/emit_hlsl.kc`, `kgpu dump <kernel> hlsl`) -> `d3dcompiler_47` -> compute pipelines; raw UAV buffers as root UAVs, scalars as root constants, explicit resource states, fence synchronisation; lists the WARP software adapter too.  COM vtable slots and GUIDs are generated from the Windows SDK headers (`tools/gen_d3d12_abi.py`).
* `KGPU_D3D12_EMU=1`: an emulated COM layer that checks API usage (resource states, root signature shape, constant counts) and runs dispatches on the CPU interpreter; `tests/test_d3d12.kc`; `tests/validate_hlsl.sh` (glslang).  Not yet run on a real Windows Direct3D 12 runtime.
* New graphics engine (`src/gfx.kc`): compute-shader rasteriser with depth + visibility buffers, deferred Blinn-Phong shading, point / directional lights, hard shadows, textures, supersampling, tone mapping; meshes (cube, plane, sphere, torus, OBJ), scenes, PNG / PPM / BMP writers; `kgpu render`; `examples/07_render_scene.kc`; `tests/test_gfx.kc` (60 checks).
* New backend id `KG_BE_D3D12`; `kgpu doctor`, `env`, help and completion know Direct3D 12 and `render`.
* Library: `kg_read_file`, `kg_r16` / `kg_w16`.
* Findings while testing: nested `callp` calls inside the argument list of another `callp` clobber argument registers in kcs (the backend hoists them into locals).

## 2.2.0 -- CUDA
* New CUDA backend (`src/cuda.kc`): NVIDIA GPUs through the driver API only (`libcuda.so.1` / `nvcuda.dll`, loaded at run time, no toolkit needed); preferred by `kg_open_best()` on NVIDIA machines; `KGPU_BACKEND=cuda`, `KG_BE_CUDA`, `-b cuda`.
* New PTX code generator (`src/emit_ptx.kc`, `kgpu dump <kernel> ptx`): every KGIR operation, including tanh / sinh / cosh / atan / asin / acos / atan2 / pow composed from PTX primitives; targets sm_50 (sm_30 for Kepler).
* New PTX interpreter + emulated driver (`src/ptx_emu.kc`): `KGPU_CUDA_EMU=1` adds a CUDA test device that runs the generated PTX through the real backend code on any machine, with bounds-checked memory.
* New 13th selftest check `allops`: one kernel that uses every KGIR operation, compared with the CPU reference on each device (it also exercises the new kernels on Vulkan and OpenCL).
* `tests/test_cuda.kc`, `tests/validate_ptx.sh` (ptxas), SPIR-V validation now covers all 31 kernels; `kgpu doctor` / `env` / `help` know CUDA.
* Fixes: `kg_open_best` and device names handle the sixth backend; infinities compare equal in the checks.

## 2.1.0 -- command line tool
* New `kgpu` CLI: proper option parsing (`-d` index or name, `-b`, `--json`, `--csv`, `-q`, `-v`, `--color`, `--name=value`), exit codes (0 / 1 failed / 2 usage), `help <command>`.
* New commands: `doctor`, `env`, `fuzz` (random cases with replayable seeds), `compare` (each device against the CPU reference), `completion` (bash, zsh, PowerShell).
* `selftest`: 12 checks per device (was 4), `--quick`, `--only`, `--json`, timing, a verdict and a failing exit code.
* `bench`: suites mem, launch, gemm (tiled / basic / fused / transposed), sort (sort, argsort, pairs), scan + compaction, fft, nn (softmax, layernorm, attention, conv2d); `--size`, `--reps`, CSV and JSON; every variant is compiled before timing.
* `dump`: `info` format, `--list`, `--all`.  `profile` output is aligned.
* `tests/cli_smoke.sh`: runs every command and checks exit codes.
* Library: `kg_fixed()` number formatting helper; `kg_profile_report` columns line up.

## 2.0.2
* OpenCL: a new buffer was zeroed through a host block as large as the buffer, so creating a 64 MB buffer cost 64 MB of host memory that then sat in the heap's quarantine; `kgpu bench` ran small machines out of memory.  Buffers are now zeroed with `clEnqueueFillBuffer` (or 1 MiB writes).  Test added.

## 2.0.1
* `kg_matmul_f32` now picks the faster of the tiled GEMM and the simple kernel per device: the first large product on a context times both and remembers the winner (`ctx->gemm_pick`, override with `KGPU_GEMM=tiled|basic`).  Found on an Intel CPU OpenCL runtime where the tiled kernel was 12x slower.
* Windows: `kg_now` uses QueryPerformanceCounter (the old clock had a 15.6 ms tick, which made short timings read 0 ms).
* `kgpu bench` reports a failing launch, the driver's error text and a wrong sort result instead of printing 0 ms / inf.

## 2.0.0
* IR: bitcast, popcount, clz, ctz, rotate, sinh, cosh, sign, fract, isnan, isinf, mix, step, saturate (all four generators + CPU).
* Runtime: content-keyed kernel cache that owns a copy of the program, growable; pooled temporary buffers; timers, per-kernel profiling, counters; `kg_fill_u32`, `kg_to_host`, `kg_buffer_dup`.
* GEMM: register-tiled 64x64, batched, transposes, strides/offsets, beta, bias, fused activation; `kg_matmul_f32` uses it.
* Algorithms: u32/i32 reductions, argmax/argmin, inclusive + exclusive typed scans, compaction, shared-memory bitonic sort with key/value and argsort, counter-based RNG (uniform, normal, u32, dropout), FFT.
* Neural-network blocks: axis reductions, layernorm, rmsnorm, softmax variants, attention, conv2d, pooling, embedding, broadcasting, strided copy; new activations.
* Tensor library (`kt_*`).
* Tool: `kgpu profile`, richer `bench` and `selftest`, 30 dumpable kernels.  Examples 05 (transformer block) and 06 (spectrum).
* Fixes: SPIR-V push-constant struct emission, CPU launch use-after-free, test heap overflow.

## 1.0.0
First release: KGIR, SPIR-V / OpenCL C / MSL generators, CPU interpreter, Vulkan and OpenCL backends, ready-made ops.
