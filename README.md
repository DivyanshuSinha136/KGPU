<div align="center">

<img src="docs/assets/banner.svg" alt="KGPU - one kernel language, every GPU" width="100%"/>

<br/>

[![version](https://img.shields.io/badge/version-2.3.0-5eead4?style=for-the-badge&labelColor=0a0f24)](CHANGELOG.md)
[![license](https://img.shields.io/badge/license-MIT-818cf8?style=for-the-badge&labelColor=0a0f24)](#license)
[![language](https://img.shields.io/badge/written%20in-KingCobra-f0abfc?style=for-the-badge&labelColor=0a0f24)](#install)
[![no C](https://img.shields.io/badge/C%20code-none-f5a623?style=for-the-badge&labelColor=0a0f24)](#how-it-works)

**[Quick start](#quick-start)** ·
**[Features](#features)** ·
**[Backends](#backends)** ·
**[CLI](#the-kgpu-command-line-tool)** ·
**[API reference](docs/API.md)** ·
**[KGIR spec](docs/KGIR.md)** ·
**[Changelog](CHANGELOG.md)**

</div>

<img src="docs/assets/divider.svg" width="100%" alt=""/>

## Overview

**KGPU** is a GPU compute library for the [KingCobra](#install) language with **no C in it, anywhere**. You describe a kernel once in **KGIR**, a small portable kernel language built with ordinary `kb_*` function calls, and KGPU compiles it for whichever device is present:

| KGIR becomes | which runs on |
|---|---|
| SPIR-V | Vulkan (Linux, Windows, macOS through MoltenVK) |
| PTX | CUDA, on NVIDIA GPUs, through the driver API only |
| HLSL (shader model 5.0) | Direct3D 12 on Windows, including the WARP software adapter |
| OpenCL C | OpenCL |
| Metal Shading Language | Metal on macOS |
| *(interpreted)* | the always-present **CPU reference device**, which also bounds-checks every memory access |

Driver libraries are loaded at run time (`dlopen` / `LoadLibrary`), so one executable runs with whichever drivers the machine has, or with none: the CPU device runs the same kernels.

On top of the kernel language sits a library that you can use without writing a single kernel: GEMM, sorting, scans, FFT, random numbers, neural-network layers, a NumPy-style tensor API, and a compute-shader 3D renderer.

<div align="center">
<img src="docs/assets/pipeline.svg" alt="KGIR is compiled to SPIR-V, PTX, HLSL, OpenCL C, MSL or interpreted on the CPU" width="85%"/>
</div>

<img src="docs/assets/divider.svg" width="100%" alt=""/>

## <img src="docs/assets/icons/sparkle.svg" width="32" height="32" alt=""/>&nbsp; Features

<table>
<tr>
<td width="64" valign="top"><img src="docs/assets/icons/kernel.svg" width="56" alt=""/></td>
<td><b>One kernel language (KGIR)</b><br/>32-bit <code>i32</code> / <code>u32</code> / <code>f32</code> / <code>bool</code> values, storage buffers, shared memory, atomics, barriers and structured control flow. About 120 builder calls. See <a href="docs/KGIR.md">KGIR.md</a>.</td>
<td width="64" valign="top"><img src="docs/assets/icons/backends.svg" width="56" alt=""/></td>
<td><b>Six backends</b><br/>CPU, Vulkan, OpenCL, Metal, CUDA and Direct3D 12. <code>kg_open_best()</code> picks the best device; environment variables override it.</td>
</tr>
<tr>
<td valign="top"><img src="docs/assets/icons/cpu.svg" width="56" alt=""/></td>
<td><b>A CPU validator, not just a fallback</b><br/>Device 0 interprets KGIR, counts out-of-range loads and stores, and rounds to f32 after every operation. Run a new kernel there first.</td>
<td valign="top"><img src="docs/assets/icons/algo.svg" width="56" alt=""/></td>
<td><b>Parallel algorithms</b><br/>Reductions, inclusive and exclusive scans, stream compaction, bitonic sort (keys, key/value, argsort), counter-based RNG, FFT.</td>
</tr>
<tr>
<td valign="top"><img src="docs/assets/icons/tensor.svg" width="56" alt=""/></td>
<td><b>Tensors and linear algebra</b><br/>A batched, register-tiled GEMM with transposes, strides, bias and fused activation, plus a <code>kt_*</code> tensor API with NumPy-style broadcasting.</td>
<td valign="top"><img src="docs/assets/icons/nn.svg" width="56" alt=""/></td>
<td><b>Neural-network blocks</b><br/>Layer norm, RMS norm, softmax variants, scaled dot-product attention with a causal mask, conv2d, pooling, embeddings. A transformer block is about 25 lines.</td>
</tr>
<tr>
<td valign="top"><img src="docs/assets/icons/gfx.svg" width="56" alt=""/></td>
<td><b>Compute-shader 3D renderer</b><br/>Rasteriser, deferred Blinn-Phong shading, lights, shadows, textures, supersampling. The picture is identical on every backend.</td>
<td valign="top"><img src="docs/assets/icons/cli.svg" width="56" alt=""/></td>
<td><b>A real command line tool</b><br/><code>info</code>, <code>doctor</code>, <code>selftest</code>, <code>fuzz</code>, <code>compare</code>, <code>bench</code>, <code>profile</code>, <code>dump</code>, <code>render</code>. JSON and CSV output, scriptable exit codes.</td>
</tr>
<tr>
<td valign="top"><img src="docs/assets/icons/shield.svg" width="56" alt=""/></td>
<td><b>Errors never abort</b><br/>Functions return <code>-1</code> or <code>null</code> and <code>kg_error()</code> holds the message. Launch arguments are type-checked.</td>
<td valign="top"><img src="docs/assets/icons/tests.svg" width="56" alt=""/></td>
<td><b>Tested on every device</b><br/>10 test suites run on the CPU interpreter, Vulkan, OpenCL, CUDA and Direct3D 12 when present. Generated SPIR-V, PTX and HLSL are validated with external tools.</td>
</tr>
</table>

<img src="docs/assets/divider.svg" width="100%" alt=""/>

## <img src="docs/assets/icons/rocket.svg" width="32" height="32" alt=""/>&nbsp; Quick start

### Install

KGPU is a KingCobra package. You need the `kcs` compiler.

```sh
kcs install .            # from this directory: makes `import "kgpu.kc";` work anywhere
```

Or,

```sh
kcs install github.com/DivyanshuSinha136/KGPU@2.3.0
```

Or import it by path from a program in this tree: `import "../kgpu.kc";`.

### Hello, GPU

Write a kernel once, run it on whatever device is there (`examples/01_hello.kc`):

```kingcobra
import "kgpu.kc";

fn main() -> int {
    // 1. describe the kernel:  out[i] = a[i] * a[i] + k
    let p = kb_new("square_plus");
    let a   = kb_buf(p, KT_F32, 1);          // read-only input
    let out = kb_buf(p, KT_F32, 0);          // output
    let k   = kb_scalar(p, KT_F32);
    let n   = kb_scalar(p, KT_U32);
    let i   = kb_gid_linear(p);
    kb_return_if(p, kb_ge(p, i, n));         // launches are whole work-groups: guard the tail
    let x = kb_load(p, a, i);
    kb_store(p, out, i, kb_fma(p, x, x, k));

    // 2. open the best device, make buffers
    let ctx = kg_open_best();
    if (ctx == null) { println("no device:", kg_error()); return 1; }
    let count = 10;
    let host = alloc(count * 4) as *f32;
    for (j in 0..count) { host[j] = j; }
    let in_buf  = kg_buffer_from(ctx, host as *u8, count);
    let out_buf = kg_buffer(ctx, count * 4);

    // 3. compile (cached), pass arguments in kernel order, launch, read back
    let kern = kg_kernel(ctx, p);
    let args = kg_args();
    kg_arg_buf(args, in_buf); kg_arg_buf(args, out_buf);
    kg_arg_f32(args, 0.5);    kg_arg_u32(args, count);
    kg_launch_1d(ctx, kern, args, count);
    kg_read(out_buf, 0, host as *u8, count * 4);      // waits for the GPU
    for (j in 0..count) { println(f"  {j}^2 + 0.5 = {host[j]}"); }
    kg_close(ctx);
    return 0;
}
```

### Or skip the kernels: the tensor API

```kingcobra
import "kgpu.kc";

fn main() -> int {
    let ctx = kg_open_best();
    var s: int[4] = [2, 64, 128, 1];
    let a = kt_random(ctx, 3, &s[0], 1, 0.0, 1.0);
    let b = kt_random(ctx, 3, &s[0], 2, 0.0, 1.0);
    let q = kt_attention(a, b, b, 1);                 // causal attention on the GPU
    println(kg_describe(ctx), q->shape[1]);
    return 0;
}
```

### Pick a device

```sh
KGPU_BACKEND=vulkan kcs run examples/05_transformer_block.kc    # cpu | vulkan | opencl | metal | cuda | d3d12
KGPU_DEVICE=2       kcs run examples/05_transformer_block.kc    # by index, see `kgpu info`
KGPU_NO_ACCEL=1     kcs run examples/05_transformer_block.kc    # CPU interpreter only
KGPU_VERBOSE=1      kcs run examples/01_hello.kc                # print errors and failing kernel source
```

<img src="docs/assets/divider.svg" width="100%" alt=""/>

## <img src="docs/assets/icons/backends.svg" width="32" height="32" alt=""/>&nbsp; Backends

| Backend | Generates | Platforms | Notes |
|---|---|---|---|
| **CPU** | *(interprets KGIR)* | everywhere | Device 0, always present. Bounds-checked, single-threaded, slow by design. |
| **Vulkan** | SPIR-V 1.0 | Linux, Windows, macOS (MoltenVK) | Works on Vulkan 1.0 drivers. Scalars are push constants. |
| **CUDA** | PTX (ISA 6.0, `sm_50`; `sm_30` for Kepler) | Linux, Windows | Driver API only (`libcuda.so.1` / `nvcuda.dll`); the CUDA toolkit is **not** needed. Preferred by `kg_open_best()` on NVIDIA machines. |
| **Direct3D 12** | HLSL SM 5.0 | Windows 10+ | Uses `d3d12.dll`, `dxgi.dll`, `d3dcompiler_47.dll`, which ship with Windows. Lists the software **WARP** adapter too. |
| **OpenCL** | OpenCL C | Linux, Windows, macOS | Build log becomes `kg_error()`. |
| **Metal** | MSL | macOS | Through the Objective-C runtime. Untested on hardware. |

`kg_open_best()` prefers discrete over integrated over virtual over software devices, and CUDA over Metal over Vulkan over OpenCL. The CUDA and Direct3D 12 emulators (`KGPU_CUDA_EMU=1`, `KGPU_D3D12_EMU=1`) add test devices and never win the default choice.

> **Verification status.** The CUDA and Direct3D 12 backends were verified against emulated driver layers and external validators (`ptxas`, glslang), and the CPU, Vulkan and OpenCL backends against real devices. Execution on physical NVIDIA hardware, on the real Windows Direct3D 12 runtime, and on Metal hardware has not been confirmed by the author. Run `kgpu doctor` and `kgpu selftest -b <backend>` on such a machine and report what they print.

<img src="docs/assets/divider.svg" width="100%" alt=""/>

## <img src="docs/assets/icons/cli.svg" width="32" height="32" alt=""/>&nbsp; The `kgpu` command line tool

```sh
kcs tools/kgpu.kc -O1 -o kgpu        # Windows: kgpu.exe
kgpu help
```

| Command | What it does |
|---|---|
| `kgpu info [-v] [--json]` | Devices with backend, kind, score, limits, memory, compute units. `-v` also times open, first build, launch round trip. |
| `kgpu doctor` | Checks that driver libraries load, opens every device, smoke-tests it, explains what to install. |
| `kgpu env` | The `KGPU_*` variables and the effective default device. |
| `kgpu selftest [--quick] [--only a,b]` | 13 correctness checks per device against host results. Exit code 1 on failure. |
| `kgpu fuzz [-n N] [--secs S] [--seed S]` | Random GEMM, sort, scan, compaction and reduction cases with replayable seeds. |
| `kgpu compare` | The same inputs on each device and the CPU reference; max relative difference per operation. |
| `kgpu bench [--suite mem,launch,gemm,sort,scan,fft,nn]` | GB/s, GFLOP/s, Mkeys/s and launch latency. `--csv` / `--json`. |
| `kgpu profile` | Per-kernel time table of a typical workload. |
| `kgpu dump <kernel> <ir\|opencl\|msl\|ptx\|hlsl\|spirv\|info>` | Show or write the generated code of any of 31 built-in kernels. |
| `kgpu render [--scene S] [--obj f.obj] [-o out.png]` | Render a 3D scene to PNG / PPM / BMP. |
| `kgpu completion bash\|zsh\|powershell` | Shell completion script. |

Global options: `-d/--device` (index or part of a name), `-b/--backend`, `--json`, `--csv`, `-q`, `-v`, `--color` (`NO_COLOR` wins). Exit codes: `0` success, `1` a check or run failed, `2` usage error.

### Measured example

Output of `kgpu bench` on an Acer TravelMate P243-M (Core i3-3110M, HD Graphics 4000, 4 GB RAM, Windows 10), KGPU 2.3.0. The integrated GPU reaches **31 GFLOP/s** on a 1024³ f32 matrix multiply, and the library's own benchmark picks the right kernel per device: the tiled GEMM on the GPU, the simple kernel on Intel's CPU OpenCL runtime (where the tiled one is 24x slower).

<div align="center">
<img src="docs/assets/bench.svg" alt="Measured f32 matrix multiply throughput per device" width="75%"/>
</div>

| Device | copy (16M floats) | sum | sort 1M f32 | scan 4M | FFT 1M | launch + sync |
|---|---|---|---|---|---|---|
| Intel HD Graphics 4000 (OpenCL) | 7.2 GB/s | 7.1 GB/s | 10.4 Mkeys/s | 1.48 GB/s | 0.89 GFLOP/s | 234 µs |
| Core i3-3110M (OpenCL on CPU) | 7.0 GB/s | 1.1 GB/s | 1.35 Mkeys/s | 0.23 GB/s | 0.25 GFLOP/s | 61 µs |
| WARP (Direct3D 12, software) | 0.49 GB/s | 0.13 GB/s | 0.38 Mkeys/s | 0.04 GB/s | 0.09 GFLOP/s | 921 µs |

<sub>Single run, no repetition statistics. No Vulkan device was listed on this machine; `kgpu doctor` explains why a backend is missing.</sub>

<img src="docs/assets/divider.svg" width="100%" alt=""/>

## <img src="docs/assets/icons/gear.svg" width="32" height="32" alt=""/>&nbsp; How it works

```mermaid
flowchart LR
    A["kb_* builder calls<br/>(KingCobra)"] --> B["KgProg<br/>KGIR instructions"]
    B --> C{"kb_finish<br/>validate + hash"}
    C --> D["kernel cache<br/>per context"]
    D --> E1["SPIR-V"] --> V["Vulkan"]
    D --> E2["PTX"] --> U["CUDA driver JIT"]
    D --> E3["HLSL"] --> X["d3dcompiler_47"]
    D --> E4["OpenCL C"] --> O["clBuildProgram"]
    D --> E5["MSL"] --> M["Metal"]
    D --> E6["interpreter"] --> P["CPU device"]
```

* A **device** is one GPU (or the CPU) seen through one backend. Device 0 is always the CPU interpreter.
* A **context** (`*KgCtx`) is an open device. Buffers, kernels and a pool of temporary buffers belong to it.
* A **buffer** (`*KgBuf`) is device memory of 32-bit elements.
* A **kernel** (`*KgKernel`) is a KGIR program compiled for one context. Identical programs hit a content-keyed cache.
* **Launches are asynchronous** on GPU devices but ordered: dependent launches see each other's writes. `kg_sync` and every `kg_read` / `kg_write` wait.

Read the [KGIR specification](docs/KGIR.md) for the language and the [API reference](docs/API.md) for every function.

<img src="docs/assets/divider.svg" width="100%" alt=""/>

## <img src="docs/assets/icons/gfx.svg" width="32" height="32" alt=""/>&nbsp; Graphics engine

`src/gfx.kc` is a 3D renderer written in KGIR, so it runs on every backend and produces the same picture on all of them: vertex transform, rasterisation into a depth buffer and a visibility buffer, deferred Blinn-Phong shading with point and directional lights, hard shadows, checker and image textures, supersampling and tone mapping.

```sh
kgpu render --scene showcase -W 640 -H 360 --ssaa 2 --shadows -o scene.png
kgpu render --obj model.obj --frames 60 -o spin.png          # orbiting camera: spin_0000.png, ...
```

Limits: triangles with a vertex behind the camera are dropped rather than clipped; no mip-mapping, normal maps, transparency or skinning; no real-time window, output is image files.

<img src="docs/assets/divider.svg" width="100%" alt=""/>

## <img src="docs/assets/icons/folder.svg" width="32" height="32" alt=""/>&nbsp; Repository layout

```text
kgpu/
├── kgpu.kc              entry point: import "kgpu.kc";
├── kcs.toml             package manifest
├── src/
│   ├── ir.kc            KGIR and its builder (kb_*)
│   ├── types.kc         devices, contexts, buffers, kernels, KgBackend interface
│   ├── core.kc          open / buffers / kernels / launches / pool / profiling
│   ├── cpu.kc           CPU interpreter backend
│   ├── vk.kc  emit_spirv.kc        Vulkan + SPIR-V
│   ├── cuda.kc emit_ptx.kc ptx_emu.kc   CUDA + PTX + PTX emulator
│   ├── d3d12.kc d3d12_abi.kc emit_hlsl.kc   Direct3D 12 + HLSL
│   ├── cl.kc mtl.kc emit_c.kc      OpenCL, Metal, OpenCL C / MSL emitter
│   ├── ops.kc linalg.kc algo.kc nn.kc tensor.kc   the library
│   ├── gfx.kc           3D renderer
│   └── util.kc sys.kc kbx.kc      helpers, OS layer, kernel-writing helpers
├── tools/               kgpu CLI, GEMM ABI generator
├── examples/            01_hello ... 07_render_scene
├── tests/               10 suites + validator scripts
└── docs/                API.md, KGIR.md, KGPU.md, assets/
```

### Examples

| File | Shows |
|---|---|
| `examples/01_hello.kc` | the whole workflow: kernel, buffers, launch, read back |
| `examples/02_mandelbrot.kc` | a 2D kernel with a loop, writing a PGM image |
| `examples/03_neural_layer.kc` | dense layer + ReLU + softmax with the ready-made ops |
| `examples/04_nbody.kc` | shared-memory tiling with barriers |
| `examples/05_transformer_block.kc` | a causal transformer block with the tensor API |
| `examples/06_spectrum.kc` | FFT, magnitude, argmax |
| `examples/07_render_scene.kc` | building a 3D scene by hand |

### Testing

```sh
kcs test                                  # every suite on every device found
KGPU_CUDA_EMU=1 kcs test                  # also on the emulated CUDA device
KGPU_D3D12_EMU=1 kgpu selftest -b d3d12   # emulated Direct3D 12
sh tests/validate_spirv.sh                # spirv-val on every built-in kernel
sh tests/validate_ptx.sh                  # ptxas on every kernel
sh tests/validate_hlsl.sh                 # glslang HLSL front end
```

<img src="docs/assets/divider.svg" width="100%" alt=""/>

## <img src="docs/assets/icons/warning.svg" width="32" height="32" alt=""/>&nbsp; Limits worth knowing

8 buffers and 16 scalars per kernel · 32 KiB of shared memory · 1024 invocations per work-group · work-group sizes are compile-time constants · element types are 32-bit only (no f64, no 8/16-bit) · no subgroup operations · no multi-GPU scheduling. Library operations allocate small temporary buffers from a per-context pool.

## <img src="docs/assets/icons/book.svg" width="32" height="32" alt=""/>&nbsp; Documentation

| Document | Contents |
|---|---|
| [`docs/API.md`](docs/API.md) | Every public function, struct and constant |
| [`docs/KGIR.md`](docs/KGIR.md) | The kernel language: model, instruction set, rules, code generation, adding a backend |
| [`docs/KGPU.md`](docs/KGPU.md) | Original design notes and per-release chapters |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history |

## <img src="docs/assets/icons/team.svg" width="32" height="32" alt=""/>&nbsp; Contributing

Bug reports with the output of `kgpu doctor` and `kgpu selftest` are the most useful thing you can send. For a new kernel, run it on the CPU device first (it counts out-of-range accesses), add a check to the matching `tests/test_*.kc`, and run `kcs test`.

## <img src="docs/assets/icons/license.svg" width="32" height="32" alt=""/>&nbsp; License

MIT License. Copyright (c) Divyanshu Sinha.

<br/>

<img src="docs/assets/footer.svg" width="100%" alt="KGPU - made with KingCobra - MIT License"/>
