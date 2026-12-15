<div align="center">

<img src="assets/icons/algo.svg" width="64" alt=""/>

# KGPU API reference

<sub>KGPU 2.3.0 &nbsp;·&nbsp; <code>import "kgpu.kc";</code> &nbsp;·&nbsp; <a href="../README.md">README</a> &nbsp;·&nbsp; <a href="KGIR.md">KGIR specification</a></sub>

</div>

<img src="assets/divider.svg" width="100%" alt=""/>

## Contents

| | |
|---|---|
| **Foundations** | [1 Conventions](#1-conventions) · [2 Devices](#2-devices) · [3 Contexts](#3-contexts) · [4 Buffers](#4-buffers) · [5 Kernels and launches](#5-kernels-and-launches) · [6 Temporary buffers](#6-temporary-buffers) · [7 Timing and profiling](#7-timing-and-profiling) · [8 Errors](#8-errors-and-diagnostics) |
| **Library** | [9 Element-wise and basic ops](#9-element-wise-and-basic-operations) · [10 Linear algebra](#10-linear-algebra) · [11 Algorithms](#11-algorithms) · [12 Neural-network blocks](#12-neural-network-blocks) · [13 Tensors](#13-tensors) |
| **Graphics** | [14 Graphics engine](#14-graphics-engine) |
| **Internals** | [15 KGIR builder summary](#15-kgir-builder-summary) · [16 Code generators](#16-code-generators) · [17 Helpers and OS layer](#17-helpers-and-os-layer) · [18 Test aids](#18-test-aids) |
| **Reference** | [19 Environment variables](#19-environment-variables) · [20 Constants](#20-constants) · [21 Limits](#21-limits) |

---

## 1. Conventions

* **Naming.** `kg_*` runtime and library, `kb_*` KGIR builder, `kx_*` kernel-writing helpers, `kt_*` tensors, `gfx_*` / `gm_*` / `gv_*` graphics, `*_prog_*` internal kernel builders.
* **Elements are 32 bits.** Buffers hold `f32`, `u32` or `i32` values, addressed by *element* index in kernels and by *byte* offset/size in `kg_read` / `kg_write` / `kg_copy`. Operation functions take **element counts** (`n`).
* **Return values.** Functions that do work return `0` on success and `-1` on failure. Functions that create something return the object or `null`. Value-returning functions (`kg_sum_f32`, `kg_compact`, `kg_argmax_f32`, ...) document their failure value.
* **Errors never abort.** The message of the last failure is `kg_error()`.
* **Asynchrony.** On GPU devices launches are queued and return immediately. Launches on one context are **ordered**. `kg_sync`, `kg_read`, `kg_write`, `kg_copy` and `kg_close` wait as needed.
* **Types in this document.** `int` is a 64-bit integer, `float` is a double that is rounded to `f32` when stored in a buffer, `*T` is a pointer. `KgBuf` etc. are the structs of `src/types.kc`.
* **Ownership.** You free what you create: `kg_buffer_free`, `kt_free`, `kg_close`, `gfx_scene_free`, `free()` for host blocks returned by `kg_to_host`, `kt_to_host`, `gfx_render_rgba`, `kg_read_file` and the `gm_*` matrices.

---

## 2. Devices

A **device** is one GPU (or the CPU) seen through one backend. The same physical GPU can appear twice (for example under Vulkan and OpenCL). Device 0 is always the CPU interpreter.

```kingcobra
struct KgDevice {
    backend: int, kind: int, local_index: int,
    name: u8[128], vendor: int,
    max_invocations: int, max_size: int[3], max_groups: int[3], shared_bytes: int,
    mem_bytes: int, units: int, score: int, subgroup: int,
    h0: int, h1: int, h2: int, id: int
}
```

| Function | Description |
|---|---|
| `kg_init() -> int` | Enumerate all devices once; returns the count. Called automatically by every function below. |
| `kg_device_count() -> int` | Number of devices. |
| `kg_device(i) -> *KgDevice` | Device `i`, or `null` if out of range. |
| `kg_device_name(i) -> *u8` | Name of device `i`, `""` if out of range. |
| `kg_best_device(backend) -> int` | Index of the highest-scoring device, optionally restricted to one backend (`0` = any). `-1` if none. |
| `kg_backend_name(id) -> *u8` | `"cpu"`, `"vulkan"`, `"opencl"`, `"metal"`, `"cuda"`, `"d3d12"`. |
| `kg_kind_name(kind) -> *u8` | `"cpu"`, `"integrated gpu"`, `"discrete gpu"`, `"virtual gpu"`, `"other"`. |
| `kg_score(d) -> int` | The ranking used by `kg_open_best`: discrete 100, integrated 70, virtual 40, other 30, plus a backend bonus (CUDA +6, Metal +5, Vulkan +4, OpenCL +3). The CPU scores 1; emulated CUDA / Direct3D 12 devices score 2. |

Key `KgDevice` fields: `backend` (`KG_BE_*`), `kind` (`KG_DEV_*`), `max_invocations` (per work-group), `max_size[3]` (per dimension), `max_groups[3]` (work-groups per dimension), `shared_bytes`, `mem_bytes`, `units` (compute units), `subgroup` (size, 0 if unknown), `score`.

---

## 3. Contexts

A **context** (`*KgCtx`) is an open device. Buffers, compiled kernels, the temporary-buffer pool and the counters belong to it.

| Function | Description |
|---|---|
| `kg_open(index) -> *KgCtx` | Open device `index`. `null` on failure. |
| `kg_open_best() -> *KgCtx` | The best device, honouring `KGPU_DEVICE` (index) then `KGPU_BACKEND` (`cpu` / `vulkan` / `opencl` / `metal` / `cuda` / `d3d12`). `KGPU_NO_ACCEL=1` leaves only the CPU. |
| `kg_open_backend(backend) -> *KgCtx` | Best device of one `KG_BE_*` backend. `null` and an error if that backend has no device. |
| `kg_open_cpu() -> *KgCtx` | The CPU interpreter. |
| `kg_close(ctx)` | Wait for the device, free pooled buffers, compiled kernels and the context. Free your own buffers first (`kg_close` does not). |
| `kg_sync(ctx) -> int` | Wait until all queued work has finished. |
| `kg_describe(ctx) -> *u8` | One line, e.g. `opencl: Intel(R) HD Graphics 4000 (integrated gpu, max group 512, shared 64 KiB)`. |

`KgCtx` fields you may read: `dev`, `launches`, `syncs`, `n_bufs`, `n_kernels`, `bytes_up`, `bytes_down`, `oob` (**CPU device only**: count of out-of-range accesses), `gemm_pick` (see [`kg_matmul_f32`](#10-linear-algebra)).

```kingcobra
let ctx = kg_open_best();
if (ctx == null) { println("no device:", kg_error()); return 1; }
println(kg_describe(ctx));
...
kg_close(ctx);
```

---

## 4. Buffers

A buffer (`*KgBuf`) is device memory holding 32-bit elements. Sizes are rounded up to a multiple of 4 bytes, with a minimum of 16.

| Function | Description |
|---|---|
| `kg_buffer(ctx, bytes) -> *KgBuf` | New **zero-filled** buffer. `null` on failure. |
| `kg_buffer_from(ctx, data, n) -> *KgBuf` | New buffer holding `n` 32-bit elements copied from host memory `data`. |
| `kg_buffer_dup(b) -> *KgBuf` | New buffer with the same contents. |
| `kg_buffer_free(b)` | Release. Safe on `null` and on an already freed buffer. |
| `kg_write(b, off, src, n) -> int` | Host → device, `n` **bytes** at byte offset `off`. Waits. |
| `kg_read(b, off, dst, n) -> int` | Device → host. Waits for queued work. |
| `kg_copy(dst, doff, src, soff, n) -> int` | Device → device copy of `n` bytes. Both buffers must belong to one context. Ordered with launches. |
| `kg_zero(b) -> int` | Zero the whole buffer. |
| `kg_zero_range(b, off, n) -> int` | Zero `n` bytes at byte offset `off`. |
| `kg_elems(b) -> int` | Capacity in 32-bit elements (`bytes / 4`). |
| `kg_to_host(b, bytes) -> *u8` | New host block with the first `bytes` bytes (plus 4 spare). `free()` it. `null` on error. |

Bounds are checked: a read, write, copy or zero outside the buffer fails with `-1` and an error message.

```kingcobra
let host = alloc(n * 4) as *f32;
let buf  = kg_buffer_from(ctx, host as *u8, n);
...
kg_read(buf, 0, host as *u8, n * 4);
kg_buffer_free(buf);
```

---

## 5. Kernels and launches

A **kernel** (`*KgKernel`) is a [KGIR](KGIR.md) program compiled for one context.

### 5.1 Compiling

```kingcobra
fn kg_kernel(ctx: *KgCtx, p: *KgProg) -> *KgKernel
```

Validates `p` (`kb_finish`), checks it against the device limits (work-group size, shared memory), compiles it, and **caches it per context by program contents**. Asking again for an identical program returns the same kernel. The kernel keeps its own copy, so `kb_free(p)` afterwards is safe. Kernels are freed with the context.

### 5.2 Arguments

`KgArgs` holds up to 8 buffers and 16 scalars, counted separately, in the order the kernel declared them.

| Function | Description |
|---|---|
| `kg_args() -> *KgArgs` | New empty argument list. |
| `kg_arg_buf(a, buf) -> *KgArgs` | Append the next buffer. |
| `kg_arg_i32(a, v)` / `kg_arg_u32(a, v)` / `kg_arg_f32(a, x)` | Append the next scalar. The type must match the kernel's declaration; it is checked at launch. All return `a` for chaining. |
| `kg_args_reset(a)` | Clear for reuse. |
| `kg_args_free(a)` | Release. |

### 5.3 Launching

| Function | Description |
|---|---|
| `kg_launch(ctx, k, args, gx, gy, gz) -> int` | Run `gx * gy * gz` **whole work-groups**. A zero or negative count is a no-op returning `0`. Fails if the argument count or types are wrong, a buffer is null / freed / from another device, or a group count exceeds the device limit. |
| `kg_launch_1d(ctx, k, args, n) -> int` | Run enough work-groups to cover `n` invocations (`ceil(n / lx)`), folded into a 2D grid when the device limits groups per dimension. The kernel **must** use `kb_gid_linear` and guard `gid < n`. |
| `kg_launch_groups(ctx, k, args, groups) -> int` | As `kg_launch_1d` but you give the number of work-groups. Kernels use `kb_group_linear`. |

Launches are asynchronous on GPU devices and ordered with respect to each other and to buffer operations. The `KgArgs` object may be freed or reused right after the call.

```kingcobra
let kern = kg_kernel(ctx, p);
let args = kg_args();
kg_arg_buf(args, x); kg_arg_buf(args, y);
kg_arg_f32(args, 2.0); kg_arg_u32(args, n);
kg_launch_1d(ctx, kern, args, n);
kg_args_free(args);
kg_sync(ctx);
```

---

## 6. Temporary buffers

A per-context pool of power-of-two buffers. Library operations use it for scratch memory.

| Function | Description |
|---|---|
| `kg_tmp(ctx, bytes) -> *KgBuf` | A pooled buffer of at least `bytes` (minimum 256). **Contents are undefined.** |
| `kg_tmp_zeroed(ctx, bytes) -> *KgBuf` | As above, cleared. |
| `kg_tmp_release(b)` | Return it to the pool (or free it if the pool is full). Safe while queued work still uses it, because launches are ordered. |
| `kg_trim(ctx)` | Give every pooled buffer back to the device. |

The pool holds at most 96 buffers and 256 MiB.

---

## 7. Timing and profiling

| Function | Description |
|---|---|
| `kg_now() -> float` | Seconds on a monotonic clock (`QueryPerformanceCounter` on Windows). |
| `kg_timer(ctx) -> float` | Wait for the device, return the time. |
| `kg_timer_end(ctx, t0) -> float` | Wait for the device, return seconds since `t0`. |
| `kg_profile(ctx, on)` | With profiling on, **every launch waits** so its time is its own. `KGPU_PROFILE=1` turns it on at open. |
| `kg_profile_reset(ctx)` | Zero the per-kernel counters. |
| `kg_profile_report(ctx) -> *u8` | Table of kernels ordered by total time: launches, total, average and maximum milliseconds. |
| `kg_stats(ctx) -> *u8` | One line of counters: launches, syncs, kernels, buffers, KiB up / down, pool hits / misses. |

```kingcobra
let t = kg_timer(ctx);
kg_gemm_f32(ctx, c, a, b, 1024, 1024, 1024, 0, 0, 1.0, 0.0);
println(f"gemm took {kg_timer_end(ctx, t) * 1000.0} ms");
```

---

## 8. Errors and diagnostics

| Function | Description |
|---|---|
| `kg_error() -> *u8` | Message of the most recent failure, `""` if none. |
| `kg_clear_error()` | Forget it. |
| `kg_set_error(msg)` | Record an error (used by the library; usable by your own wrappers). |
| `kg_set_verbose(v)` | Print every error to stderr as it happens. `KGPU_VERBOSE=1` does it at start-up and also prints the source of failing kernels. |

Messages are prefixed by the layer: `kgpu:` (runtime and ops), `kgir:` (kernel construction), `gfx:` (graphics). Driver failures carry the driver's own text (OpenCL build log, Vulkan result, CUDA error, Direct3D `HRESULT` with a hint).

---

## 9. Element-wise and basic operations

`src/ops.kc`. All functions take element counts, check buffer sizes, and return `0` / `-1`. `x`, `y`, `out` are `f32` buffers unless noted.

### 9.1 Fill and element-wise

| Function | Computes |
|---|---|
| `kg_fill_f32(ctx, out, n, value)` | `out[i] = value` |
| `kg_fill_u32(ctx, out, n, value)` / `kg_fill_i32(...)` | fill with a 32-bit pattern |
| `kg_binary_f32(ctx, op, out, x, y, n)` | `out[i] = x[i] (op) y[i]`; `op` is `OP_ADD` `OP_SUB` `OP_MUL` `OP_DIV` `OP_MIN` `OP_MAX` `OP_POW` |
| `kg_add_f32(ctx, out, x, y, n)` `kg_mul_f32(...)` | shortcuts |
| `kg_unary_f32(ctx, op, out, x, n)` | `out[i] = f(x[i])`; see the `OPU_*` table below |
| `kg_scale_add_f32(ctx, out, x, s, t, n)` | `out[i] = x[i] * s + t` |
| `kg_axpy_f32(ctx, y, x, alpha, n)` | `y[i] += alpha * x[i]` |

`OPU_*` unary operations: `NEG` `ABS` `SQRT` `EXP` `LOG` `SIN` `COS` `TANH` `RELU` `SIGMOID` `FLOOR` `CEIL` `SQUARE` `RECIP` `GELU` `SILU` `SOFTPLUS` `SIGN` `RSQRT` `FRACT` `LEAKY` (slope 0.01) `EXP2` `LOG2`. GELU uses the tanh approximation.

### 9.2 Reductions

| Function | Description |
|---|---|
| `kg_reduce_f32(ctx, op, x, n, *result) -> int` | `op`: `0` sum, `1` min, `2` max. Result written through the pointer. |
| `kg_sum_f32(ctx, x, n) -> float` `kg_min_f32` `kg_max_f32` | Value-returning forms (on failure the result is `0.0`; check `kg_error()`). |
| `kg_dot_f32(ctx, x, y, n) -> float` | Dot product. |

### 9.3 Matrix basics

| Function | Description |
|---|---|
| `kg_matmul_basic_f32(ctx, c, a, b, m, n, k)` | The simple 16 × 16 shared-memory kernel: `C[m×n] = A[m×k] · B[k×n]`, row-major. Prefer [`kg_matmul_f32`](#10-linear-algebra). |
| `kg_transpose_f32(ctx, out, inp, rows, cols)` | `out[cols×rows] = inp[rows×cols]ᵀ`. |
| `kg_softmax_f32(ctx, out, inp, rows, cols)` | Row-wise softmax. |

### 9.4 Basic scan, histogram, sort

| Function | Description |
|---|---|
| `kg_scan_basic_f32(ctx, out, inp, n)` | The 1.0 inclusive scan. Prefer `kg_scan_f32`. |
| `kg_histogram_u32(ctx, hist, data, n, bins)` | Zeroes `hist[0..bins)` then counts; values `>= bins` are counted in the last bin. Uses atomics. |
| `kg_sort_basic_f32(ctx, data, n)` | The 1.0 bitonic sort. Prefer `kg_sort_f32`. |

---

## 10. Linear algebra

`src/linalg.kc`. One register-tiled GEMM kernel (64 × 64 tile per work-group, 4 × 4 results per invocation, 64 × 16 operand tiles through shared memory) with a fused epilogue:

```text
C[b] = act( alpha * op(A[b]) * op(B[b]) + beta * C[b] + bias )         for every matrix b of a batch
```

### 10.1 `KgGemm` and `kg_gemm`

```kingcobra
struct KgGemm {
    m: int, n: int, k: int,
    a: *KgBuf, b: *KgBuf, c: *KgBuf, bias: *KgBuf,     // bias: n values added to every row, or null
    ta: int, tb: int,                                   // A is stored k x m / B is stored n x k
    alpha: float, beta: float, act: int,
    batch: int, a_bs: int, b_bs: int, c_bs: int,        // distance between batch matrices (0: share one matrix)
    lda: int, ldb: int, ldc: int,                       // row strides in elements; 0 = tight
    a_off: int, b_off: int, c_off: int                  // element offset of the first matrix
}
```

```kingcobra
var g: KgGemm;
kg_gemm_init(&g);                    // zero everything; alpha = 1, batch = 1
g.m = 128; g.n = 256; g.k = 64;
g.a = a; g.b = b; g.c = c; g.bias = bias;
g.act = ACT_GELU;
kg_gemm(ctx, &g);
```

| Function | Description |
|---|---|
| `kg_gemm_init(g)` | Set defaults. Call before filling a `KgGemm`. |
| `kg_gemm(ctx, g) -> int` | Run. Buffer sizes are checked from the strides. With `k = 0`, `C = act(beta * C + bias)`. |

Activations (`ACT_*`): `NONE` `RELU` `GELU` `SILU` `TANH` `SIGMOID` `LEAKY` (slope 0.01) `SOFTPLUS`.

### 10.2 Shortcuts

| Function | Description |
|---|---|
| `kg_gemm_f32(ctx, c, a, b, m, n, k, ta, tb, alpha, beta)` | `C[m×n] = alpha·op(A)·op(B) + beta·C`, row-major; `ta` / `tb` mean the operand is stored transposed. |
| `kg_gemm_batched_f32(ctx, c, a, b, batch, m, n, k, ta, tb, a_stride, b_stride, alpha)` | `batch` independent products; a stride of `0` reuses one matrix. |
| `kg_dense_f32(ctx, y, x, w, bias, rows, in_n, out_n, act)` | `y = act(x·W + bias)`; `x [rows×in]`, `W [in×out]`, `bias [out]` or `null`. |
| `kg_gemv_f32(ctx, y, a, x, m, n, ta, alpha, beta)` | `y = alpha·A·x + beta·y`; `A` is `m×n` (or `n×m` when `ta`). |
| `kg_matmul_f32(ctx, c, a, b, m, n, k)` | `C = A·B`, row-major. Two kernels exist, tiled and simple; **the first large product on a context times both and the context keeps the faster** (`ctx->gemm_pick`: 1 tiled, 2 basic; set it yourself to skip the measurement; `KGPU_GEMM=tiled\|basic` overrides). |

---

## 11. Algorithms

`src/algo.kc`. All work for any length unless noted.

### 11.1 Reductions and arg-search

| Function | Description |
|---|---|
| `kg_sum_u32` `kg_min_u32` `kg_max_u32` `kg_sum_i32` `kg_min_i32` `kg_max_i32` `(ctx, x, n) -> int` | Integer reductions. Sums wrap modulo 2³². |
| `kg_argmax_f32(ctx, x, n) -> int` `kg_argmin_f32` | Index of the **first** maximum / minimum. `-1` on error or when every value is NaN. |

### 11.2 Scans and compaction

| Function | Description |
|---|---|
| `kg_scan_f32` `kg_scan_u32` `kg_scan_i32` `(ctx, out, inp, n)` | **Inclusive** prefix sum. `out` may equal `inp`. |
| `kg_scan_ex_f32` `kg_scan_ex_u32` `kg_scan_ex_i32` `(ctx, out, inp, n)` | **Exclusive** prefix sum (`out[0] = 0`). |
| `kg_compact(ctx, out, inp, mask, n) -> int` | Copy the elements of `inp` whose `mask` value is non-zero into `out`, in order; any 32-bit element type. Returns the number kept, `-1` on error. |

### 11.3 Sorting

Shared-memory bitonic blocks of 512 plus global merges. **Not stable.** Floats are ordered `-NaN < -inf < ... < +inf < +NaN`.

| Function | Description |
|---|---|
| `kg_sort_f32` `kg_sort_u32` `kg_sort_i32` `(ctx, data, n)` | Sort ascending in place. |
| `kg_sort_pairs_f32` `kg_sort_pairs_u32` `kg_sort_pairs_i32` `(ctx, keys, vals, n)` | Sort `keys` and apply the same permutation to the 32-bit `vals`. |
| `kg_argsort_f32` `kg_argsort_u32` `(ctx, idx, keys, n)` | `idx[i]` = position in `keys` of the i-th smallest; `keys` is unchanged. |

### 11.4 Random numbers

Counter-based (a triple32 integer hash of `(seed, i)`), so element `i` depends only on the seed and `i`; `u32` and uniform output is **bit-identical on every device**.

| Function | Description |
|---|---|
| `kg_rand_u32(ctx, out, n, seed)` | Random 32-bit patterns into a `u32` buffer. |
| `kg_rand_uniform_f32(ctx, out, n, seed, lo, hi)` | Uniform in `[lo, hi)`. |
| `kg_rand_normal_f32(ctx, out, n, seed, mean, std)` | Normal distribution. |
| `kg_dropout_f32(ctx, out, x, n, prob, seed)` | Inverted dropout: keep with probability `1 - prob` and scale by `1 / (1 - prob)`, else 0. |

### 11.5 FFT

```kingcobra
fn kg_fft_f32(ctx, out, inp, n, batch, inverse) -> int
```

`batch` complex sequences of length `n` (**a power of two**), stored interleaved (`re, im, re, im, ...`, so `2 * n * batch` floats). `out` and `inp` must be **different** buffers. `inverse != 0` computes the inverse transform scaled by `1/n`, so `inverse(forward(x)) == x`.

```kingcobra
kg_fft_f32(ctx, y, x, 4096, 1, 0);     // see examples/06_spectrum.kc
```

---

## 12. Neural-network blocks

`src/nn.kc`. All `f32`, row-major.

| Function | Description |
|---|---|
| `kg_reduce_axis_f32(ctx, out, inp, outer, r, inner, op)` | Reduce the middle axis of `[outer, r, inner]`: `out[o, i] = op over k of in[o, k, i]`. `op`: `RED_SUM` `RED_MIN` `RED_MAX` `RED_MEAN`. |
| `kg_argmax_axis_f32(ctx, out, inp, outer, r, inner, is_min)` | `out` is a `u32` buffer with the index of the first maximum (`is_min != 0`: minimum). |
| `kg_layernorm_f32(ctx, out, inp, gamma, beta, rows, cols, eps)` | `(x - mean) / sqrt(var + eps) * gamma + beta` per row. `gamma` and `beta` may be `null`. |
| `kg_rmsnorm_f32(ctx, out, inp, gamma, rows, cols, eps)` | `x / sqrt(mean(x²) + eps) * gamma`. |
| `kg_softmax_ex_f32(ctx, out, inp, rows, cols, scale, causal, seq, logp)` | `softmax(x * scale)` per row. `causal != 0`: row `r` (counted modulo `seq`) sees only columns `0..r % seq`. `logp != 0`: log-softmax. |
| `kg_log_softmax_f32(ctx, out, inp, rows, cols)` | Log-softmax shortcut. |
| `kg_attention_f32(ctx, out, q, k, v, batch, sq, sk, d, scale, causal)` | `out = softmax(q kᵀ · scale [+ causal mask]) v` for `batch` (batch × heads) problems. `q [batch,sq,d]`, `k` and `v [batch,sk,d]`, `out [batch,sq,d]`. A causal mask needs `sq == sk`. Built from two batched GEMMs and a softmax. |
| `kg_conv_out_size(inp, k, stride, pad) -> int` | `(inp + 2·pad - k) / stride + 1`. |
| `kg_conv2d_f32(ctx, out, inp, w, bias, n, c, h, wd, f, kh, kw, stride, pad, act)` | NCHW direct convolution: `inp [n,c,h,wd]`, `w [f,c,kh,kw]`, `bias [f]` or `null`, fused `ACT_*`. |
| `kg_pool2d_f32(ctx, out, inp, planes, h, wd, k, stride, pad, avg)` | `k × k` pooling over `[planes, h, wd]` (`planes = n * channels`); `avg != 0` average (padding counts as zeros), else maximum. |
| `kg_gather_rows_f32(ctx, out, table, idx, n, d, vocab)` | `out[i, :] = table[idx[i], :]` (embedding lookup); `idx` is a `u32` buffer; an index outside the table gives zeros. |
| `kg_bcast_f32(ctx, op, out, a, b, shape, sa, sb)` | `out[i0..i3] = a[...] (op) b[...]` over `shape[4]` with element strides `sa[4]` and `sb[4]` (stride `0` broadcasts); `out` is contiguous. `op`: `OP_*`. |
| `kg_copy_nd_f32(ctx, dst, src, shape, dst_strides, src_strides, dst_off, src_off)` | Strided copy over `shape[4]`: a permutation, slice, concatenation or broadcast copy. |

---

## 13. Tensors

`src/tensor.kc`: contiguous tensors of up to **4 dimensions**, dtype `f32` or `u32` (indices), NumPy-style broadcasting. **Every function returns a new tensor** (`null` on error, see `kg_error()`); release with `kt_free`.

```kingcobra
struct KgTensor { ctx: *KgCtx, buf: *KgBuf, nd: int, shape: int[4], dtype: int, owns: int }
```

Dtypes: `KT_DT_F32`, `KT_DT_U32`.

### 13.1 Creation and access

| Function | Description |
|---|---|
| `kt_new(ctx, nd, shape)` `kt_new_u32(ctx, nd, shape)` | Zero-filled tensor. `shape` is a pointer to `nd` ints. |
| `kt_new1(ctx, a)` `kt_new2(ctx, a, b)` `kt_new3(...)` `kt_new4(...)` | Shape shortcuts (`f32`). |
| `kt_from_host(ctx, host, nd, shape, dtype)` | Tensor holding a copy of host data. |
| `kt_to_host(t) -> *u8` | New host array (`free()` it). |
| `kt_random(ctx, nd, shape, seed, mean, std)` | Normally distributed values. |
| `kt_fill(t, v) -> int` | Fill with a constant. |
| `kt_clone(t)` | Deep copy. |
| `kt_reshape(t, nd, shape)` | A **view** of the same memory (does not own it); same element count. |
| `kt_numel(t) -> int` | Number of elements. |
| `kt_dim(t, axis) -> int` | Size of an axis; negative axes count from the end. |
| `kt_free(t)` | Release (views free only the header). |

### 13.2 Operations

| Function | Description |
|---|---|
| `kt_add` `kt_sub` `kt_mul` `kt_div` `kt_maximum` `kt_minimum` `(a, b)` | Element-wise with broadcasting (shapes aligned on the right; a dimension of 1 stretches). |
| `kt_unary(op, a)` | Any `OPU_*` operation. |
| `kt_relu` `kt_gelu` `kt_silu` `kt_sigmoid` `kt_tanh` `kt_exp` `(a)` | Shortcuts. |
| `kt_scale(a, s, t)` | `a * s + t`. |
| `kt_matmul(a, b)` | `a [..., M, K]` times `b [K, N]` (shared by every batch) or `b [..., K, N]` with matching leading dimensions. |
| `kt_dense(x, w, bias, act)` | `act(x·w + bias)`; `x [..., in]`, `w [in, out]`, `bias [out]` or `null`. |
| `kt_transpose(a, ax0, ax1)` | Swap two axes; a contiguous copy. |
| `kt_concat(a, b, axis)` | Concatenate along an axis. |
| `kt_reduce(a, axis, op)` | `op`: `RED_*`. Shortcuts: `kt_sum` `kt_mean` `kt_max` `kt_min` `(a, axis)`. |
| `kt_argmax(a, axis)` | `u32` tensor of first-maximum indices. |
| `kt_softmax(a)` | Softmax over the last axis. |
| `kt_layernorm(a, gamma, beta, eps)` | Over the last axis; `gamma` / `beta` may be `null`. |
| `kt_attention(q, k, v, causal)` | `q, k, v [..., S, D]`; returns `softmax(q kᵀ / sqrt(D)) v`; leading dimensions are batch / heads. |
| `kt_conv2d(x, w, bias, stride, pad, act)` | NCHW: `x [N,C,H,W]`, `w [F,C,KH,KW]`. |
| `kt_pool2d(x, k, stride, pad, avg)` `kt_maxpool2d(x, k, stride)` `kt_avgpool2d(x, k, stride)` | Pooling on `[N,C,H,W]`. |
| `kt_embedding(table, idx)` | Rows of a `[V, D]` table picked by a `u32` index tensor of up to 3 dimensions; the result has `idx`'s shape plus `D`. |

```kingcobra
// examples/05_transformer_block.kc, abridged
let n1  = kt_layernorm(x, null, null, 1e-5);
let q   = kt_dense(n1, wq, null, ACT_NONE);
...
let att = kt_attention(q4, k4, v4, 1);                // causal
let out = kt_add(r1, kt_dense(kt_dense(n2, w1, null, ACT_GELU), w2, null, ACT_NONE));
```

---

## 14. Graphics engine

`src/gfx.kc`: a 3D renderer written in KGIR, so it runs on every backend and gives the same image on all of them. Conventions: **right-handed, y up, the camera looks down −z, depth 0..1**, matrices are **row-major `float[16]`**.

### 14.1 Matrices and vectors

All `gm_*` functions return a new 16-float matrix allocated with `alloc` (`free()` it when done; matrices passed to `gfx_add_instance` / `gfx_set_model` are copied).

| Function | Description |
|---|---|
| `gm_new()` `gm_identity()` | Zero / identity matrix. |
| `gm_mul(a, b)` | Matrix product `a · b`. |
| `gm_translate(x, y, z)` `gm_scale(x, y, z)` | Translation, scale. |
| `gm_rotate(ax, ay, az, angle)` | Rotation about an axis (need not be unit length), `angle` in radians. |
| `gm_lookat(ex, ey, ez, tx, ty, tz, ux, uy, uz)` | View matrix (eye, target, up). |
| `gm_perspective(fov_deg, aspect, near, far)` | Perspective projection. |
| `gm_ortho(half_height, aspect, near, far)` | Orthographic projection. |
| `gm_normal(m)` | The normal matrix of a model matrix (cofactor of the upper 3 × 3). |
| `gv_norm(v)` | Normalise a 3-float vector in place. |

### 14.2 Meshes

```kingcobra
struct GfxMesh { nv: int, nt: int, pos: *f32, nrm: *f32, uv: *f32, idx: *u32 }
```

| Function | Description |
|---|---|
| `gfx_cube(size)` | Cube. |
| `gfx_plane(w, d, div)` | Plane in x–z facing +y, subdivided `div × div`. |
| `gfx_sphere(r, seg, rings)` | UV sphere. |
| `gfx_torus(big, small, seg, sides)` | Torus. |
| `gfx_load_obj(path)` | Wavefront OBJ (positions, normals, uvs, polygon faces). `null` and an error if unreadable. |
| `gfx_mesh_alloc(nv, nt)` `gfx_vtx(m, i, x, y, z, nx, ny, nz, u, v)` `gfx_tri(m, t, a, b, c)` | Build a mesh by hand. |
| `gfx_mesh_free(m)` | Release a mesh. A scene never frees its meshes, so free them yourself after `gfx_scene_free`. |

### 14.3 Scene

```kingcobra
let s = gfx_scene(ctx);
```

| Function | Description |
|---|---|
| `gfx_add_mesh(s, mesh) -> int` | Register a mesh; returns its id. |
| `gfx_material(s, r, g, b, spec, shininess, emissive) -> int` | Material: albedo, specular strength, shininess exponent, emissive factor (`0..1`, the share of the albedo that is self-lit). |
| `gfx_mat_checker(s, m, r2, g2, b2, scale)` | Make material `m` a checkerboard of its albedo and a second colour, `scale` squares across the uv range. |
| `gfx_texture(s, rgba, w, h) -> int` | Register an RGBA8 image as a texture. |
| `gfx_mat_texture(s, m, tex, scale)` | Use texture `tex` on material `m` (bilinear filtering, wrapping). |
| `gfx_add_instance(s, mesh, model, mat) -> int` | Place a mesh with a model matrix and a material; returns the instance id. |
| `gfx_set_model(s, inst, model)` | Move an instance (for animation). |
| `gfx_directional_light(s, dx, dy, dz, r, g, b, intensity)` | Light shining **along** `(dx, dy, dz)`. |
| `gfx_point_light(s, x, y, z, r, g, b, intensity, radius)` | Point light with a range of `radius`. |
| `gfx_scene_free(s)` | Release the scene and its device data (not the meshes). |

Scene fields you can set: `ambient[3]`, `bg_top[3]` / `bg_bot[3]` (background gradient), `shadows` (`1` = hard shadows), `cull` (`1` = back-face culling, default). Limits: 256 instances, 32 meshes, 16 lights, 32 materials, 16 textures.

### 14.4 Camera and rendering

| Function | Description |
|---|---|
| `gfx_camera(ex, ey, ez, tx, ty, tz, fov) -> *GfxCam` | Perspective camera (eye, target, vertical field of view in degrees). Fields `near` (0.1), `far` (100), `up`, `ortho` (`!= 0` for orthographic) can be edited. |
| `gfx_render(s, cam, w, h, ssaa, tone, exposure) -> *KgBuf` | Render into a new device buffer of `w × h` RGBA8 pixels (one `u32` per pixel, byte order R, G, B, A). The caller frees it. |
| `gfx_render_rgba(s, cam, w, h, ssaa, tone, exposure) -> *u8` | Render and download: `w * h * 4` bytes. `free()` it. `null` on error. |
| `gfx_build(s) -> int` | Upload the scene to the device. Called automatically by render; call it once yourself to keep upload out of timing. |

`ssaa` is the number of samples per pixel **per axis** (`1` none, `2` = 4 samples). `tone`: `GFX_TONE_NONE`, `GFX_TONE_GAMMA`, `GFX_TONE_REINHARD`. `exposure` scales the linear colour.

### 14.5 Image files

| Function | Description |
|---|---|
| `gfx_save_png(path, rgba, w, h) -> bool` | PNG with stored (uncompressed) deflate blocks: valid, but large. |
| `gfx_save_ppm(path, rgba, w, h) -> bool` `gfx_save_bmp(...)` | PPM / BMP. |
| `gfx_demo_scene(ctx, name)` `gfx_demo_camera(name, t)` | The built-in `showcase`, `spheres` and `cornell` scenes and cameras (`t` animates the camera). |

```kingcobra
// examples/07_render_scene.kc, abridged
let s = gfx_scene(ctx);
let ball = gfx_add_mesh(s, gfx_sphere(1.0, 48, 24));
let red  = gfx_material(s, 0.85, 0.1, 0.08, 0.8, 60.0, 0.0);
gfx_add_instance(s, ball, gm_translate(-2.5, 0.0, 0.0), red);
gfx_directional_light(s, -0.6, -1.0, -0.5, 1.0, 0.96, 0.88, 0.9);
s->shadows = 1;
let cam  = gfx_camera(0.0, 3.0, 8.0, 0.0, 0.0, 0.0, 45.0);
let rgba = gfx_render_rgba(s, cam, 640, 360, 2, GFX_TONE_GAMMA, 1.0);
gfx_save_png("scene.png", rgba, 640, 360);
```

**Pipeline.** Vertex transform → rasterisation, one invocation per triangle, into a depth buffer (atomic minimum of the depth bits) and then a visibility buffer (lowest triangle id at that depth, so output never depends on invocation order) → deferred shading (perspective-correct interpolation, Lambert + Blinn-Phong, any number of lights, optional ray-traced hard shadows, textures, emissive, two-sided lighting) → supersampled resolve with exposure, tone mapping and gamma.

**Limits.** Triangles with a vertex behind the camera are dropped, not clipped; no mip-mapping, normal maps, transparency or skinning; shadows are brute force (cost grows with triangles × lights × pixels).

---

## 15. KGIR builder summary

Full semantics are in [KGIR.md](KGIR.md). All functions take the program `p` first and return a value id unless noted.

| Group | Functions |
|---|---|
| Program | `kb_new(name)` `kb_free(p)` `kb_clone(p)` `kb_equal(a, b)` `kb_finish(p) -> int` `kb_dump(p) -> *u8` `kb_local_size(p, x, y, z)` |
| Parameters | `kb_buf(p, ty, readonly)` `kb_scalar(p, ty)` `kb_shared(p, ty, len)` |
| Builtins | `kb_gid` `kb_lid` `kb_group` `kb_ngroups` `kb_lsize` `kb_gsize` `(p, dim)` · `kb_gid_linear` `kb_group_linear` `(p)` |
| Constants | `kb_i32` `kb_u32` `kb_f32` `kb_bool` |
| Arithmetic | `kb_add` `kb_sub` `kb_mul` `kb_div` `kb_rem` `kb_min` `kb_max` `kb_and` `kb_or` `kb_xor` `kb_shl` `kb_shr` `kb_clamp` `kb_neg` `kb_not` `kb_abs` |
| Bits | `kb_popcount` `kb_clz` `kb_ctz` `kb_rotl` `kb_rotr` `kb_bitcast` |
| Compare / logic | `kb_eq` `kb_ne` `kb_lt` `kb_le` `kb_gt` `kb_ge` `kb_land` `kb_lor` `kb_lnot` `kb_select` `kb_cast` |
| f32 maths | `kb_sqrt` `kb_rsqrt` `kb_sin` `kb_cos` `kb_tan` `kb_asin` `kb_acos` `kb_atan` `kb_atan2` `kb_sinh` `kb_cosh` `kb_tanh` `kb_exp` `kb_exp2` `kb_log` `kb_log2` `kb_pow` `kb_fma` `kb_floor` `kb_ceil` `kb_trunc` `kb_round` `kb_sign` `kb_fract` `kb_isnan` `kb_isinf` `kb_mix` `kb_step` `kb_saturate` `kb_square` |
| Memory | `kb_load` `kb_store` `kb_sload` `kb_sstore` |
| Atomics | `kb_atomic_add` `_min` `_max` `_and` `_or` `_xor` `_xchg` `kb_atomic_cas` |
| Variables | `kb_var` `kb_get` `kb_set` |
| Control | `kb_if` `kb_else` `kb_endif` `kb_loop` `kb_endloop` `kb_break_if` `kb_return_if` `kb_for_begin(lo, hi)` `kb_for_end(v, step)` `kb_barrier` |

**Kernel-writing helpers** (`src/kbx.kc`) used by the library's own kernels and available to yours:

| Function | Description |
|---|---|
| `kx_u(p, v)` `kx_i(p, v)` `kx_f(p, x)` | Short names for `kb_u32` / `kb_i32` / `kb_f32`. |
| `kx_add` `kx_sub` `kx_mul` `kx_div` `kx_rem` `kx_lt` `kx_ge` `kx_ld` `kx_get` `kx_set` | Short names for the matching `kb_*`. |
| `kx_au(p, a, k)` `kx_mu(p, a, k)` | `a + k` / `a * k` with a `u32` constant `k`. |
| `kx_inc(p, v, by)` | `v += by` on a `u32` variable. |
| `kx_act(p, x, act)` | Emit an `ACT_*` activation. |
| `kx_find(key)` `kx_put(key, p)` | A process-wide cache of built programs keyed by a number you compute from the builder's parameters (up to 1024). |
| `kx_run(ctx, p, args, gx, gy, gz)` `kx_run_1d(ctx, p, args, n)` | Compile (cached), launch, **free the args**. |

---

## 16. Code generators

Each takes a **finished** program (`kb_finish`) and returns the generated text or module. They are what `kgpu dump` prints.

| Function | Returns |
|---|---|
| `kg_emit_c(p, dialect) -> *u8` | OpenCL C (`KG_C_OPENCL`) or Metal Shading Language (`KG_C_MSL`). The entry point is named `p->name`. |
| `kg_emit_spirv(p, *nwords) -> *u32` | SPIR-V words and their count; `null` on error. |
| `kg_emit_ptx(p, sm) -> *u8` | PTX text for `sm_<sm>` (50, or 30 for Kepler). |
| `kg_emit_hlsl(p) -> *u8` | HLSL shader model 5.0. |

---

## 17. Helpers and OS layer

### 17.1 Memory and numbers (`src/util.kc`)

| Function | Description |
|---|---|
| `kg_r8` `kg_r16` `kg_r32` `kg_r64 (p, off)` | Read little-endian values at a byte offset. |
| `kg_w8` `kg_w16` `kg_w32` `kg_w64` `kg_wptr (p, off, v)` | Write them. |
| `kg_zalloc(n)` | Zeroed block. |
| `kg_f32bits(x) -> int` `kg_bitsf32(b) -> float` | Reinterpret between an `f32` and its bits. |
| `kg_rnd32(x) -> float` | Round to `f32`. |
| `kg_s32(x)` `kg_u32(x)` | Sign / zero-extend the low 32 bits. |
| `kg_min` `kg_max` `kg_cdiv(a, b)` | Integer helpers; `kg_cdiv` is ceiling division. |
| `kg_fixed(x, decimals, width) -> *u8` | Fixed-point text, right-aligned to `width`. |

String builder: `kg_sb_new()` `kg_sb_s(s, text)` `kg_sb_c(s, ch)` `kg_sb_i(s, n)` `kg_sb_nl(s, depth)` `kg_sb_str(s)`. Word buffer: `kg_wb_new()` `kg_wb_put(w, v)`.

### 17.2 Operating system (`src/sys.kc`)

| Function | Description |
|---|---|
| `kg_dl_open(names) -> int` | Load the first library of a `\|`-separated list; `0` if none loads. |
| `kg_dl_sym(h, name) -> int` | Symbol address, `0` if missing. |
| `kg_getenv(name) -> *u8` | Environment variable or `null`. |
| `kg_env_flag(name) -> bool` | `true` for values starting with `1`, `t`, `T`, `y`. |
| `kg_os_name() -> *u8` | `"linux"`, `"windows"`, `"macos"`. |
| `kg_save_file(path, data, n) -> bool` | Write a file. |
| `kg_read_file(path) -> *u8` | Whole file as a NUL-terminated block (`free()` it), `null` if unreadable. |

---

## 18. Test aids

| Function / variable | Description |
|---|---|
| `kg_cuda_use_emulator()` or `KGPU_CUDA_EMU=1` | Add a "KGPU CUDA emulator" device that interprets the generated PTX through the real backend code, with bounds-checked memory. Never the default; slow. |
| `kg_d3d12_use_emulator()` or `KGPU_D3D12_EMU=1` | Add an emulated Direct3D 12 device: header-derived COM vtable slots, API-misuse checks (resource states, root signature shape, constant counts), dispatches run on the CPU interpreter. |
| `ctx->oob` | Out-of-range access counter of the CPU device. |
| `tests/common.kc` | `t_check(name, ok)`, `t_near(a, b, tol)`, `t_rand()`, `t_rf()`, `t_done()` for writing suites. |

---

## 19. Environment variables

| Variable | Effect |
|---|---|
| `KGPU_BACKEND` | Preferred backend for `kg_open_best`: `cpu`, `vulkan`, `opencl`, `metal`, `cuda`, `d3d12`. |
| `KGPU_DEVICE` | Device index for `kg_open_best` (takes precedence over `KGPU_BACKEND`). |
| `KGPU_NO_ACCEL=1` | Skip all accelerated backends; only the CPU device exists. |
| `KGPU_GEMM=tiled\|basic` | Force the `kg_matmul_f32` kernel instead of measuring. |
| `KGPU_PROFILE=1` | Enable per-launch profiling at context open. |
| `KGPU_VERBOSE=1` | Print errors and failing kernel source. |
| `KGPU_CUDA_EMU=1` | Add the PTX-emulating CUDA test device. |
| `KGPU_D3D12_EMU=1` | Add the emulated Direct3D 12 test device. |
| `NO_COLOR` | Disable ANSI colours in the `kgpu` tool. |

---

## 20. Constants

| Group | Constants |
|---|---|
| Backends | `KG_BE_CPU` 1 · `KG_BE_VULKAN` 2 · `KG_BE_OPENCL` 3 · `KG_BE_METAL` 4 · `KG_BE_CUDA` 5 · `KG_BE_D3D12` 6 |
| Device kinds | `KG_DEV_OTHER` 0 · `KG_DEV_CPU` 1 · `KG_DEV_INTEGRATED` 2 · `KG_DEV_DISCRETE` 3 · `KG_DEV_VIRTUAL` 4 |
| KGIR types | `KT_BOOL` 1 · `KT_I32` 2 · `KT_U32` 3 · `KT_F32` 4 |
| Binary ops | `OP_ADD` 1 · `OP_SUB` 2 · `OP_MUL` 3 · `OP_DIV` 4 · `OP_MIN` 5 · `OP_MAX` 6 · `OP_POW` 7 |
| Unary ops | `OPU_NEG` 1 · `ABS` 2 · `SQRT` 3 · `EXP` 4 · `LOG` 5 · `SIN` 6 · `COS` 7 · `TANH` 8 · `RELU` 9 · `SIGMOID` 10 · `FLOOR` 11 · `CEIL` 12 · `SQUARE` 13 · `RECIP` 14 · `GELU` 15 · `SILU` 16 · `SOFTPLUS` 17 · `SIGN` 18 · `RSQRT` 19 · `FRACT` 20 · `LEAKY` 21 · `EXP2` 22 · `LOG2` 23 |
| Activations | `ACT_NONE` 0 · `RELU` 1 · `GELU` 2 · `SILU` 3 · `TANH` 4 · `SIGMOID` 5 · `LEAKY` 6 · `SOFTPLUS` 7 |
| Axis reductions | `RED_SUM` 0 · `RED_MIN` 1 · `RED_MAX` 2 · `RED_MEAN` 3 |
| Tensor dtypes | `KT_DT_F32` 1 · `KT_DT_U32` 2 |
| Tone mapping | `GFX_TONE_NONE` 0 · `GFX_TONE_GAMMA` 1 · `GFX_TONE_REINHARD` 2 |
| Code generators | `KG_C_OPENCL` 1 · `KG_C_MSL` 2 |
| Version | `KGPU_VERSION` (`"2.3.0"`) |

---

## 21. Limits

| Limit | Value |
|---|---|
| Buffers per kernel | 8 |
| Scalars per kernel | 16 |
| Shared arrays per kernel | 8 (32 KiB in total) |
| Invocations per work-group | 1024 (device may allow less: `max_invocations`) |
| Devices | 32 |
| Pooled temporary buffers | 96, 256 MiB |
| Tensor rank | 4 |
| Graphics | 256 instances · 32 meshes · 16 lights · 32 materials · 16 textures |
| Element types | `i32` `u32` `f32` only |

<br/>

<img src="assets/footer.svg" width="100%" alt="KGPU - made with KingCobra - MIT License"/>
