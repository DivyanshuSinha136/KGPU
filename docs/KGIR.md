<div align="center">

<img src="assets/icons/kernel.svg" width="64" alt=""/>

# KGIR

**The portable compute-kernel language of KGPU**

<sub>Specification for KGPU 2.3.0 &nbsp;·&nbsp; source: <code>src/ir.kc</code> &nbsp;·&nbsp; <a href="../README.md">README</a> &nbsp;·&nbsp; <a href="API.md">API reference</a></sub>

</div>

<img src="assets/divider.svg" width="100%" alt=""/>

## Contents

1. [What KGIR is](#1-what-kgir-is)
2. [Execution model](#2-execution-model)
3. [Types](#3-types)
4. [Building a program](#4-building-a-program)
5. [Instruction reference](#5-instruction-reference)
6. [Control flow and variables](#6-control-flow-and-variables)
7. [Validation rules](#7-validation-rules)
8. [Semantics and numerics](#8-semantics-and-numerics)
9. [Program representation](#9-program-representation)
10. [Code generation](#10-code-generation)
11. [Writing kernels: patterns](#11-writing-kernels-patterns)
12. [Adding a backend](#12-adding-a-backend)
13. [Limits](#13-limits)

---

## 1. What KGIR is

KGIR is a small, typed, structured intermediate language for **compute kernels**. A kernel is built at run time with ordinary KingCobra function calls (`kb_*`), not parsed from text. The result, a `KgProg`, is a flat array of instructions that KGPU

* validates (`kb_finish`),
* hashes (FNV-1a) so compiled kernels can be cached,
* lowers to **SPIR-V**, **PTX**, **HLSL**, **OpenCL C** or **Metal Shading Language**, or
* interprets directly on the CPU device.

KGIR is deliberately the **common denominator** of those targets: 32-bit scalars only, storage buffers, workgroup (shared) memory, atomics, structured control flow and a workgroup barrier. Anything a kernel can express here behaves the same on every backend, to within floating-point tolerance.

> **Not a text language.** There is no KGIR source syntax. The "source code" of a kernel is the sequence of `kb_*` calls that builds it. `kb_dump` prints a readable listing for debugging ([section 9.3](#93-the-textual-listing)).

---

## 2. Execution model

KGIR follows the OpenCL / Vulkan compute model.

| Concept | Meaning |
|---|---|
| **Invocation** | One thread of the kernel. |
| **Work-group** | A block of `lx * ly * lz` invocations that run together, share workgroup memory and can synchronise with `kb_barrier`. The size is a **compile-time constant** (`kb_local_size`, default 64 x 1 x 1, at most 1024 invocations in total). |
| **Grid** | A launch runs `gx * gy * gz` whole work-groups (`kg_launch`). |
| **Global id** | `group * local_size + local id`, per dimension. |

```text
grid (gx x gy x gz work-groups)
 ├─ work-group (0,0,0)   ── invocations 0 .. lx*ly*lz-1, shared memory, barrier
 ├─ work-group (1,0,0)
 └─ ...
```

Rules that follow from this model:

* **Launches are whole work-groups.** Round the invocation count up and guard the tail with `kb_return_if(i >= n)`.
* **There is no synchronisation between work-groups inside a kernel.** Use separate launches; launches on one device are ordered, so a later launch sees the writes of an earlier one.
* **Buffers are arrays of 32-bit elements**, addressed by element index, not byte offset.

---

## 3. Types

Every value has one of four types.

| Constant | Name | Meaning |
|---|---|---|
| `KT_BOOL` | `bool` | Result of comparisons and logic. Cannot be stored in a buffer or passed as a parameter. |
| `KT_I32` | `i32` | Signed 32-bit integer. |
| `KT_U32` | `u32` | Unsigned 32-bit integer. |
| `KT_F32` | `f32` | IEEE-754 binary32. |

* Buffers, shared arrays and scalar parameters hold `i32`, `u32` or `f32` only.
* There are **no implicit conversions**. Both operands of a binary operation must have the same type, or the builder records an error. Use `kb_cast` (value conversion) or `kb_bitcast` (same bits).
* Indices into buffers and shared arrays may be `i32` or `u32`.
* All builtin ids (`kb_gid`, `kb_lid`, `kb_group`, `kb_ngroups`) are `u32`.

---

## 4. Building a program

### 4.1 Values are instruction indices

Every builder call that produces a value returns an `int`: the index of the instruction that made it (a *value id*). Pass ids to later builder calls. A value id only refers to an earlier instruction (SSA-like, but with no phi nodes: see [variables](#62-variables)).

### 4.2 Skeleton

```kingcobra
let p = kb_new("my_kernel");            // name = entry point name in generated code
kb_local_size(p, 256, 1, 1);            // optional; default 64 x 1 x 1

// parameters, in the order the host will pass them
let x   = kb_buf(p, KT_F32, 1);         // buffer 0, read-only
let y   = kb_buf(p, KT_F32, 0);         // buffer 1, read-write
let a   = kb_scalar(p, KT_F32);         // scalar 0
let n   = kb_scalar(p, KT_U32);         // scalar 1
let sh  = kb_shared(p, KT_F32, 256);    // workgroup array, 256 elements

// body ...
let i = kb_gid_linear(p);
kb_return_if(p, kb_ge(p, i, n));
kb_store(p, y, i, kb_mul(p, kb_load(p, x, i), a));

// optional: validate now. kg_kernel() does it implicitly.
if (kb_finish(p) != 0) { println(kg_error()); }
```

### 4.3 Parameters are numbered per kind

Buffers are numbered `0, 1, 2, ...` in declaration order, scalars separately `0, 1, 2, ...`. At launch the host adds **buffers and scalars in the order declared, counted separately**:

```kingcobra
let args = kg_args();
kg_arg_buf(args, bx);  kg_arg_buf(args, by);     // buffer 0, buffer 1
kg_arg_f32(args, 2.0); kg_arg_u32(args, count);  // scalar 0 (f32), scalar 1 (u32)
```

`kg_launch` rejects a wrong count, a scalar of the wrong type, or a null / freed / foreign buffer.

### 4.4 Errors

A builder call that breaks a typing rule does not abort. It records the **first** error in `p->err` (and in `kg_error()`), returns a harmless value, and `kb_finish` / `kg_kernel` then fail with that message. Messages begin with `kgir:`.

---

## 5. Instruction reference

`p` is the `*KgProg`. All functions return a value id unless noted.

### 5.1 Parameters and declarations

| Call | Description |
|---|---|
| `kb_new(name)` | New program. `kb_free(p)` releases it. |
| `kb_local_size(p, x, y, z)` | Work-group size. Each ≥ 1, product ≤ 1024. |
| `kb_buf(p, ty, readonly)` | Declare a storage buffer of `ty` elements. `readonly != 0` forbids stores and atomics. Max **8**. |
| `kb_scalar(p, ty)` | Declare a scalar parameter. Max **16**. |
| `kb_shared(p, ty, len)` | Declare a workgroup array of `len` elements. Max **8** arrays, **32 KiB** in total. |

### 5.2 Constants and builtins

| Call | Type | Description |
|---|---|---|
| `kb_i32(p, v)` `kb_u32(p, v)` `kb_f32(p, x)` `kb_bool(p, v)` | as named | Constants. |
| `kb_gid(p, dim)` | `u32` | Global invocation id in dimension `dim` (0, 1, 2). |
| `kb_lid(p, dim)` | `u32` | Local invocation id. |
| `kb_group(p, dim)` | `u32` | Work-group id. |
| `kb_ngroups(p, dim)` | `u32` | Number of work-groups launched. |
| `kb_lsize(p, dim)` | `u32` | Work-group size (a constant). |
| `kb_gsize(p, dim)` | `u32` | `ngroups * lsize`. |
| `kb_group_linear(p)` | `u32` | `group.x + group.y * ngroups.x`. |
| `kb_gid_linear(p)` | `u32` | `group_linear * lsize.x + lid.x`. Use with `kg_launch_1d`. |

`kg_launch_1d` folds a long 1D launch into a 2D grid when the device limits work-groups per dimension (typically 65535). Kernels launched that way **must** use `kb_gid_linear` / `kb_group_linear`, not `kb_gid(p, 0)`.

### 5.3 Arithmetic and bit operations

Both operands have the same type; the result has it too. Not defined on `bool`.

| Call | Operation | Notes |
|---|---|---|
| `kb_add` `kb_sub` `kb_mul` | `+ - *` | Integers wrap modulo 2³². |
| `kb_div` `kb_rem` | `/ %` | See [8.2](#82-integers). Float `rem` has the sign of the dividend (`fmod`). |
| `kb_min` `kb_max` | minimum, maximum | |
| `kb_clamp(x, lo, hi)` | `min(max(x, lo), hi)` | Helper. |
| `kb_and` `kb_or` `kb_xor` | bitwise | **Integers only.** |
| `kb_shl` `kb_shr` | shifts | Integers only. Count is taken **mod 32**. `shr` is arithmetic on `i32`, logical on `u32`. |
| `kb_neg` `kb_abs` | unary minus, absolute value | |
| `kb_not` | bitwise not | Integers only. |
| `kb_popcount` `kb_clz` `kb_ctz` | bit counts | Integers only. `clz` / `ctz` of 0 is 32. |
| `kb_rotl(x, n)` `kb_rotr(x, n)` | rotate | `x` and `n` integers of the same type; `n` mod 32. Helpers built from shifts. |

### 5.4 Comparison, logic, selection, conversion

| Call | Result | Description |
|---|---|---|
| `kb_eq` `kb_ne` | `bool` | Any same-typed operands, including `bool`. |
| `kb_lt` `kb_le` `kb_gt` `kb_ge` | `bool` | Numeric operands only. |
| `kb_land` `kb_lor` `kb_lnot` | `bool` | Logic on `bool`. **Not short-circuit**: both sides are evaluated. |
| `kb_select(c, a, b)` | type of `a` | `c ? a : b`; `a` and `b` have the same type; both are evaluated. |
| `kb_cast(ty, v)` | `ty` | Value conversion between any of the four types (`f32` to an integer truncates toward zero; `bool` converts to 0 / 1; a number to `bool` is `!= 0`). Returns `v` itself if the type already matches. |
| `kb_bitcast(ty, v)` | `ty` | Reinterpret the bits between `i32`, `u32`, `f32`. |

### 5.5 `f32` mathematics

All take `f32` operands and return `f32`.

| Group | Calls |
|---|---|
| Algebraic | `kb_sqrt` `kb_rsqrt` `kb_fma(a, b, c)` `kb_pow(a, b)` |
| Exponential | `kb_exp` `kb_log` `kb_exp2` `kb_log2` |
| Trigonometric | `kb_sin` `kb_cos` `kb_tan` `kb_asin` `kb_acos` `kb_atan` `kb_atan2(y, x)` |
| Hyperbolic | `kb_tanh` `kb_sinh` `kb_cosh` |
| Rounding | `kb_floor` `kb_ceil` `kb_trunc` `kb_round` (half away from zero) |
| Shaping | `kb_sign` (-1, 0, 1) `kb_fract` (`x - floor(x)`, always below 1) |
| Predicates | `kb_isnan(x)`, `kb_isinf(x)` return `bool` |
| Helpers | `kb_mix(a, b, t)` = `fma(b - a, t, a)`, `kb_step(edge, x)` (0 below edge, else 1), `kb_saturate(x)` (clamp to [0, 1]), `kb_square(x)` |

### 5.6 Memory

| Call | Description |
|---|---|
| `kb_load(buf, idx)` | Read element `idx` of a buffer. Type is the buffer's element type. |
| `kb_store(buf, idx, v)` | Write. `v` must match the element type. Error on a read-only buffer. *(no value)* |
| `kb_sload(sh, idx)` | Read a workgroup array. |
| `kb_sstore(sh, idx, v)` | Write a workgroup array. *(no value)* |

`buf` and `sh` are the ids returned by `kb_buf` / `kb_shared`.

### 5.7 Atomics

On **`i32` / `u32` buffers that are not read-only**. Each returns the **old** value. The operand has the buffer's element type.

| Call | Operation |
|---|---|
| `kb_atomic_add` `kb_atomic_min` `kb_atomic_max` | arithmetic |
| `kb_atomic_and` `kb_atomic_or` `kb_atomic_xor` | bitwise |
| `kb_atomic_xchg(buf, idx, v)` | exchange |
| `kb_atomic_cas(buf, idx, compare, v)` | if `old == compare` store `v`; returns `old` |

Atomics operate on global buffers only; there are no atomics on shared memory and no `f32` atomics. Float accumulation therefore uses reductions, or compare-and-swap on a `bitcast` of the value.

### 5.8 Synchronisation

| Call | Description |
|---|---|
| `kb_barrier(p)` | All invocations of the work-group wait. Shared and buffer writes before it are visible to the group after it. Must be reached by **every** invocation (uniform control flow). |

---

## 6. Control flow and variables

### 6.1 Structured control flow

KGIR has no goto. Control flow is a properly nested bracket structure.

| Call | Meaning |
|---|---|
| `kb_if(c)` ... `kb_else()` ... `kb_endif()` | Conditional. `else` is optional; at most one per `if`. |
| `kb_loop()` ... `kb_endloop()` | Infinite loop; leave with `kb_break_if`. |
| `kb_break_if(c)` | Leave the innermost loop when `c` is true. Only inside a loop. |
| `kb_return_if(c)` | End this invocation when `c` is true. |
| `kb_for_begin(lo, hi)` ... `kb_for_end(v, step)` | Counted loop `for (v = lo; v < hi; v += step)`. `kb_for_begin` returns the loop variable `v` (read it with `kb_get`). `lo`, `hi`, `step` must share one type. |

```kingcobra
// sum = 0; for (j = 0; j < n; j++) sum += x[j];
let sum = kb_var(p, kb_f32(p, 0.0));
let j = kb_for_begin(p, kb_u32(p, 0), n);
    kb_set(p, sum, kb_add(p, kb_get(p, sum), kb_load(p, x, kb_get(p, j))));
kb_for_end(p, j, kb_u32(p, 1));
```

### 6.2 Variables

A value id is immutable. Mutable state lives in **variables**, which stand in for phi nodes:

| Call | Description |
|---|---|
| `kb_var(init)` | Declare a mutable local, initialised to `init`. Its type is `init`'s type. Returns the variable handle. |
| `kb_get(v)` | Read the current value (a new value id each call). |
| `kb_set(v, x)` | Assign. `x` must have the variable's type. *(no value)* |

### 6.3 Scoping of values

> **A value made inside an `if` or a loop cannot be used after it ends.** Copy it into a variable declared **outside** the construct.

```kingcobra
// WRONG: t is made inside the if and used after endif
kb_if(p, c);  let t = kb_mul(p, a, b);  kb_endif(p);
kb_store(p, out, i, t);                        // kgir: a value is used outside the if/loop it was made in

// RIGHT
let r = kb_var(p, kb_f32(p, 0.0));
kb_if(p, c);  kb_set(p, r, kb_mul(p, a, b));  kb_endif(p);
kb_store(p, out, i, kb_get(p, r));
```

Both arms of an `if` have their own scope: a value made in the `then` arm is not visible in the `else` arm.

---

## 7. Validation rules

`kb_finish(p)` (called by `kg_kernel`) checks the whole program once and returns `0` or `-1`.

| Check | Error message |
|---|---|
| builder type errors | `kgir: the operands of a binary operation differ in type`, `... bit operations need integers`, `... stored value and buffer element differ in type`, `... store into a read-only buffer`, `... atomics work on i32 and u32 buffers`, and similar |
| unbalanced structure | `kgir: unbalanced if/loop nesting`, `unterminated if/loop`, `else without if`, `a second else`, `endif without if`, `endloop without loop` |
| `break_if` outside a loop | `kgir: break_if outside a loop` |
| operand not yet defined | `kgir: an operand refers to a value that does not exist yet` |
| scope violation | `kgir: a value is used outside the if/loop it was made in (copy it into a variable)` |
| parameter limits | `too many buffer parameters (max 8)`, `too many scalar parameters (max 16)`, `shared memory is limited to 32 KiB per work-group` |

`kg_kernel(ctx, p)` additionally checks the **device**: work-group size and dimensions against `max_invocations` / `max_size`, and shared memory against `shared_bytes`.

**Not checked** (you are responsible for these):

* barrier in non-uniform control flow ([8.4](#84-barriers-and-divergence)),
* out-of-range loads and stores,
* integer division by zero,
* data races between invocations.

Run new kernels on the **CPU device** first: it counts out-of-range accesses (`ctx->oob`) and reports them.

---

## 8. Semantics and numerics

### 8.1 Floating point

* `f32` is IEEE binary32. The CPU device computes in double precision and **rounds to f32 after every operation**.
* `+ - * /`, `sqrt` and the rounding functions are exact on GPUs. Transcendentals (`sin cos exp log ...`) differ by a few ulp between devices; KGPU's own checks allow `2e-3` relative error against the CPU reference (`1e-3` in `kgpu compare`).
* On CUDA, `sin cos exp exp2 log log2 rsqrt` use hardware approximations; `tanh sinh cosh atan asin acos atan2 pow` are composed from them (about `1e-6` relative).
* NaN and infinity behave as in IEEE. `kb_isnan` / `kb_isinf` test for them.
* Sorting uses an order key under which floats order `-NaN < -inf < ... < +inf < +NaN` ([API.md](API.md#algorithms)).

### 8.2 Integers

* `+ - *` wrap modulo 2³².
* **Division and remainder by zero are undefined on GPUs** (the CPU device yields 0). Guard divisors.
* Shift counts are taken mod 32.
* `kb_cast` from `f32` to an integer type of an out-of-range value is saturating on the CPU device (NaN gives 0) and implementation-defined on GPUs.

### 8.3 Memory

* Out-of-range loads and stores are **undefined on GPUs** and detected on the CPU device.
* Within one work-group, a `kb_barrier` orders both shared and buffer writes. Across work-groups there is no ordering inside a launch; write results from one launch and read them in the next.
* Atomics are the only safe way for several invocations to update the same buffer element within a launch.

### 8.4 Barriers and divergence

`kb_barrier` must be in **uniform control flow**: every invocation of the work-group reaches the same barrier. Two common mistakes:

```kingcobra
// WRONG: some invocations return before the barrier
kb_return_if(p, kb_ge(p, i, n));
kb_barrier(p);

// RIGHT: keep every invocation alive through the barrier; guard the work instead
let live = kb_lt(p, i, n);
... shared-memory work ...
kb_barrier(p);
kb_if(p, live);  ...guarded stores...  kb_endif(p);
```

and a barrier inside an `if` whose condition differs between invocations. The CPU interpreter runs the invocations of a group in lock-step phases between barriers. Direct3D's compiler (FXC) rejects some non-uniform barriers that other compilers accept; the library's own kernels avoid them.

---

## 9. Program representation

### 9.1 Instruction

```kingcobra
struct KgIns { op: int, ty: int, a: int, b: int, c: int, d: int, imm: int }
```

| Field | Use |
|---|---|
| `op` | opcode (`K_*`) |
| `ty` | result type (`KT_*`), or 0 for instructions with no result |
| `a b c d` | operand value ids (and, after `kb_finish`, jump targets of control-flow instructions) |
| `imm` | immediate: constant bits (an `f32` as IEEE bits), buffer / shared / scalar index, builtin code |

### 9.2 Program

```kingcobra
struct KgProg {
    name: *u8,
    ins: *KgIns, n: int, cap: int,                       // the instruction array
    nbuf: int, buf_ty: int[8], buf_ro: int[8], buf_atomic: int[8],
    nsc: int,  sc_ty: int[16],
    nsh: int,  sh_ty: int[8], sh_len: int[8],
    lx: int, ly: int, lz: int,                            // work-group size
    has_barrier: int, has_atomic: int,
    depth: int, finished: int, err: *u8, hash: int
}
```

| Function | Description |
|---|---|
| `kb_finish(p)` | Validate, resolve jump targets, compute `hash`. Idempotent. |
| `kb_clone(p)` | Independent copy. Kernels keep their own copy, so `kb_free(p)` after `kg_kernel` is safe. |
| `kb_equal(a, b)` | Same name, signature, work-group size and every instruction? |
| `kb_free(p)` | Release. |
| `kb_dump(p)` | Textual listing (below). |

`kg_kernel` caches by `hash` and confirms with `kb_equal`, so building an identical program twice costs one compilation.

### 9.3 The textual listing

`kb_dump` prints one instruction per line as `%id = op:type operands`, indenting inside `if` / `loop`. For a kernel that doubles its input:

```text
kernel double local(64,1,1)
  %0 = buf:f32 #0
  %1 = buf:f32 #1
  %2 = builtin:u32 #0
  %3 = load:f32 %0 %2
  %4 = add:f32 %3 %3
  %5 = store:void %1 %2 %4
```

`#n` is the immediate (binding index, builtin code, or constant bits). Builtin codes: `gid = 0 + dim`, `lid = 3 + dim`, `group = 6 + dim`, `ngroups = 9 + dim`. `kgpu dump <kernel> ir` prints this form for any of the 31 built-in kernels, and `kgpu dump <kernel> info` prints its signature.

### 9.4 Opcodes

| Range | Opcodes |
|---|---|
| declarations | `K_CONST 1` `K_BUF 2` `K_SHARED 3` `K_PARAM 4` `K_BUILTIN 5` |
| variables | `K_VAR 10` `K_GET 11` `K_SET 12` |
| integer / float arithmetic | `K_ADD 20` `K_SUB` `K_MUL` `K_DIV` `K_REM` `K_MIN` `K_MAX` `K_AND` `K_OR` `K_XOR` `K_SHL` `K_SHR 31` |
| comparison and logic | `K_EQ 32` `K_NE` `K_LT` `K_LE` `K_GT` `K_GE 37` `K_LAND 38` `K_LOR 39` `K_NEG 40` `K_NOT 41` `K_LNOT 42` `K_ABS 43` |
| conversion, select | `K_CAST 44` `K_SELECT 45` `K_BITCAST 46` `K_POPC 47` `K_CLZ 48` `K_CTZ 49` |
| f32 maths | `K_SQRT 50` ... `K_ATAN 66`, `K_POW 70` `K_ATAN2 71` `K_FMA 72` `K_SINH 73` `K_COSH 74` `K_SIGN 75` `K_FRACT 76` `K_ISNAN 77` `K_ISINF 78` |
| memory | `K_LOAD 80` `K_STORE 81` `K_SLOAD 82` `K_SSTORE 83` |
| atomics | `K_ATOM_ADD 90` ... `K_ATOM_XCHG 96` `K_ATOM_CAS 97` |
| control | `K_IF 100` `K_ELSE` `K_ENDIF` `K_LOOP` `K_ENDLOOP` `K_BREAKIF` `K_RETIF` `K_BARRIER 107` |

After `kb_finish`, `K_IF` holds the index of its `else` (or `endif`) in `c` and of its `endif` in `d`; `K_LOOP` / `K_ENDLOOP` point at each other and every `K_BREAKIF` points at the end of its loop in `d`. Backends and the interpreter use these to jump.

---

## 10. Code generation

Each emitter takes a finished `KgProg` and returns source text or a binary module. `kgpu dump` shows all of them.

| Target | Function | Notes |
|---|---|---|
| **OpenCL C** | `kg_emit_c(p, KG_C_OPENCL)` | `__kernel` with `reqd_work_group_size(lx,ly,lz)`; atomics through `volatile __global` casts. |
| **MSL** | `kg_emit_c(p, KG_C_MSL)` | `kernel void`, buffers at `[[buffer(i)]]`, `device atomic_*` casts. |
| **SPIR-V** | `kg_emit_spirv(p, &nwords)` | SPIR-V 1.0, `Uniform` + `BufferBlock` storage (Vulkan 1.0 drivers). Scalars become push constants. |
| **PTX** | `kg_emit_ptx(p, sm)` | ISA 6.0, `.target sm_50` (`sm_30` for Kepler), 64-bit addresses. Registers `%uN %sN %fN %pN` hold instruction N's result. |
| **HLSL** | `kg_emit_hlsl(p)` | Shader model 5.0. Buffers are `RWByteAddressBuffer u0..u7` (root UAVs); scalars are root constants in `cbuffer b0` (all `uint`, `f32` as bits) followed by the dispatch size `kg_ngx, kg_ngy, kg_ngz`, since HLSL has no built-in for the number of groups. |
| **CPU** | interpreter in `src/cpu.kc` | Runs the instruction array directly. |

Notable lowerings:

* **Signed atomic min / max on HLSL**: HLSL only has unsigned versions, so they become compare-exchange loops.
* **`kb_round`, `kb_pow`, `kb_ctz`** have no single native instruction on some targets and are emitted through small helper functions there (for example in the HLSL and OpenCL C output).
* **CUDA transcendentals** use hardware approximations ([8.1](#81-floating-point)).

Because every backend lowers the same instruction array, a bug in a *shared* semantic (for example a wrong kernel algorithm) shows up everywhere; a bug in one *emitter* shows up as a difference between devices. `kgpu selftest` and `kgpu fuzz` compare with host arithmetic and catch the first kind; `kgpu compare` compares device against the CPU reference and catches the second.

---

## 11. Writing kernels: patterns

### 11.1 Elementwise with a tail guard

```kingcobra
let p = kb_new("saxpy");
let x = kb_buf(p, KT_F32, 1);  let y = kb_buf(p, KT_F32, 0);
let a = kb_scalar(p, KT_F32);  let n = kb_scalar(p, KT_U32);
let i = kb_gid_linear(p);
kb_return_if(p, kb_ge(p, i, n));
kb_store(p, y, i, kb_fma(p, a, kb_load(p, x, i), kb_load(p, y, i)));
// host: kg_launch_1d(ctx, k, args, n);
```

### 11.2 Shared-memory tree reduction

```kingcobra
let sh = kb_shared(p, KT_F32, 256);                 // local size 256
let t  = kb_lid(p, 0);
kb_sstore(p, sh, t, value);
kb_barrier(p);
var s = 128;
while (s >= 1) {                                    // unrolled at build time
    kb_if(p, kb_lt(p, t, kb_u32(p, s)));
        kb_sstore(p, sh, t, kb_add(p, kb_sload(p, sh, t), kb_sload(p, sh, kb_add(p, t, kb_u32(p, s)))));
    kb_endif(p);
    kb_barrier(p);                                  // outside the if: uniform
    s = s / 2;
}
```

Note that the host-language `while` runs while *building*, so the loop is unrolled into the instruction stream. Use `kb_loop` / `kb_for_begin` for loops that must run on the device.

### 11.3 Tiling with a barrier

`examples/04_nbody.kc` stages 64 bodies at a time into shared memory, `kb_barrier`s, accumulates forces, `kb_barrier`s again before the next tile.

### 11.4 Histogram with atomics

```kingcobra
let h = kb_buf(p, KT_U32, 0);  let d = kb_buf(p, KT_U32, 1);
...
kb_atomic_add(p, h, kb_load(p, d, i), kb_u32(p, 1));
```

### 11.5 Checklist

1. Guard the tail with `return_if`, *after* barriers or with `if` blocks around guarded work.
2. Keep barriers in uniform control flow.
3. Copy values needed after an `if` / loop into variables.
4. Use `kb_gid_linear` with `kg_launch_1d`.
5. Never divide by a value that may be zero.
6. Run on the CPU device first; check `ctx->oob`.
7. Compare against a host computation with a relative tolerance of about `1e-3`.

---

## 12. Adding a backend

A backend is a `KgBackend` record of function pointers (`src/types.kc`). Register it in `kg_init` (`src/core.kc`) and give it a `KG_BE_*` id.

```kingcobra
struct KgBackend {
    id: int, name: *u8,
    enumerate: fn() -> int,                                  // add KgDevice entries with kg_dev_add(); return how many
    open:  fn(*KgCtx) -> int,    close: fn(*KgCtx),
    buf_new:  fn(*KgCtx, *KgBuf) -> int,    buf_free: fn(*KgCtx, *KgBuf),
    buf_write: fn(*KgCtx, *KgBuf, int, *u8, int) -> int,     // (ctx, buf, offset, src, bytes)
    buf_read:  fn(*KgCtx, *KgBuf, int, *u8, int) -> int,
    buf_copy:  fn(*KgCtx, *KgBuf, int, *KgBuf, int, int) -> int,
    buf_zero:  fn(*KgCtx, *KgBuf, int, int) -> int,
    kernel_new:  fn(*KgCtx, *KgKernel) -> int,               // compile k->prog; keep handles in k->impl..impl5
    kernel_free: fn(*KgCtx, *KgKernel),
    launch: fn(*KgCtx, *KgKernel, *KgArgs, int, int, int) -> int,   // gx, gy, gz work-groups
    sync:   fn(*KgCtx) -> int
}
```

Checklist for a new backend:

* Fill `KgDevice` (`kind`, `max_invocations`, `max_size[3]`, `max_groups[3]`, `shared_bytes`, `mem_bytes`, `units`, `subgroup`, `vendor`) and let `kg_score` rank it.
* Writes, reads and copies must be **ordered** with kernel launches, and `launch` may be asynchronous as long as `sync` waits.
* Report failures through `kg_set_error` and return `-1`; never abort.
* Honour every semantic in [section 8](#8-semantics-and-numerics), especially: shift counts mod 32, `f32` rounding, atomics returning the old value, barriers ordering buffer writes.
* Add the backend to `tests/` (the existing suites run on every device) and validate emitted code with an external tool where one exists.

---

## 13. Limits

| Limit | Value |
|---|---|
| Buffer parameters per kernel | 8 |
| Scalar parameters per kernel | 16 |
| Shared arrays per kernel | 8 |
| Shared memory per work-group | 32 KiB |
| Invocations per work-group | 1024 |
| Element types | `i32`, `u32`, `f32` (no `f64`, no 8 / 16-bit) |
| Subgroup operations | not available |

<br/>

<img src="assets/footer.svg" width="100%" alt="KGPU - made with KingCobra - MIT License"/>
