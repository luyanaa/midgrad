# tinygrad on Google TPU (PJRT + StableHLO)

The TPU backend lowers each scheduled tinygrad kernel to StableHLO, compiles it with the
XLA TPU compiler through the PJRT C API, and runs it on libtpu. There is no JAX graph
tracing involved: `jaxlib` is used only as the Python binding for `PjRtClient` buffer
creation, compilation and execution, which is the same API `jax.make_tpu_client()` calls.

```
tinygrad scheduler -> kernel SINK (scalar over RANGEs)
                   -> tinygrad.renderer.stablehlo   (typed buffers, gather/scatter, dot_general)
                   -> StableHLO text
                   -> PJRT Client.compile_and_load  (libtpu / XLA TPU)
                   -> PJRT LoadedExecutable.execute_sharded
```

## Run

On a TPU VM (Colab `--tpu V5E1` or Kaggle TPU):

```sh
DEV=TPU python your_program.py
```

`TPU` is first in `ALL_DEVICES`, so it is selected automatically when no `DEV` is set and
libtpu is present. The TPU client reads these environment variables:

- `TPU_PLATFORM`: `tpu` (default) or `cpu`. `cpu` uses the CPU PJRT plugin and runs the whole
  StableHLO path without a TPU, which is how this backend is developed and tested off-TPU.
- `TPU_LIBTPU`: path to the PJRT plugin. Defaults to `libtpu/libtpu.so` from the installed
  `libtpu` package, then common `/usr/local/lib/python3*/dist-packages/libtpu/libtpu.so`
  locations. Colab TPU images currently have `jax/jaxlib 0.11.2`, Python 3.13 and
  `/usr/local/lib/python3.13/dist-packages/libtpu/libtpu.so`.

With the Colab CLI, a session is created with `colab new --tpu V5E1 -s tpu`, code is uploaded
with `colab upload local.tgz /content/tg.tgz -s tpu`, and executed with
`colab exec -f script.py -s tpu`.

## What is supported

The backend consumes the scheduler's `KernelInfo` SINK before linearization. That IR is
already tensor-shaped: every UOp is scalar over its free `RANGE`s and the free ranges define
the tensor dimensions. This maps directly to StableHLO:

| tinygrad IR | StableHLO |
| --- | --- |
| `RANGE` | tensor dimension |
| `INDEX` + affine offsets | `slice` + `reshape` for dense/strided loads, `gather` fallback |
| `STORE` | full-buffer result when dense, `scatter` otherwise |
| `REDUCE(ADD/MUL/MAX)` | `reduce` |
| `REDUCE(ADD, MUL(a, b))` | `dot_general` (contraction/batch dims taken from the range axes) |
| elementwise ALU | elementwise op, `broadcast_in_dim` for axis alignment |
| `THREEFRY` | threefry2x32 expansion |

Buffers are typed PJRT buffers. The allocator records the dtype from `BufferSpec.dtype`
(set by `UOp.new_buffer`/`bufferize_buf`), so a kernel that reads an `f32` buffer gets an
`f32` parameter: byte-buffer bitcasts around the dot make XLA pick a slow convolution
layout (measured 0.65 vs 12.5 TFLOPS on v5e1).

The TPU memory planner exclusion in `tinygrad/codegen/memory.py` is required: PJRT buffers
have no device-side pointer views, so the arena packing that CL/WEBGPU also disable would
turn every kernel argument into an offset view.

## Coverage

`extra/tpu/coverage_tpu.py` is a 77-case op/dtype matrix (unary/binary/reduce/movement,
matmul variants, conv, softmax/layernorm, indexing, assignment, RNG, backward, f16/bf16/i8/u8/
i64/bool). Each case runs on TPU and on a reference device and compares values.

- CPU PJRT, reference CPU: **77/77 pass** (`TPU_PLATFORM=cpu`).
- Real TPU v5e1, reference PYTHON (the TPU image has no clang, so the native CPU backend
  cannot compile): **76 pass, 1 skip, 0 fail**. The skip is a PYTHON-reference bitcast
  semantics difference, not a TPU failure.

Selected `test/runtime` suites on the single-device backend: 269 pass, 3 skip, 8 xfail.
The remaining failures are out of scope for this backend, not op misexecution:

- multi-device tests (`TPU:1`, sharding/allreduce) - the prototype is single-chip;
- `test_symbolic_partial_store` - symbolic store extents need dynamic shapes;
- `test_range_movement.py` custom-kernel IR tests - `Tensor.custom_kernel` passes
  hand-written UOps, including kernels whose `INDEX` base is a movement of a PARAM;
- `GlobalCounters.global_mem` assertions - the runtime does not populate those counters;
- tests that import torch (not installed on the TPU image).

## Performance

Matmul, f32, 5 warm iterations on TPU v5e1:

| N | plain `Tensor.realize` | `TinyJit` replay | precompiled LINEAR replay | JAX jit |
| --- | --- | --- | --- | --- |
| 512 | 1.226 ms / 0.2 TFLOPS | 0.344 ms / 0.8 | 0.234 ms / 1.1 | 0.16 ms / 1.6 |
| 1024 | 1.250 ms / 1.7 | 0.454 ms / 4.7 | 0.268 ms / 8.0 | 0.18 ms / 11.2 |
| 2048 | 1.323 ms / 12.7 | 0.449 ms / 38.3 | 0.296 ms / 58.1 | 0.29 ms / 59.2 |

`Tensor.realize` spends ~1 ms/call in tinygrad's host-side export/link/dispatch, which
dominates small kernels. `TinyJit` captures the same program and replays the linked LINEAR:
at 2048 it removes ~0.9 ms and raises the user-facing rate from 12.7 to 38.3 TFLOPS. bf16
2048 through `TinyJit` is 0.448 ms / 38.4 TFLOPS (mixed-precision `cast(mul(bf16,bf16)) ->
f32 reduce` is detected as a bf16 `dot_general`; before that fix it fell back to an
elementwise reduce at 1.3 TFLOPS).

Logical storage shapes are propagated instead of flattening every parameter. `BufferSpec.shape`
is carried from buffer creation (`UOp.new_buffer`, `bufferize_buf`, export), `ParamArg.shape`
rides on the kernel parameter, and the StableHLO emitter also infers the shape from a full
dense access when metadata is absent. The parameter is declared as its real type (e.g.
`tensor<2048x2048xf32>`) and `dot_general` consumes it directly. A cell that is still flat is
reshaped once on first use by the runtime. This removes the 1-D `reshape` before the dot:
direct 2-D dot was 68.2 TFLOPS at 2048 vs 48.6 with a 1-D parameter, so it is the main
device-side win. The precompiled LINEAR replay went from 45.2 to **58.1 TFLOPS**, within 2%
of `jax.jit` (59.2) at 2048. The unused output parameter costs <2%.

TPU f32 dot is bf16-precision by default: max abs error vs float64 on 1024x1024 random
matmul is 0.104, exactly the same as `jax.jit` f32 (XLA does not use full f32 MXU). Tests
with tight f32 tolerances will fail on TPU; compare against a TPU reference or use bf16
aware tolerances. `precision_config` can be added to `dot_general` later to trade speed for
accuracy.

Compiled XLA executables are persisted with `Client.serialize_executable` and keyed by a
hash of the StableHLO, platform version and arch, so a fresh process does not recompile
every kernel. `CACHELEVEL=0` disables the disk cache.

## Limitations (current prototype)

- Static shapes only. Symbolic `RANGE` bounds and symbolic partial stores are rejected; use
  fixed shapes or bucket.
- The compiler does not create offset view arguments for TPU: `contiguous_mops_to_view` keeps
  the movement so kernels read/write the base buffer with an offset, and the memory planner
  does not pack buffers into an arena. A handle that still arrives with a non-zero offset
  (constructed outside the scheduler) is rejected.
- Kernel parameters must have the buffer's dtype. Reinterpreting a buffer inside a kernel
  (`bitcast` view) is rejected; do the bitcast as a separate tinygrad op instead.
- Single device (`TPU:0`). Multi-chip TPU (v3-8, v5e-8, etc.) needs PJRT multi-device
  executables and `ALLREDUCE` lowering to collectives.
- One XLA compile per distinct kernel shape at first execution (~0.1-0.9 s for matmul on
  v5e1); the serialized executable is cached on disk after that.
- `Ops.IF`, `Ops.STACK`, `Ops.BARRIER`, nested `CALL`s and `Tensor.custom_kernel` bodies are
  not lowered.
- fp8/f64 are excluded from the renderer's supported dtypes.

## Files

- `tinygrad/renderer/stablehlo.py`: StableHLO emission from the scheduled kernel (graph-target
  renderer via `Renderer.lower_sink`).
- `tinygrad/runtime/ops_tpu.py`: PJRT client, typed buffer allocator, program execution.
- `tinygrad/codegen/__init__.py`: `lower_sink` hook before linearization.
- `tinygrad/renderer/__init__.py`: `TinyELF` carries `slots`/`outs` for functional runtimes.
- `tinygrad/codegen/memory.py`: TPU excluded from arena planning.
- `extra/tpu/coverage_tpu.py`: op/dtype matrix and reference comparison.
- `tinygrad/device.py`, `tinygrad/uop/ops.py`, `tinygrad/engine/realize.py`: `BufferSpec.dtype`
  propagation.

## Reproduce

```sh
# off-TPU, CPU PJRT plugin
TPU_PLATFORM=cpu DEV=TPU PARALLEL=0 python -c "from tinygrad import Tensor; print((Tensor.ones(8,8)@Tensor.ones(8,8)).numpy())"

# coverage matrix (CPU PJRT, no TPU needed)
TPU_PLATFORM=cpu DEV=TPU python extra/tpu/coverage_tpu.py

# on a TPU VM
DEV=TPU python extra/tpu/coverage_tpu.py --ref PYTHON
DEV=TPU python extra/tpu/bench_tpu.py
```
