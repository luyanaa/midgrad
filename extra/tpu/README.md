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

## Verified on Colab TPU v5e1

Correctness on the full StableHLO path (CPU PJRT, compared with the CPU backend, exact match
unless noted): add, matmul, batched matmul, A.T@B / A@B.T / A.T@B.T, sum/max/mean/var, softmax,
exp/log/pow, transpose, pad, shrink, cat, stack, flip, where, cast, int div/mod, shift, conv2d,
threefry RNG, and a 20-step SGD training loop.

On a real TPU v5e1: add, matmul, batched matmul, conv2d, softmax and the matmul benchmark below
were verified end to end.

Matmul performance, f32, 5 warm iterations (`extra/tpu/bench_tpu.py`):

| N | tinygrad, precompiled LINEAR replay | JAX jit | tinygrad via `Tensor.realize` |
| --- | --- | --- | --- |
| 512 | 1.3 TFLOPS (0.20 ms) | 1.6 TFLOPS | 0.2 TFLOPS (1.22 ms) |
| 1024 | 10.2 TFLOPS (0.21 ms) | 11.2 TFLOPS | 1.8 TFLOPS (1.18 ms) |
| 2048 | 43.2 TFLOPS (0.40 ms) | 59.2 TFLOPS | 12.8 TFLOPS (1.41 ms) |

The device path is within ~15-30% of JAX. `Tensor.realize` adds ~1 ms of host-side graph
export/link/dispatch per call, which dominates small kernels; use tinygrad's capturing/JIT
path (or batch kernels) for latency-sensitive TPU work.

TPU f32 dot is bf16-precision by default: max abs error vs float64 on 1024x1024 random
matmul is 0.104, exactly the same as `jax.jit` f32 (XLA does not use full f32 MXU). Tests
with tight f32 tolerances will fail on TPU; compare against a TPU reference or use bf16
aware tolerances. `precision_config` can be added to `dot_general` later to trade speed for
accuracy.

## Limitations (current prototype)

- Static shapes only. Symbolic `RANGE` bounds are rejected; use fixed shapes or bucket.
- No non-zero buffer-view arguments. Views with offset 0 work (`.assign` to a full buffer);
  offset views raise. The memory planner is disabled for TPU, which removes the usual arena
  views, but explicit sliced views still need an offset parameter.
- Kernel parameters must have the buffer's dtype. Reinterpreting a buffer inside a kernel
  (`bitcast` view) is rejected; do the bitcast as a separate tinygrad op instead.
- Single device (`TPU:0`). Multi-chip TPU (v3-8, v5e-8, etc.) needs PJRT multi-device
  executables and `ALLREDUCE` lowering to collectives.
- One XLA compile per distinct kernel shape at first execution (~0.1-0.9 s for matmul on
  v5e1); compiled executables are cached in-process only. A persistent cache via
  `Client.serialize_executable` / `deserialize_executable` is the next obvious win.
- `Ops.IF`, `Ops.STACK`, `Ops.BARRIER` and nested `CALL`s in a kernel are not lowered.
- fp8/f64 are excluded from the renderer's supported dtypes.

## Files

- `tinygrad/renderer/stablehlo.py`: StableHLO emission from the scheduled kernel (graph-target
  renderer via `Renderer.lower_sink`).
- `tinygrad/runtime/ops_tpu.py`: PJRT client, typed buffer allocator, program execution.
- `tinygrad/codegen/__init__.py`: `lower_sink` hook before linearization.
- `tinygrad/renderer/__init__.py`: `TinyELF` carries `slots`/`outs` for functional runtimes.
- `tinygrad/codegen/memory.py`: TPU excluded from arena planning.
- `tinygrad/device.py`, `tinygrad/uop/ops.py`, `tinygrad/engine/realize.py`: `BufferSpec.dtype`
  propagation.

## Reproduce

```sh
# off-TPU, CPU PJRT plugin
TPU_PLATFORM=cpu DEV=TPU PARALLEL=0 python -c "from tinygrad import Tensor; print((Tensor.ones(8,8)@Tensor.ones(8,8)).numpy())"

# on a TPU VM
DEV=TPU python extra/tpu/bench_tpu.py
```
