# GL backend

The GL runtime is a version-tiered OpenGL backend. It creates a surfaceless EGL context, picks the best tier
for that context, and can be forced with `GL_TIER=compute|image|texel|float` (`fragment` means the best non-compute tier).

| Tier | Context | Execution | Storage |
|------|---------|-----------|---------|
| `compute` | GL 4.3+ | compute shader + SSBO | `uint[]` packed words |
| `image` | GL 4.2+ | fragment shader + image load/store | `R32UI` 2D images |
| `texel` | GL 3.3+ | fragment shader, `texelFetch` reads | `R32UI` 2D textures, color attachment output |
| `float` | GL 2.1+ | fragment shader, `texture2D` reads | `RGBA32F` textures, `gl_FragData` output |

## Compute tier

The rendered GLSL uses one SSBO per buffer and a uniform for each scalar parameter. The scheduler's global ids are
dispatched with `glDispatchCompute`. Local memory and atomics are available. This is the only tier that is a real
compute shader.

## Image tier

GL 4.2 has image load/store but no compute shaders. One fragment is one invocation; reads and writes go through
`layout(r32ui) uniform uimage2D` buffers with `imageLoad` / `imageStore` / `imageAtomic*`. Scatter and packed 8/16-bit
stores work, so the tier supports the same kernels as the compute tier.

## Texel tier

GL 3.3 has no image load/store. Buffers are 2D `R32UI` textures read with `texelFetch`. Each fragment writes the
single output word to an `R32UI` color attachment. This requires the store index to be the flattened global id and
exactly one output buffer per kernel. 8/16-bit and 64-bit dtypes are not supported because a word cannot be updated
with atomics; the renderer rejects them.

## Float tier

GL 2.1 predates integer textures and bitwise GLSL. Buffers are `RGBA32F` textures with one float per texel and
output goes through `gl_FragData[0]`. Only float32 kernels are supported. Bit shifts, masks, and bitcasts are rewritten
to arithmetic where possible; unsupported kernels raise a clear error.

The float tier needs `ARB_texture_float`, `EXT_framebuffer_object` (or `ARB_framebuffer_object`), and
`ARB_color_buffer_float`. It requests a compatibility context, since 2.1 has no core profile.

## macOS / GLFW fallback

macOS has no EGL. If `libEGL` is unavailable, `GLContext` falls back to a hidden GLFW window and resolves GL entry
points through `glfwGetProcAddress` (GLFW 3.5 is installed locally; the GLAD headers in `~/Downloads` are not needed
because the backend already declares its constants and ctypes signatures). Apple's native OpenGL implementation tops
out at 4.1 core, so the available tiers are `texel` (3.3) and `float` (2.1); `compute` and `image` correctly fail to
create a context.

Local Apple A18 Pro results (Python 3.15 venv):

```text
GL_TIER=texel: test_tiny.py  15 passed, 7 skipped; test/device/gl  6 passed
GL_TIER=float: test_tiny.py  13 passed, 9 skipped; test/device/gl  5 passed, 1 skipped
test/runtime/test_dtype_alu.py: skipped on both fragment tiers
```

The supported cases are elementwise float32/int32, `gemm`, views/copies, and batched dispatches in `test/device/gl`.
The skips are the documented texel/float limitations: half storage (`test_hgemm`), multi-dimensional store indices
(`test_mnist`, `test_symbolic`), constant/scatter stores (`test_random`), and bool/narrow-dtype ALU memory. These are
backend tier constraints, not context-creation failures; use the Mesa compute/image tiers on Linux for those tests.

## Hardware notes

On the Ivy Bridge test machine (Mesa 25.0.7, hasvk) desktop GL tops out at 4.2: requesting a 4.3 core context returns
`EGL_BAD_MATCH`, and the GLSL compiler reports "GLSL 4.30 is not supported." The 4.2 image tier runs on the hardware;
the 3.3/2.1 shaders were exercised with `MESA_GL_VERSION_OVERRIDE=3.3` and `MESA_GL_VERSION_OVERRIDE=2.1COMPAT`.
llvmpipe provides GL 4.5 and runs the compute tier.

Test commands:

```sh
DEV=GL python3 -m pytest test/test_tiny.py                     # picks image on GL 4.2, compute on 4.3+
GL_TIER=texel DEV=GL python3 -m pytest test/test_tiny.py       # 3.3 path
GL_TIER=float DEV=GL python3 -m pytest test/test_tiny.py       # 2.1 path
GL_TIER=compute DEV=GL python3 -m pytest test/test_tiny.py     # 4.3 path
```

## Texel performance tuning

The texel tier now creates one framebuffer object per texture at allocation time instead of attaching the output
texture, setting draw buffers, and checking completeness on every dispatch. The VAO is also bound once per draw.
Measured locally on the Apple A18 Pro (GL 4.1, texel tier):

| workload | before | after |
|---|---:|---:|
| 1M float add | 1.21 ms | 1.13 ms |
| 100×1K add, one sync | 0.43 ms/op | 0.385 ms/op |
| 512 matmul | 5.70 ms / 47 GFLOPS | 3.02 ms / 89 GFLOPS |

`GL_TEX_WIDTH` selects the texture row width (default 1024). Wider rows can help bandwidth-bound elementwise work
(4096 reached ~0.94 ms for the 1M add in one run), but increased the 512 matmul time in the same sweep; 1024 is the
balanced default and remains overridable for specific workloads. The remaining texel ceiling is the fragment-shader
execution model: one invocation per output word, no local workgroups, and a flat store index requirement.

## Coverage matrix

Coverage was checked with the local Apple GL 4.1 context, and with Mesa GL 4.2/4.5 on the Linux test machine for the
tiers the Apple context cannot create. The shared runtime subset is the 12 files around arange/assign/buffer/call/
const-folding/export/function/jit/pickle/setitem/tensor-variable/symbolic-ops; the full `test/runtime` collection needs
optional torch/safetensors dependencies that are not present in this environment.

| tier | environment | `test_tiny.py` + `test/device/gl` | shared runtime subset | example |
|---|---|---:|---:|---|
| compute | llvmpipe GL 4.5 (`LIBGL_ALWAYS_SOFTWARE=1 GL_TIER=compute`) | 25 passed, 3 skipped | 410 passed, 0 failed, 23 skipped, 9 xfailed | `beautiful_mnist.py STEPS=1` passed |
| image | hasvk GL 4.2 (`DEV=GL`) | 25 passed, 3 skipped | 408 passed, 0 failed, 25 skipped, 9 xfailed | `beautiful_mnist.py STEPS=1` passed |
| texel | Apple GL 4.1 | 21 passed, 7 skipped | 228 passed, 204 failed, 25 skipped, 9 xfailed | `beautiful_mnist.py` fails at the flat-store check |
| float | Apple GL 2.1 | 18 passed, 10 skipped | 151 passed, 283 failed, 25 skipped, 9 xfailed | not suitable (float32-only) |

The texel/float failures are the documented fragment-tier limits: non-flat store indices, reading and writing the same
buffer in one kernel, and bool/8/16-bit memory. They are expected capability failures rather than context or dispatch
failures. The `test/runtime/test_dtype_alu.py` suite is skipped on the local fragment tiers; on the Mesa tiers it is
`50 passed, 15 skipped, 16 subtests passed` for both compute and image.

Fixes found during this coverage pass:
- GL target archives now use `x` width/group-count separators instead of `:`; exported targets no longer fail
  `Target.parse` with "too many ':'".
- GL compute SSBO allocations round the backing size up to a 32-bit word, fixing 8/16-bit atomic stores for buffers
  whose length is not a multiple of four.
- GL compute now passes int64/uint64 scalars through `glUniform1i64ARB`/`glUniform1ui64ARB` when available.
- Per-texture FBO caching covers texel/float output and avoids per-dispatch attachment/check overhead.

Remaining coverage limits:
- The full `test/runtime` collection is blocked by missing optional dependencies (torch CUBLAS and safetensors), not
  by GL.
- Native Apple OpenGL 4.1 cannot create compute or image tier contexts; those paths are covered on Mesa.
- Fragment tiers cannot cover arbitrary scatter/multi-dimensional store kernels; those tests should be considered
  unsupported rather than missing tests in the fragment path.
