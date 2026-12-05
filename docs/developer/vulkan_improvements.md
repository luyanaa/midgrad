# Vulkan backend: what to borrow from ncnn

Research notes for the next Vulkan iterations, based on `../ncnn` (commit `f8cd618e`, "prefer device-only memory for
discrete gpu weights"). The goal is to close the gap between the current simple backend and a production compute
runtime, while keeping tinygrad's buffer/program model.

## Current backend

- `tinygrad/runtime/ops_vulkan.py`
  - one `VkBuffer` + `VkDeviceMemory` per allocation, always `HOST_VISIBLE | HOST_COHERENT`;
  - one compute queue, one command buffer + fence per `Program.__call__`, submitted immediately;
  - descriptor set cached by `(program, buffer handles)`, pool reset on buffer free;
  - pipeline per `Program`, push constants for offsets/scalars, local size baked into GLSL;
  - one global `VkMemoryBarrier` before/after every dispatch;
  - no timestamps (wait returns CPU time), no transfer queue, no staging, no suballocation, no pipeline cache.
- `tinygrad/renderer/vulkan.py`
  - GLSL compute, packed 32-bit word storage, 8/16-bit RMW, dtype decomposition;
  - glslang compile at runtime with tinygrad's disk cache.

This is correct on hasvk/lavapipe, but per-dispatch submission and host-visible storage leave a lot on the table,
especially on discrete GPUs.

## ncnn architecture survey

ncnn's Vulkan runtime is a useful reference because it targets mobile/desktop GPUs with the same constraints
(no cooperative launch, vendor extensions, limited memory).

### Command submission: `VkCompute` (`ncnn/src/command.cpp`)

- `VkComputePrivate` owns **two command pools/buffers**: compute and upload, with fences and four semaphores
  (`compute_compute`, `upload_upload`, `compute_upload`, `upload_compute`).
- `record_*` appends deferred `record` structs (copy, bind pipeline, bind descriptor sets, push constants, dispatch,
  barriers); `flush_records` replays them into the command buffer. The fast path with
  `VK_KHR_push_descriptor` records directly.
- `record_pipeline` walks the shader bindings, inserts **per-buffer barriers** via `barrier_readwrite` and
  `barrier_readonly`, then binds pipeline/descriptors/push constants and dispatches.
- `VkBufferMemory`/`VkImageMemory` carry mutable `access_flags`, `stage_flags`, `image_layout`, `command_refcount`;
  barriers are emitted only when the state requires it.
- `submit_and_wait` ends the command buffer, submits with a fence, waits, and drains upload/download chains.
- `VkTransfer` has a dedicated upload path and queue, separate from compute.
- Timestamps use `vkCmdWriteTimestamp` and a query pool.

### Memory: `ncnn/src/allocator.cpp`, `allocator.h`

- `VkBlobAllocator` (16 MiB blocks): suballocates ranges from large `VkBuffer`/`VkDeviceMemory` blocks, aligned to
  `bufferOffsetAlignment`, `memoryMapAlignment`, `nonCoherentAtomSize`, and robustness2 storage alignment.
  Memory type is chosen device-local first, with a host-visible fallback.
- `VkWeightAllocator` (8 MiB blocks): device/host tiers, optional disk-backed weights, memory limits, and
  `finalize_weights`; recent commits prefer device-only memory for discrete GPUs.
- `VkStagingAllocator`: host-visible/coherent/cached staging with a size-compare reuse ratio (0.75); flush/invalidate
  ranges use `nonCoherentAtomSize`.
- `VkAllocator::find_memory_index(required, preferred, preferred_not)` selects memory types declaratively.
- Images track layout and are destroyed only after recorded commands complete (`command_refcount`).

### Pipelines: `ncnn/src/pipelinecache.cpp`, `gpu.cpp`

- `PipelineCache` maps a digest of `(SPIR-V, specializations, local size, subgroup size)` to a
  `{shader module, descriptor layout, pipeline layout, pipeline, descriptor update template}` artifact.
- On-disk cache header includes vendor/device/API/driver/device name/driver name/UUID, so stale caches are rejected.
- `create_pipeline` uses `VkSpecializationInfo` for shader constants; `create_pipeline_layout` handles push constants.
- Shaders use `layout(constant_id = ...)` for shape constants and local size (`src/layer/vulkan/shader/*.comp`).
- Adreno needs `LocalSizeId` (`OpSpecConstant` + `OpExecutionModeId`), which ncnn injects into SPIR-V.
- Optional required subgroup size via `VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT`.
- `VK_KHR_push_descriptor` and descriptor update templates avoid descriptor-set churn.

### Feature negotiation: `ncnn/src/gpu.cpp`

- Extensive `GpuInfo`: `VK_KHR_8bit_storage`, `16bit_storage`, `shader_float16_int8`, `cooperative_matrix`,
  `push_descriptor`, subgroup properties, image storage, robustness2, memory properties.
- `VkPhysicalDeviceFeatures2` chain enables only supported features; queue families for compute and transfer are
  selected separately; device creation enables the queried feature structs.

## Gap analysis

| Area | ncnn | Current tinygrad Vulkan | Impact | Effort |
|---|---|---|---|---|
| Dispatch batching | one command buffer per `VkCompute`, deferred records, semaphores | one submit per `Program.__call__` | High (CPU overhead, queue stalls) | Medium |
| Memory | device-local blob allocator + staging + transfer queue | host-visible per allocation | High on discrete GPUs | Medium |
| Pipeline cache | persistent `VkPipelineCache` + artifact digest | none (pipeline per Program) | Medium (startup, JIT) | Low |
| Specialization | local size/shape via `constant_id` | baked into GLSL | Medium (pipeline reuse) | Low |
| Barriers | per-buffer access/stage tracking | global memory barrier per dispatch | Medium | Medium |
| Descriptors | push descriptors, update templates, pooled sets | set cache + pool reset on free | Medium | Low |
| Timestamps | query pool + `timestampPeriod` | CPU wall time | Low (profiling) | Low |
| Features | 8/16-bit, subgroup, coop matrix, push descriptor | packed words, no subgroup/coop | High on capable GPUs | High |
| Queueing | compute + transfer queues | one compute queue | Medium | Medium |
| Weight memory | device/host/disk tiers | all host-visible | Medium | Medium |
| Validation | validation/debug paths | none | Medium (correctness) | Low |

## Recommended roadmap

### P0: batching, device memory, pipeline cache

**1. Deferred command buffer (`VulkanQueue`)**

- Keep one open compute command buffer per device (or per queue). `Program.__call__` records
  bind/push/barrier/dispatch into it and returns immediately.
- Flush (end + submit + fence) on `synchronize`, `wait=True`, `_copyin/_copyout`, descriptor pool exhaustion, or when
  the command buffer reaches a size limit. Reuse command buffers/fences in a ring; update the timeline on flush.
- Insert per-buffer barriers from a small state table on `BufferStorage` (`access`, `stage`) instead of the global
  barrier. Reads use `SHADER_READ`, writes `SHADER_WRITE`; host copies use `HOST_WRITE/HOST_READ` and staging.
- Hold strong references to buffers/descriptor sets used by an in-flight command buffer; recycle after the fence.
- This mirrors ncnn `VkCompute` without adopting ncnn's deferred-record vector; direct recording is simpler for
  tinygrad because the command buffer is reset only after a fence.
- Alternative: implement tinygrad's HCQ `pm_encode` path (like CL/CUDA) later. A device-level queue is the smaller
  step and preserves the current `Program` contract.

**2. Device-local block allocator + staging**

- `VulkanAllocator` gets two pools:
  - `device`: `VkBuffer` blocks (16 MiB) with `DEVICE_LOCAL` memory, suballocated on
    `bufferOffsetAlignment`/`nonCoherentAtomSize`/robustness2 alignment; used for storage buffers.
  - `staging`: `HOST_VISIBLE | HOST_COHERENT` blocks (or host-cached) for upload/download.
- `_alloc` picks device-local when available and the buffer is not `host/cpu_access`; otherwise host-visible.
- `_copyin`: map staging, memcpy, `vkCmdCopyBuffer` to device buffer, barrier, submit/flush.
  `_copyout`: `vkCmdCopyBuffer` to staging, barrier to `HOST_READ`, submit, wait, memcpy.
- Integrated GPUs (hasvk) expose device-local host-visible memory; the same code path can avoid a copy when
  `DEVICE_LOCAL | HOST_VISIBLE` exists.
- Track block/offset in `BufferStorage.meta`; `_offset` returns `(block buffer, offset)`; descriptors bind the block
  at an aligned offset and push the remainder to the shader (already supported).
- Use a transfer queue when the device exposes a separate one; otherwise reuse the compute queue with semaphores.
- Fall back to the current per-allocation host-visible path if device-local allocation fails.

**3. Pipeline cache + specialization constants**

- Create a `VkPipelineCache` per device; optionally seed/serialize it to tinygrad's cache dir, keyed by the Phase 1
  `Capabilities.key()` + device UUID/driver. Validate the header on load.
- Cache pipelines by a digest of `(SPIR-V hash, specialization values, local size, subgroup size, pipeline layout)`.
- Emit `layout(constant_id = ...) const uint ...` for local size (and later shape constants); fill
  `VkSpecializationInfo` at pipeline creation. This lets one SPIR-V module serve multiple local sizes and makes the
  cache key explicit.
- Add the `LocalSizeId` path only when needed for Adreno-style drivers; hasvk/lavapipe accept the standard
  `LocalSize` execution mode.

### P1: descriptors, timestamps, features

- **Descriptor layouts**: cache `VkDescriptorSetLayout` by signature; allocate sets from per-command-buffer pools;
  use `VK_KHR_push_descriptor` when available; use `VkDescriptorUpdateTemplate` to update sets in one call.
  Remove the current "reset the whole pool on buffer free" behavior.
- **Timestamps**: query pool per command buffer; `vkCmdWriteTimestamp` around dispatches; `vkGetQueryPoolResults`
  with `WAIT`; multiply by `limits.timestampPeriod`. Return real GPU time for `wait=True` and feed PROFILE.
- **Capabilities integration**: use Phase 1 `detect_vulkan`; enable `VkPhysicalDeviceFeatures2` chain for
  `storageBuffer16BitAccess`, `storageBuffer8BitAccess`, `shaderFloat16`, `shaderInt8`, `shaderInt64`,
  `shaderFloat64`, `shaderBufferInt64Atomics`, `bufferDeviceAddress`, `descriptorIndexing`, `timelineSemaphore`,
  `maintenance4`, `subgroupSizeControl`, `cooperativeMatrix` when present. Keep packed-word fallbacks for hasvk.
- **Subgroup**: query `VkPhysicalDeviceSubgroupProperties`; expose `subgroup`/`subgroup_size` to the renderer; use
  subgroup reductions when the renderer supports them.
- **Memory/queue details**: `find_memory_index(required, preferred, preferred_not)`; select separate transfer
  queue; non-coherent flush/invalidate with `nonCoherentAtomSize`; robustness2 alignment when enabled.

### P2: tensor cores, images, memory tiers

- **Cooperative matrix** (`VK_KHR_cooperative_matrix`): add a tensor-core path in the renderer and a separate tier
  trait; use `VkPhysicalDeviceCooperativeMatrixPropertiesKHR` to pick M/N/K and scope. This is the Vulkan analogue
  of tinygrad's WMMA backends.
- **Image path**: optional `VkImage` storage for texture-friendly ops (ncnn has both buffer and image shaders);
  only worth it if a workload shows an SSBO disadvantage.
- **Weight memory tiers**: device/host/disk like ncnn's `VkWeightAllocator`; lower priority for tinygrad because the
  scheduler already controls buffer lifetime.
- **Validation/stress**: run with `VK_LAYER_KHRONOS_validation` on lavapipe/hasvk; add a stress test that batches
  many dispatches with aliasing/views/copies and checks barriers and descriptor lifetime.

## Measurement plan

- CPU submission overhead: 1k small dispatches with and without batching (`wait=False`, then one `synchronize`).
- End-to-end: `test/test_tiny.py`, `test/runtime/test_dtype_alu.py` on hasvk and lavapipe; compare before/after.
- Memory: count `vkAllocateMemory`/`vkCreateBuffer` for a model-like sequence; measure upload/download throughput.
- Pipeline: cold vs warm startup with the pipeline cache; count `vkCreateComputePipelines`.
- Discrete GPU (if available): compare host-visible vs device-local + staging for a 1024x1024 matmul and a
  memory-bound elementwise chain.
- Profiling: timestamp queries vs CPU wall time; validate the timeline/fence accounting.

## Risks and open questions

- hasvk is incomplete (no 8/16-bit storage, no int64/f64); every new feature needs a fallback and a test on
  hasvk/lavapipe.
- Deferred submission + allocator reuse is the highest-risk change: a missed barrier or a buffer freed while a
  command buffer is in flight is a use-after-free. Use fences, timeline gating, and validation runs.
- Descriptor set lifetime with batching: prefer push descriptors or per-command-buffer pools; never reset a pool
  while a submission is in flight.
- Pipeline cache portability: include device UUID/driver/API in the cache key; reject corrupted caches (ncnn has a
  driver bug workaround for corrupted online caches).
- Device-local + staging on integrated GPUs can be slower than host-visible; choose based on memory properties and
  benchmark both.
- `VK_KHR_cooperative_matrix` shapes/scopes vary by vendor; expose it as a tier/trait only after the Phase 1
  capability registry can describe it.

## Implementation status (P0/P1)

The P0/P1 roadmap above is implemented in `tinygrad/runtime/ops_vulkan.py`:

- **Batching**: `VulkanQueue` records dispatches into reusable command buffers with a fence ring, flushes on
  `synchronize`/`wait`/host copies/record limits, updates the timeline on flush, and inserts per-buffer
  access/stage barriers.
- **Memory**: `VulkanAllocator` uses 16 MiB device-local and host-visible blocks with aligned suballocation,
  host-visible staging for non-mappable device memory, `vkCmdCopyBuffer` transfers, and a transfer queue when the
  device exposes a separate family.
- **Pipelines**: a persistent `VkPipelineCache` keyed by the Phase 1 capability key/device UUID, shared pipeline
  artifacts keyed by SPIR-V/local size/pipeline layout digest, and `local_size_*_id` specialization constants.
- **Descriptors**: cached descriptor set layouts, per-command-buffer descriptor pools, `VK_KHR_push_descriptor` when
  available, and `VkDescriptorUpdateTemplate` for the fallback path.
- **Timestamps**: query pools with `vkCmdWriteTimestamp`; `wait=True` returns GPU time.
- **Capabilities**: `detect_vulkan` drives the `VkPhysicalDeviceFeatures2` chain and enables the supported
  extensions/features, with the packed-word/host-visible fallbacks retained for hasvk.

Tests live in `test/device/vulkan/test_vulkan.py` and cover batching, allocator blocks/alignment, staging copies,
transfer copies, pipeline cache hits/serialization, specialization, timestamps, descriptors, the update-template
fallback, and capability/fallback behavior.

## P2 status and ncnn mapping

ncnn's Vulkan backend is a useful reference for the parts tinygrad does not already have: `VkCompute` records a
command stream with explicit barriers, `VkWeightAllocator` tiers weight storage, `VkImageMat` is a parallel image
storage path, and its `*_cm.comp` shaders use `coopMatLoad`/`coopMatMulAdd`/`coopMatStore`. We reused those patterns
where they fit tinygrad's direct-recording scheduler:

- **Cooperative matrix**: `detect_vulkan` now queries `VkPhysicalDeviceCooperativeMatrixPropertiesKHR` and selects a
  subgroup-scope F16/F32 shape whose per-lane A/B/C fragments fit a GLSL vec4. `VK_TIERS` exposes a `coopmat` tier.
  `VulkanCoopMatRenderer` stages tinygrad's per-lane `Ops.WMMA` fragments through workgroup memory, calls the
  cooperative-matrix builtins, and scatters the accumulator back. The 8x8x16 path is gated on `subgroup=32`; devices
  without a usable shape keep the normal `VulkanRenderer`. Shader compilation is tested on every device; the numeric
  matmul test is skipped when the device has no cooperative matrix.
- **Image storage**: `VulkanAllocator` can allocate a `VK_FORMAT_R32_SFLOAT` storage image and perform
  `vkCmdCopyBufferToImage`/`vkCmdCopyImageToBuffer` with explicit layout transitions. The shader-side `imageLoad`/
  `imageStore` path is implemented for float images. Automatic `IMAGE=1` rewriting is deliberately not enabled for
  Vulkan yet: tinygrad's image transform is built around 4-wide `SHRINK` loads, while the Vulkan renderer still has a
  scalar packed-word memory path; enabling it without a vectorized image load/store implementation regresses ordinary
  kernels. The experimental image copy path also did not produce reliable image-to-buffer readback on hasvk/lavapipe,
  so it is not exposed as a supported tier or test. ncnn only benefits from images on tile GPUs with texture-cache
  pressure; hasvk and lavapipe do not show that pressure, so this remains an opt-in follow-up rather than a default tier.
- **Weight tiers**: ncnn's disk-backed `VkWeightAllocator` exists because ncnn owns model-file lifetimes. In tinygrad
  the scheduler owns buffer lifetimes and weights are ordinary buffers, so a disk tier would duplicate the scheduler
  and break device-neutral Buffer semantics. The existing device/host block allocator already provides the useful
  device-local plus host-visible staging tiers; no separate weight allocator is added.
- **Validation/stress**: `test_stress_views_copies` exercises batching, suballocated views, overlapping Tensor
  assignments, and buffer copies. The Nix `vulkan-validation-layers` package was installed and the loader found
  `VkLayer_khronos_validation`, but that build links against Nix glibc 2.44 while the system `~/tgvenv` Python runs
  against glibc 2.41, so the layer cannot be loaded in this environment. The stress test passes on hasvk without it;
  run the same test under a matching Nix Python/loader to enable validation.

P2 tests live in `test/device/vulkan/test_vulkan.py`: cooperative-matrix shader compilation, capability/tier gating,
optional numeric matmul, image allocation/copy, and the view/copy stress test.

### Local MoltenVK validation

On macOS, MoltenVK 1.4.3 is available as `/usr/local/lib/libMoltenVK.dylib` and is loaded with
`VULKAN_PATH=/usr/local/lib/libMoltenVK.dylib`. The first local run exposed a real portability issue: MoltenVK
advertises `VK_KHR_push_descriptor` but dispatches using the push-descriptor path returned zeros, and the full Vulkan
suite crashed inside `vkQueueSubmit`. `detect_vulkan` now marks Apple/MoltenVK as `moltenvk_push_descriptor_broken`,
and the runtime excludes `VK_KHR_push_descriptor` for that driver; the descriptor-set/update-template path is used
instead. After that fix, local MoltenVK results are:

```text
test/test_tiny.py + test/device/vulkan + test/runtime/test_dtype_alu.py
82 passed, 23 skipped, 16 subtests passed
```

The remaining dtype skips are MoltenVK/Metal floating-point reassociation and NaN-propagation differences, not
dispatch failures.
