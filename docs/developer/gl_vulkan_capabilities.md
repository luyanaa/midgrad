# GL/Vulkan capability and extension negotiation

Design for handling the version × vendor × extension matrix in the GL and Vulkan backends.

## Current state

Both backends currently decide what to run from a hand-written slice of the API:

- **GL** parses the context version, checks a handful of extension strings, and maps the result to one of four
  tiers (`compute` 4.3+, `image` 4.2+, `texel` 3.3+, `float` 2.1+). The renderer version is hard-coded per tier and
  version-specific calls (`glMemoryBarrier`, `glUniform*ui`, VAOs, FBO entry points) are selected with ad-hoc
  fallbacks.
- **Vulkan** requests core 1.0/1.1 features (`shaderInt64`, `shaderFloat64`) and never enumerates instance/device
  extensions or builds a `VkPhysicalDeviceFeatures2` chain. The GLSL renderer infers capabilities from an `arch`
  string such as `vulkan,1.2,...,i64,f64`.

This works on Mesa hasvk/lavapipe, but it does not scale to other vendors or to extensions that materially change
code generation (16-bit storage, subgroups, cooperative matrices, atomics on floats, timeline semaphores,
descriptor indexing, buffer device address).

## Goals

- Detect **what the device can actually do**, not just the API version.
- Normalize core-promoted extensions and vendor aliases into a stable **feature set**.
- Select a backend tier/renderer from declarative **capability predicates**, never from raw version checks.
- Make feature-dependent code generation explicit, with deterministic fallbacks and clear errors.
- Keep the compile cache key stable and reproducible across devices with the same effective capabilities.
- Encode known driver/vendor bugs as **quirks** with targeted workarounds.
- Expose diagnostics: tier selected, features used, features disabled and why.

## Capability model

```python
@dataclass(frozen=True)
class Capabilities:
  api: Literal["gl", "vulkan"]
  version: tuple[int, int, int]          # e.g. (4, 2, 0), (1, 2, 305)
  vendor: str                            # "mesa", "nvidia", "amd", "apple", ...
  driver: str                            # driver name/version, from the API
  extensions: frozenset[str]             # raw extension strings
  features: frozenset[str]               # canonical, promotion-normalized
  limits: Mapping[str, int]              # only the limits codegen reads
  quirks: frozenset[str]                 # detected driver/vendor workarounds
  tier: str                              # chosen execution tier

  def key(self) -> str:
    # stable, sorted, codegen-relevant; used in Target.arch and compile caches
    ...
```

`features` is the only thing renderers switch on:

```
GL:     compute, ssbo, image_load_store, texture_buffer, fbo, r32ui, float_texture,
        color_buffer_float, int64, fp64, f16, subgroup, atomic_float, shader_clock,
        buffer_storage, direct_state_access, timer_query, debug
Vulkan: storage_buffer_8bit, storage_buffer_16bit, shader_f16, shader_i8, shader_i64,
        shader_f64, atomic_i64, atomic_float, buffer_device_address, descriptor_indexing,
        timeline_semaphore, maintenance4, subgroup, subgroup_size_control,
        cooperative_matrix, integer_dot_product, scalar_block_layout
```

### Detection

**GL** (`GLContext`):

- `glGetString(GL_VERSION)` / `GL_MAJOR_VERSION`, `GL_MINOR_VERSION`.
- `glGetStringi(GL_EXTENSIONS, i)` for 3.0+; `glGetString(GL_EXTENSIONS)` on 2.1.
- `GL_VENDOR` / `GL_RENDERER` / `GL_SHADING_LANGUAGE_VERSION` for vendor and quirk detection.
- Limits only through queries valid on that version (`glGetIntegeri_v` is 3.0+, compute limits only if a compute
  context/extension exists).
- EGL client extensions (`eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS)`) for platform features (surfaceless,
  device selection, image dma-buf for interop).

**Vulkan**:

- Instance API version via `vkEnumerateInstanceVersion`; `vkEnumerateInstanceExtensionProperties`.
- `vkEnumerateDeviceExtensionProperties` on the physical device.
- `VkPhysicalDeviceProperties2` (through `VK_KHR_get_physical_device_properties2` on 1.0) for vendor/device IDs,
  driver version, subgroup size, memory budget, etc.
- `VkPhysicalDeviceFeatures2` with a `pNext` chain for 1.1/1.2/1.3 feature structs. Chain only the structs whose
  `sType` the instance API version or an enabled/queried extension allows. The detector needs a features2-capable
  instance (`VK_KHR_get_physical_device_properties2` or Vulkan 1.1); the backend passes the driver string when it has
  enabled `VK_KHR_driver_properties`/Vulkan 1.2 properties.
- Queue-family properties (compute queue, timestamp valid bits, queue count).

### Normalization and promotion

Never test `GL_ARB_*` or `VK_*_*` directly in a renderer. A single registry maps raw extension/version evidence to
feature names:

```python
Feature("image_load_store", core=(4, 2), aliases=("GL_ARB_shader_image_load_store",
                                                  "GL_EXT_shader_image_load_store"))
Feature("buffer_device_address", core=(1, 2), aliases=("VK_KHR_buffer_device_address",))
Feature("int64", aliases=("GL_ARB_gpu_shader_int64",))
```

The tables should be **generated** from the Khronos registries rather than copied by hand:

- `vk.xml`: extension `depends`, `promotedto`, `obsoletedby`, feature structs; generate the Vulkan table.
- `gl.xml`: `<feature>` blocks per version and `<extension>` aliases; validate the GL aliases against it.

`gl.xml` does not carry extension-promotion metadata, so GL core versions stay curated while every alias is
validated. The generated module is `tinygrad/runtime/autogen/capabilities.py`; `extra/gen_capabilities.py` regenerates
it from pinned `vk.xml`/`gl.xml` revisions. CI checks the generated file is up to date.

GL features also carry a **minimum GLSL version**. Mesa advertises `GL_ARB_compute_shader` on a GL 4.2 context whose
compiler still rejects `#version 430`; extension presence alone is not enough. The generated table therefore stores
`glsl` next to `core`/`aliases`, and normalization checks the reported `GL_SHADING_LANGUAGE_VERSION`.

Representative promotions (verified against the headers, not exhaustive):

| GL feature | Core | Extension alias |
|---|---|---|
| `texture_buffer` | 3.1 | `GL_ARB_texture_buffer_object` |
| `fbo` | 3.0 | `GL_ARB_framebuffer_object`, `GL_EXT_framebuffer_object` |
| `float_texture` | 3.0 | `GL_ARB_texture_float` |
| `color_buffer_float` | 3.0 | `GL_ARB_color_buffer_float` |
| `fp64` | 4.0 | `GL_ARB_gpu_shader_fp64` |
| `gpu_shader5` | 4.0 | `GL_ARB_gpu_shader5` |
| `image_load_store` | 4.2 | `GL_ARB_shader_image_load_store` |
| `atomic_counters` | 4.2 | `GL_ARB_shader_atomic_counters` |
| `compute` / `ssbo` | 4.3 | `GL_ARB_compute_shader`, `GL_ARB_shader_storage_buffer_object` |
| `buffer_storage` | 4.4 | `GL_ARB_buffer_storage` |
| `direct_state_access` | 4.5 | `GL_ARB_direct_state_access` |
| `int64` | — | `GL_ARB_gpu_shader_int64` |
| `subgroup` | — | `GL_KHR_shader_subgroup` (aliases: `GL_ARB_shader_ballot`, `GL_ARB_shader_group_vote`) |
| `atomic_float` | — | `GL_NV_shader_atomic_float` |

| Vulkan feature | Core | Extension |
|---|---|---|
| `get_physical_device_properties2`, `16bit_storage`, `maintenance1/2/3`, `variable_pointers` | 1.1 | `VK_KHR_*` |
| `8bit_storage`, `shader_f16`, `shader_i8`, `shader_i64`, `shader_f64`, `atomic_i64`, `buffer_device_address`, `descriptor_indexing`, `timeline_semaphore`, `shader_float_controls` | 1.2 | `VK_KHR_*` / `VK_EXT_*` |
| `synchronization2`, `maintenance4`, `copy_commands2`, `subgroup_size_control`, `integer_dot_product` | 1.3 | `VK_KHR_*` / `VK_EXT_*` |
| `cooperative_matrix`, `atomic_float`, `shader_clock` | — | `VK_KHR_*` / `VK_EXT_*` |

Some features are *not* integer-gated: `shaderInt64` is a `VkPhysicalDeviceFeatures` bit even though
`VK_KHR_shader_atomic_int64` is a device extension. The registry entry must therefore list both the extension
evidence and the feature bit name; the detector requires both.

### Vendor and driver quirks

Quirks are detected from `(api, vendor, driver, device, version)` and are **explicitly named**. They change codegen
or test expectations, not correctness of the capability model.

| Quirk | Evidence | Effect |
|---|---|---|
| `mesa_hasvk_incomplete` | Mesa hasvk on Ivy Bridge | Vulkan 1.2 reported but no 8/16-bit storage, no i64/f64; use packed words + dtype decomposition |
| `mesa_fp_reassoc` | Mesa GL/Vulkan | `(x+C)-C` may be reassociated; tests skip the libm-precision case, or codegen inserts a bitcast barrier when required |
| `mesa_sin_imprecise` | Mesa GL/Vulkan | sin/cos differ from libm; dtype tests skip transcendental precision, or use a software polynomial when f64 exists |
| `mesa_crocus_gl42` | Mesa crocus, Ivy Bridge | GL 4.2 max, no GLSL 4.30; compute tier unavailable, image tier is the highest |
| `llvmpipe_no_subgroup` | llvmpipe | no subgroup ops; fall back to shared memory |
| `lavapipe_native_i64` | lavapipe | native i64 path currently has test failures; prefer `EMULATED_DTYPES=long` until fixed |
| `moltenvk_portability` | MoltenVK | `VK_KHR_portability_subset`; no geometry/tessellation; limited formats |
| `nvidia_*`, `radv_*`, `intel_anv_*` | vendor ID | cooperative matrix / subgroup / atomic-float availability and workarounds |

The quirk table is data, not code. Each entry carries a short reason, a mitigation, and (when possible) a test.

## Tier and renderer selection

Tiers become declarative descriptors with *required* and *preferred* features:

```python
GL_TIERS = [
  Tier("compute", required={"compute", "ssbo"}, renderer=GLComputeRenderer),
  Tier("image",   required={"image_load_store"}, renderer=GLImageRenderer),
  Tier("texel",   required={"texel_fetch", "fbo", "r32ui"}, renderer=GLTexelRenderer),
  Tier("float",   required={"texture_float", "fbo", "color_buffer_float"}, renderer=GLFloatRenderer),
]
```

Selection is the first tier whose required features are present, in priority order. `GL_TIER`/`VULKAN_TIER`
force a tier, but the forced tier is still validated against the capability set and produces a diagnostic on failure.
Optional features produce renderer traits, not tier changes:

```python
GLTraits(packed_storage=not has("storage_16bit"),
         native_i64=has("int64"), native_f64=has("fp64"),
         subgroup=has("subgroup"), image_atomics=has("image_load_store"),
         precise_float=not has("mesa_fp_reassoc"))
```

The renderer receives the traits through `Target.arch` (canonical capability key) and never reads a raw extension
string. Codegen differences are localized to:

- GLSL `#version` and `#extension` lines (require only what is used; enable optional extensions).
- storage element type and load/store helpers (packed words vs native 16-bit);
- dtype support in `supported_dtypes` (fall back to tinygrad decomposition);
- matmul/WMMA path (cooperative matrix only when present);
- barriers and memory model (subgroup/shared fallbacks).

For Vulkan, the enabled `VkPhysicalDeviceFeatures2` chain is derived from the same features; no feature is enabled
unless it is both supported and needed. Extension entry points are resolved through `vkGetInstanceProcAddr` /
`vkGetDeviceProcAddr`; the autogen bindings stay, but dispatch is capability-gated.

## Cache and diagnostics

- `Target.arch` becomes a canonical key: `api;version;feature1,feature2,...;limit=...;vendor;driver;quirks`.
  Only codegen-relevant data is included. Sorted sets make the key independent of enumeration order.
- Cache the *effective* key, not the raw extension list: two drivers exposing different unions of extensions but the
  same features share compiled kernels.
- `Device[DEFAULT].caps` exposes the `Capabilities` object. `DEBUG=1` prints tier, features, and disabled features;
  `enumerate_devices_str` prints the chosen tier and the first missing requirement of higher tiers.
- `GL_DISABLE_EXT` / `VK_DISABLE_EXT` (comma-separated) force-disable features for testing fallbacks; a feature
  required by the forced tier then fails with a precise message.

## Test matrix

1. **Pure unit tests** with synthetic capability sets: promotion, aliases, tier predicates, forced-tier validation,
   canonical keys (order stability, no raw extension leakage).
2. **Selection tests** for every known device class: hasvk, lavapipe, crocus 4.2, llvmpipe 4.5, Mesa 3.3/2.1
   overrides, NVIDIA/AMD/mobile profiles as data.
3. **Fallback tests**: disable 16-bit storage -> packed storage; disable int64 -> pair decomposition; disable
   subgroup -> shared memory; disable image load/store -> texel tier; disable compute -> image/texel tier.
   Each test asserts the selected tier and a correct numeric result.
4. **Driver matrix on real devices** where available:
   `VK_ICD_FILENAMES` (hasvk, lavapipe), `LIBGL_ALWAYS_SOFTWARE=1`, `MESA_GL_VERSION_OVERRIDE=4.2/3.3/2.1COMPAT`.
5. **Cache-key tests**: same features from different alias sets produce the same key; quirks and driver family change
   it when they change codegen.
6. **CI**: capability tables are regenerated from pinned `gl.xml`/`vk.xml`; a dirty diff fails the job.

## Rollout

1. Add `tinygrad/runtime/support/capabilities.py` (dataclasses, registry, GL/Vulkan detectors) and generated
   promotion tables with unit tests. No behavior change; log the detected caps.
2. Switch the GL tier predicates and the Vulkan feature enablement to the registry; keep the current tests green.
3. Add trait-driven codegen fallbacks (packed vs native 16-bit, subgroup, cooperative matrix, atomic float) and
   vendor quirks.
4. Add diagnostics, forced-feature env knobs, and the multi-driver CI matrix.

## Open questions

- Should quirk detection use driver version ranges (fragile) or a probe (compile a tiny shader/allocate a small
  buffer) plus a versioned allowlist? Prefer probe + allowlist.
- Do we expose capabilities as a first-class `Target` field instead of encoding them in `arch`? `Target` is used for
  cache keys; a structured field would be cleaner but touches every backend. The canonical `arch` string is the
  minimal-risk path.
- Cooperative matrix support needs a SPIR-V capability and a separate tiling layout; it should be its own tier
  descriptor, not a boolean trait, when it lands.
