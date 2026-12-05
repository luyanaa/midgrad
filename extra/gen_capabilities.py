#!/usr/bin/env python3
"""Generate tinygrad/runtime/autogen/capabilities.py from the Khronos registries.

The feature list below is curated (the registries do not carry the exact codegen policy), but every extension
alias, Vulkan promotion and Vulkan feature bit is validated against the pinned XML.  Run this script after
updating the pinned registry revisions.
"""
from __future__ import annotations
import argparse, pathlib, urllib.request
import xml.etree.ElementTree as ET

VK_URL = "https://raw.githubusercontent.com/KhronosGroup/Vulkan-Headers/v1.4.309/registry/vk.xml"
GL_URL = "https://raw.githubusercontent.com/KhronosGroup/OpenGL-Registry/6af574a14089ccfee87efe230ebcdd8742859813/xml/gl.xml"

# name: (core version or None, extension aliases)
GL_FEATURES = {
  "texture_buffer": ((3, 1), ("GL_ARB_texture_buffer_object",), None),
  "fbo": ((3, 0), ("GL_ARB_framebuffer_object", "GL_EXT_framebuffer_object"), None),
  "texture_float": ((3, 0), ("GL_ARB_texture_float",), None),
  "color_buffer_float": ((3, 0), ("GL_ARB_color_buffer_float",), None),
  "texel_fetch": ((3, 0), (), (1, 30)),
  "r32ui": ((3, 0), (), (1, 30)),
  "timer_query": ((3, 3), ("GL_ARB_timer_query",), None),
  "fp64": ((4, 0), ("GL_ARB_gpu_shader_fp64",), (4, 0)),
  "gpu_shader5": ((4, 0), ("GL_ARB_gpu_shader5",), (4, 0)),
  "image_load_store": ((4, 2), ("GL_ARB_shader_image_load_store",), (4, 20)),
  "atomic_counters": ((4, 2), ("GL_ARB_shader_atomic_counters",), None),
  "compute": ((4, 3), ("GL_ARB_compute_shader",), (4, 30)),
  "ssbo": ((4, 3), ("GL_ARB_shader_storage_buffer_object",), (4, 30)),
  "debug": ((4, 3), ("GL_KHR_debug",), None),
  "buffer_storage": ((4, 4), ("GL_ARB_buffer_storage",), None),
  "direct_state_access": ((4, 5), ("GL_ARB_direct_state_access",), None),
  "int64": (None, ("GL_ARB_gpu_shader_int64",), (4, 0)),
  "subgroup": (None, ("GL_KHR_shader_subgroup", "GL_ARB_shader_ballot", "GL_ARB_shader_group_vote"), (4, 30)),
  "atomic_float": (None, ("GL_NV_shader_atomic_float",), (4, 20)),
  "shader_clock": (None, ("GL_ARB_shader_clock",), (4, 20)),
}

# name: (extension aliases, feature bits, explicit core when the extension list cannot supply one)
VK_FEATURES = {
  "compute": ((), (), (1, 0)),
  "subgroup": ((), (), (1, 1)),
  "storage_buffer_16bit": (("VK_KHR_16bit_storage",), ("storageBuffer16BitAccess",), None),
  "storage_buffer_8bit": (("VK_KHR_8bit_storage",), ("storageBuffer8BitAccess",), None),
  "shader_f16": (("VK_KHR_shader_float16_int8",), ("shaderFloat16",), None),
  "shader_i8": (("VK_KHR_shader_float16_int8",), ("shaderInt8",), None),
  "shader_i64": ((), ("shaderInt64",), (1, 0)),
  "shader_f64": ((), ("shaderFloat64",), (1, 0)),
  "atomic_i64": (("VK_KHR_shader_atomic_int64",), ("shaderBufferInt64Atomics",), None),
  "atomic_float": (("VK_EXT_shader_atomic_float",), ("shaderBufferFloat32Atomics",), None),
  "buffer_device_address": (("VK_KHR_buffer_device_address",), ("bufferDeviceAddress",), None),
  "descriptor_indexing": (("VK_EXT_descriptor_indexing",), ("descriptorIndexing",), None),
  "timeline_semaphore": (("VK_KHR_timeline_semaphore",), ("timelineSemaphore",), None),
  "maintenance4": (("VK_KHR_maintenance4",), (), None),
  "subgroup_size_control": (("VK_EXT_subgroup_size_control",), ("subgroupSizeControl",), None),
  "cooperative_matrix": (("VK_KHR_cooperative_matrix",), ("cooperativeMatrix",), None),
  "integer_dot_product": (("VK_KHR_shader_integer_dot_product",), ("shaderIntegerDotProduct",), None),
  "scalar_block_layout": (("VK_EXT_scalar_block_layout",), ("scalarBlockLayout",), None),
  "shader_clock": (("VK_KHR_shader_clock",), ("shaderSubgroupClock",), None),
}

# extension: (feature struct, sType constant) for bits that are not in a core feature struct
VK_EXT_FEATURE_STRUCTS = {
  "VK_KHR_shader_atomic_int64": ("VkPhysicalDeviceShaderAtomicInt64Features", "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES"),
  "VK_EXT_shader_atomic_float": ("VkPhysicalDeviceShaderAtomicFloatFeaturesEXT", "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT"),
  "VK_KHR_cooperative_matrix": ("VkPhysicalDeviceCooperativeMatrixFeaturesKHR", "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR"),
  "VK_KHR_shader_clock": ("VkPhysicalDeviceShaderClockFeaturesKHR", "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR"),
  "VK_EXT_subgroup_size_control": ("VkPhysicalDeviceSubgroupSizeControlFeatures", "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES"),
}

def load(url:str, path:str|None) -> ET.Element:
  if path: return ET.parse(path).getroot()
  with urllib.request.urlopen(url) as r: return ET.fromstring(r.read())

def v3(v) -> tuple[int, ...] | None: return None if v is None else tuple(v)
def version_from_name(name:str, prefix:str) -> tuple[int, int]:
  return tuple(int(x) for x in name.removeprefix(prefix).split("_"))[:2]  # type: ignore[return-value]

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--vk-xml"); ap.add_argument("--gl-xml")
  ap.add_argument("-o", "--output", default=str(pathlib.Path(__file__).parent.parent / "tinygrad/runtime/autogen/capabilities.py"))
  args = ap.parse_args()

  vk = load(VK_URL, args.vk_xml)
  gl = load(GL_URL, args.gl_xml)

  gl_exts = {e.get("name"): e.get("supported", "") for e in gl.findall("./extensions/extension")}
  for name, (_, aliases, _) in GL_FEATURES.items():
    for a in aliases:
      if a not in gl_exts: raise SystemExit(f"GL feature {name}: unknown extension {a}")
      if not ({"gl", "glcore"} & set(gl_exts[a].split("|"))): raise SystemExit(f"GL feature {name}: {a} is not a desktop GL extension ({gl_exts[a]})")

  vk_exts = {e.get("name"): e.get("promotedto") for e in vk.findall("./extensions/extension")}
  vk_feature_bits = {m.findtext("name") for t in vk.findall("./types/type[@category='struct']") if "Features" in (t.get("name") or "")
                     for m in t.findall("member")}
  vk_structs = {t.get("name") for t in vk.findall("./types/type[@category='struct']")}

  vk_out = {}
  for name, (aliases, bits, explicit_core) in VK_FEATURES.items():
    cores = []
    for a in aliases:
      if a not in vk_exts: raise SystemExit(f"VK feature {name}: unknown extension {a}")
      if (p := vk_exts[a]): cores.append(version_from_name(p, "VK_VERSION_"))
    for b in bits:
      if b not in vk_feature_bits: raise SystemExit(f"VK feature {name}: unknown feature bit {b}")
    core = min(cores) if cores else explicit_core
    vk_out[name] = {"core": v3(core), "aliases": aliases, "bits": bits}

  for ext, (struct, stype) in VK_EXT_FEATURE_STRUCTS.items():
    if ext not in vk_exts: raise SystemExit(f"VK extension {ext} not in registry")
    if struct not in vk_structs: raise SystemExit(f"VK struct {struct} not in registry")
    if stype not in {e.get("name") for e in vk.iter("enum")}: raise SystemExit(f"VK sType {stype} not in registry")

  lines = [
    "# generated by extra/gen_capabilities.py; do not edit",
    f"# vk.xml: {VK_URL}",
    f"# gl.xml: {GL_URL}",
    "",
    "GL_FEATURES = {",
    *[f"  {name!r}: {{'core': {v3(core)!r}, 'aliases': {aliases!r}, 'glsl': {v3(glsl)!r}}}," for name, (core, aliases, glsl) in GL_FEATURES.items()],
    "}",
    "",
    "VK_FEATURES = {",
    *[f"  {name!r}: {data!r}," for name, data in vk_out.items()],
    "}",
    "",
    "VK_EXT_FEATURE_STRUCTS = {",
    *[f"  {ext!r}: {value!r}," for ext, value in VK_EXT_FEATURE_STRUCTS.items()],
    "}",
    "",
  ]
  pathlib.Path(args.output).write_text("\n".join(lines))
  print(f"wrote {args.output} ({len(lines)} lines)")

if __name__ == "__main__": main()
