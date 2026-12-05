from __future__ import annotations
import ctypes
from dataclasses import dataclass, replace
from typing import Literal, Mapping

from tinygrad.runtime.autogen import capabilities as _tables

Version = tuple[int, int, int]

@dataclass(frozen=True)
class Feature:
  name: str
  core: Version | None = None
  aliases: tuple[str, ...] = ()
  bits: tuple[str, ...] = ()
  glsl: tuple[int, int] | None = None

  def present(self, version:Version, extensions:frozenset[str], bits:frozenset[str], glsl:tuple[int, int]|None=None) -> bool:
    if self.glsl is not None and (glsl is None or glsl < self.glsl): return False
    if self.bits and not all(b in bits for b in self.bits): return False
    return (self.core is not None and version >= self.core) or any(a in extensions for a in self.aliases)

def _features(table:dict) -> dict[str, Feature]:
  return {name: Feature(name, tuple(v["core"]) if v["core"] is not None else None, tuple(v["aliases"]), tuple(v.get("bits", ())),
                        tuple(v["glsl"]) if v.get("glsl") is not None else None) for name, v in table.items()}

GL_FEATURES = _features(_tables.GL_FEATURES)
VK_FEATURES = _features(_tables.VK_FEATURES)

@dataclass(frozen=True)
class Tier:
  name: str
  required: frozenset[str]
  renderer: str
  min_version: Version = (0, 0, 0)

GL_TIERS = (
  Tier("compute", frozenset({"compute", "ssbo"}), "GLComputeRenderer", (4, 3, 0)),
  Tier("image", frozenset({"image_load_store"}), "GLImageRenderer", (4, 2, 0)),
  Tier("texel", frozenset({"texel_fetch", "fbo", "r32ui"}), "GLTexelRenderer", (3, 3, 0)),
  Tier("float", frozenset({"texture_float", "fbo", "color_buffer_float"}), "GLFloatRenderer", (2, 1, 0)),
)
VK_TIERS = (Tier("coopmat", frozenset({"cooperative_matrix", "coopmat_shape"}), "VulkanCoopMatRenderer", (1, 0, 0)),
            Tier("compute", frozenset({"compute"}), "VulkanProgram", (1, 0, 0)))

def v3(v:tuple[int, ...]) -> Version:
  assert 2 <= len(v) <= 3, f"bad version {v}"
  return (v[0], v[1], v[2] if len(v) == 3 else 0)

@dataclass(frozen=True)
class Capabilities:
  api:Literal["gl", "vulkan"]
  version:Version
  vendor:str
  driver:str
  extensions:frozenset[str]
  features:frozenset[str]
  limits:Mapping[str, int]
  quirks:frozenset[str]
  device:str = ""
  tier:str = ""

  def has(self, *names:str) -> bool: return all(n in self.features for n in names)

  def key(self) -> str:
    """Canonical codegen key: stable across extension aliases and enumeration order."""
    limits = ",".join(f"{k}={self.limits[k]}" for k in sorted(self.limits))
    return ";".join((self.api, ".".join(map(str, self.version)), ",".join(sorted(self.features)), limits,
                     self.vendor, self.driver, ",".join(sorted(self.quirks))))

  def __repr__(self) -> str:
    return f"<Capabilities {self.api} {'.'.join(map(str, self.version))} tier={self.tier or 'none'} " \
           f"features={','.join(sorted(self.features))} quirks={','.join(sorted(self.quirks))}>"

def _glsl_version(version:Version) -> tuple[int, int]:
  v = version[:2]
  if v >= (4, 0): return (v[0], v[1] * 10)
  if v == (3, 3): return (3, 30)
  if v == (3, 2): return (1, 50)
  if v == (3, 1): return (1, 40)
  if v == (3, 0): return (1, 30)
  return (1, 20)

def normalize_features(api:Literal["gl", "vulkan"], version:Version, extensions:frozenset[str],
                       bits:frozenset[str]=frozenset(), glsl:tuple[int, int]|None=None) -> frozenset[str]:
  defs = GL_FEATURES if api == "gl" else VK_FEATURES
  glsl = _glsl_version(version) if api == "gl" and glsl is None else glsl
  return frozenset(name for name, f in defs.items() if f.present(version, extensions, bits, glsl))

def select_tier(tiers:tuple[Tier, ...], caps:Capabilities, forced:str|None=None) -> str:
  def ok(t:Tier) -> bool: return caps.version >= t.min_version and t.required <= caps.features
  if forced is not None:
    t = next((t for t in tiers if t.name == forced), None)
    if t is None: raise ValueError(f"unknown tier {forced!r}, choose from {[t.name for t in tiers]}")
    if not ok(t):
      missing = sorted(t.required - caps.features)
      raise ValueError(f"tier {forced!r} needs features {missing or 'none'} and version >= {t.min_version}, got {caps.version}")
    return forced
  return next((t.name for t in tiers if ok(t)), "")

def _vendor_name(vendor_id:int) -> str:
  return {0x10DE:"nvidia", 0x1002:"amd", 0x8086:"intel", 0x13B5:"arm", 0x5143:"qualcomm", 0x1010:"imagination",
          0x106B:"apple"}.get(vendor_id, f"0x{vendor_id:04x}")

def _gl_quirks(vendor:str, renderer:str, version:Version, features:frozenset[str]) -> frozenset[str]:
  low = f"{vendor} {renderer}".lower()
  quirks = set()
  if "mesa" in low: quirks |= {"mesa_fp_reassoc", "mesa_sin_imprecise"}
  if "llvmpipe" in low: quirks |= {"llvmpipe", "llvmpipe_no_subgroup"} if "subgroup" not in features else {"llvmpipe"}
  if "ivb" in low or "hd graphics 4000" in low: quirks.add("mesa_crocus_gl42")
  if "nvidia" in low: quirks.add("nvidia")
  if "amd" in low or "ati" in low: quirks.add("amd")
  if "intel" in low: quirks.add("intel")
  return frozenset(quirks)

def _vk_quirks(vendor:str, device:str, driver:str, features:frozenset[str]) -> frozenset[str]:
  low = f"{vendor} {device} {driver}".lower()
  quirks = set()
  # hasvk and lavapipe are Mesa even when the driver properties query is unavailable on a 1.0 instance
  mesa = "mesa" in low or "llvmpipe" in low or "lavapipe" in low or ("intel" in low and ("ivb" in low or "hd graphics 4000" in low))
  if mesa: quirks |= {"mesa_fp_reassoc", "mesa_sin_imprecise"}
  if "ivb" in low or "hd graphics 4000" in low: quirks.add("mesa_hasvk_incomplete")
  if "llvmpipe" in low or "lavapipe" in low: quirks.add("lavapipe")
  if "moltenvk" in low or "apple" in low: quirks.add("moltenvk_portability")
  if "moltenvk" in low or "apple" in low: quirks.add("moltenvk_push_descriptor_broken")
  if "nvidia" in low: quirks.add("nvidia")
  if "amd" in low: quirks.add("amd")
  return frozenset(quirks)

def build_capabilities(api:Literal["gl", "vulkan"], version:tuple[int, ...], extensions:frozenset[str],
                       bits:frozenset[str]=frozenset(), vendor:str="", driver:str="", device:str="",
                       limits:Mapping[str, int]|None=None, forced_tier:str|None=None,
                       glsl:tuple[int, int]|None=None) -> Capabilities:
  version = v3(version)
  features = normalize_features(api, version, extensions, bits, glsl)
  quirks = _gl_quirks(vendor, driver, version, features) if api == "gl" else _vk_quirks(vendor, device, driver, features)
  caps = Capabilities(api, version, vendor, driver, extensions, features, dict(limits or {}), quirks, device)
  return replace(caps, tier=select_tier(GL_TIERS if api == "gl" else VK_TIERS, caps, forced_tier))

def detect_gl(version:tuple[int, ...], extensions:set[str]|frozenset[str], vendor:str="", renderer:str="",
              limits:Mapping[str, int]|None=None, forced_tier:str|None=None,
              glsl:tuple[int, int]|None=None) -> Capabilities:
  return build_capabilities("gl", version, frozenset(extensions), vendor=vendor, driver=renderer,
                            limits=limits, forced_tier=forced_tier, glsl=glsl)

# **************** Vulkan detection ****************

def _vk_extensions(physical_device) -> frozenset[str]:
  from tinygrad.runtime.autogen import vulkan as vk
  count = ctypes.c_uint32()
  if vk.vkEnumerateDeviceExtensionProperties(physical_device, None, ctypes.byref(count), None) != 0: return frozenset()
  props = (vk.VkExtensionProperties * count.value)()
  if vk.vkEnumerateDeviceExtensionProperties(physical_device, None, ctypes.byref(count), props) != 0: return frozenset()
  return frozenset(bytes(p.extensionName).split(b"\0")[0].decode() for p in props)

def _vk_feature_bits(physical_device, version:Version, extensions:frozenset[str], features2:bool=True) -> frozenset[str]:
  from tinygrad.runtime.autogen import vulkan as vk
  bits:dict[str, bool] = {}

  def collect(obj):
    for name, typ, *_ in obj._real_fields_:
      if name in ("sType", "pNext"): continue
      try: bits[name] = bool(getattr(obj, name))
      except (TypeError, ValueError): pass

  if version >= (1, 1) and features2:
    structs = []
    if version >= (1, 1): structs.append(vk.VkPhysicalDeviceVulkan11Features(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES))
    if version >= (1, 2): structs.append(vk.VkPhysicalDeviceVulkan12Features(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES))
    if version >= (1, 3): structs.append(vk.VkPhysicalDeviceVulkan13Features(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES))
    for ext, (struct_name, stype_name) in _tables.VK_EXT_FEATURE_STRUCTS.items():
      if ext not in extensions: continue
      try: structs.append(getattr(vk, struct_name)(sType=getattr(vk, stype_name)))
      except AttributeError: pass
    f2 = vk.VkPhysicalDeviceFeatures2(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
    prev = f2
    for s in structs:
      prev.pNext = ctypes.cast(ctypes.pointer(s), ctypes.c_void_p); prev = s
    if hasattr(vk, "vkGetPhysicalDeviceFeatures2"): vk.vkGetPhysicalDeviceFeatures2(physical_device, ctypes.byref(f2))
    else: vk.vkGetPhysicalDeviceFeatures2KHR(physical_device, ctypes.byref(f2))
    collect(f2.features)
    for s in structs: collect(s)
  else:
    feats = vk.VkPhysicalDeviceFeatures()
    vk.vkGetPhysicalDeviceFeatures(physical_device, ctypes.byref(feats))
    collect(feats)
  return frozenset(name for name, val in bits.items() if val)

def _vk_driver(physical_device, version:Version, properties2:bool=True) -> str:
  if version >= (1, 2) and properties2:
    from tinygrad.runtime.autogen import vulkan as vk
    dp = vk.VkPhysicalDeviceVulkan12Properties(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES)
    p2 = vk.VkPhysicalDeviceProperties2(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                       pNext=ctypes.cast(ctypes.pointer(dp), ctypes.c_void_p))
    vk.vkGetPhysicalDeviceProperties2(physical_device, ctypes.byref(p2))
    return bytes(dp.driverName).split(b"\0")[0].decode()
  return ""


def _vk_subgroup_size(physical_device, version:Version, properties2:bool=True) -> int:
  if version < (1, 1) or not properties2: return 0
  from tinygrad.runtime.autogen import vulkan as vk
  sp = vk.VkPhysicalDeviceSubgroupProperties(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES)
  p2 = vk.VkPhysicalDeviceProperties2(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                     pNext=ctypes.cast(ctypes.pointer(sp), ctypes.c_void_p))
  vk.vkGetPhysicalDeviceProperties2(physical_device, ctypes.byref(p2))
  return int(sp.subgroupSize)

def _vk_coopmat(physical_device, extensions:frozenset[str], subgroup_size:int) -> dict[str, int]:
  """Pick a subgroup-scope f16/f32 cooperative-matrix shape whose per-lane fragments fit a GLSL vec4."""
  if "VK_KHR_cooperative_matrix" not in extensions or subgroup_size != 32: return {}
  from tinygrad.runtime.autogen import vulkan as vk
  fn = getattr(vk, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR", None)
  if fn is None: return {}
  count = ctypes.c_uint32()
  if fn(physical_device, ctypes.byref(count), None) != 0 or count.value == 0: return {}
  props = (vk.VkCooperativeMatrixPropertiesKHR * count.value)()
  for p in props: p.sType = vk.VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR
  if fn(physical_device, ctypes.byref(count), props) != 0: return {}
  candidates = []
  for p in props:
    if p.AType != vk.VK_COMPONENT_TYPE_FLOAT16_KHR or p.BType != vk.VK_COMPONENT_TYPE_FLOAT16_KHR: continue
    if p.CType != vk.VK_COMPONENT_TYPE_FLOAT32_KHR or p.ResultType != vk.VK_COMPONENT_TYPE_FLOAT32_KHR: continue
    if p.scope != vk.VK_SCOPE_SUBGROUP_KHR or p.MSize == 0 or p.NSize == 0 or p.KSize == 0: continue
    # the renderer stages fragments in vec4, so each operand must have at most four elements per lane
    sizes = (p.MSize * p.KSize, p.KSize * p.NSize, p.MSize * p.NSize)
    if any(s % subgroup_size for s in sizes) or max(s // subgroup_size for s in sizes) > 4: continue
    # A and B must use the same k fragment layout for the shared-memory staging path
    if sizes[0] != sizes[1]: continue
    candidates.append((p.MSize * p.NSize * p.KSize, p))
  if not candidates: return {}
  p = min(candidates, key=lambda x: (x[0], x[1].MSize, x[1].NSize, x[1].KSize))[1]
  return {"coopmat_m": int(p.MSize), "coopmat_n": int(p.NSize), "coopmat_k": int(p.KSize),
          "coopmat_scope": int(p.scope), "coopmat_component_type": int(p.AType), "coopmat_acctype": int(p.CType)}

def detect_vulkan(physical_device, forced_tier:str|None=None, driver:str|None=None, features2:bool=True) -> Capabilities:
  from tinygrad.runtime.autogen import vulkan as vk
  props = vk.VkPhysicalDeviceProperties()
  vk.vkGetPhysicalDeviceProperties(physical_device, ctypes.byref(props))
  api = props.apiVersion
  version = (api >> 22, (api >> 12) & 0x3FF, api & 0xFFF)
  extensions = _vk_extensions(physical_device)
  bits = _vk_feature_bits(physical_device, version, extensions, features2)
  driver = driver if driver is not None else _vk_driver(physical_device, version, features2)
  device = bytes(props.deviceName).split(b"\0")[0].decode()
  lim = props.limits
  limits = {
    "maxComputeWorkGroupCount": tuple(lim.maxComputeWorkGroupCount),
    "maxComputeWorkGroupSize": tuple(lim.maxComputeWorkGroupSize),
    "maxComputeWorkGroupInvocations": lim.maxComputeWorkGroupInvocations,
    "maxComputeSharedMemorySize": lim.maxComputeSharedMemorySize,
    "maxStorageBufferRange": lim.maxStorageBufferRange,
    "minStorageBufferOffsetAlignment": lim.minStorageBufferOffsetAlignment,
    "maxPushConstantsSize": lim.maxPushConstantsSize,
    "maxPerStageDescriptorStorageBuffers": lim.maxPerStageDescriptorStorageBuffers,
  }
  subgroup_size = _vk_subgroup_size(physical_device, version, features2)
  if subgroup_size: limits["subgroup_size"] = subgroup_size
  coopmat = _vk_coopmat(physical_device, extensions, subgroup_size)
  limits.update(coopmat)
  caps = build_capabilities("vulkan", version, extensions, bits, _vendor_name(props.vendorID), driver, device, limits, forced_tier)
  if coopmat:
    caps = replace(caps, features=caps.features | {"coopmat_shape"})
    caps = replace(caps, tier=select_tier(VK_TIERS, caps, forced_tier))
  return caps
