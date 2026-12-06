from __future__ import annotations
import functools, os, shutil, subprocess, tempfile
from tinygrad.dtype import DType, dtypes, AddrSpace
from tinygrad.helpers import ceildiv, getenv, prod, Target, is_image_shape
from tinygrad.renderer import Compiler, CompileError
from tinygrad.renderer.cstyle import CStyleLanguage, base_rewrite, pm_narrow_uint, wmma_args
from tinygrad.uop.ops import Ops, PatternMatcher, UPat, UOp
from tinygrad.renderer.tc import TensorCore

# storage is packed into 32-bit words, so 8/16-bit dtypes need no storage extensions
def word_count(dtype:DType, numel:int) -> int: return ceildiv(dtype.itemsize * numel, 4)

def push_constant_layout(params:tuple[tuple[int, AddrSpace, DType], ...]) -> tuple[dict[int, int], dict[int, int], int]:
  """Returns (buffer byte offset member -> offset, scalar slot -> offset, total size)."""
  boffs:dict[int, int] = {}
  soffs:dict[int, int] = {}
  off = 0
  for slot, addrspace, dt in params:
    if addrspace is AddrSpace.ALU:
      # push constants are 32-bit words, a smaller scalar still occupies one
      sz = max(dt.itemsize, 4)
      off = (off + sz - 1) // sz * sz
      soffs[slot] = off
      off += sz
    else:
      off = (off + 3) // 4 * 4
      boffs[slot] = off
      off += 4
  return boffs, soffs, off

def scalar_type(dt:DType) -> str:
  if dt == dtypes.bool: return "bool"
  if dt == dtypes.float64: return "double"
  if dt == dtypes.int64: return "int64_t"
  if dt == dtypes.uint64: return "uint64_t"
  if dt == dtypes.float: return "float"
  if dt == dtypes.int32: return "int"
  if dt == dtypes.uint32: return "uint"
  if dt in (dtypes.int8, dtypes.int16): return "int"
  if dt in (dtypes.uint8, dtypes.uint16): return "uint"
  if dt in (dtypes.float16, dtypes.bfloat16): return "float"
  raise NotImplementedError(f"no GLSL scalar type for {dt}")

def vector_type(dt:DType, n:int) -> str:
  if n == 1: return scalar_type(dt)
  assert n in (2, 3, 4), f"GLSL has no {n}-wide vectors"
  if dt == dtypes.float64: return f"dvec{n}"
  if dt == dtypes.int64: return f"i64vec{n}"
  if dt == dtypes.uint64: return f"u64vec{n}"
  if dt in (dtypes.float, dtypes.float16, dtypes.bfloat16): return f"vec{n}"
  if dt in (dtypes.int32, dtypes.int8, dtypes.int16): return f"ivec{n}"
  if dt in (dtypes.uint32, dtypes.uint8, dtypes.uint16): return f"uvec{n}"
  if dt == dtypes.bool: return f"bvec{n}"
  raise NotImplementedError(f"no GLSL vector type for {dt}[{n}]")

class VulkanCompiler(Compiler):
  def __init__(self, arch:str):
    self.arch = arch
    self.bin = (getenv("VULKAN_GLSLANG", "") or shutil.which("glslangValidator") or shutil.which("glslang") or
                next((p for p in (os.path.expanduser("~/.local/bin/glslangValidator"), "/usr/bin/glslangValidator") if os.path.isfile(p)), ""))
    # vulkan1.1 is the baseline the backend requires, newer targets only change validation of the spv
    self.target_env = "vulkan1.2" if any(x in arch.split(",") for x in ("1.2", "1.3")) else "vulkan1.1"
    super().__init__(f"compile_vulkan_{arch}")

  def compile(self, src:str) -> bytes:
    if not self.bin: raise CompileError("glslangValidator not found, install glslang-tools or set VULKAN_GLSLANG")
    with tempfile.TemporaryDirectory() as td:
      spv = os.path.join(td, "shader.spv")
      with open(cf := os.path.join(td, "shader.comp"), "w") as f: f.write(src)
      r = subprocess.run([self.bin, "-V", "--target-env", self.target_env, "-S", "comp", "-o", spv, cf],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
      if r.returncode != 0: raise CompileError((r.stdout + r.stderr).decode() + "\n" + src)
      with open(spv, "rb") as f: return f.read()

class VulkanRenderer(CStyleLanguage):
  device = "VULKAN"
  # these are the Vulkan minimums, the device opens with its real limits in arch
  global_max = (65535, 65535, 65535)
  local_max = (128, 128, 64)
  shared_max = 16384
  supports_float4 = False
  has_local = True
  has_shared = True
  code_for_workitem = {"g": lambda x: f"int(gl_WorkGroupID.{'xyz'[int(x)]})", "l": lambda x: f"int(gl_LocalInvocationID.{'xyz'[int(x)]})"}
  barrier = "memoryBarrierShared(); barrier();"
  infinity = "uintBitsToFloat(0x7f800000u)"
  nan = "uintBitsToFloat(0x7fc00000u)"
  extra_matcher = pm_narrow_uint
  # GLSL % is undefined for negative operands, trunc modulo is a - b*(a/b)
  # negate floats by flipping the sign bit, a lowered 0-x loses the sign of zero
  code_for_op = {**CStyleLanguage.code_for_op, Ops.TRUNCMOD: lambda a,b,dtype: f"({a}-({b})*({a}/{b}))",
    Ops.NEG: lambda x,dtype: f"uintBitsToFloat(floatBitsToUint({x})^0x80000000u)" if dtype == dtypes.float else
                             f"uint64BitsToDouble(doubleBitsToUint64({x})^0x8000000000000000UL)" if dtype == dtypes.float64 else f"(-{x})",
    # GLSL division by zero is undefined, preserve the sign when the divisor is zero
    Ops.RECIP: lambda x,dtype: (f"(({x})==0.0f?uintBitsToFloat(0x7f800000u|(floatBitsToUint({x})&0x80000000u)):(1.0f/({x})))"
                                if dtype == dtypes.float else f"(1.0/({x}))")}
  type_map = {dtypes.void: "void", dtypes.bool: "bool", dtypes.i8: "int", dtypes.u8: "uint", dtypes.i16: "int", dtypes.u16: "uint",
              dtypes.i32: "int", dtypes.u32: "uint", dtypes.i64: "int64_t", dtypes.u64: "uint64_t", dtypes.f16: "float", dtypes.bf16: "float",
              dtypes.f32: "float", dtypes.f64: "double"}

  version = "#version 450"

  def make_compiler(self, target:Target) -> Compiler: return VulkanCompiler(target.arch)
  def buf_offset_expr(self, slot:int) -> str: return f"pc.b{slot}_off"

  def __init__(self, target:Target):
    super().__init__(target)
    parts = target.arch.split(",")
    self.feats = {p for p in parts[1:] if "=" not in p and p}
    for p in parts[1:]:
      if p.startswith("wg="):
        try: self.local_max = tuple(int(x) for x in p[3:].replace("x", ":").split(":"))
        except ValueError: pass
      if p.startswith("smem="):
        try: self.shared_max = int(p[5:])
        except ValueError: pass
      if p.startswith("gcount="):
        try: self.global_max = tuple(int(x) for x in p[7:].split(":"))
        except ValueError: pass
      if p.startswith("tw="):
        try: self.tex_width = int(p[3:])
        except ValueError: pass
    self.compiler = self.make_compiler(target)

  def supported_dtypes(self) -> set[DType]:
    ret = {dtypes.bool, dtypes.int8, dtypes.uint8, dtypes.int16, dtypes.uint16, dtypes.int32, dtypes.uint32, dtypes.float}
    if "i64" in self.feats: ret |= {dtypes.int64, dtypes.uint64}
    if "f64" in self.feats and "i64" in self.feats: ret.add(dtypes.float64)
    return ret

  def _render_dtype(self, dtype:DType, sz:int=1, addrspace=AddrSpace.REG, mutable=True, override_ptr=False, shape=None):
    return vector_type(dtype, sz) + ("*" if (addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL) or override_ptr) else "")

  def render_type(self, u:UOp) -> str:
    return ("precise " if u.dtype in (dtypes.float, dtypes.float64) else "") + vector_type(u.dtype, u.max_numel())

  def render_cast(self, u:UOp, val:str) -> str:
    dt, n = u.dtype, u.max_numel()
    if n > 1: return f"{vector_type(dt, n)}({val})"
    if dt == dtypes.bool: return f"bool({val})"
    if dt == dtypes.uint8: return f"(uint({val}) & 0xFFu)"
    if dt == dtypes.uint16: return f"(uint({val}) & 0xFFFFu)"
    if dt == dtypes.int8: return f"(int((uint({val}) & 0xFFu) << 24u) >> 24)"
    if dt == dtypes.int16: return f"(int((uint({val}) & 0xFFFFu) << 16u) >> 16)"
    return f"{scalar_type(dt)}({val})"

  def render_buffer(self, x:UOp):
    if x.addrspace is AddrSpace.LOCAL: return f"shared uint {self[x]}[{word_count(x.dtype, x.max_numel())}];"
    # a register buffer is a private array
    return f"{scalar_type(x.dtype)} {self[x]}[{x.max_numel()}];"

  def render_index(self, x:UOp, buf:UOp, idx:UOp):
    if buf.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL, AddrSpace.REG): return f"{self[buf]}[{self[idx]}]"
    return super().render_index(x, buf, idx)

  # the byte address of an element, the view offset of a global buffer lives in a push constant
  def _byte_addr(self, ctx, bidx:UOp) -> tuple[str, UOp, int]:
    buf, idx = bidx.src[0], bidx.src[1]
    isz = bidx.dtype.itemsize
    addr = f"(uint({ctx[idx]}) * {isz}u)"
    if buf.addrspace is AddrSpace.GLOBAL: addr = f"({addr} + {self.buf_offset_expr(buf.arg.slot)})"
    return addr, buf, isz

  # load/write a value out of a packed 32-bit word buffer
  def render_mem_load(self, ctx, bidx:UOp) -> str:
    if not is_image_shape(bidx.src[0]._shape): assert bidx.max_numel() == 1, "packed GLSL memory only supports scalar accesses"
    if bidx.src[0].addrspace is AddrSpace.REG: return f"{ctx[bidx.src[0]]}[{ctx[bidx.src[1]]}]"
    if is_image_shape(bidx.src[0]._shape):
      coord = f"ivec2({ctx[bidx.src[2]]}, {ctx[bidx.src[1]]})" if len(bidx.src) == 3 else f"ivec2({ctx[bidx.src[1]]})"
      return f"imageLoad(img{bidx.src[0].arg.slot}, {coord}).x"
    name, dt = ctx[bidx.src[0]], bidx.dtype
    addr, _, isz = self._byte_addr(ctx, bidx)
    word, shift = f"({addr} >> 2)", f"(({addr} & 3u) * 8u)"
    if isz == 4:
      if dt == dtypes.float: return f"uintBitsToFloat({name}[{word}])"
      if dt == dtypes.int32: return f"int({name}[{word}])"
      if dt == dtypes.uint32: return f"{name}[{word}]"
    elif isz == 8:
      if dt == dtypes.float64: return f"packDouble2x32(uvec2({name}[{word}], {name}[({word}) + 1u]))"
      if dt in (dtypes.int64, dtypes.uint64):
        bits = f"(uint64_t({name}[{word}]) | (uint64_t({name}[({word}) + 1u]) << 32u))"
        return f"int64_t({bits})" if dt == dtypes.int64 else bits
    elif isz == 2:
      bits = f"(({name}[{word}] >> {shift}) & 0xFFFFu)"
      if dt == dtypes.uint16: return bits
      if dt == dtypes.int16: return f"(int({bits} << 16u) >> 16)"
      if dt == dtypes.float16: return f"unpackHalf2x16(uvec2({name}[{word}], 0u))[{shift} == 16u ? 1 : 0]"
    elif isz == 1:
      bits = f"(({name}[{word}] >> {shift}) & 0xFFu)"
      if dt == dtypes.uint8: return bits
      if dt == dtypes.int8: return f"(int({bits} << 24u) >> 24)"
      if dt == dtypes.bool: return f"({bits} != 0u)"
    raise NotImplementedError(f"no GLSL memory load for {dt}")

  def render_mem_store(self, ctx, bidx:UOp, val:str) -> str:
    if not is_image_shape(bidx.src[0]._shape): assert bidx.max_numel() == 1, "packed GLSL memory only supports scalar accesses"
    if bidx.src[0].addrspace is AddrSpace.REG: return f"{ctx[bidx.src[0]]}[{ctx[bidx.src[1]]}] = {val};"
    if is_image_shape(bidx.src[0]._shape):
      assert bidx.dtype == dtypes.float, "Vulkan image storage is float-only"
      coord = f"ivec2({ctx[bidx.src[2]]}, {ctx[bidx.src[1]]})" if len(bidx.src) == 3 else f"ivec2({ctx[bidx.src[1]]})"
      return f"imageStore(img{bidx.src[0].arg.slot}, {coord}, vec4({val}, 0.0, 0.0, 0.0));"
    name, dt = ctx[bidx.src[0]], bidx.dtype
    addr, _, isz = self._byte_addr(ctx, bidx)
    word, shift = f"({addr} >> 2)", f"(({addr} & 3u) * 8u)"
    if isz == 4:
      bits = f"floatBitsToUint({val})" if dt == dtypes.float else f"uint({val})"
      return f"{name}[{word}] = {bits};"
    if isz == 8:
      bits = val
      if dt == dtypes.float64: low, high = f"(unpackDouble2x32({bits}).x)", f"(unpackDouble2x32({bits}).y)"
      elif dt in (dtypes.int64, dtypes.uint64): low, high = f"uint(uint64_t({bits}))", f"uint(uint64_t({bits}) >> 32u)"
      else: raise NotImplementedError(f"no GLSL memory store for {dt}")
      return f"{{ {name}[{word}] = {low}; {name}[({word}) + 1u] = {high}; }}"
    if isz in (1, 2):
      mask = "0xFFu" if isz == 1 else "0xFFFFu"
      bits = f"(uint({val}) & {mask})"
      return f"{{ atomicAnd({name}[{word}], ~({mask} << {shift})); atomicAdd({name}[{word}], {bits} << {shift}); }}"
    raise NotImplementedError(f"no GLSL memory store for {dt}")

  def render_bitcast(self, ctx, x:UOp) -> str:
    val, (fdt, tdt) = ctx[x.src[0]], (x.src[0].dtype, x.dtype)
    if fdt == tdt: return val
    if fdt.itemsize == tdt.itemsize == 4:
      if fdt == dtypes.float and tdt == dtypes.int32: return f"floatBitsToInt({val})"
      if fdt == dtypes.float and tdt == dtypes.uint32: return f"floatBitsToUint({val})"
      if fdt == dtypes.int32 and tdt == dtypes.float: return f"intBitsToFloat({val})"
      if fdt == dtypes.uint32 and tdt == dtypes.float: return f"uintBitsToFloat({val})"
      if fdt == dtypes.int32 and tdt == dtypes.uint32: return f"uint({val})"
      if fdt == dtypes.uint32 and tdt == dtypes.int32: return f"int({val})"
    if fdt.itemsize == tdt.itemsize == 8:
      if fdt == dtypes.float64 and tdt in (dtypes.int64, dtypes.uint64):
        bits = f"(uint64_t(unpackDouble2x32({val}).x) | (uint64_t(unpackDouble2x32({val}).y) << 32u))"
        return f"int64_t({bits})" if tdt == dtypes.int64 else bits
      if fdt in (dtypes.int64, dtypes.uint64) and tdt == dtypes.float64:
        return f"packDouble2x32(uvec2(uint(uint64_t({val})), uint(uint64_t({val}) >> 32u)))"
      if fdt == dtypes.int64 and tdt == dtypes.uint64: return f"uint64_t({val})"
      if fdt == dtypes.uint64 and tdt == dtypes.int64: return f"int64_t({val})"
    if fdt.itemsize == tdt.itemsize == 2:
      if tdt == dtypes.int16: return f"(int((uint({val}) & 0xFFFFu) << 16u) >> 16)"
      if tdt == dtypes.uint16: return f"(uint({val}) & 0xFFFFu)"
      if tdt == dtypes.float16: return f"unpackHalf2x16(uvec2(uint({val}) & 0xFFFFu, 0u)).x"
    if fdt.itemsize == tdt.itemsize == 1:
      if tdt == dtypes.int8: return f"(int((uint({val}) & 0xFFu) << 24u) >> 24)"
      if tdt == dtypes.uint8 or tdt == dtypes.bool: return f"(uint({val}) & 0xFFu)"
    # smaller types share the 32-bit arithmetic path, a widening bitcast zero extends and a narrowing one truncates
    if tdt.itemsize > fdt.itemsize: return f"{scalar_type(tdt)}({val})" if tdt != dtypes.bool else f"({val} != 0)"
    return f"({scalar_type(tdt)}({val}) & {(1 << (8*tdt.itemsize))-1}u)"

  @functools.cached_property
  def string_rewrite(self) -> PatternMatcher: return PatternMatcher([
    # GLSL bools are not integers, constants must be bool literals
    (UPat.cvar("c").cast(dtypes.bool), lambda ctx,c: "true" if c.val else "false"),
    # GLSL has no bitwise operators on bool
    (UPat(Ops.AND, dtypes.bool, name="x"), lambda ctx,x: f"({ctx[x.src[0]]} && {ctx[x.src[1]]})"),
    (UPat(Ops.OR, dtypes.bool, name="x"), lambda ctx,x: f"({ctx[x.src[0]]} || {ctx[x.src[1]]})"),
    (UPat(Ops.XOR, dtypes.bool, name="x"), lambda ctx,x: f"({ctx[x.src[0]]} != {ctx[x.src[1]]})"),
    (UPat(Ops.CMPLT, src=(UPat(dtype=dtypes.bool), UPat(dtype=dtypes.bool)), name="x"),
     lambda ctx,x: f"(int({ctx[x.src[0]]}) < int({ctx[x.src[1]]}))"),
    (UPat(Ops.LOAD, src=(UPat((Ops.INDEX, Ops.SHRINK), name="bidx"),)),
     lambda ctx,bidx: ctx.render_mem_load(ctx, bidx) if bidx.src[0].addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL, AddrSpace.REG) else None),
    (UPat(Ops.LOAD, src=(UPat((Ops.INDEX, Ops.SHRINK), name="bidx"), UPat.var("var"), UPat.var("gate"))),
     lambda ctx,bidx,var,gate: f"({ctx[gate]} ? {ctx.render_mem_load(ctx, bidx)} : {ctx[var]})"
     if bidx.src[0].addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL, AddrSpace.REG) else None),
    (UPat(Ops.STORE, src=(UPat((Ops.INDEX, Ops.SHRINK), name="bidx"), UPat.var("var"))),
     lambda ctx,bidx,var: ctx.render_mem_store(ctx, bidx, ctx[var]) if bidx.src[0].addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL, AddrSpace.REG) else None),
    (UPat(Ops.STACK, name="x"), lambda ctx,x: f"{vector_type(x.dtype, x.max_numel())}({', '.join(ctx[y] for y in x.src)})"),
    (UPat(Ops.BITCAST, name="x"), lambda ctx,x: ctx.render_bitcast(ctx, x)),
    (UPat.cvar("c").cast(dtypes.double), lambda ctx,c: ctx.nan if c.val != c.val else
      f"uint64BitsToDouble(0x{'fff0000000000000' if c.val < 0 else '7ff0000000000000'}UL)" if c.val in (float('inf'), float('-inf')) else f"{c.val}lf"),
    (UPat.cvar("c").cast(dtypes.uint64), lambda ctx,c: f"{c.val}UL"),
    (UPat.cvar("c").cast(dtypes.int64), lambda ctx,c: f"{c.val}L"),
  ]) + base_rewrite

  def render_kernel(self, function_name:str, kernel:list[str], bufs:list[tuple[str, tuple[UOp, bool]]], uops:list[UOp], prefix=None) -> str:
    params = sorted(((name, u, mutable) for name, (u, mutable) in bufs), key=lambda x: x[1].arg.slot)
    boffs, soffs, pcs = push_constant_layout(tuple((u.arg.slot, u.addrspace, u.dtype) for _, u, _ in params))

    pc_members, ssbos, aliases = [], [], []
    for name, u, mutable in params:
      if u.addrspace is AddrSpace.ALU:
        ty = scalar_type(u.dtype)
        pc_members.append(f"  layout(offset={soffs[u.arg.slot]}) {'uint' if u.dtype == dtypes.bool else ty} {name};")
        aliases.append(f"  bool {name} = pc.{name} != 0u;" if u.dtype == dtypes.bool else f"  {ty} {name} = pc.{name};")
      elif is_image_shape(u._shape):
        pc_members.append(f"  layout(offset={boffs[u.arg.slot]}) uint b{u.arg.slot}_off;")
        ssbos.append(f"layout(binding={u.arg.slot}, r32f) uniform image2D img{u.arg.slot};")
      else:
        pc_members.append(f"  layout(offset={boffs[u.arg.slot]}) uint b{u.arg.slot}_off;")
        ssbos.append(f"layout(std430, binding={u.arg.slot}) {'' if mutable else 'readonly '}buffer VB{u.arg.slot} {{ uint {name}[]; }};")

    local_decls = [line.strip() for line in kernel if line.strip().startswith("shared ")]
    kernel = [line for line in kernel if not line.strip().startswith("shared ")]

    ext = ["#extension GL_ARB_gpu_shader_int64 : require"] if "i64" in self.feats else []
    if "f64" in self.feats: ext.append("#extension GL_ARB_gpu_shader_fp64 : require")
    prg = "\n".join([self.version, *ext,
                     "layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;",
                     "layout(push_constant, std430) uniform TGPC {", *pc_members, "} pc;",
                     *ssbos, *local_decls, *(prefix if isinstance(prefix, list) else [prefix] if prefix else []),
                     f"void main() {{", *aliases, *kernel, "}"])
    return prg


class VulkanCoopMatRenderer(VulkanRenderer):
  """Subgroup cooperative-matrix WMMA path.

  tinygrad's WMMA op carries per-lane fragments, while VK_KHR_cooperative_matrix consumes a whole
  subgroup tile.  Stage each lane's fragment through workgroup memory, run coopMatLoad/MulAdd/Store,
  then scatter the accumulator back to the per-lane fragment.  This is the same staging pattern ncnn
  uses for its *_cm shaders, but kept behind the normal Ops.WMMA contract.
  """
  float4 = "vec4"
  version = "\n".join([
    "#version 450",
    "#extension GL_KHR_memory_scope_semantics : require",
    "#extension GL_EXT_shader_explicit_arithmetic_types : require",
    "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require",
    "#extension GL_KHR_shader_subgroup_basic : require",
    "#extension GL_KHR_cooperative_matrix : require",
  ])

  def __init__(self, target:Target):
    super().__init__(target)
    parts = target.arch.split(",")
    self.coopmat = next((p[8:] for p in parts if p.startswith("coopmat=")), "")
    self.subgroup_size = next((int(p[9:]) for p in parts if p.startswith("subgroup=")), 0)
    if not self.coopmat or self.subgroup_size != 32:
      raise RuntimeError("cooperative matrix renderer needs coopmat= and subgroup=32")
    shape = tuple(int(x) for x in self.coopmat.split("x")[:3])
    if shape not in ((8, 8, 8), (8, 8, 16)):
      raise RuntimeError(f"unsupported cooperative matrix shape {shape}")
    self.coopmat_shape = shape
    # A/B/C fragments are vec4/vec4/vec2 for 8x8x16 and vec2/vec2/vec2 for 8x8x8.
    self.tensor_cores = [self._make_tensor_core(shape)]
    # Two subgroups of scratch; keep the workgroup small enough that gl_SubgroupID indexes it.
    self.local_max = (2 * self.subgroup_size, 1, 1)
    self.shared_max = max(self.shared_max, 4096)

  @staticmethod
  def _make_tensor_core(shape:tuple[int, int, int]) -> TensorCore:
    n, m, k = shape
    if (n, m, k) == (8, 8, 16):
      return TensorCore(dtype_in=dtypes.half, dtype_out=dtypes.float,
        frag_a=(("m0", "m1", "m2", "k0", "k1"), ("k2", "k3")),
        frag_b=(("n0", "n1", "n2", "k0", "k1"), ("k2", "k3")),
        frag_c=(("n0", "n1", "n2", "m0", "m1"), ("m2",)))
    return TensorCore(dtype_in=dtypes.half, dtype_out=dtypes.float,
      frag_a=(("m0", "m1", "m2", "k0", "k1"), ("k2",)),
      frag_b=(("n0", "n1", "n2", "k0", "k1"), ("k2",)),
      frag_c=(("n0", "n1", "n2", "m0", "m1"), ("m2",)))

  def supported_dtypes(self) -> set[DType]:
    return super().supported_dtypes() | {dtypes.half}

  @property
  def string_rewrite(self) -> PatternMatcher:
    return PatternMatcher([
      (UPat(Ops.WMMA, name="x"),
       lambda ctx,x: f"{self._wmma_name(x)}({ctx[x.src[0]]}, {ctx[x.src[1]]}, {ctx[x.src[2]]})"),
    ]) + super().string_rewrite

  def _wmma_name(self, x:UOp) -> str:
    return f"WMMA_{'_'.join(map(str, x.arg[0]))}_{x.arg[1].name}_{x.dtype.name}"

  @staticmethod
  def _coord_expr(frag:tuple[tuple[str, ...], tuple[str, ...]], axis:str, elem:int) -> str:
    lane_bits, elem_bits = frag
    terms = []
    for i in range(max(int(c[1:]) for c in frag[0] + frag[1] if c[0] == axis) + 1):
      c = f"{axis}{i}"
      if c in lane_bits: terms.append(f"((lane >> {lane_bits.index(c)}) & 1) << {i}")
      elif c in elem_bits:
        if (elem >> elem_bits.index(c)) & 1: terms.append(f"1 << {i}")
      else: raise RuntimeError(f"missing fragment bit {c}")
    return " | ".join(terms) if terms else "0"

  def _shared_decls(self, uops:list[UOp]) -> str:
    max_mk = max_kn = max_mn = 1
    for _, dims, dtype_in, dtype_out, _ in wmma_args(uops):
      n, m, k = dims
      tc = next((t for t in self.tensor_cores if t.dims == dims and t.dtype_in == dtype_in and t.dtype_out == dtype_out), None)
      if tc is None: continue
      max_mk, max_kn, max_mn = max(max_mk, m * k), max(max_kn, k * n), max(max_mn, m * n)
    return "\n".join([
      f"shared float16_t cm_a[{2 * self.subgroup_size // 32}][{max_mk}];",
      f"shared float16_t cm_b[{2 * self.subgroup_size // 32}][{max_kn}];",
      f"shared float cm_c[{2 * self.subgroup_size // 32}][{max_mn}];",
    ])

  def render_wmma(self, name:str, dims:tuple[int, int, int], dtype_in:DType, dtype_out:DType,
                  upcast_sizes:tuple[int, ...]) -> str:
    n, m, k = dims
    tc = next((t for t in self.tensor_cores if t.dims == dims and t.dtype_in == dtype_in and t.dtype_out == dtype_out), None)
    if tc is None: raise NotImplementedError(f"no cooperative-matrix tensor core for {dims} {dtype_in}->{dtype_out}")
    if upcast_sizes != (4, 4, 2) and upcast_sizes != (2, 2, 2):
      raise NotImplementedError(f"unexpected cooperative-matrix fragment sizes {upcast_sizes}")
    a_ty, b_ty, c_ty = (vector_type(dtype_in, upcast_sizes[0]), vector_type(dtype_in, upcast_sizes[1]),
                        vector_type(dtype_out, upcast_sizes[2]))
    out = [f"{c_ty} {name}({a_ty} a, {b_ty} b, {c_ty} c) {{", "  int sg = int(gl_SubgroupID);",
           "  int lane = int(gl_SubgroupInvocationID);", "  memoryBarrierShared(); subgroupBarrier();"]
    for e in range(upcast_sizes[0]):
      mm = self._coord_expr(tc.frag_a, "m", e); kk = self._coord_expr(tc.frag_a, "k", e)
      out.append(f"  cm_a[sg][({mm}) * {k} + ({kk})] = float16_t(a[{e}]);")
    for e in range(upcast_sizes[1]):
      kk = self._coord_expr(tc.frag_b, "k", e); nn = self._coord_expr(tc.frag_b, "n", e)
      out.append(f"  cm_b[sg][({kk}) * {n} + ({nn})] = float16_t(b[{e}]);")
    for e in range(upcast_sizes[2]):
      mm = self._coord_expr(tc.frag_c, "m", e); nn = self._coord_expr(tc.frag_c, "n", e)
      out.append(f"  cm_c[sg][({mm}) * {n} + ({nn})] = c[{e}];")
    out += [
      "  memoryBarrierShared(); subgroupBarrier();",
      f"  coopmat<float16_t, gl_ScopeSubgroup, {m}, {k}, gl_MatrixUseA> A;",
      f"  coopmat<float16_t, gl_ScopeSubgroup, {k}, {n}, gl_MatrixUseB> B;",
      f"  coopmat<float, gl_ScopeSubgroup, {m}, {n}, gl_MatrixUseAccumulator> C;",
      f"  coopMatLoad(A, cm_a[sg], 0, {k}, gl_CooperativeMatrixLayoutRowMajor);",
      f"  coopMatLoad(B, cm_b[sg], 0, {n}, gl_CooperativeMatrixLayoutRowMajor);",
      f"  coopMatLoad(C, cm_c[sg], 0, {n}, gl_CooperativeMatrixLayoutRowMajor);",
      "  C = coopMatMulAdd(A, B, C);",
      f"  coopMatStore(C, cm_c[sg], 0, {n}, gl_CooperativeMatrixLayoutRowMajor);",
      "  memoryBarrierShared(); subgroupBarrier();",
    ]
    for e in range(upcast_sizes[2]):
      mm = self._coord_expr(tc.frag_c, "m", e); nn = self._coord_expr(tc.frag_c, "n", e)
      out.append(f"  c[{e}] = cm_c[sg][({mm}) * {n} + ({nn})];")
    out += ["  return c;", "}"]
    return "\n".join(out)

  def render_kernel(self, function_name:str, kernel:list[str], bufs:list[tuple[str, tuple[UOp, bool]]],
                    uops:list[UOp], prefix=None) -> str:
    args = wmma_args(uops)
    if args:
      prefix = list(prefix or []) + [self._shared_decls(uops)]
      seen = set()
      for name, dims, dtype_in, dtype_out, upcast_sizes in args:
        if name not in seen:
          seen.add(name); prefix.append(self.render_wmma(name, dims, dtype_in, dtype_out, upcast_sizes))
    return super().render_kernel(function_name, kernel, bufs, uops, prefix=prefix)
