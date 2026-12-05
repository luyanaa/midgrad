from __future__ import annotations
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.helpers import Target
from tinygrad.uop.ops import Ops, UOp
from tinygrad.renderer import Compiler
from tinygrad.renderer.vulkan import VulkanRenderer, scalar_type, vector_type
from tinygrad.renderer.cstyle import pm_narrow_uint
from tinygrad.uop.ops import PatternMatcher, UPat

def _flat_index_ok(uops, bidx) -> bool:
  from tinygrad.uop.ops import graph_rewrite, PatternMatcher, UPat
  from tinygrad.uop.symbolic import symbolic
  sp = {int(u.arg[-1]): u for u in uops if u.op is Ops.SPECIAL and u.arg[0] == "g"}
  g = [sp[i] if i in sp else UOp.const(0, dtypes.int32) for i in range(3)]
  try: s = [int(sp[i].src[0].ssimplify()) if i in sp else 1 for i in range(3)]
  except (TypeError, ValueError): return False
  flat = g[0].cast(dtypes.int64) + s[0]*g[1].cast(dtypes.int64) + s[0]*s[1]*g[2].cast(dtypes.int64)
  shl = PatternMatcher([(UPat(Ops.SHL, src=(UPat.var("a"), UPat.cvar("c"))), lambda a,c: a * (1 << c.val))])
  norm = lambda x: graph_rewrite(x, shl)
  d = (norm(bidx.src[1].cast(dtypes.int64)) - norm(flat)).ssimplify()
  if isinstance(d, int): return d == 0
  diff = graph_rewrite(d, symbolic)
  if isinstance(diff, UOp) and diff.op is Ops.CONST: return diff.val == 0
  for vals in ((0,0,0),(1,0,0),(0,1,0),(0,0,1),(2,1,0),(1,2,1),(3,2,1),(4,3,2)):
    r = diff.substitute({g[i]: UOp.const(v, g[i].dtype) for i,v in enumerate(vals)}).ssimplify()
    if not (isinstance(r, int) and r == 0):
      return False
  return True


# GL compute: SSBOs, same packed word memory model as Vulkan, parameters are plain uniforms
class GLComputeRenderer(VulkanRenderer):
  version = "#version 430"
  def make_compiler(self, target:Target) -> Compiler: return Compiler()
  def __init__(self, target:Target):
    super().__init__(target)
    if "compute" not in self.feats: raise RuntimeError(f"{target.arch} has no compute shader support")

  def buf_offset_expr(self, slot:int) -> str: return f"b{slot}_off"

  def render_kernel(self, function_name:str, kernel:list[str], bufs:list[tuple[str, tuple]], uops, prefix=None) -> str:
    params = sorted(((name, u, mutable) for name, (u, mutable) in bufs), key=lambda x: x[1].arg.slot)
    globals_ = [u.arg.slot for _, u, _ in params if u.addrspace is not AddrSpace.ALU]
    self._bindings = {slot:i for i, slot in enumerate(globals_)}

    uniforms, ssbos, aliases = [], [], []
    for name, u, mutable in params:
      if u.addrspace is AddrSpace.ALU:
        ty = scalar_type(u.dtype)
        if u.dtype == dtypes.bool:
          uniforms.append(f"uniform uint {name}_u;")
          aliases.append(f"  bool {name} = {name}_u != 0u;")
        else: uniforms.append(f"uniform {ty} {name};")
      else:
        uniforms.append(f"uniform uint b{u.arg.slot}_off;")
        ssbos.append(f"layout(std430, binding={self._bindings[u.arg.slot]}) {'' if mutable else 'readonly '}buffer "
                     f"VB{self._bindings[u.arg.slot]} {{ uint {name}[]; }};")

    local_decls = [line.strip() for line in kernel if line.strip().startswith("shared ")]
    kernel = [line for line in kernel if not line.strip().startswith("shared ")]
    local_dims = [u.src[0].ssimplify() for u in sorted((u for u in uops if u.op is Ops.SPECIAL
                                                         and u.arg[0] == "l"), key=lambda u: u.arg)]
    if not local_dims: local_dims = [1]
    local_dims += [1] * (3 - len(local_dims))

    ext = ["#extension GL_ARB_gpu_shader_int64 : require"] if "i64" in self.feats else []
    if "f64" in self.feats: ext.append("#extension GL_ARB_gpu_shader_fp64 : require")
    return "\n".join([self.version, *ext,
                      f"layout(local_size_x={local_dims[0]}, local_size_y={local_dims[1]}, local_size_z={local_dims[2]}) in;",
                      *uniforms, *ssbos, *local_decls, *([prefix] if prefix else []),
                      "void main() {", *aliases, *kernel, "}"])

# GL 4.2: no compute shaders, one invocation per fragment, storage is a 2D R32UI image per buffer
class GLImageRenderer(VulkanRenderer):
  def make_compiler(self, target:Target) -> Compiler: return Compiler()
  version = "#version 420"
  has_local = False
  has_shared = False
  force_global = True
  code_for_workitem = {"g": lambda x: f"int(tg_wg.{'xyz'[int(x)]})", "l": lambda x: "0"}
  def __init__(self, target:Target):
    super().__init__(target)
    self.local_max, self.shared_max, self.global_max = (1, 1, 1), 0, (0x8FFFFFFF,)*3
    if "image" not in self.feats: raise RuntimeError(f"{target.arch} has no image load/store fragment path")

  def buf_offset_expr(self, slot:int) -> str: return f"b{slot}_off"

  def _img_coord(self, slot:int, word:str) -> str:
    return f"ivec2(int(({word}) % tw{slot}), int(({word}) / tw{slot}))"
  def _img_load(self, buf, word:str) -> str:
    return f"imageLoad(img{buf.arg.slot}, {self._img_coord(buf.arg.slot, word)}).x"
  def _img_store(self, buf, word:str, bits:str) -> str:
    return f"imageStore(img{buf.arg.slot}, {self._img_coord(buf.arg.slot, word)}, uvec4({bits}, 0u, 0u, 0u));"
  def _img_atomic(self, op:str, buf, word:str, val:str) -> str:
    return f"imageAtomic{op}(img{buf.arg.slot}, {self._img_coord(buf.arg.slot, word)}, {val})"

  def render_mem_load(self, ctx, bidx) -> str:
    assert bidx.max_numel() == 1, "packed GL memory only supports scalar accesses"
    if bidx.src[0].addrspace is AddrSpace.REG: return f"{ctx[bidx.src[0]]}[{ctx[bidx.src[1]]}]"
    buf, dt = bidx.src[0], bidx.dtype
    addr, _, isz = self._byte_addr(ctx, bidx)
    word, shift = f"({addr} >> 2)", f"(({addr} & 3u) * 8u)"
    if isz == 4:
      if dt == dtypes.float: return f"uintBitsToFloat({self._img_load(buf, word)})"
      if dt == dtypes.int32: return f"int({self._img_load(buf, word)})"
      if dt == dtypes.uint32: return self._img_load(buf, word)
    elif isz == 8:
      lo, hi = self._img_load(buf, word), self._img_load(buf, f"({word}) + 1u")
      if dt == dtypes.float64: return f"packDouble2x32(uvec2({lo}, {hi}))"
      if dt in (dtypes.int64, dtypes.uint64):
        bits = f"(uint64_t({lo}) | (uint64_t({hi}) << 32u))"
        return f"int64_t({bits})" if dt == dtypes.int64 else bits
    elif isz == 2:
      bits = f"(({self._img_load(buf, word)} >> {shift}) & 0xFFFFu)"
      if dt == dtypes.uint16: return bits
      if dt == dtypes.int16: return f"(int({bits} << 16u) >> 16)"
    elif isz == 1:
      bits = f"(({self._img_load(buf, word)} >> {shift}) & 0xFFu)"
      if dt == dtypes.uint8: return bits
      if dt == dtypes.int8: return f"(int({bits} << 24u) >> 24)"
      if dt == dtypes.bool: return f"({bits} != 0u)"
    raise NotImplementedError(f"no GL image load for {dt}")

  def render_mem_store(self, ctx, bidx, val:str) -> str:
    assert bidx.max_numel() == 1, "packed GL memory only supports scalar accesses"
    if bidx.src[0].addrspace is AddrSpace.REG: return f"{ctx[bidx.src[0]]}[{ctx[bidx.src[1]]}] = {val};"
    buf, dt = bidx.src[0], bidx.dtype
    addr, _, isz = self._byte_addr(ctx, bidx)
    word, shift = f"({addr} >> 2)", f"(({addr} & 3u) * 8u)"
    if isz == 4:
      bits = f"floatBitsToUint({val})" if dt == dtypes.float else f"uint({val})"
      return self._img_store(buf, word, bits)
    if isz == 8:
      if dt == dtypes.float64: low, high = f"(unpackDouble2x32({val}).x)", f"(unpackDouble2x32({val}).y)"
      elif dt in (dtypes.int64, dtypes.uint64): low, high = f"uint(uint64_t({val}))", f"uint(uint64_t({val}) >> 32u)"
      else: raise NotImplementedError(f"no GL image store for {dt}")
      return f"{{ {self._img_store(buf, word, low)} {self._img_store(buf, f'({word}) + 1u', high)} }}"
    if isz in (1, 2):
      mask = "0xFFu" if isz == 1 else "0xFFFFu"
      bits = f"(uint({val}) & {mask})"
      return f"{{ {self._img_atomic('And', buf, word, f'~({mask} << {shift})')}; " \
             f"{self._img_atomic('Add', buf, word, f'{bits} << {shift}')}; }}"
    raise NotImplementedError(f"no GL image store for {dt}")

  def render_kernel(self, function_name:str, kernel:list[str], bufs:list[tuple[str, tuple]], uops, prefix=None) -> str:
    params = sorted(((name, u, mutable) for name, (u, mutable) in bufs), key=lambda x: x[1].arg.slot)

    uniforms, images, aliases = [], [], []
    for name, u, mutable in params:
      if u.addrspace is AddrSpace.ALU:
        ty = scalar_type(u.dtype)
        if u.dtype == dtypes.bool:
          uniforms.append(f"uniform uint {name}_u;")
          aliases.append(f"  bool {name} = {name}_u != 0u;")
        else: uniforms.append(f"uniform {ty} {name};")
      else:
        uniforms += [f"uniform uint b{u.arg.slot}_off;", f"uniform uint tw{u.arg.slot};"]
        images.append(f"layout(binding={u.arg.slot}, r32ui) uniform uimage2D img{u.arg.slot};")
    assert not any(line.strip().startswith("shared ") for line in kernel), "fragment tier has no shared memory"
    assert not [u for u in uops if u.op is Ops.SPECIAL and u.arg[0] == "l" and u.src[0].ssimplify() != 1], "fragment tier has local workgroups"

    ext = ["#extension GL_ARB_gpu_shader_int64 : require"] if "i64" in self.feats else []
    if "f64" in self.feats: ext.append("#extension GL_ARB_gpu_shader_fp64 : require")
    return "\n".join([self.version, *ext, *uniforms, *images,
                      "uniform uvec3 tg_grid;", "uniform uint tg_n;", "uniform uint tg_base;", "uniform uint tg_tile_w;",
                      "layout(location=0) out vec4 tg_dummy;",
                      *([prefix] if prefix else []),
                      "void main() {",
                      "  tg_dummy = vec4(0.0);",
                      "  uint tg_flat = tg_base + uint(gl_FragCoord.y)*tg_tile_w + uint(gl_FragCoord.x);",
                      "  if (tg_flat >= tg_n) return;",
                      "  uvec3 tg_wg = uvec3(tg_flat % tg_grid.x, (tg_flat / tg_grid.x) % tg_grid.y, tg_flat / (tg_grid.x * tg_grid.y));",
                      *aliases, *kernel, "}"])

# GL 3.3: no compute, no image load/store. Storage is a 2D R32UI texture, reads use texelFetch,
# each fragment writes its own output word to an R32UI framebuffer attachment.
class GLTexelRenderer(VulkanRenderer):
  def make_compiler(self, target:Target) -> Compiler: return Compiler()
  version = "#version 330"
  has_local = False
  has_shared = False
  force_global = True
  no_upcast = True
  code_for_workitem = {"g": lambda x: f"int(tg_wg.{'xyz'[int(x)]})", "l": lambda x: "0"}
  def __init__(self, target:Target):
    super().__init__(target)
    self.local_max, self.shared_max, self.global_max = (1, 1, 1), 0, (0x8FFFFFFF,)*3
    self.tex_width = getattr(self, "tex_width", 1024)
    if "texel" not in self.feats: raise RuntimeError(f"{target.arch} has no texelFetch fragment path")

  def supported_dtypes(self):
    return {dtypes.float, dtypes.int32, dtypes.uint32}
  def render_type(self, u:UOp) -> str: return vector_type(u.dtype, u.max_numel())
  def buf_offset_expr(self, slot:int) -> str: return f"b{slot}_off"

  def render(self, uops): self._uops, self._out_att = uops, {}; return super().render(uops)

  def store_flat(self, bidx):
    if not _flat_index_ok(self._uops, bidx):
      raise RuntimeError(f"GL texel/fixed tier requires the store index to be the flat global id, got {bidx.src[1].render()} ({bidx.dtype}) for {bidx.src[0].arg}")

  def _tex_word(self, buf, word:str) -> str:
    W = self.tex_width
    return f"texelFetch(img{buf.arg.slot}, ivec2(int(({word}) % {W}u), int(({word}) / {W}u)), 0).x"

  def render_mem_load(self, ctx, bidx) -> str:
    if bidx.src[0].addrspace is AddrSpace.REG: return f"{ctx[bidx.src[0]]}[{ctx[bidx.src[1]]}]"
    buf, dt = bidx.src[0], bidx.dtype
    if dt.itemsize != 4: raise RuntimeError(f"GL texel tier only supports 32-bit memory, got {dt}")
    addr, _, _ = self._byte_addr(ctx, bidx)
    word = f"(({addr}) >> 2)"
    if dt == dtypes.float: return f"uintBitsToFloat({self._tex_word(buf, word)})"
    if dt == dtypes.int32: return f"int({self._tex_word(buf, word)})"
    if dt == dtypes.uint32: return self._tex_word(buf, word)
    raise RuntimeError(f"GL texel tier can't load {dt}")

  def render_mem_store(self, ctx, bidx, val:str) -> str:
    if bidx.src[0].addrspace is AddrSpace.REG: return f"{ctx[bidx.src[0]]}[{ctx[bidx.src[1]]}] = {val};"
    buf, dt = bidx.src[0], bidx.dtype
    if dt.itemsize != 4: raise RuntimeError(f"GL texel tier only supports 32-bit memory, got {dt}")
    self.store_flat(bidx)
    att = self._out_att.setdefault(buf.arg.slot, len(self._out_att))
    bits = f"floatBitsToUint({val})" if dt == dtypes.float else f"uint({val})"
    return f"tg_out{att} = {bits};"

  def render_kernel(self, function_name:str, kernel:list[str], bufs:list[tuple[str, tuple]], uops, prefix=None) -> str:
    params = sorted(((name, u, mutable) for name, (u, mutable) in bufs), key=lambda x: x[1].arg.slot)
    if len(self._out_att) != 1:
      raise RuntimeError(f"GL texel/fixed tier requires exactly one output buffer, got {list(self._out_att)}")
    out_slot = next(iter(self._out_att))
    loaded = set()
    for u in uops:
      if u.op is Ops.LOAD and u.src[0].op in (Ops.INDEX, Ops.SHRINK):
        b = u.src[0].src[0]
        if b.addrspace is AddrSpace.GLOBAL and b.arg is not None: loaded.add(b.arg.slot)
    if out_slot in loaded: raise RuntimeError("GL texel/fixed tier can't read and write the same buffer inside one kernel")
    uniforms, images, aliases = [], [], []
    for name, u, mutable in params:
      if u.addrspace is AddrSpace.ALU:
        ty = scalar_type(u.dtype)
        if u.dtype == dtypes.bool:
          uniforms.append(f"uniform uint {name}_u;")
          aliases.append(f"  bool {name} = {name}_u != 0u;")
        else: uniforms.append(f"uniform {ty} {name};")
      else:
        uniforms.append(f"uniform uint b{u.arg.slot}_off;")
        if u.arg.slot != out_slot: images.append(f"uniform usampler2D img{u.arg.slot};")
    return "\n".join([self.version, f"//TG_OUT:{out_slot}", *uniforms, *images,
                      "uniform ivec3 tg_grid;", "uniform int tg_n;",
                      "layout(location=0) out uint tg_out0;",
                      *([prefix] if prefix else []),
                      "void main() {",
                      f"  int tg_flat = int(gl_FragCoord.x) + {self.tex_width}*int(gl_FragCoord.y);",
                      "  if (tg_flat >= tg_n) return;",
                      "  ivec3 tg_wg = ivec3(tg_flat % tg_grid.x, (tg_flat / tg_grid.x) % tg_grid.y, tg_flat / (tg_grid.x * tg_grid.y));",
                      *aliases, *kernel, "}"])

# GL 2.1: no integer textures. Storage is a 2D RGBA32F texture with one float per texel (R).
# This tier only runs float32 kernels, at the cost of float based addressing.
class GLFloatRenderer(VulkanRenderer):
  def make_compiler(self, target:Target) -> Compiler: return Compiler()
  version = "#version 120"
  has_local = False
  has_shared = False
  force_global = True
  no_upcast = True
  code_for_workitem = {"g": lambda x: f"int(tg_wg.{'xyz'[int(x)]})", "l": lambda x: "0"}
  infinity, nan = "1e38", "sqrt(-1.0)"
  def __init__(self, target:Target):
    super().__init__(target)
    self.local_max, self.shared_max, self.global_max = (1, 1, 1), 0, (0x8FFFFFFF,)*3
    self.tex_width = getattr(self, "tex_width", 1024)
    if "float21" not in self.feats: raise RuntimeError(f"{target.arch} has no GL 2.1 float path")
    # integer bit tricks are not in GLSL 1.20
    self.code_for_op = {**self.code_for_op, Ops.NEG: lambda x,dtype: f"(-{x})", Ops.RECIP: lambda x,dtype: f"(1.0/({x}))",
                        Ops.TRUNC: lambda x,dtype: f"(({x}) < 0.0 ? ceil({x}) : floor({x}))"}
    def shl(a, c): return a * UOp.const(1 << c.val, a.dtype)
    def shr(a, c): return a.alu(Ops.TRUNCDIV, UOp.const(1 << c.val, a.dtype)) if c.val < 31 else a.const_like(0)
    def bitand(a, c):
      if c.val < 0 or (c.val & (c.val + 1)) != 0: return None
      m = UOp.const(c.val + 1, a.dtype)
      return a - (a.alu(Ops.TRUNCDIV, m) * m)
    self.extra_matcher = pm_narrow_uint + PatternMatcher([
      (UPat(Ops.SHL, src=(UPat.var("a"), UPat.cvar("c"))), shl),
      (UPat(Ops.SHR, src=(UPat.var("a"), UPat.cvar("c"))), shr),
      (UPat(Ops.AND, src=(UPat.var("a"), UPat.cvar("c"))), bitand),
    ])

  def supported_dtypes(self): return {dtypes.float}
  def render_type(self, u:UOp) -> str: return vector_type(u.dtype, u.max_numel())
  def buf_offset_expr(self, slot:int) -> str: return f"b{slot}_off"
  def render(self, uops): self._uops, self._out_att = uops, {}; return super().render(uops)

  def store_flat(self, bidx):
    if not _flat_index_ok(self._uops, bidx):
      raise RuntimeError(f"GL texel/fixed tier requires the store index to be the flat global id, got {bidx.src[1].render()} ({bidx.dtype}) for {bidx.src[0].arg}")

  def render_mem_load(self, ctx, bidx) -> str:
    if bidx.src[0].addrspace is AddrSpace.REG: return f"{ctx[bidx.src[0]]}[{ctx[bidx.src[1]]}]"
    buf, dt = bidx.src[0], bidx.dtype
    if dt != dtypes.float: raise RuntimeError(f"GL 2.1 tier only supports float32 memory, got {dt}")
    slot, W = buf.arg.slot, self.tex_width
    i = f"(int({ctx[bidx.src[1]]})+b{slot}_off)"
    return (f"texture2D(img{slot}, vec2((float({i}-({i}/{W})*{W})+0.5)/{W}.0, "
            f"(float({i}/{W})+0.5)/float(th{slot}))).r")

  def render_mem_store(self, ctx, bidx, val:str) -> str:
    if bidx.src[0].addrspace is AddrSpace.REG: return f"{ctx[bidx.src[0]]}[{ctx[bidx.src[1]]}] = {val};"
    if bidx.dtype != dtypes.float: raise RuntimeError(f"GL 2.1 tier only supports float32 memory, got {bidx.dtype}")
    self.store_flat(bidx)
    self._out_att.setdefault(bidx.src[0].arg.slot, len(self._out_att))
    return f"gl_FragData[0] = vec4({val}, 0.0, 0.0, 0.0);"

  def render_kernel(self, function_name:str, kernel:list[str], bufs:list[tuple[str, tuple]], uops, prefix=None) -> str:
    params = sorted(((name, u, mutable) for name, (u, mutable) in bufs), key=lambda x: x[1].arg.slot)
    if len(self._out_att) != 1:
      raise RuntimeError(f"GL texel/fixed tier requires exactly one output buffer, got {list(self._out_att)}")
    out_slot = next(iter(self._out_att))
    loaded = set()
    for u in uops:
      if u.op is Ops.LOAD and u.src[0].op in (Ops.INDEX, Ops.SHRINK):
        b = u.src[0].src[0]
        if b.addrspace is AddrSpace.GLOBAL and b.arg is not None: loaded.add(b.arg.slot)
    if out_slot in loaded: raise RuntimeError("GL texel/fixed tier can't read and write the same buffer inside one kernel")
    uniforms, images, aliases = [], [], []
    for name, u, mutable in params:
      if u.addrspace is AddrSpace.ALU:
        ty = scalar_type(u.dtype)
        if u.dtype == dtypes.bool:
          uniforms.append(f"uniform uint {name}_u;")
          aliases.append(f"  bool {name} = {name}_u != 0u;")
        else: uniforms.append(f"uniform {ty} {name};")
      else:
        uniforms.append(f"uniform int b{u.arg.slot}_off;")
        if u.arg.slot != out_slot: images += [f"uniform sampler2D img{u.arg.slot};", f"uniform int th{u.arg.slot};"]
    return "\n".join([self.version, f"//TG_OUT:{out_slot}", *uniforms, *images,
                      "uniform ivec3 tg_grid;", "uniform int tg_n;",
                      *([prefix] if prefix else []),
                      "void main() {",
                      f"  int tg_flat = int(gl_FragCoord.x) + {self.tex_width}*int(gl_FragCoord.y);",
                      "  if (tg_flat >= tg_n) return;",
                      "  float tg_f = float(tg_flat);",
                      "  ivec3 tg_wg = ivec3(int(mod(tg_f, float(tg_grid.x))), int(mod(floor(tg_f / float(tg_grid.x)), float(tg_grid.y))), int(floor(tg_f / (float(tg_grid.x) * float(tg_grid.y)))));",
                      *aliases, *kernel, "}"])
