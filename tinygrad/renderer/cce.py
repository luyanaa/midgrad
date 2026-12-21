from __future__ import annotations
import os, pathlib, re, shlex, shutil, subprocess, tempfile
from tinygrad.dtype import AddrSpace, dtypes
import hashlib
from tinygrad.uop.ops import GroupOp
from tinygrad.helpers import getenv, prod, round_up, DEBUG, cpu_objdump
from tinygrad.renderer import Compiler, CompileError
from tinygrad.renderer.cstyle import CStyleLanguage
from tinygrad.renderer import cce_vec
from tinygrad.renderer.cce_cube import cube_mm_src
from tinygrad.runtime.support import cce_arch
from tinygrad.uop.ops import Ops, UOp

# Ascend "ccec" backend (Huawei's LLVM fork, arch dav-m100).
#
# The device code model is not a SIMT machine: an aicore kernel can not dereference a __gm__
# pointer at all. Everything the kernel touches must first be DMA'd into UB (a flat, fixed
# offset address space) with copy_gm_to_ubuf, computed on there, and DMA'd back with
# copy_ubuf_to_gm. The UB is addressed as (__ubuf__ T*)offset, so the code generator owns the
# UB layout. Phase 1 does one tile per launch: the whole buffer has to fit in UB.

LANES = getenv("A_LANES", 32)  # elements one aicore handles per launch, the lane loop below runs LANES times
# The local dim limiter (codegen/gpudims.py) has to fold whatever the optimizer picked into one axis; it is given
# this budget, and 32 was too small for a 3-D local shape -- `(4,3,3)` is 36 and came back as "cannot limit dim".
# The lane loop is a `for`, not a mask, so the only real cost of a bigger group is a bigger chunk.
LANE_LIMIT = getenv("A_LANE_LIMIT", 1024)

def kernel_symbol(name: str, body: list[str]) -> str:
  """A unique symbol per kernel body.

  tinygrad names a kernel after its shape pattern (`E_16_4`), so two *different* bodies share a name, and the
  runtime looks a kernel up by name: the second registration silently launched the first one's code. Measured on
  the card -- `x * 2` then `x + 3` on 64 floats returned the multiply's answer for both. The ELF's own symbol is
  the identity that matters, so the hash goes into it and `AscendProgram` reads it back out of the string table.
  """
  digest = hashlib.sha256(("\n".join(body)).encode()).hexdigest()[:8]
  return f"{name}_{digest}"

def cube_tile(function_name:str) -> tuple[int,int,int] | None:
  """(m, n, k) if this kernel is a cube matmul, else None.

  It is read off the kernel's *name*, because that is the one part of a kernel the renderer still receives
  intact: the body has already been lowered to address arithmetic over flat buffers and every UOp's shape is
  (), so m/n/k cannot be recovered from it (see extra/ascend/ARCHS.md, two probes). A hand-written kernel
  (extra/ascend/cube_graph.py) therefore names itself `cce_cube_mm<m>_<n>_<k>__s<bytes>`: the tile in the
  name, and the `__s` suffix is the scratch pointer the runtime appends (see AscendProgram).
  """
  hit = re.match(r"cce_cube_mm(\d+)_(\d+)_(\d+)(_bf16)?", function_name)
  return (int(hit.group(1)), int(hit.group(2)), int(hit.group(3)), "bfloat16" if hit.group(4) else "float16") \
         if hit is not None else None

def find_ccec() -> str:
  if (p:=getenv("CCEC", "")): return p
  for home in (getenv("ASCEND_HOME_PATH", ""), getenv("ASCEND_TOOLKIT_HOME", ""), "/usr/local/Ascend/ascend-toolkit/latest"):
    if not home: continue
    for sub in ("aarch64-linux/ccec_compiler/bin/ccec", "x86_64-linux/ccec_compiler/bin/ccec",
                "compiler/ccec_compiler/bin/ccec", "tools/ccec_compiler/bin/ccec"):
      if (c:=pathlib.Path(home)/sub).exists(): return str(c)
  return shutil.which("ccec") or "ccec"

def find_llvm_objdump(ccec:str) -> str:
  p = pathlib.Path(ccec).parent/"llvm-objdump"
  return str(p) if p.exists() else "llvm-objdump"

def ascendc_includes() -> list[str]:
  """The AscendC kernel headers. kernel_operator.h lives under ascendc/include, and it pulls impl
  headers out of basic_api/impl, which is why all five roots are needed."""
  root = pathlib.Path(find_ccec()).parents[2] / "ascendc/include"
  return [f"-I{root}", f"-I{root}/basic_api", f"-I{root}/basic_api/interface", f"-I{root}/basic_api/impl",
          f"-I{root}/highlevel_api"]

class CCECompiler(Compiler):
  def __init__(self, arch:str="dav-m100", opt:str="-O2", ascendc:bool=False, aicore_only:bool=True):
    self.arch, self.opt, self.ascendc, self.aicore_only = arch, opt, ascendc, aicore_only
    super().__init__(f"compile_cce_{'ascendc_' if ascendc else ''}{arch}")

  def compile(self, src:str) -> bytes:
    with tempfile.TemporaryDirectory() as d:
      s, o = pathlib.Path(d)/"k.cce", pathlib.Path(d)/"k.o"
      s.write_text(src)
      ccec = find_ccec()
      args = [ccec, f"--cce-aicore-arch={self.arch}", "-x", "cce", "-std=c++17", self.opt, "-c", str(s), "-o", str(o)]
      if self.aicore_only: args.append("--cce-aicore-only")
      if (extra:=os.environ.get("A_CCE_FLAGS", "").strip()): args += shlex.split(extra)  # e.g. --cce-aiv
      if self.ascendc: args += ascendc_includes()
      if DEBUG >= 3: print("CCEC " + " ".join(args))
      r = subprocess.run(args, capture_output=True)
      if r.returncode != 0 or not o.exists():
        raise CompileError(f"ccec failed:\n{r.stdout.decode(errors='replace')}{r.stderr.decode(errors='replace')}\n--- src ---\n{src}")
      if DEBUG >= 4: print(f"CCEC {self.arch}: {o.stat().st_size} bytes")
      return o.read_bytes()

  def disassemble(self, lib:bytes):
    with tempfile.TemporaryDirectory() as d:
      o = pathlib.Path(d)/"k.o"
      o.write_bytes(lib)
      print(subprocess.run([find_llvm_objdump(find_ccec()), "-d", "--section=__aicore_rel_binary", str(o)],
                           capture_output=True).stdout.decode(errors="replace"))
    return cpu_objdump(lib)

# (nBurst, lenBurst): copy_*_ubuf/gm move lenBurst blocks of ub_block bytes per burst, contiguously when the strides are 0
def dma_bursts(nbytes:int, blk:int=32) -> tuple[int, int]:
  nblk = max(1, (nbytes + blk - 1)//blk)
  len_burst = min(nblk, 0xFFFF)
  return (nblk + len_burst - 1)//len_burst, len_burst

# ccec on dav-m300 has no `<math.h>`: `exp2`, `log2`, `sin`, `cos`, `trunc`, `INFINITY` and `NAN` are all
# "use of undeclared identifier". These are the scalar forms the op audit needed, written so that a kernel does
# not have to leave the card for them. Accuracy is a few 1e-7 relative, well inside what the audit checks.
def _mcast(dtype) -> str:
  """The C type a math helper's result has to come back as."""
  return "half" if dtype == dtypes.float16 else "float" if dtype == dtypes.float32 else "double"

CCE_MATH = """
[aicore] static inline float cce_as_float(int i) { union { int i; float f; } u; u.i = i; return u.f; }
[aicore] static inline int cce_as_int(float f) { union { int i; float f; } u; u.f = f; return u.i; }
// 2^x: split into an integer exponent (the float bias trick) and a degree-5 poly on f in [0,1)
[aicore] static inline float cce_exp2(float x) {
  x = x < -126.0f ? -126.0f : (x > 126.0f ? 126.0f : x);
  int i = (int)(x + 127.0f);
  float f = x - (float)(i - 127);
  float p = 1.0f + f*(0.6931472f + f*(0.2402265f + f*(0.0555041f + f*(0.0096181f + f*0.0013334f))));
  return p * cce_as_float(i << 23);
}
// log2(x) = e + log2(m), m in [1,2), from the atanh series in s=(m-1)/(m+1) which converges fast there
[aicore] static inline float cce_log2(float x) {
  int b = cce_as_int(x);
  int e = ((b >> 23) & 0xFF) - 127;
  float m = cce_as_float((b & 0x7FFFFF) | 0x3F800000);
  float s = (m - 1.0f) / (m + 1.0f), s2 = s * s;
  float l = 2.0f * s * (1.0f + s2*(0.3333333f + s2*(0.2f + s2*(0.1428571f + s2*0.1111111f))));
  return (float)e + l * 1.4426950f;
}
// trunc toward zero, and the range of an int is the honest limit: |x| < 2^31
[aicore] static inline float cce_trunc(float x) { return (float)(int)x; }
[aicore] static inline float cce_round(float x) { return (float)(int)(x + (x < 0.0f ? -0.5f : 0.5f)); }
// sin: reduce to [-pi,pi] by a rounded multiple of 2pi, then the Taylor terms to x^11 (1e-8 there)
[aicore] static inline float cce_sin(float x) {
  float n = cce_round(x * 0.15915494f);
  x = x - n * 6.2831853f;
  float x2 = x * x;
  return x * (1.0f - x2*(0.1666667f - x2*(0.0083333f - x2*(0.0001984f - x2*(0.0000028f - x2*0.00000002f)))));
}
"""

class CCERenderer(CStyleLanguage):
  device = "ASCEND"
  # Bump the suffix when the emission changes shape. tinygrad caches both the compiled kernel and the BEAM
  # choice per AST, and a stale choice is now *refused* rather than silently wrong (see _split_reduce), so a
  # changed emitter has to invalidate its cache instead of tripping over it.
  suffix = "cce-2026-12-20b"
  has_local = True
  has_shared = False
  # `l` here is a serial `for (int lid ...)` loop, not a wave of threads, so a reduce may never be split
  # into LOCAL: one lane would write the partial and another read it before it exists (heuristic.py's
  # "grouping" step is where that split happens, and it is gated on this flag).
  no_local_reduce = True
  supports_float4 = False
  # a 32B burst over-reads the tail of a buffer that isn't 32B aligned
  overread = 32
  global_max = (65535, 65535, 65535)
  # (LANES, 1, 1) is a real limit, not a placeholder: raising it to (LANES, LANES, LANES) so that the
  # heuristic's three-axis splits would render made a 32x32 pack and the `permute` vector case wrong, so the
  # emitter does not carry more than one local axis. The cost is that a shape whose splits need three axes
  # fails to render ("cannot limit dim dims=(8, 3, 4), max_sizes=(32, 1, 1)") -- a 16x48 pack is one, and
  # that is what tensor_wd records.
  local_max = (LANE_LIMIT, 1, 1)
  kernel_typedef = 'extern "C" __global__ [aicore] void'
  buffer_prefix = "__gm__ "
  # A C array may not carry a memory attribute here: ccec says "array buf2 is only valid for Local
  # Memory(default), which is not allowed to have any memory attribute: __gm__, ..., __ubuf__". So a scalar
  # local buffer is declared plain (`float buf2[16];`) and stays in the default space, and casts to it are
  # plain too. UB addressing does not come through here: the tile path emits its own
  # `#define ub0 ((__ubuf__ float*)0)` and keeps `__ubuf__` where the pointer really is UB.
  smem_prefix_for_cast = False
  buffer_suffix = ""
  smem_prefix = "__ubuf__ "
  # "g" is the aicore the block runs on. "l" is not a hardware thread here: it is the serial lane
  # loop the kernel body runs in, one vector per iteration after the compiler vectorizes it.
  code_for_workitem = {"g": lambda x: "(int)get_block_idx()", "l": lambda x: "lid"}
  type_map = {**CStyleLanguage.type_map, dtypes.bf16: "bfloat16_t", dtypes.bool: "unsigned char"}
  code_for_op = {**CStyleLanguage.code_for_op,
    # the helpers are float functions and ccec will not convert a half argument implicitly ("no matching
    # function for call to cce_exp2"), so the value goes out and comes back with an explicit cast
    Ops.EXP2: lambda x, dtype: f"{_mcast(dtype)}(cce_exp2((float)({x})))",
    Ops.LOG2: lambda x, dtype: f"{_mcast(dtype)}(cce_log2((float)({x})))",
    Ops.SIN: lambda x, dtype: f"{_mcast(dtype)}(cce_sin((float)({x})))",
    Ops.TRUNC: lambda x, dtype: f"{_mcast(dtype)}(cce_trunc((float)({x})))"}
  # no <math.h> on this target (`INFINITY`, `NAN`, `trunc`, `exp2`, `log2` are all undeclared), so a constant
  # has to be spelled out and a float->bool cast has to become a comparison ccec will take
  infinity, nan = "3.402823466e38f", "(0.0f/0.0f)"

  def render_cast(self, u:UOp, val:str) -> str:
    # ccec refuses both directions of a bool/float conversion outright: "cast between floating and unsigned
    # integer variable is not allowed in aicore function". Measured on a dav-m300, with both a compare
    # stored as a byte and a byte loaded and widened to float.
    if u.dtype == dtypes.bool: return f"(({val}) != 0)"
    if u.src and u.src[0].dtype == dtypes.bool:
      t = self.render_type(u)
      return f"(({val}) ? ({t})1 : ({t})0)"
    return super().render_cast(u, val)

  def render_buffer(self, x:UOp):
    """A local buffer as a plain array: see smem_prefix_for_cast above for why no attribute."""
    return f"{self._render_dtype(x.dtype)} {self[x]}[{x.max_numel()}];"

  def __init__(self, target=None):
    self.target = target
    # the dav arch decides what we may emit, so resolve it before anything else and refuse the cores
    # that can not run this code at all (cube-only, or AscendC-only cores where the raw intrinsics are gone)
    name = getattr(target, "arch", "") or getenv("A_ARCH", "dav-m100")
    self.arch_info = cce_arch.arch(name)
    self._gate()
    # one block owns LANES lanes x the upcast width. The g/l split itself is tinygrad's business (the
    # optimizer picks it from the shape), so the block count is not ours to set: what this backend owns
    # is that one block == one vector core, and that a grid above the core count only costs waves
    # (AscendProgram.warn_grid says so once).
    self.local_max = (LANE_LIMIT, 1, 1)
    # a micro core's kernel includes kernel_operator.h for the *Impl entry points, so it needs the roots
    self.compiler = CCECompiler(self.arch_info.name, ascendc=(self.arch_info.tier == "micro"))

  def _gate(self) -> None:
    """Refuse the arch if this emitter can not target it. Each emitter overrides this."""
    self.arch_info.require_vectors()

  def _uses_scalar_fp(self, uops:list[UOp]) -> bool:
    """Element-wise float math in the body. Fine almost everywhere, fatal on dav-m100 / dav-c310."""
    return any(u.op in GroupOp.ALU and dtypes.is_float(u.dtype) for u in uops)

  def _vec_plan(self, uops:list[UOp]) -> "cce_vec.VecPlan|None":
    """Whole-tile vector form if the kernel is a plain element-wise map, else None (per-lane body)."""
    plan = cce_vec.plan_elementwise(uops)
    if plan is None: return None
    # every op in the plan must be *known* to exist on this core, for this dtype: dav-m100 allows
    # vadds/vmuls on half and float but not on int, and an arch whose ISA row does not list the
    # intrinsic at all (dav-310r6 / dav-s200 carry different signatures) keeps the per-lane body
    # instead of getting code this emitter would be guessing at.
    kind = "half" if plan.dtype == dtypes.float16 else "float" if dtypes.is_float(plan.dtype) else "int"
    # a micro core's ISA row says "no" to the *memory* intrinsics on purpose (vadd nnn); what it has is the
    # pointer-level form, so gate on the mapping tables instead of the ISA row
    if self.arch_info.tier == "micro":
      for st in plan.steps:
        if not (st.arity == "s" and st.ascendc in MICRO_SCALAR or st.arity == "b" and st.ascendc in MICRO_BINARY):
          return None
      return plan if self._block_covers_tensor(plan, uops) else None
    if plan.lanes > 128: return None    # one vector mask is 128 lanes; wider groups stay per-lane
    for st in plan.steps:
      if self.arch_info.has(st.raw, kind) is not True: return None
    return plan

  def _block_covers_tensor(self, plan:"cce_vec.VecPlan", uops:list[UOp]) -> bool:
    """Does `nblk * per_block` account for the whole output, or would the launch drop blocks?

    The launch is clamped to the vector cores (`AscendProgram.grid_cap`), so a grid larger than the clamp is
    only safe when the kernel itself walks the rest -- that is what coalescing (`__b<n>`) is for. When the
    two numbers disagree the kernel covers half a tensor and the rest is stale, which is exactly what BEAM's
    `SPLIT LOCAL 256 padto` produced (a 64-block grid with a 256-element tile: 63 blocks never ran, and the
    kernel timed *faster* so the search preferred it). Refuse the plan instead of emitting half a kernel.
    """
    if (nblk:=self._grid_count(uops)) is None: return True
    # every global buffer has to be the tile (or fit inside one block): a reduce kernel's *input* is 64
    # elements while its output is 1, and a plan sized off the output summed a fraction of the input
    # (measured with a BEAM tile on an MLP: `sum` came back 0.0070 instead of 4.6517).
    written = {u.src[0].src[0].arg.slot for u in uops if u.op is Ops.STORE and u.src[0].op is Ops.INDEX
               and u.src[0].src[0].op is Ops.PARAM}
    for u in uops:
      if u.op is not Ops.PARAM or u.arg.addrspace != AddrSpace.GLOBAL: continue
      numel, slot = int(u.max_numel()), u.arg.slot
      if nblk * plan.per_block == numel: continue
      # a written buffer has to be exactly the tile: a reduce's output is one element while the tree
      # covers `per_block` lanes, and the vector call then wrote `per_block` elements into it (measured:
      # `sum` gave 0.0070 instead of 4.6517). A read-only buffer smaller than a block is a broadcast and
      # is fine; one bigger than a block cannot be held by it.
      if slot in written or numel > plan.per_block: return False
    return True

  def _lane_count(self, uops:list[UOp]) -> int:
    return prod([int(u.src[0].vmax) for u in uops if u.op is Ops.SPECIAL and u.arg[0] == "l"]) or 1

  def _grid_count(self, uops:list[UOp]) -> int | None:
    """How many blocks the launch has, or None when the extent is not a constant."""
    n = 1
    for u in uops:
      if u.op is Ops.SPECIAL and u.arg[0] == "g":
        if (vmax:=u.src[0].vmax) is None: return None
        try: n *= int(vmax)
        except (TypeError, ValueError): return None
    return n

  def _coalesce(self, nblk:int|None, plan:"cce_vec.VecPlan") -> int:
    """How many tinygrad blocks one vector call and one DMA can cover, contiguously.

    This is the shape that is already measured exact on the card -- one load, one vector call, one store,
    two flag pairs -- with bigger sizes: `repeats` up to 255 (each 128B) and `lenBurst` up to 65535 (each
    32B). Nothing new has to be trusted, and it needs no loop and no second slice, which is where the
    emitted bodies kept going wrong.

    Only a divisor of the grid is used, so every block covers exactly the same range: a partial tail
    would need a runtime DMA length, and over-writing the tensor is not an option.
    """
    knob = getenv("A_COALESCE", 1)
    per = plan.per_block
    if nblk is None or nblk <= 1 or knob == 0 or per <= 0: return 1
    reps_per_block = max(1, plan.dtype.itemsize * per // MICRO_REPEAT_BYTES)
    k_max = min(nblk, 255 // reps_per_block)              # one instruction, one mask
    if (ub := self.arch_info.ub_size) is not None:        # in + out have to fit, temps are per chunk
      k_max = min(k_max, max(1, ub // (2 * per * plan.dtype.itemsize)))
    k_max = min(k_max, knob) if knob > 1 else k_max
    return max([d for d in range(1, k_max + 1) if nblk % d == 0] or [1])

  def _split_reduce(self, uops:list[UOp]) -> bool:
    """Does this tile hand one output element to more than one lane (or block)?

    tinygrad may split a reduce *across lanes* (BEAM's `SPLIT LOCAL 32` on `(x*x).sum()` did): every lane
    sums its own slice and stores the same single output element, so the last one to finish wins. This
    backend has no cross-lane accumulate, so the kernel cannot be emitted -- the stores collide. Measured on
    a dav-m300: 0.636 instead of 10.4995, and the tile *timed* faster because each lane did 1/32 of the adds.

    The signature is a written address that no hardware axis with more than one value moves. A fill is not
    this case (its store index walks the lanes), and neither is a one-writer kernel (no axis spans a range).
    """
    for u in uops:
      if u.op is not Ops.STORE or u.src[0].op is not Ops.INDEX: continue
      ptr, buf = u.src[0], u.src[0].src[0]
      if buf.op is not Ops.PARAM or buf.addrspace != AddrSpace.GLOBAL: continue
      ax = [x for x in ptr.src[1].toposort() if x.op is Ops.SPECIAL]
      writers = (self._grid_count(uops) or 1) * self._lane_count(uops)
      if not ax: return writers > 1                # a constant address: only safe while one writer exists
      xs = {}
      for x in ax: xs.setdefault(x.arg[0], []).append(x)
      live = [x for x in ax if x.src[0].vmin != x.src[0].vmax]
      if not live: continue                        # every axis is a single value: one writer
      zero = {x: x.const_like(0) for x in ax}
      base = ptr.src[1].substitute(zero).simplify()
      if base.vmin != base.vmax: continue          # not provable here, leave it to the body
      # any live axis that does not move the address means several writers land on it: the lanes of that
      # axis each store their own partial (a split reduce), and the last one wins. Measured on an MLP,
      # BEAM split the *batch* axis of the bias gradient over two blocks and both came back at half.
      for x in live:
        one = dict(zero); one[x] = x.const_like(1)
        moved = ptr.src[1].substitute(one).simplify()
        if moved.vmin == moved.vmax and int(moved.vmin) == int(base.vmin): return True
    return False

  def _per_lane_body(self, kernel:list[str], uops:list[UOp], blkidx:str, rebase:str="",
                     blocks:int|None=None) -> tuple[list[str], list[str]]:
    """(guard, body) for the per-lane path, plus the serialization it needs.

    This path DMA's the *whole* buffer into UB and writes the *whole* buffer back (see the note where
    the prologue is built). That is only sound on one core: with two blocks both write the same GM
    range and the loser's untouched half ends up in the output. Measured on a 310B1: a 2-block copy
    kernel came back all zeros even after the pipe was fixed, and the renderer only computed one
    block's slice into UB.

    So for a multi-block launch one core runs everything and the others exit before the first DMA.
    Serial, and only used where the vector path can't express the index map -- but correct. The guard
    has to sit above the prologue, hence the split return.
    """
    lanes = self._lane_count(uops)
    if (nblk:=self._grid_count(uops)) in (None, 1):
      return [], ["  " + x if x else x for x in [f"for (int lid = 0; lid < {lanes}; ++lid) {{", *kernel, "}"]]
    # The grid is not always one axis: the heuristic can split it (2x4 for a 64x64 copy), and tinygrad
    # linearises it with the first axis slowest. Substituting every axis with the same `gb` therefore walks
    # only the diagonal of a split grid -- measured on a 310B1, a 64x64 permute-copy came back with a quarter
    # of its rows right and the rest stale, while the same copy at 32x32 (a single axis) was exact. So give
    # each axis its own digit of the linear block id.
    ext = []
    for u in uops:
      if u.op is Ops.SPECIAL and u.arg[0] == "g":
        try: ext.append(int(u.src[0].vmax))
        except (TypeError, ValueError): ext = []; break
    ext = ext if len(ext) > 1 else [nblk]
    # `rebase` is the first block of the pass this body runs in (see the chunked prologue): the UB
    # indices it computes have to start at 0 in every pass, or the second pass reads the first one's slot
    gbs = f"(gb-{rebase})" if rebase else "gb"
    exprs = []
    for k in range(len(ext)):
      stride = 1
      for e in ext[k + 1:]: stride *= e
      exprs.append(gbs if len(ext) == 1 else f"(({gbs}/{stride})%{ext[k]})")
    inner, seen = [], 0
    for line in kernel:
      while blkidx in line:
        line = line.replace(blkidx, exprs[seen] if seen < len(exprs) else "gb", 1)
        seen += 1
      inner.append(line)
    first, count = rebase or "0", blocks or nblk
    return [f"  if ({blkidx} != 0) return;  // one DMA covers the whole buffer: a 2nd block would race"], \
           [f"  for (int gb = {first}; gb < ({first})+{count}; ++gb) {{",
            f"    for (int lid = 0; lid < {lanes}; ++lid) {{",
            *("      " + x for x in inner), "    }", "  }"]

  def _tile_split(self, plan:"cce_vec.VecPlan", nbufs:int, banks:int=1) -> tuple[int, int]:
    """(elements per chunk, chunk count) for one block, so the working set fits UB.

    The buffers scale with the chunk, the temporaries do not: a temporary is one vector register's
    worth of UB (a lane group) and is rewritten by every statement. So the room left for buffers is
    ub_size - ntemps*lane_bytes, and each chunk is a whole number of vector groups on a 32B boundary.
    With no UB size known (dav-m100 has no platform ini) there is nothing to split against.
    """
    ub = self.arch_info.ub_size
    if ub is None or plan.per_block <= 0: return plan.per_block, 1
    blk, it = self.arch_info.ub_block, plan.dtype.itemsize
    room = ub - round_up(it * plan.lanes, blk) * plan.ntemps
    if room <= 0: return plan.per_block, 1
    cap_bytes = min(room // max(nbufs * banks, 1), it * plan.per_block)  # a slot per buffer per bank
    cap = (cap_bytes - cap_bytes % blk) // it
    cap -= cap % plan.lanes
    if cap >= plan.per_block: return plan.per_block, 1
    # the chunk has to divide the block's slice, or the last pass would run past it: walk down in whole
    # vector groups until it does. No divisor means the caller keeps the assert (a partial tail would
    # need a mask plus a short DMA, which is a different kernel, not a smaller tile).
    while cap >= plan.lanes and plan.per_block % cap: cap -= plan.lanes
    if cap < plan.lanes or plan.per_block % cap: return plan.per_block, 1
    return cap, plan.per_block // cap

  def _tiling(self, plan:"cce_vec.VecPlan", nbufs:int) -> tuple[int, int, int]:
    """(chunk, chunk count, banks). Two banks when that still tiles, so MTE2 can run ahead of V.

    Ping-pong doubles the UB every buffer needs, so it can shrink the chunk; if that leaves an odd chunk
    count (the unrolled loop works in pairs) or no split at all, one bank is the better answer. A fill has
    nothing to prefetch, so it stays single-buffered.
    """
    chunk, nchunks = self._tile_split(plan, nbufs)
    # four pipe pairs per bank and the ids are one shared pool, so two banks need eight of them. A
    # 100-class core has four (see ev()), and a shared id hangs the core rather than just corrupting data.
    if (self.arch_info.event_ids or 4) < 8 or chunk >= plan.per_block or plan.fill is not None \
       or not getenv("A_PINGPONG", 1) or not getenv("A_SYNC", 1):
      return chunk, nchunks, 1
    c2, n2 = self._tile_split(plan, nbufs, banks=2)
    return (c2, n2, 2) if c2 <plan.per_block and n2 % 2 == 0 and n2 >= 2 else (chunk, nchunks, 1)

  def render_kernel(self, function_name:str, kernel:list[str], bufs:list[tuple[str,tuple[UOp,bool]]], uops:list[UOp],
                    prefix:list[str]|None=None) -> str:
    # a cube matmul hands its tile over as a marker and gets a whole AIC kernel back; the body it wrote is
    # only there to make the buffers the program's parameters, and it is not rendered at all
    if (mm:=cube_tile(function_name)) is not None:
      m, n, k, dt_in = mm
      return cube_mm_src(function_name, m, n, k, dtype_in=dt_in, dtype_out="float32", layout="rowmajor", out_layout="rowmajor")
    # before any emission: the symbol must be unique per body (see kernel_symbol)
    function_name = kernel_symbol(function_name, kernel)
    plan = self._vec_plan(uops)
    if self._split_reduce(uops):
      raise RuntimeError("ASCEND: this tile hands one output element to several lanes or blocks (a split "
                         "reduce), which this backend cannot accumulate -- refusing it is the only correct "
                         "thing to do here (see cce.py:_split_reduce)")
    if plan is None and self._uses_scalar_fp(uops):
      self.arch_info.require_scalar_fp("the kernel body computes on floats element by element")
    blk, params, defines, ubslot = self.arch_info.ub_block, [], [], {}
    tile = plan is not None          # the vector path keeps only this aicore's slice in UB
    glob = [b for b in bufs if b[1][0].addrspace != AddrSpace.ALU]
    micro = tile and self.arch_info.tier == "micro"
    # a micro tile is one call per statement with repeats, so there is nothing to ping-pong or to split.
    # Coalescing folds several tinygrad blocks into that one call (`repeats` and `lenBurst` both scale),
    # which shrinks the launch without adding a slice or a loop.
    coal = self._coalesce(self._grid_count(uops), plan) if micro else 1
    chunk, nchunks, banks = (coal * plan.per_block, 1, 1) if micro else \
                            (self._tiling(plan, len(glob)) if tile else (0, 1, 1))
    # The per-lane path below walks *every* tinygrad block in one pass and DMA's the whole buffer, so UB
    # has to hold all of it. A batch-sized elementwise map does not fit -- 49152 fp32 in and out is 393216B
    # on a part with 253952B -- so the walk is split: each pass rebases the block loop onto its own slice
    # and DMA's `pass_elems` at the matching GM offset. Only a map whose buffers are all one size can be
    # split, because a broadcast buffer has to stay whole in UB.
    lane_bufs = [u for _,(_u,(u,_m)) in enumerate(bufs) if u.addrspace != AddrSpace.ALU]
    pass_elems, pass_blocks, npass = 0, 0, 1
    if not tile and len({u.max_numel() for u in lane_bufs}) == 1 \
       and (ub_room := self.arch_info.ub_size) is not None and (nlane:=self._grid_count(uops)) and nlane > 1:
      numel = lane_bufs[0].max_numel()
      per_blk, nbytes = numel // nlane, sum(u.dtype.itemsize for u in lane_bufs)
      if per_blk and numel % nlane == 0 and nbytes and ub_room // nbytes < numel:
        k = (ub_room // nbytes) // per_blk           # blocks whose slice fits, in and out together
        while k >= 1 and nlane % k: k -= 1           # every pass covers the same count
        if 1 <= k < nlane and (k * per_blk * lane_bufs[0].dtype.itemsize) % blk == 0:
          pass_elems, pass_blocks, npass = k * per_blk, k, nlane // k
    ub_off, ub, ubname_i = 0, 0, []
    for i,(name,(u,mutable)) in enumerate(bufs):
      if u.addrspace == AddrSpace.ALU:  # a scalar kernel argument, passed by value
        params.append(f"{self._render_dtype(u.dtype, 1, AddrSpace.ALU, override_ptr=False)} {name}")
        continue
      keep = plan.dtype.itemsize * chunk * banks if tile else \
             (pass_elems if pass_elems else u.max_numel()) * u.dtype.itemsize
      ulen = round_up(max(keep, blk), blk)
      params.append(f"{self._render_dtype(u.dtype, 1, u.addrspace, override_ptr=True)} g{i}")
      ubname = f"ub{u.arg.slot}" if tile else name
      ubname_i.append(ubname)
      ubslot[u.arg.slot] = (ubname, ub_off)
      defines.append(f"#define {ubname} ((__ubuf__ {self._render_dtype(u.dtype, 1, AddrSpace.REG, override_ptr=True)}){ub_off})")
      ub_off += ulen
      ub += ulen
    if tile:
      tsz = round_up(plan.dtype.itemsize * (chunk if micro else plan.lanes), blk)
      for t in range(plan.ntemps):
        defines.append(f"#define t{t} ((__ubuf__ {self._render_dtype(plan.dtype, 1, AddrSpace.REG, override_ptr=True)}){ub_off})")
        ub_off += tsz
        ub += tsz
    if (ub_size := self.arch_info.ub_size) is not None:
      assert ub <= ub_size, (f"CCE: kernel needs {ub} bytes of UB, {self.arch_info.name} has {ub_size}"
                             f"{' per AIV' if self.arch_info.decoupled else ''}, even at one vector group "
                             f"per chunk. A smaller tile is not possible for this kernel.")

    # ccec already inserts pipe sync (--cce-auto-sync is on by default); ours is explicit so the order is
    # visible and the ping-pong has events to hang the prefetch on. A_SYNC=0 drops only our own flags, which
    # is the first thing to try if the two ever disagree on a real core (it also forces a single bank).
    sync = bool(getenv("A_SYNC", 1))
    # the per-lane body stores into UB from the scalar unit; the tiled body uses vector instructions. A
    # PIPE_V flag would wait on a unit that did nothing and the store DMA would read stale UB (measured:
    # a copy kernel came back all zeros on a 310B1).
    pipe = "PIPE_V" if tile else "PIPE_S"
    sync_in = [f"set_flag(PIPE_MTE2, {pipe}, EVENT_ID0);", f"wait_flag(PIPE_MTE2, {pipe}, EVENT_ID0);"] if sync else []
    sync_out = [f"set_flag({pipe}, PIPE_MTE3, EVENT_ID0);", f"wait_flag({pipe}, PIPE_MTE3, EVENT_ID0);"] if sync else []
    if not tile:  # the per-lane body moves a whole buffer per DMA: tiling is what the vector path owns
      # a chunked pass moves `pass_elems` at GM offset c*pass_elems; without one, the whole buffer at 0
      gm = (f"(g{{i}}+c*{pass_elems})" if pass_elems else "g{i}")
      prologue = [dma_copy("gm_to_ubuf", ubname_i[i], gm.format(i=i), (pass_elems or u.max_numel()) * u.dtype.itemsize, blk)
                  for i,(_,(u,_m)) in enumerate(bufs) if u.addrspace != AddrSpace.ALU]
      epilogue = [dma_copy("ubuf_to_gm", gm.format(i=i), ubname_i[i], (pass_elems or u.max_numel()) * u.dtype.itemsize, blk)
                  for i,(_,(u,m)) in enumerate(bufs) if m and u.addrspace != AddrSpace.ALU]
      guard, body = self._per_lane_body(kernel, uops, "(int)get_block_idx()",
                                        rebase=f"c*{pass_blocks}" if npass > 1 else "", blocks=pass_blocks or None)
      head = [*defines, "", f"{self.kernel_typedef} {function_name}({', '.join(params)}) {{"]
      if npass == 1:
        text = [*head, *guard, *("  " + x for x in prologue), *("  " + x for x in sync_in), "", *body, "",
                *("  " + x for x in sync_out), *("  " + x for x in epilogue), "}"]
        return "\n".join((prefix or []) + [CCE_MATH] + text)
      # between passes the MTE3 of the store and the MTE2 of the next load share UB: order them, or the
      # next pass's load can land while this pass's store is still reading (same reasoning as the tile path)
      loop_sync = ["  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);", "  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);"] \
                  if sync else []
      text = [*head, *guard, f"  for (int c = 0; c < {npass}; ++c) {{",
              *("  " + x for x in prologue), *("  " + x for x in sync_in), "", *("  " + x for x in body), "",
              *("  " + x for x in sync_out), *("  " + x for x in epilogue), *loop_sync, "  }", "}"]
      return "\n".join((prefix or []) + [CCE_MATH] + text)

    hd = "c*" + str(chunk) if nchunks > 1 else ""
    # A block is 128 elements (tinygrad's own budget), which on a part with few vector cores means many
    # waves of 512B. The launch is clamped to the core count (see AscendProgram), so each block walks a
    # strided set of tinygrad blocks here: one launch, and the head/tail cost is paid once per core.
    # the wrapper needs the launch to be clamped (see cce_arch.grid_override), and it needs a loop that
    # iterates -- which on a 310B1 the raw DMA + vector intrinsics do not (measured, oncard.py bare loop_addr)
    nblk = self._grid_count(uops)
    persistent = nblk is not None and nblk > 1 and cce_arch.grid_override() is not None
    blkidx = "vb" if persistent else "(int)get_block_idx()"
    span = chunk if micro else plan.per_block   # coalesced: one block covers `chunk` elements
    def gmptr(i:int, off:str) -> str:
      return f"(g{i}+{blkidx}*{span}" + (f"+{off}" if off else "") + ")"
    def ubptr(slot:int, off:str) -> str: return f"{ubslot[slot][0]}{off}"
    nb = plan.dtype.itemsize * chunk
    # a buffer that is only written has nothing to fetch: loading it costs a full MTE2 pass and, for a
    # fill, reads device memory that is about to be overwritten. Ask the uops which slots are LOADed.
    read = {u.src[0].src[0].arg.slot for u in uops if u.op is Ops.LOAD and u.src[0].op is Ops.INDEX
            and u.src[0].src[0].op is Ops.PARAM}
    ins  = [(i, u) for i,(_,(u,_m)) in enumerate(bufs) if u.addrspace != AddrSpace.ALU and u.arg.slot in read]
    outs = [(i, u) for i,(_,(u,m)) in enumerate(bufs) if m and u.addrspace != AddrSpace.ALU]

    if banks == 1:
      # One bank: every iteration reads and writes the same UB, so consecutive iterations have to be
      # ordered against the compute in *both* directions. Two of those pairs are new -- with one block
      # per launch the stream used to give them for free, and inside one kernel it does not:
      #   V -> MTE2 : the next load must not overwrite ub-in while the compute still reads it
      #   MTE3 -> V : the next compute must not overwrite ub-out while MTE3 still reads it
      # Measured on a 310B1: `mul` came back 3x too large and drifting, `add`/`fma` likewise, while
      # `fill` still passed -- a fill loads nothing, so a clobbered ub-in is invisible there.
      # four pairs, four ids: one pool slot each, or the waits would eat each other's flags
      # one pass needs none of the loop-carried pairs: ub-in and ub-out are touched once. Keep the minimal
      # two pairs there (that is the shape measured exact on a 310B1) and pay for four only when looping.
      # one way to cover more than one tinygrad block: coalescing, which is the one measured exact on the
      # card. Slicing them up instead is a documented dead end on this part (see ARCHS.md).
      loops = nchunks > 1 or persistent
      free_in = [f"  wait_flag(PIPE_V, PIPE_MTE2, {ev(EV_V_MTE2)});"] if sync and loops else []  # ub-in is free
      release_in = [f"  set_flag(PIPE_V, PIPE_MTE2, {ev(EV_V_MTE2)});"] if sync and loops else []
      free_out = [f"  wait_flag(PIPE_MTE3, PIPE_V, {ev(EV_MTE3_V)});"] if sync and loops else []
      release_out = [f"  set_flag(PIPE_MTE3, PIPE_V, {ev(EV_MTE3_V)});"] if sync and loops else []
      load_sync = [f"  set_flag(PIPE_MTE2, PIPE_V, {ev(EV_MTE2_V)});",
                   f"  wait_flag(PIPE_MTE2, PIPE_V, {ev(EV_MTE2_V)});"] if sync else []
      store_sync = [f"  set_flag(PIPE_V, PIPE_MTE3, {ev(EV_V_MTE3)});",
                    f"  wait_flag(PIPE_V, PIPE_MTE3, {ev(EV_V_MTE3)});"] if sync else []
      inner = [*free_in,
               *("  " + dma_copy("gm_to_ubuf", ubptr(u.arg.slot, ""), gmptr(i, hd), nb, blk)
                 for i,u in ins),
               *load_sync,
               *free_out, "",
               *(vec_body_micro(plan, {k: v[0] for k, v in ubslot.items()}, chunk) if micro
                 else vec_body_raw(self, plan, ubslot, chunk)), "",
               *release_in,
               *store_sync,
               *("  " + dma_copy("ubuf_to_gm", gmptr(i, hd), ubptr(u.arg.slot, ""), nb, blk)
                 for i,u in outs),
               *release_out]
      pre = ['#include "kernel_operator.h"', "using namespace AscendC;", ""] if micro else []
      seed = [f"  set_flag(PIPE_V, PIPE_MTE2, {ev(EV_V_MTE2)});", f"  set_flag(PIPE_MTE3, PIPE_V, {ev(EV_MTE3_V)});"] \
             if sync and loops else []
      body = [*seed, f"  for (int c = 0; c < {nchunks}; ++c) {{", *("  " + x for x in inner), "  }"]
      name = f"{function_name}__b{nblk // coal}" if (micro and coal > 1 and nblk) else function_name
      head = [*pre, *defines, "", f"{self.kernel_typedef} {name}({', '.join(params)}) {{"]
      return "\n".join((prefix or []) + wrap_persistent(head, body, nblk if persistent else None))

    # Two banks: chunk c lives in bank c&1, and the loop is unrolled in pairs because a flag takes a
    # literal event id (a register would not do). Per half: prefetch the next chunk into the *other*
    # bank, wait for this bank, compute it, store it, then release it. Bank 1 starts out free, so the
    # prologue seeds that one event -- a wait_flag with no matching set_flag would block for ever.
    def prefetch(bank:int, off:str, guard:str|None) -> list[str]:
      body = [f"    wait_flag(PIPE_V, PIPE_MTE2, {ev(EV_V_MTE2, bank)});",
              *[f"    {dma_copy('gm_to_ubuf', ubptr(u.arg.slot, f'+{bank * chunk}' if bank else ''), gmptr(i, off), nb, blk)}"
                for i,u in ins],
              f"    set_flag(PIPE_MTE2, PIPE_V, {ev(EV_MTE2_V, bank)});"]
      if guard is None: return body
      return [f"    if ({guard}) {{", *("  " + x for x in body), "    }"]
    def consume(bank:int, store_off:str) -> list[str]:
      off = f"{bank * chunk}+" if bank else ""
      uoff = f"+{bank * chunk}" if bank else ""
      return [f"    wait_flag(PIPE_MTE2, PIPE_V, {ev(EV_MTE2_V, bank)});",
              *("  " + x for x in vec_body_raw(self, plan, ubslot, chunk, bank_off=off)), "",
              f"    set_flag(PIPE_V, PIPE_MTE3, {ev(EV_V_MTE3, bank)});",
              f"    wait_flag(PIPE_V, PIPE_MTE3, {ev(EV_V_MTE3, bank)});",
              *[f"    {dma_copy('ubuf_to_gm', gmptr(i, store_off), ubptr(u.arg.slot, uoff), nb, blk)}" for i,u in outs],
              f"    set_flag(PIPE_MTE3, PIPE_V, {ev(EV_MTE3_V, bank)});",
              f"    wait_flag(PIPE_MTE3, PIPE_V, {ev(EV_MTE3_V, bank)});",
              f"    set_flag(PIPE_V, PIPE_MTE2, {ev(EV_V_MTE2, bank)});"]
    body = [f"  set_flag(PIPE_V, PIPE_MTE2, {ev(EV_V_MTE2, 1)});",
            *("  " + dma_copy("gm_to_ubuf", ubptr(u.arg.slot, ""), gmptr(i, ""), nb, blk) for i,u in ins),
            f"  set_flag(PIPE_MTE2, PIPE_V, {ev(EV_MTE2_V, 0)});",
            f"  for (int c = 0; c < {nchunks}; c += 2) {{",
            *prefetch(1, f"(c+1)*{chunk}", None), *consume(0, f"c*{chunk}"),
            *prefetch(0, f"(c+2)*{chunk}", f"c + 2 < {nchunks}"), *consume(1, f"(c+1)*{chunk}"),
            "  }",
            # the last pair releases both banks but has no next pass to consume them: drain them here, or
            # the core carries the sets into whatever runs next
            # only the V->MTE2 releases are left over: the MTE3->V pair is set *and* waited inside consume
            f"  wait_flag(PIPE_V, PIPE_MTE2, {ev(EV_V_MTE2, 0)});",
            f"  wait_flag(PIPE_V, PIPE_MTE2, {ev(EV_V_MTE2, 1)});"]
    head = [*defines, "", f"{self.kernel_typedef} {function_name}({', '.join(params)}) {{"]
    return "\n".join((prefix or []) + wrap_persistent(head, body, nblk if persistent else None))

# dav-m300 / dav-m310 drive the vector unit through registers and a predicate, and their memory-based
# intrinsics (vmuls(dst, src, s, rep, ...)) do not exist: ccec rejects them. The pointer-level entry points
# below are what the AscendC tensor API calls itself (basic_api/impl/dav_m300/*), and they take raw
# `__ubuf__` pointers -- so the same tile plan drives them with no TPipe, no LocalTensor and no UB allocator.
MICRO_REPEAT_BYTES = 128          # one repeat is 4 blocks of 32B, measured on a 310B1
MICRO_T = {dtypes.float32: "float", dtypes.float16: "half", dtypes.int32: "int32_t"}
MICRO_SCALAR = {"Adds": "AddsImpl", "Muls": "MulsImpl"}
MICRO_BINARY = {"Add": "AddImpl", "Sub": "SubImpl", "Mul": "MulImpl", "Max": "MaxImpl"}

def micro_decls(plan:"cce_vec.VecPlan") -> list[str]:
  """The repeat/mask parameters the micro calls take, declared once.

  They are constants for a given chunk, so they are declared once per kernel body.
  """
  stride = MICRO_REPEAT_BYTES // 32
  return ["  uint64_t vmask[2] = {0xffffffffffffffffULL, 0xffffffffffffffffULL};",
          f"  UnaryRepeatParams urp; urp.srcRepStride = {stride}; urp.dstRepStride = {stride};",
          f"  BinaryRepeatParams brp; brp.src0RepStride = {stride}; brp.src1RepStride = {stride}; brp.dstRepStride = {stride};"]

def vec_body_micro(plan:"cce_vec.VecPlan", names:dict[int, str], chunk:int|None=None) -> list[str]:
  """One call per statement over the whole chunk, in the vendor's pointer-level form.

  The repeat count is bytes/128, so a 512B fp32 tile is 4 repeats and a 256B fp16 tile is 2 -- the same
  instruction covers a different number of elements per dtype, which is why this is computed from bytes.
  """
  chunk = chunk or plan.per_block
  nbytes = plan.dtype.itemsize * chunk
  if nbytes % MICRO_REPEAT_BYTES:
    raise cce_vec._Bail(f"a {nbytes}B tile is not a whole number of {MICRO_REPEAT_BYTES}B repeats")
  reps, stride, t = nbytes // MICRO_REPEAT_BYTES, MICRO_REPEAT_BYTES // 32, MICRO_T[plan.dtype]
  def ptr(slot:str) -> str: return names[int(slot[2:])] if slot.startswith("ub") else f"t{slot[1:]}"
  out = micro_decls(plan)
  if plan.fill is not None:
    out.append(f"  DuplicateImpl<{t}>({ptr(plan.out)}, ({t})({plan.fill}), vmask, {reps}, 1, {stride});")
    return out
  for st in plan.steps:
    d, srcs = ptr(st.dst), [ptr(x) for x in st.srcs]
    if st.arity == "s":
      if (fn:=MICRO_SCALAR.get(st.ascendc)) is None: raise cce_vec._Bail(f"no pointer-level {st.ascendc} here")
      out.append(f"  {fn}<{t}>({d}, {srcs[0]}, ({t})({st.scalar}), vmask, {reps}, urp);")
    elif st.arity == "b":
      if (fn:=MICRO_BINARY.get(st.ascendc)) is None: raise cce_vec._Bail(f"no pointer-level {st.ascendc} here")
      out.append(f"  {fn}<{t}>({d}, {srcs[0]}, {srcs[1]}, vmask, {reps}, brp);")
    else: raise cce_vec._Bail(f"unary {st.ascendc} has no pointer-level form yet")
  return out

def _slot(u:UOp) -> int: return u.arg.slot

def fill_word(plan:"cce_vec.VecPlan") -> tuple[str, int]:
  """(C type, bit pattern) for a constant fill.

  A fill stores a bit pattern, not a float expression, so it stays legal on dav-m100 and dav-c310
  where the cores have no scalar float unit at all: the store is an integer store either way.
  """
  import struct
  it = plan.dtype.itemsize
  ct = {1: "unsigned char", 2: "unsigned short", 4: "unsigned int", 8: "unsigned long long"}[it]
  word_t = {1: "B", 2: "H", 4: "I", 8: "Q"}[it]
  if not dtypes.is_float(plan.dtype): return ct, int(plan.fill) & ((1 << (8 * it)) - 1)
  # a float fill stores the *bit pattern*: this is the point of the trick, so pack it, do not cast it
  return ct, struct.unpack("<" + word_t, struct.pack("<" + {2: "e", 4: "f", 8: "d"}[it], float(plan.fill)))[0]

def vec_body_raw(ren:"CCERenderer", plan:"cce_vec.VecPlan", ubslot:dict[int, tuple[str,int]],
                 chunk:int|None=None, bank_off:str="") -> list[str]:
  """One intrinsic call per op, over the whole upcast group.

  repeat is always 1: one repeat covers 256B (8 blocks), and a lane group is at most that. The
  argument order is the one from the reference kernel, vadd(dst, s0, s1, repeat, blkStride*3,
  repStride*3), with a full-window stride of 1 block inside a repeat and 8 blocks between repeats.
  """
  chunk = chunk or plan.per_block
  # Only the bank offset moves the UB pointer. The chunk loop moves the *GM* pointer: every pass fills
  # the same UB slot from scratch, so `+c*chunk` here would read whatever the previous pass left.
  base = bank_off or ""
  groups = max(1, chunk // plan.lanes)
  if plan.fill is not None:
    # no intrinsic needed: the tile is one 128-bit broadcast of a bit pattern
    ct, word = fill_word(plan)
    u = ubslot[int(plan.out[2:])][0]
    return [f"  for (int lid = 0; lid < {chunk}; ++lid) *(((__ubuf__ {ct}*){u}) + lid) = ({ct}){word}ull;"]
  hi, lo = cce_vec.vector_mask(plan.lanes)
  mask = f"  set_vector_mask((uint64_t)0x{hi:016x}, (uint64_t)0x{lo:016x});"
  if groups == 1: return [mask, *_vec_steps(plan, ubslot, lane_off=base or None)]
  # the lane loop is still here, but every iteration is one vector instruction instead of `lanes` scalars
  body = _vec_steps(plan, ubslot, lane_off=f"{base}lid*{plan.lanes}")
  return [mask, f"  for (int lid = 0; lid < {groups}; ++lid) {{", *("  " + x for x in body), "  }"]

def _vec_steps(plan:"cce_vec.VecPlan", ubslot:dict[int, tuple[str,int]], lane_off:str|None) -> list[str]:
  def ptr(slot:str) -> str:
    if slot.startswith("t"): return slot   # a temporary is one group of scratch, rewritten by every step
    return f"{ubslot[int(slot[2:])][0]}+{lane_off}" if lane_off else ubslot[int(slot[2:])][0]
  out = []
  for st in plan.steps:
    d, a = ptr(st.dst), ptr(st.srcs[0])
    if st.arity == "b": out.append(f"{st.raw}({d}, {a}, {ptr(st.srcs[1])}, 1, 1, 1, 1, 8, 8, 8);")
    elif st.arity == "s": out.append(f"{st.raw}({d}, {a}, ({ren_dtype(plan)})({st.scalar}), 1, 1, 1, 8, 8);")
    else: out.append(f"{st.raw}({d}, {a}, 1, 1, 1, 8, 8);")
  return ["  " + x for x in out]

def ren_dtype(plan:"cce_vec.VecPlan") -> str:
  """The C scalar type of the tile: it is also the type of an immediate, and ccec type-checks it."""
  dt, it = plan.dtype, plan.dtype.itemsize
  if dtypes.is_float(dt): return {2: "half", 4: "float", 8: "double"}[it]
  if dt == dtypes.bool: return "unsigned char"
  return f"{'unsigned ' if dt in (dtypes.uint8, dtypes.uint16, dtypes.uint32, dtypes.uint64) else ''}" + \
         {1: "char", 2: "short", 4: "int", 8: "long"}[it]

# The event ids are one shared pool keyed by id, *not* by (src, dst): two pairs that are alive at the same
# time must not share one, or a wait consumes the other pair's flag. Measured on a 310B1: sharing
# EVENT_ID0 between the V->MTE2 and MTE3->V pairs hung the core on the first kernel of the sweep.
# A 100-class core has four ids (ccec rejects EVENT_ID4 for dav-c100/l100/m100/t100); the rest have eight.
EV_V_MTE2, EV_MTE2_V, EV_V_MTE3, EV_MTE3_V = 0, 1, 2, 3
def ev(kind:int, bank:int=0) -> str: return f"EVENT_ID{4 * bank + kind}"

def wrap_persistent(head:list[str], body:list[str], nblk:int|None) -> list[str]:
  """head ends at the function signature; body is the kernel body; the closing brace is added here.

  A grid of more than one block means many 512B waves on a part with a single vector core, and the
  per-launch cost is what dominates there (measured on a 310B1: 1024 elements took 13ms). The launch is
  clamped to the core count in AscendProgram, so each block walks a strided set of tinygrad blocks: the
  body is unchanged, the head/tail cost is paid once per core. `get_block_num()` is the actual blockDim,
  so a kernel rendered for a clamp to 1 still works when the launch is not clamped at all.
  """
  if nblk is None or nblk <= 1: return [*head, *body, "}"]
  return [*head, f"  for (int vb = (int)get_block_idx(); vb < {nblk}; vb += (int)get_block_num()) {{",
          *("  " + x if x else x for x in body), "  }", "}"]

def dma_copy(direction:str, dst:str, src:str, nbytes:int, blk:int=32) -> str:
  n_burst, len_burst = dma_bursts(nbytes, blk)
  # (dst, src, sid, nBurst, lenBurst, srcStride, dstStride)
  if direction == "gm_to_ubuf": return f"copy_gm_to_ubuf({dst}, {src}, 0, {n_burst}, {len_burst}, 0, 0);"
  return f"copy_ubuf_to_gm({dst}, {src}, 0, {n_burst}, {len_burst}, 0, 0);"


class CCEAscendCRenderer(CCERenderer):
  """AscendC emitter: the same tile model, expressed through the AscendC C++ API.

  The third-generation cores (dav-m300 / dav-m310) keep the UB DMA but gate off every raw intrinsic,
  so copy_gm_to_ubuf / vadd / set_flag are gone. AscendC is a C++ layer over the same hardware:
  TPipe/TBuf own the UB layout, DataCopy is the MTE2/MTE3 move, SetFlag/WaitFlag is the pipe sync,
  and a LocalTensor is UB with element access. That last part is what lets the per-lane body survive
  almost verbatim: only the access syntax changes, `*(p+i)` becomes `d(i)`.
  """

  ascendc = True

  def _gate(self) -> None: self.arch_info.require_ascendc()

  def __init__(self, target=None):
    super().__init__(target)
    self.compiler = CCECompiler(self.arch_info.name, ascendc=True)
    self.code_for_workitem = {"g": lambda x: "(int)GetBlockIdx()", "l": lambda x: "lid"}

  def render_access(self, u:UOp) -> str:
    # u is the INDEX of a UB buffer; AscendC tensors have element access but no pointer arithmetic
    return f"{self[u.src[0]]}({self[u.src[1]]})"

  def _vec_plan(self, uops:list[UOp]) -> "cce_vec.VecPlan|None":
    """Whole-tile vector form, in AscendC.

    Only float tiles take this path. AscendC's int scalar forms (Adds/Muls/Duplicate) route to a
    vadds/vmuls variant that dav-c100 and dav-m300 reject at compile time, while an int tile on the
    per-lane body compiles on every AscendC arch -- so int keeps the body it always had.
    """
    plan = cce_vec.plan_elementwise(uops)
    if plan is None or not dtypes.is_float(plan.dtype): return None
    return plan

  def _tiling(self, plan:"cce_vec.VecPlan", nbufs:int) -> tuple[int, int, int]:
    """(chunk, chunk count, banks). Two banks when that still tiles, so MTE2 can run ahead of V.

    Ping-pong doubles the UB every buffer needs, so it can shrink the chunk; if that leaves an odd chunk
    count (the unrolled loop works in pairs) or no split at all, one bank is the better answer. A fill has
    nothing to prefetch, so it stays single-buffered.
    """
    chunk, nchunks = self._tile_split(plan, nbufs)
    # four pipe pairs per bank and the ids are one shared pool, so two banks need eight of them. A
    # 100-class core has four (see ev()), and a shared id hangs the core rather than just corrupting data.
    if (self.arch_info.event_ids or 4) < 8 or chunk >= plan.per_block or plan.fill is not None \
       or not getenv("A_PINGPONG", 1) or not getenv("A_SYNC", 1):
      return chunk, nchunks, 1
    c2, n2 = self._tile_split(plan, nbufs, banks=2)
    return (c2, n2, 2) if c2 <plan.per_block and n2 % 2 == 0 and n2 >= 2 else (chunk, nchunks, 1)

  def render_kernel(self, function_name:str, kernel:list[str], bufs:list[tuple[str,tuple[UOp,bool]]], uops:list[UOp],
                    prefix:list[str]|None=None) -> str:
    # before any emission: the symbol must be unique per body (see kernel_symbol)
    function_name = kernel_symbol(function_name, kernel)
    plan = self._vec_plan(uops)
    if self._split_reduce(uops):
      raise RuntimeError("ASCEND: this tile hands one output element to several lanes or blocks (a split "
                         "reduce), which this backend cannot accumulate -- refusing it is the only correct "
                         "thing to do here (see cce.py:_split_reduce)")
    if plan is None and self._uses_scalar_fp(uops):
      self.arch_info.require_scalar_fp("the kernel body computes on floats element by element")
    tile = plan is not None
    blk, params, defines, tbuls, decls = self.arch_info.ub_block, [], [], [], []
    glob = [b for b in bufs if b[1][0].addrspace != AddrSpace.ALU]
    chunk, nchunks, banks = self._tiling(plan, len(glob)) if tile else (0, 1, 1)
    read = {u.src[0].src[0].arg.slot for u in uops if u.op is Ops.LOAD and u.src[0].op is Ops.INDEX
            and u.src[0].src[0].op is Ops.PARAM} if tile else set()
    copies_in, copies_out, slots, ub = [], [], {}, 0
    for i,(name,(u,mutable)) in enumerate(bufs):
      if u.addrspace == AddrSpace.ALU:  # a scalar kernel argument, passed by value
        params.append(f"{self._render_dtype(u.dtype, 1, AddrSpace.ALU, override_ptr=False)} {name}")
        continue
      t = self._render_dtype(u.dtype, 1, AddrSpace.REG)
      nelem = chunk if tile else round_up(max(u.max_numel() * u.dtype.itemsize, blk), blk) // u.dtype.itemsize
      base = f"(int)GetBlockIdx()*{plan.per_block}" if tile else None
      off = f"{base}+c*{chunk}" if (tile and nchunks > 1) else base
      params.append(f"GM_ADDR p{i}")
      defines.append(f"#define {name} d{i}")
      slots[u.arg.slot] = f"d{i}"
      tbuls.append(f"  TBuf<TPosition::VECCALC> b{i};")
      decls += [f"  pipe.InitBuffer(b{i}, {round_up(nelem * u.dtype.itemsize * banks, blk)});",
                f"  LocalTensor<{t}> d{i} = b{i}.Get<{t}>();",
                f"  GlobalTensor<{t}> g{i};", f"  g{i}.SetGlobalBuffer((__gm__ {t}*)p{i});"]
      if tile and u.arg.slot not in read: pass   # write-only buffer: nothing to fetch
      else: copies_in.append(f"  DataCopy(d{i}, g{i}[{off}], {nelem});" if tile else f"  DataCopy(d{i}, g{i}, {nelem});")
      if mutable:
        copies_out.append(f"  DataCopy(g{i}[{off}], d{i}, {nelem});" if tile else f"  DataCopy(g{i}, d{i}, {nelem});")
      ub += round_up(nelem * u.dtype.itemsize * banks, blk)  # ping-pong keeps two banks per buffer
    if tile:
      t = ren_dtype(plan)
      for k in range(plan.ntemps):
        tbuls.append(f"  TBuf<TPosition::VECCALC> tb{k};")
        decls += [f"  pipe.InitBuffer(tb{k}, {round_up(plan.dtype.itemsize * plan.lanes, blk)});",
                  f"  LocalTensor<{t}> T{k} = tb{k}.Get<{t}>();"]
        ub += round_up(plan.dtype.itemsize * plan.lanes, blk)
    if (ub_size := self.arch_info.ub_size) is not None:
      assert ub <= ub_size, (f"CCE/AscendC: kernel needs {ub} bytes of UB, {self.arch_info.name} has {ub_size}"
                             f"{' per AIV' if self.arch_info.decoupled else ''}, even at one vector group "
                             f"per chunk. A smaller tile is not possible for this kernel.")

    pre = ["  TPipe pipe;", *tbuls, *decls]
    if not tile:
      guard, body = self._per_lane_body(kernel, uops, "(int)GetBlockIdx()")
      text = ['#include "kernel_operator.h"', "using namespace AscendC;", "", *defines, "",
              f"{self.kernel_typedef} {function_name}({', '.join(params)}) {{", *guard, *pre, "",
              *copies_in, "  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);", "  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);", "",
              *body, "", "  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);", "  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);",
              *copies_out, "}"]
      return "\n".join((prefix or []) + [CCE_MATH] + text)

    def gmidx(off:str) -> str: return f"(int)GetBlockIdx()*{plan.per_block}" + (f"+{off}" if off else "")
    ins  = [i for i,(_,(u,_m)) in enumerate(bufs) if u.addrspace != AddrSpace.ALU]
    outs = [i for i,(_,(u,m)) in enumerate(bufs) if m and u.addrspace != AddrSpace.ALU]
    read_i = {i for i in ins if bufs[i][1][0].arg.slot in read}
    def dcin(bank:int, off:str) -> list[str]:
      return [f"DataCopy(d{i}[{bank * chunk}], g{i}[{gmidx(off)}], {chunk});" for i in ins if i in read_i]
    def dcout(bank:int, off:str) -> list[str]:
      return [f"DataCopy(g{i}[{gmidx(off)}], d{i}[{bank * chunk}], {chunk});" for i in outs]

    if banks == 1:
      off = f"c*{chunk}" if nchunks > 1 else ""
      sync = bool(getenv("A_SYNC", 1))
      inner = [*("  " + x for x in dcin(0, off)),
               *(["  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);", "  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);"] if sync else []), "",
               *ascendc_body(plan, slots, chunk, nchunks), "",
               *(["  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);", "  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);"] if sync else []),
               *("  " + x for x in dcout(0, off))]
      text = ['#include "kernel_operator.h"', "using namespace AscendC;", "", *defines, "",
              f"{self.kernel_typedef} {function_name}({', '.join(params)}) {{", *pre, "",
              f"  for (int c = 0; c < {nchunks}; ++c) {{", *inner, "  }", "}"]
      return "\n".join((prefix or []) + [CCE_MATH] + text)

    # ping-pong: chunk c lives in bank c&1, and pairs are unrolled so the event ids stay literal
    def prefetch(bank:int, off:str, guard:str|None) -> list[str]:
      body = [f"    WaitFlag<HardEvent::V_MTE2>(EVENT_ID{bank});", *("    " + x for x in dcin(bank, off)),
              f"    SetFlag<HardEvent::MTE2_V>(EVENT_ID{bank});"]
      return body if guard is None else [f"    if ({guard}) {{", *("  " + x for x in body), "    }"]
    def consume(bank:int, off:str) -> list[str]:
      return [f"    WaitFlag<HardEvent::MTE2_V>(EVENT_ID{bank});",
              *("    " + x for x in ascendc_body(plan, slots, chunk, 1, bank_off=bank * chunk if bank else 0)), "",
              "    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);", "    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);",
              *("    " + x for x in dcout(bank, off)),
              "    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);", "    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);",
              f"    SetFlag<HardEvent::V_MTE2>(EVENT_ID{bank});"]
    text = ['#include "kernel_operator.h"', "using namespace AscendC;", "", *defines, "",
            f"{self.kernel_typedef} {function_name}({', '.join(params)}) {{", *pre, "",
            "  SetFlag<HardEvent::V_MTE2>(EVENT_ID1);", *("  " + x for x in dcin(0, "")),
            "  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);",
            f"  for (int c = 0; c < {nchunks}; c += 2) {{",
            *prefetch(1, f"(c+1)*{chunk}", None), *consume(0, f"c*{chunk}"),
            *prefetch(0, f"(c+2)*{chunk}", f"c + 2 < {nchunks}"), *consume(1, f"(c+1)*{chunk}"),
            "  }",
            # the last pair releases both banks but has no next pass to consume them: drain them here, or
            # the core carries two set events into whatever runs next
            "  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);", "  WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);", "}"]
    return "\n".join((prefix or []) + [CCE_MATH] + text)

def ascendc_body(plan:"cce_vec.VecPlan", slots:dict[int, str], chunk:int|None=None, nchunks:int=1,
                 bank_off:int=0) -> list[str]:
  """The same tile plan, spoken in AscendC.

  AscendC's level-2 API takes a count instead of a repeat/stride triple, so every statement is
  `Op(dst, src..., lanes)`. A LocalTensor has no pointer arithmetic (`d+i` is a vector add), but
  `d[off]` is a view of the same buffer, which is what the chunk and lane loops need.
  """
  chunk = chunk or plan.per_block
  # the chunk loop moves the GM side only: every pass refills the same UB slot, so tensor views take the
  # bank offset and nothing else
  base = f"{bank_off}+" if bank_off else ""
  view = base
  groups = max(1, chunk // plan.lanes)
  loop = groups > 1
  def ref(slot:str) -> str:
    name = slots[int(slot[2:])] if slot.startswith("ub") else "T" + slot[1:]
    if slot.startswith("t"): return name          # a temporary is scratch, rewritten by every step
    return f"{name}[{base}lid*{plan.lanes}]" if loop else f"{name}[{view.rstrip('+')}]" if view else name
  t, n = ren_dtype(plan), plan.lanes
  if plan.fill is not None:
    d = slots[int(plan.out[2:])]
    if nchunks > 1: d = f"{d}[c*{chunk}]"
    return [f"  Duplicate({d}, ({t})({plan.fill}), {chunk});"]
  out = []
  for st in plan.steps:
    if st.dst == plan.out:
      d = slots[int(plan.out[2:])]
      if loop: d = f"{d}[{base}lid*{plan.lanes}]"
      elif view: d = f"{d}[{view.rstrip('+')}]"
    else:
      d = "T" + st.dst[1:]                    # no view: a temporary lives at its own base
    if st.arity == "b": out.append(f"  {st.ascendc}({d}, {ref(st.srcs[0])}, {ref(st.srcs[1])}, {n});")
    elif st.arity == "s": out.append(f"  {st.ascendc}({d}, {ref(st.srcs[0])}, ({t})({st.scalar}), {n});")
    else: out.append(f"  {st.ascendc}({d}, {ref(st.srcs[0])}, {n});")
  if not loop: return out
  return [f"  for (int lid = 0; lid < {groups}; ++lid) {{", *("  " + x for x in out), "  }"]
