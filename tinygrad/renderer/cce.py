from __future__ import annotations
import pathlib, shutil, subprocess, tempfile
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import GroupOp
from tinygrad.helpers import getenv, prod, round_up, DEBUG, cpu_objdump
from tinygrad.renderer import Compiler, CompileError
from tinygrad.renderer.cstyle import CStyleLanguage
from tinygrad.renderer import cce_vec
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

def find_ccec() -> str:
  if (p:=getenv("CCEC", "")): return p
  for home in (getenv("ASCEND_HOME_PATH", ""), getenv("ASCEND_TOOLKIT_HOME", ""), "/usr/local/Ascend/ascend-toolkit/latest"):
    if not home: continue
    for sub in ("aarch64-linux/ccec_compiler/bin/ccec", "x86_64-linux/ccec_compiler/bin/ccec",
                "compiler/ccec_compiler/bin/ccec", "tools/ccec_compiler/bin/ccec"):
      if (c:=pathlib.Path(home)/sub).exists(): return str(c)
  return shutil.which("ccec") or "ccec"

def find_llvm_objdump(ccec:str) -> str:
  return str((p:=pathlib.Path(ccec).parent/"llvm-objdump")) if p.exists() else "llvm-objdump"

def ascendc_includes() -> list[str]:
  """The AscendC kernel headers. kernel_operator.h lives under ascendc/include, and it pulls impl
  headers out of basic_api/impl, which is why all five roots are needed."""
  root = pathlib.Path(find_ccec()).parents[2] / "ascendc/include"
  return [f"-I{root}", f"-I{root}/basic_api", f"-I{root}/basic_api/interface", f"-I{root}/basic_api/impl",
          f"-I{root}/highlevel_api"]

class CCECompiler(Compiler):
  def __init__(self, arch:str="dav-m100", opt:str="-O2", ascendc:bool=False):
    self.arch, self.opt, self.ascendc = arch, opt, ascendc
    super().__init__(f"compile_cce_{'ascendc_' if ascendc else ''}{arch}")

  def compile(self, src:str) -> bytes:
    with tempfile.TemporaryDirectory() as d:
      s, o = pathlib.Path(d)/"k.cce", pathlib.Path(d)/"k.o"
      s.write_text(src)
      ccec = find_ccec()
      args = [ccec, f"--cce-aicore-arch={self.arch}", "-x", "cce", "-std=c++17", self.opt, "-c", str(s), "-o", str(o)]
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

class CCERenderer(CStyleLanguage):
  device = "ASCEND"
  has_local = True
  has_shared = False
  supports_float4 = False
  # a 32B burst over-reads the tail of a buffer that isn't 32B aligned
  overread = 32
  global_max = (65535, 65535, 65535)
  local_max = (LANES, 1, 1)
  kernel_typedef = 'extern "C" __global__ [aicore] void'
  buffer_prefix = "__gm__ "
  buffer_suffix = ""
  smem_prefix = "__ubuf__ "
  # "g" is the aicore the block runs on. "l" is not a hardware thread here: it is the serial lane
  # loop the kernel body runs in, one vector per iteration after the compiler vectorizes it.
  code_for_workitem = {"g": lambda x: "(int)get_block_idx()", "l": lambda x: "lid"}
  type_map = {**CStyleLanguage.type_map, dtypes.bf16: "bfloat16_t", dtypes.bool: "unsigned char"}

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
    self.local_max = (LANES, 1, 1)
    self.compiler = CCECompiler(self.arch_info.name)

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
    for st in plan.steps:
      if self.arch_info.has(st.raw, kind) is not True: return None
    return plan

  def _lane_count(self, uops:list[UOp]) -> int:
    return prod([int(u.src[0].vmax) for u in uops if u.op is Ops.SPECIAL and u.arg[0] == "l"]) or 1

  def _tile_split(self, plan:"cce_vec.VecPlan", nbufs:int) -> tuple[int, int]:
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
    cap_bytes = min(room // max(nbufs, 1), it * plan.per_block)  # every global buffer gets a slot
    cap = (cap_bytes - cap_bytes % blk) // it
    cap -= cap % plan.lanes
    if cap >= plan.per_block: return plan.per_block, 1
    # the chunk has to divide the block's slice, or the last pass would run past it: walk down in whole
    # vector groups until it does. No divisor means the caller keeps the assert (a partial tail would
    # need a mask plus a short DMA, which is a different kernel, not a smaller tile).
    while cap >= plan.lanes and plan.per_block % cap: cap -= plan.lanes
    if cap < plan.lanes or plan.per_block % cap: return plan.per_block, 1
    return cap, plan.per_block // cap

  def render_kernel(self, function_name:str, kernel:list[str], bufs:list[tuple[str,tuple[UOp,bool]]], uops:list[UOp],
                    prefix:list[str]|None=None) -> str:
    plan = self._vec_plan(uops)
    if plan is None and self._uses_scalar_fp(uops):
      self.arch_info.require_scalar_fp("the kernel body computes on floats element by element")
    blk, params, defines, ubslot = self.arch_info.ub_block, [], [], {}
    tile = plan is not None          # the vector path keeps only this aicore's slice in UB
    glob = [b for b in bufs if b[1][0].addrspace != AddrSpace.ALU]
    chunk, nchunks = self._tile_split(plan, len(glob)) if tile else (0, 1)
    ub_off, ub, ubname_i = 0, 0, []
    for i,(name,(u,mutable)) in enumerate(bufs):
      if u.addrspace == AddrSpace.ALU:  # a scalar kernel argument, passed by value
        params.append(f"{self._render_dtype(u.dtype, 1, AddrSpace.ALU, override_ptr=False)} {name}")
        continue
      keep = plan.dtype.itemsize * chunk if tile else u.max_numel() * u.dtype.itemsize
      ulen = round_up(max(keep, blk), blk)
      params.append(f"{self._render_dtype(u.dtype, 1, u.addrspace, override_ptr=True)} g{i}")
      ubname = f"ub{u.arg.slot}" if tile else name
      ubname_i.append(ubname)
      ubslot[u.arg.slot] = (ubname, ub_off)
      defines.append(f"#define {ubname} ((__ubuf__ {self._render_dtype(u.dtype, 1, AddrSpace.REG, override_ptr=True)}){ub_off})")
      ub_off += ulen
      ub += ulen
    if tile:
      tsz = round_up(plan.dtype.itemsize * plan.lanes, blk)
      for t in range(plan.ntemps):
        defines.append(f"#define t{t} ((__ubuf__ {self._render_dtype(plan.dtype, 1, AddrSpace.REG, override_ptr=True)}){ub_off})")
        ub_off += tsz
        ub += tsz
    if (ub_size := self.arch_info.ub_size) is not None:
      assert ub <= ub_size, (f"CCE: kernel needs {ub} bytes of UB, {self.arch_info.name} has {ub_size}"
                             f"{' per AIV' if self.arch_info.decoupled else ''}, even at one vector group "
                             f"per chunk. A smaller tile is not possible for this kernel.")

    sync_in = ["set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);", "wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);"]
    sync_out = ["set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);", "wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);"]
    if not tile:  # the per-lane body still moves the whole buffer in one DMA: tiling is the vector path's job
      prologue = [dma_copy("gm_to_ubuf", ubname_i[i], f"g{i}", u.max_numel() * u.dtype.itemsize, blk)
                  for i,(_,(u,_m)) in enumerate(bufs) if u.addrspace != AddrSpace.ALU]
      epilogue = [dma_copy("ubuf_to_gm", f"g{i}", ubname_i[i], u.max_numel() * u.dtype.itemsize, blk)
                  for i,(_,(u,m)) in enumerate(bufs) if m and u.addrspace != AddrSpace.ALU]
      body = [f"  for (int lid = 0; lid < {self._lane_count(uops)}; ++lid) {{", *("  " + x for x in kernel), "  }"]
      text = [*defines, "", f"{self.kernel_typedef} {function_name}({', '.join(params)}) {{",
              *("  " + x for x in prologue), *("  " + x for x in sync_in), "", *body, "",
              *("  " + x for x in sync_out), *("  " + x for x in epilogue), "}"]
      return "\n".join((prefix or []) + text)

    c = "c*" + str(chunk) if nchunks > 1 else ""
    prologue = [dma_copy("gm_to_ubuf", ubslot[u.arg.slot][0], f"(g{i}+(int)get_block_idx()*{plan.per_block}{'+' + c if c else ''})",
                         plan.dtype.itemsize * chunk, blk)
                for i,(_,(u,_m)) in enumerate(bufs) if u.addrspace != AddrSpace.ALU]
    epilogue = [dma_copy("ubuf_to_gm", f"(g{i}+(int)get_block_idx()*{plan.per_block}{'+' + c if c else ''})",
                         ubslot[u.arg.slot][0], plan.dtype.itemsize * chunk, blk)
                for i,(_,(u,m)) in enumerate(bufs) if m and u.addrspace != AddrSpace.ALU]
    body = vec_body_raw(self, plan, ubslot, chunk, nchunks)
    inner = [*("  " + x for x in prologue), *("  " + x for x in sync_in), "", *body, "",
             *("  " + x for x in sync_out), *("  " + x for x in epilogue)]
    if nchunks == 1:
      text = [*defines, "", f"{self.kernel_typedef} {function_name}({', '.join(params)}) {{", *inner, "}"]
    else:
      # one pass per chunk, so a tile larger than UB becomes a loop instead of a build error
      text = [*defines, "", f"{self.kernel_typedef} {function_name}({', '.join(params)}) {{",
              f"  for (int c = 0; c < {nchunks}; ++c) {{", *("  " + x for x in inner), "  }", "}"]
    return "\n".join((prefix or []) + text)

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
                 chunk:int|None=None, nchunks:int=1) -> list[str]:
  """One intrinsic call per op, over the whole upcast group.

  repeat is always 1: one repeat covers 256B (8 blocks), and a lane group is at most that. The
  argument order is the one from the reference kernel, vadd(dst, s0, s1, repeat, blkStride*3,
  repStride*3), with a full-window stride of 1 block inside a repeat and 8 blocks between repeats.
  """
  chunk = chunk or plan.per_block
  base = "c*" + str(chunk) + "+" if nchunks > 1 else ""    # the chunk loop moves through the tile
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
    if slot.startswith("ub"):
      return f"{ubslot[int(slot[2:])][0]}+{lane_off}" if lane_off else ubslot[int(slot[2:])][0]
    return f"{slot}+{lane_off}" if lane_off else slot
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

  def render_kernel(self, function_name:str, kernel:list[str], bufs:list[tuple[str,tuple[UOp,bool]]], uops:list[UOp],
                    prefix:list[str]|None=None) -> str:
    plan = self._vec_plan(uops)
    if plan is None and self._uses_scalar_fp(uops):
      self.arch_info.require_scalar_fp("the kernel body computes on floats element by element")
    tile = plan is not None
    blk, params, defines, tbuls, decls = self.arch_info.ub_block, [], [], [], []
    glob = [b for b in bufs if b[1][0].addrspace != AddrSpace.ALU]
    chunk, nchunks = self._tile_split(plan, len(glob)) if tile else (0, 1)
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
      decls += [f"  pipe.InitBuffer(b{i}, {round_up(nelem * u.dtype.itemsize, blk)});",
                f"  LocalTensor<{t}> d{i} = b{i}.Get<{t}>();",
                f"  GlobalTensor<{t}> g{i};", f"  g{i}.SetGlobalBuffer((__gm__ {t}*)p{i});"]
      copies_in.append(f"  DataCopy(d{i}, g{i}[{off}], {nelem});" if tile else f"  DataCopy(d{i}, g{i}, {nelem});")
      if mutable:
        copies_out.append(f"  DataCopy(g{i}[{off}], d{i}, {nelem});" if tile else f"  DataCopy(g{i}, d{i}, {nelem});")
      ub += round_up(nelem * u.dtype.itemsize, blk)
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

    body = ascendc_body(plan, slots, chunk, nchunks) if tile else \
      [f"  for (int lid = 0; lid < {self._lane_count(uops)}; ++lid) {{", *("  " + x for x in kernel), "  }"]
    inner = [*("  " + x for x in copies_in), "  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);",
             "  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);", "", *body, "",
             "  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);", "  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);",
             *("  " + x for x in copies_out)]
    text = ['#include "kernel_operator.h"', "using namespace AscendC;", "", *defines, "",
            f"{self.kernel_typedef} {function_name}({', '.join(params)}) {{",
            "  TPipe pipe;", *tbuls, *decls, ""]
    if nchunks == 1:
      text += inner + ["}"]
    else:
      text += [f"  for (int c = 0; c < {nchunks}; ++c) {{", *("  " + x for x in inner), "  }", "}"]
    return "\n".join((prefix or []) + text)

def ascendc_body(plan:"cce_vec.VecPlan", slots:dict[int, str], chunk:int|None=None, nchunks:int=1) -> list[str]:
  """The same tile plan, spoken in AscendC.

  AscendC's level-2 API takes a count instead of a repeat/stride triple, so every statement is
  `Op(dst, src..., lanes)`. A LocalTensor has no pointer arithmetic (`d+i` is a vector add), but
  `d[off]` is a view of the same buffer, which is what the chunk and lane loops need.
  """
  chunk = chunk or plan.per_block
  base = f"c*{chunk}+" if nchunks > 1 else ""
  groups = max(1, chunk // plan.lanes)
  loop = groups > 1
  def ref(slot:str) -> str:
    name = slots[int(slot[2:])] if slot.startswith("ub") else "T" + slot[1:]
    return f"{name}[{base}lid*{plan.lanes}]" if loop else f"{name}[c*{chunk}]" if nchunks > 1 else name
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
      elif nchunks > 1: d = f"{d}[c*{chunk}]"
    else:
      d = "T" + st.dst[1:]
      if loop: d = f"{d}[{base}lid*{plan.lanes}]"
      elif nchunks > 1: d = f"{d}[c*{chunk}]"
    if st.arity == "b": out.append(f"  {st.ascendc}({d}, {ref(st.srcs[0])}, {ref(st.srcs[1])}, {n});")
    elif st.arity == "s": out.append(f"  {st.ascendc}({d}, {ref(st.srcs[0])}, ({t})({st.scalar}), {n});")
    else: out.append(f"  {st.ascendc}({d}, {ref(st.srcs[0])}, {n});")
  if not loop: return out
  return [f"  for (int lid = 0; lid < {groups}; ++lid) {{", *("  " + x for x in out), "  }"]
