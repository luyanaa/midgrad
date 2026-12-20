from __future__ import annotations
from dataclasses import dataclass
from tinygrad.dtype import dtypes
from tinygrad.helpers import prod
from tinygrad.uop.ops import Ops, UOp

# Whole-tile vector lowering for element-wise kernels.
#
# tinygrad renders a kernel body lane by lane, which is fine on a SIMT machine but not on Ascend: the
# raw vector intrinsics are dst-style statements (vadd(dst, s0, s1, repeat, ...)) and dav-m100 does
# not even allow scalar float math. So the body has to become one call per op, operating on the whole
# upcast group at once.
#
# The shape we recognize is deliberately narrow: one STORE whose value is a tree of ALU ops and LOADs,
# where every access in the group shares one base address and differs only by a lane constant. That is
# exactly what tinygrad's UPCAST axis produces, so it covers element-wise maps (add/mul/exp/...) which
# is most of what a graph runs. Anything else returns None and the caller falls back to the per-lane
# body - correctness first, and the fallback is what the classic emitter already did.

# op -> (raw intrinsic, AscendC function, arity). arity: b = (dst, a, b), s = (dst, a, scalar), u = (dst, a)
VEC_OPS: dict[Ops, tuple[str, str, str]] = {
  Ops.ADD: ("vadd", "Add", "b"),
  Ops.SUB: ("vsub", "Sub", "b"),
  Ops.MUL: ("vmul", "Mul", "b"),
  Ops.MAX: ("vmax", "Max", "b"),
  Ops.RECIP: ("vrec", "Reciprocal", "u"),
  Ops.SQRT: ("vsqrt", "Sqrt", "u"),
}
# tinygrad has no ABS: it emits MAX(x, -x), and NEG is a multiply by -1, so vabs is unused for now.
# A const operand folds into the scalar form of the same op. Only the forms the probe confirmed are
# listed: vadds and vmuls. tinygrad has no MIN (it lowers to -max(-a,-b)), so only these four.
VEC_OPS_SCALAR: dict[Ops, tuple[str, str]] = {Ops.ADD: ("vadds", "Adds"), Ops.MUL: ("vmuls", "Muls")}

@dataclass(frozen=True)
class VecStep:
  dst: str                 # "ub0" (a param slot) or "t0" (a temporary)
  op: Ops
  raw: str                 # intrinsic name for the raw emitter
  ascendc: str             # function name for the AscendC emitter
  arity: str               # b / s / u
  srcs: tuple[str, ...]    # 1 or 2 operand slots
  scalar: float|int|None = None

@dataclass(frozen=True)
class VecPlan:
  lanes: int               # lanes per vector instruction (the UPCAST group)
  steps: tuple[VecStep, ...]
  ntemps: int
  dtype: object            # element type of the tile
  per_block: int           # elements one aicore handles, proven from the index base
  groups: int              # per_block // lanes, the lane loop trip count
  out: str = "ub0"         # the destination buffer slot
  fill: float|int|None = None   # a constant fill: no steps, the whole tile is one value

class _Bail(Exception): pass

def _const_of(x:UOp) -> float|int|None:
  """The immediate behind a constant operand. tinygrad wraps immediates as CONST, or as CAST(CONST)
  when the expression widens them (`x * 3.0` on half is MUL(x, CAST(CONST 3.0)))."""
  if x.op is Ops.CONST: return x.arg
  if x.op is Ops.CAST and x.src[0].op is Ops.CONST: return x.src[0].arg
  return None

def _slot_of(param:UOp) -> int: return param.arg.slot

def _split_const(idx:UOp) -> tuple[UOp, int]:
  """(base, lane offset). tinygrad flattens a+b+c into one n-ary ADD, so pull the single constant out."""
  def as_const(x:UOp) -> int|None:
    if x.op is Ops.CONST: return int(x.arg)
    if x.op is Ops.CAST and x.src[0].op is Ops.CONST: return int(x.src[0].arg)  # lane offsets arrive as CAST(CONST)
    return None
  if idx.op is Ops.ADD:
    ks = [as_const(x) for x in idx.src]
    rest = tuple(x for x, k in zip(idx.src, ks) if k is None)
    if sum(k is not None for k in ks) == 1 and rest:
      base = rest[0] if len(rest) == 1 else idx.replace(src=rest)
      return base, next(k for k in ks if k is not None)
  if (k := as_const(idx)) is not None: return idx, k
  return idx, 0

def plan_elementwise(uops:list[UOp]) -> VecPlan|None:
  """Lower to vector statements, or None when the kernel is not a plain element-wise map."""
  from tinygrad.helpers import getenv
  try: return _plan(uops)
  except _Bail as e:
    if getenv("A_VEC_DEBUG", 0): print(f"CCE vector lowering bailed: {e}")
    return None
  except Exception as e:  # never let a recognizer bug break a kernel that otherwise compiles
    if getenv("A_VEC_DEBUG", 0): print(f"CCE vector lowering error: {type(e).__name__}: {e}")
    return None

def _plan(uops:list[UOp]) -> VecPlan:
  # bookkeeping ops the code generator also ignores
  bodies = [u for u in uops if u.op not in (Ops.NOOP, Ops.CONST, Ops.NATIVE, Ops.SINK, Ops.AFTER)
            and not (u.op is Ops.STACK and len(u.src) == 0)]
  # anything with control flow or a reduction loop keeps the per-lane path
  for u in bodies:
    if u.op in (Ops.IF, Ops.ENDIF, Ops.RANGE, Ops.END, Ops.BACKEDGE, Ops.WHERE, Ops.WMMA, Ops.CALL, Ops.BARRIER, Ops.STACK):
      raise _Bail(f"control flow {u.op}")
  stores = [u for u in bodies if u.op is Ops.STORE]
  if not stores: raise _Bail("no store")

  # every access must be base + k with one common base, and the lane offsets must tile [0, lanes)
  bases:dict[str, UOp] = {}
  offsets:set[int] = set()
  for u in bodies:
    if u.op is not Ops.INDEX: continue
    buf, idx = u.src[0], u.src[1]
    if buf.op is not Ops.PARAM or buf.arg.addrspace.name != "GLOBAL": raise _Bail("index into a non-global buffer")
    base, k = _split_const(idx)
    bases.setdefault(base.render(), base)
    offsets.add(k)
  if len(bases) != 1:
    from tinygrad.helpers import getenv
    if getenv("A_VEC_DEBUG", 0):
      for k in bases: print("   base:", k)
    raise _Bail(f"{len(bases)} distinct index bases")
  lanes = max(offsets) + 1
  if offsets != set(range(lanes)): raise _Bail(f"lane offsets are not contiguous: {sorted(offsets)}")

  # post-order over the stored value of the lane-0 store: every other lane in the group is the
  # same tree at a different constant offset, so one walk defines the body.
  store0 = None
  for st_u in stores:
    if _split_const(st_u.src[0].src[1])[1] == 0: store0 = st_u; break
  if store0 is None: raise _Bail("no store at the group base")
  base_r = next(iter(bases))
  steps:list[VecStep] = []
  memo:dict[UOp, str] = {}
  ntemps = [0]
  def slot(u:UOp) -> str:
    if u in memo: return memo[u]
    if u.op is Ops.LOAD:
      ptr = u.src[0]
      if ptr.op is not Ops.INDEX: raise _Bail("load through a non-index pointer")
      if len(u.src) > 2: raise _Bail("gated load")  # a predicate would need a masked select
      lbase, k = _split_const(ptr.src[1])
      if k != 0 or lbase.render() != base_r: raise _Bail("load is not at the group base")
      memo[u] = f"ub{_slot_of(ptr.src[0])}"
      return memo[u]
    if u.op is Ops.CONST:
      memo[u] = f"c{u.arg}"  # only reachable as an immediate, never as a slot
      return memo[u]
    if u.op is Ops.CAST and u.src[0].op is Ops.CONST:  # widen an immediate, not a vector op
      memo[u] = f"c{u.src[0].arg}"
      return memo[u]
    if u.op is Ops.NEG:  # negate is a multiply by -1: no vneg intrinsic is probed
      a = slot(u.src[0])
      dst = f"t{ntemps[0]}"; ntemps[0] += 1
      steps.append(VecStep(dst, u.op, "vmuls", "Muls", "s", (a,), -1))
      memo[u] = dst
      return dst
    if u.op not in VEC_OPS: raise _Bail(f"no vector form for {u.op}")
    raw, asc, arity = VEC_OPS[u.op]
    if arity == "u":
      if len(u.src) != 1: raise _Bail("unary op with a predicate")
      a = slot(u.src[0])
      if a.startswith("c"): raise _Bail("unary of an immediate")
      dst = f"t{ntemps[0]}"; ntemps[0] += 1
      steps.append(VecStep(dst, u.op, raw, asc, "u", (a,)))
      memo[u] = dst
      return dst
    if len(u.src) != 2: raise _Bail("binary op with three sources")
    a, b = u.src
    # a const operand becomes the scalar form: vadd -> vadds, one less buffer
    ca, cb = _const_of(a), _const_of(b)
    if u.op in VEC_OPS_SCALAR and (ca is not None or cb is not None):
      if ca is not None and cb is not None: raise _Bail("two immediates")
      if ca is not None and u.op is not Ops.ADD: raise _Bail(f"immediate on the left of {u.op}")
      src, val = (b, ca) if ca is not None else (a, cb)
      s = slot(src)
      if s.startswith("c"): raise _Bail("two immediates")
      dst = f"t{ntemps[0]}"; ntemps[0] += 1
      steps.append(VecStep(dst, u.op, *VEC_OPS_SCALAR[u.op], "s", (s,), val))
      memo[u] = dst
      return dst
    sa, sb = slot(a), slot(b)
    if sa.startswith("c") or sb.startswith("c"): raise _Bail("immediate operand")
    dst = f"t{ntemps[0]}"; ntemps[0] += 1
    steps.append(VecStep(dst, u.op, raw, asc, "b", (sa, sb)))
    memo[u] = dst
    return dst

  # Prove the index base is exactly gidx*per_block + lid*lanes, by evaluating it at the corners.
  # That is what lets us DMA only this aicore's slice and address UB block-locally; without it the
  # whole-buffer DMA each block does today would let the blocks clobber each other.
  base = next(iter(bases.values()))
  gspec = [x for x in base.toposort() if x.op is Ops.SPECIAL and x.arg[0] == "g"]
  lspec = [x for x in base.toposort() if x.op is Ops.SPECIAL and x.arg[0] == "l"]
  if len(gspec) > 1 or len(lspec) > 1: raise _Bail("more than one hardware index")
  def at(gv:int, lv:int) -> int:
    sub = {x: x.const_like(gv) for x in gspec} | {x: x.const_like(lv) for x in lspec}
    got = base.substitute(sub).simplify()
    if got.vmin != got.vmax: raise _Bail(f"index base is not affine in the hardware indices: {got.render()}")
    return int(got.vmin)
  if at(0, 0) != 0: raise _Bail("index base does not start at the block origin")
  # A one-block launch has no gidx term in the base at all, so `at(1, 0)` proves nothing about the block
  # size -- it returns 0 and the plan then DMA'd zero bytes and masked only one group (measured on a
  # dav-m300: `x*2` on 64 floats came back as 64 elements of garbage). One block covers everything the
  # lane axes reach, so evaluate *every* one of them at its maximum: an upcast axis is a separate range in
  # the base (`SPLIT LOCAL 2` on a 1024-vector put 512B in one block while the base's lane sweep was only
  # half of it, and the other half of the output was never written).
  gext = prod([int(x.src[0].vmax) for x in gspec]) if gspec else 1
  def at_lane_max() -> int:
    subs = {x: x.const_like(int(x.vmax)) for x in base.toposort() if x.op is Ops.SPECIAL and x.arg[0] != "g"}
    import os
    if os.getenv("A_DBG_BLOCK"):
      print("DBG base", base.render(), "axes", [(x.arg, int(x.vmin), int(x.vmax), x.src[0].vmax) for x in base.toposort() if x.op is Ops.SPECIAL])
    got = base.substitute(subs).simplify()
    if got.vmin != got.vmax: raise _Bail(f"index base is not affine in the lane axes: {got.render()}")
    return int(got.vmin) + 1
  per_block = at(1, 0) if gext > 1 else at_lane_max()
  if per_block % lanes or per_block == 0: raise _Bail("index base is not gidx*E + lid*lanes")

  # one store per lane: all of them must land in the same buffer
  out_slot = _slot_of(store0.src[0].src[0])
  for st_u in stores:
    ptr = st_u.src[0]
    if ptr.op is not Ops.INDEX: raise _Bail("store through a non-index pointer")
    if _slot_of(ptr.src[0]) != out_slot: raise _Bail("stores into different buffers")
  out = f"ub{out_slot}"
  # a constant fill (Tensor.ones / zeros / full) has no loads and no tree: one broadcast of a scalar
  if not any(u.op is Ops.LOAD for u in bodies) and all(_const_of(st_u.src[1]) is not None for st_u in stores):
    fills = [_const_of(st_u.src[1]) for st_u in stores]
    if len({float(f) for f in fills}) != 1: raise _Bail("stores of different constants")
    return VecPlan(lanes, (), 0, stores[0].src[0].src[0].dtype, per_block, per_block // lanes, out,
                   fill=fills[0])
  dst_slot = slot(store0.src[1])
  if dst_slot == out:
    pass                               # the value is already where it has to end up
  elif dst_slot.startswith("t"):
    idx = int(dst_slot[1:])
    st = steps[idx]
    steps[idx] = VecStep(out, st.op, st.raw, st.ascendc, st.arity, st.srcs, st.scalar)
    if idx == ntemps[0] - 1: ntemps[0] -= 1   # the last temporary became the destination
  else:
    # a plain copy of one buffer into another: MUL by 1 is exact (and keeps -0 / NaN)
    steps.append(VecStep(out, Ops.MUL, "vmuls", "Muls", "s", (dst_slot,), 1))
  return VecPlan(lanes, tuple(steps), ntemps[0], stores[0].src[1].dtype, per_block, per_block // lanes, out)

# 128-bit vector mask: lanes below 64 go in the low word, the rest in the high one
def vector_mask(lanes:int) -> tuple[int, int]:
  if lanes >= 128: return (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF)
  if lanes >= 64: return ((1 << (lanes - 64)) - 1, 0xFFFFFFFFFFFFFFFF)
  return (0, (1 << lanes) - 1)
