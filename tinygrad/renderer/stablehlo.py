# ruff: noqa: E702,E731
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Any
import math, struct
from tinygrad.helpers import prod, Target
from tinygrad.dtype import DType, dtypes, least_upper_dtype
from tinygrad.uop.ops import UOp, Ops, GroupOp, ProgramInfo, KernelInfo
from tinygrad.renderer import Renderer

# StableHLO lowering of a scheduled tinygrad kernel.
#
# The scheduler hands us a SINK whose body is "scalar over RANGEs": every UOp is a scalar
# that carries its free RANGEs, an INDEX is a load (or a store destination when its only
# consumer is a STORE), and REDUCE folds one or more RANGEs. That is a tensor program with
# implicit dimensions, which is exactly what StableHLO wants. We never linearize: XLA does
# the tiling, vectorization and fusion.
#
# Buffers are typed PJRT buffers: the parameter element type is the buffer dtype, so XLA can
# pick the fast layout for a dot. A differently-typed INDEX view is a bitcast_convert.

_MLIR = {
  dtypes.float: "f32", dtypes.half: "f16", dtypes.bfloat16: "bf16", dtypes.double: "f64",
  dtypes.int: "i32", dtypes.int8: "i8", dtypes.int16: "i16", dtypes.int32: "i32", dtypes.int64: "i64",
  dtypes.uint8: "ui8", dtypes.uint16: "ui16", dtypes.uint32: "ui32", dtypes.uint64: "ui64",
  dtypes.bool: "i1", dtypes.fp8e4m3: "f8E4M3FN", dtypes.fp8e5m2: "f8E5M2",
  dtypes.fp8e4m3fnuz: "f8E4M3FNUZ", dtypes.fp8e5m2fnuz: "f8E5M2FNUZ",
  dtypes.weakint: "i32", dtypes.weakfloat: "f32",
}
def mlir_dtype(dt:DType) -> str: return _MLIR[dt]
def float_bits(f:float, dt:DType) -> str:
  # MLIR wants the target type's in-memory bits for inf/nan literals
  if dt is dtypes.half: return struct.pack('<H', struct.unpack('<H', struct.pack('<e', f))[0]).hex().upper()
  if dt is dtypes.bfloat16:
    u = struct.unpack('<I', struct.pack('<f', f))[0]
    return f"{(u >> 16) & 0xFFFF:04X}"
  if dt is dtypes.double: return struct.pack('<Q', struct.unpack('<Q', struct.pack('<d', f))[0]).hex().upper()
  assert dt is dtypes.float, f"no float literal for {dt}"
  return f"{struct.unpack('<I', struct.pack('<f', f))[0]:08X}"
def is_float(dt:DType) -> bool: return dtypes.is_float(dt)
def cmp_type(dt:DType) -> str:
  if dtypes.is_bool(dt): return "UNSIGNED"
  return "FLOAT" if is_float(dt) else ("UNSIGNED" if dtypes.is_unsigned(dt) else "SIGNED")

@dataclass(frozen=True)
class Val:
  ssa: str
  dtype: DType
  dims: tuple[UOp, ...]  # subset of the emitter's axis order, in that order

@dataclass(frozen=True)
class Flat:
  ssa: str
  dtype: DType
  n: int

@dataclass(frozen=True)
class Buf:
  slot: int
  dtype: DType

@dataclass(frozen=True)
class Ptr:
  slot: int
  dtype: DType
  offset: UOp

class StableHLOEmitter:
  def __init__(self, sink:UOp, target:Target):
    assert isinstance(sink.arg, KernelInfo), "StableHLO lowering needs a scheduled kernel"
    self.info = ProgramInfo.from_sink(sink, target)
    self.params = {p.arg.slot: p for p in self.info.params}
    self.ranges = sorted({r for u in sink.toposort() for r in u.ranges if r.op is Ops.RANGE},
                         key=lambda r: (r.axis_type.value, r.arg[1:]))
    self.pos = {r:i for i,r in enumerate(self.ranges)}
    self.extent: dict[UOp, int] = {}
    for r in self.ranges:
      n = r.vmax - r.vmin + 1
      assert isinstance(n, int), f"StableHLO needs static ranges, got {r}"
      assert n > 0, f"zero sized range {r}"
      self.extent[r] = n
    self.lines: list[str] = []
    self.n = 0
    self.vals: dict[UOp, Val] = {}
    self.ptrs: dict[UOp, Ptr] = {}
    self.views: dict[tuple[int, DType], Flat] = {}
    self.cur: dict[int, Flat] = {}
    self.stores: list[tuple[Ptr, Val]] = []
    self.inferred: dict[int, tuple[int, ...]] = {}
    self.flat_slots: set[int] = set()
    self.argnames = {slot: f"%p{slot}" for slot in self.params}

  # ***** emission *****
  def fresh(self) -> str:
    self.n += 1
    return f"%t{self.n}"
  def emit(self, line:str) -> str:
    self.lines.append(line)
    return line.split("=", 1)[0].strip()
  def tstr(self, dt:DType, shape:tuple[int, ...]) -> str:
    return "tensor<" + "x".join([*(str(x) for x in shape), mlir_dtype(dt)]) + ">"
  def dtype_of(self, u:UOp) -> DType:
    dt = u.dtype
    if dt is dtypes.weakint: return dtypes.int32
    if dt is dtypes.weakfloat: return dtypes.float
    return dt
  def shape_of(self, dims:tuple[UOp, ...]) -> tuple[int, ...]: return tuple(self.extent[d] for d in dims)
  def prod_shape(self, dims:tuple[UOp, ...]) -> int: return prod(self.shape_of(dims))

  # ***** constants and broadcasts *****
  def const_lit(self, val:Any, dt:DType) -> str:
    # constants live in the target dtype: weakint/weakfloat may hold values wider than the kernel dtype
    if dtypes.is_bool(dt): return "true" if val else "false"
    if is_float(dt):
      f = float(dt.const(val))
      if math.isnan(f) or math.isinf(f): return "0x" + float_bits(f, dt)
      lit = repr(f)
      if "e" in lit:
        mant, exp = lit.split("e")
        lit = (mant if "." in mant else mant + ".0") + "e" + exp
      return lit
    v = int(dt.const(val))
    return str(v & ((1 << dt.bitsize) - 1)) if dtypes.is_unsigned(dt) else str(v)
  def const(self, val:Any, dt:DType) -> Val:
    name = self.fresh()
    self.emit(f"{name} = stablehlo.constant dense<{self.const_lit(val, dt)}> : tensor<{mlir_dtype(dt)}>")
    return Val(name, dt, ())
  def splat(self, val:Any, dt:DType, shape:tuple[int, ...]) -> str:
    name = self.fresh()
    self.emit(f"{name} = stablehlo.constant dense<{self.const_lit(val, dt)}> : {self.tstr(dt, shape)}")
    return name
  def bcast(self, v:Val, dims:tuple[UOp, ...]) -> Val:
    if v.dims == dims: return v
    assert set(v.dims) <= set(dims), f"cannot broadcast {v.dims} to {dims}"
    # broadcast_in_dim only inserts dimensions. a pure reorder must be a transpose: XLA miscompiles
    # a rank>=3 permutation expressed as broadcast_in_dim (rank 2 happens to work).
    if set(v.dims) == set(dims): return self.permute(v, dims)
    name = self.fresh()
    bd = ", ".join(str(dims.index(d)) for d in v.dims)
    attr = f"array<i64: {bd}>" if bd else "array<i64>"
    self.emit(f'{name} = "stablehlo.broadcast_in_dim"({v.ssa}) {{broadcast_dimensions = {attr}}} : '
              f'({self.tstr(v.dtype, self.shape_of(v.dims))}) -> {self.tstr(v.dtype, self.shape_of(dims))}')
    return Val(name, v.dtype, dims)
  def cast(self, v:Val, dt:DType) -> Val:
    if v.dtype == dt: return v
    name = self.fresh()
    self.emit(f'{name} = "stablehlo.convert"({v.ssa}) : ({self.tstr(v.dtype, self.shape_of(v.dims))}) -> {self.tstr(dt, self.shape_of(v.dims))}')
    return Val(name, dt, v.dims)
  def reshape_val(self, v:Val, shape:tuple[int, ...]) -> str:
    name = self.fresh()
    self.emit(f'{name} = "stablehlo.reshape"({v.ssa}) : ({self.tstr(v.dtype, self.shape_of(v.dims))}) -> {self.tstr(v.dtype, shape)}')
    return name

  # ***** flat typed buffers *****
  # params are typed PJRT buffers. the declared type uses the logical storage shape, so a matmul keeps
  # its 2-D operands. accesses that need flat indexing reshape the (free) parameter view.
  def param_shape(self, slot:int) -> tuple[int, ...]:
    p = self.params[slot]
    shp = tuple(p.arg.shape) if p.arg.shape is not None else self.inferred.get(slot, (p.max_numel(),))
    assert prod(shp) == p.max_numel(), f"param shape {shp} does not hold {p.max_numel()} elements"
    return shp
  def flat(self, slot:int, dt:DType) -> Flat:
    """this slot's buffer as a flat tensor of dt"""
    key = (slot, dt)
    if key in self.views: return self.views[key]
    p = self.params[slot]
    self.flat_slots.add(slot)
    n, shp = p.max_numel(), self.param_shape(slot)
    if dt == p.dtype: name = self.argnames[slot]
    else:
      assert dt.itemsize == p.dtype.itemsize, f"cannot view {p.dtype} buffer as {dt}"
      name = self.fresh()
      self.emit(f'{name} = "stablehlo.bitcast_convert"({self.argnames[slot]}) : ({self.tstr(p.dtype, shp)}) -> {self.tstr(dt, shp)}')
    if shp != (n,):
      flat = self.fresh()
      self.emit(f'{flat} = "stablehlo.reshape"({name}) : ({self.tstr(dt, shp)}) -> {self.tstr(dt, (n,))}')
      name = flat
    out = Flat(name, dt, n)
    self.views[key] = out
    return out

  # ***** affine indexing *****
  def affine(self, off:UOp) -> tuple[int, dict[UOp, int]]|None:
    rs = list(off.ranges)
    if not rs:
      v = off.ssimplify()
      return (v, {}) if isinstance(v, int) else None
    def ev(idx:dict[UOp, int]) -> int|None:
      e = off.substitute({r: UOp.const(idx.get(r, 0), r.dtype) for r in rs}).ssimplify()
      return e if isinstance(e, int) else None
    base = ev({})
    if base is None: return None
    strides: dict[UOp, int] = {}
    for r in rs:
      s = ev({r: 1})
      if s is None: return None
      strides[r] = s - base
    for probe in ({rs[0]: 2}, {r: 1 for r in rs}):
      got = ev(probe)
      if got != base + sum(strides[r]*v for r,v in probe.items()): return None
    return base, strides
  def dense_order(self, dims:tuple[UOp, ...], strides:dict[UOp, int]) -> tuple[list[UOp], int]|None:
    """dims in buffer layout order and the element count, when the access is a dense permutation"""
    nz = [d for d in dims if strides.get(d, 0) != 0]
    order = sorted(nz, key=lambda d: strides[d], reverse=True)
    want = 1
    for d in reversed(order):
      if strides[d] != want: return None
      want *= self.extent[d]
    return order, want

  # ***** loads *****
  def ptr(self, u:UOp) -> Ptr:
    if u.op is not Ops.INDEX: raise RuntimeError(f"expected an INDEX pointer, got {u.op}")
    if (idx:=self.ptrs.get(u)) is None:
      base = u.src[0]
      while base.op in (Ops.CAST, Ops.BITCAST): base = base.src[0]
      if base.op is not Ops.PARAM: raise RuntimeError(f"INDEX base must be a PARAM, got {base.op}")
      idx = self.ptrs[u] = Ptr(base.arg.slot, self.dtype_of(u), u.src[1])
    return idx

  def load(self, u:UOp, ptr:Ptr) -> Val:
    if u in self.vals: return self.vals[u]
    dt = self.dtype_of(u)
    dims = tuple(sorted(ptr.offset.ranges, key=lambda r: self.pos[r]))
    p = self.params[ptr.slot]
    n, pshape = p.max_numel(), self.param_shape(ptr.slot)
    aff = self.affine(ptr.offset)
    if aff is not None:
      base, strides = aff
      dense = self.dense_order(dims, strides)
      # a predicated out-of-bounds load is legal: fall through to the clamped gather when the
      # affine window does not fit instead of assuming unmasked access
      if dense is not None and base >= 0 and base + dense[1] <= n:
        order, total = dense
        # a full dense access tells us the logical storage shape when the buffer metadata did not.
        # matmul operands are the important case: the parameter becomes 2-D and needs no reshape.
        if total == n and base == 0 and dt == p.dtype:
          cand = tuple(self.extent[d] for d in order)
          if len(cand) > 1 and ptr.slot not in self.inferred and ptr.slot not in self.flat_slots: self.inferred[ptr.slot] = cand
          pshape = self.param_shape(ptr.slot)
        # the whole storage is read as the dense tile the parameter already is: no reshape, so a
        # matmul operand reaches dot_general with its 2-D type and XLA's fast layout
        if total == n and base == 0 and dt == p.dtype and pshape == tuple(self.extent[d] for d in order):
          out = Val(self.argnames[ptr.slot], dt, tuple(order))
          self.vals[u] = out
          return out
        buf = self.flat(ptr.slot, dt)
        if total == n: src = buf.ssa
        else:
          src = self.fresh()
          self.emit(f'{src} = "stablehlo.slice"({buf.ssa}) {{start_indices = array<i64: {base}>, limit_indices = array<i64: {base+total}>, '
                    f'strides = array<i64: 1>}} : (tensor<{n}x{mlir_dtype(dt)}>) -> tensor<{total}x{mlir_dtype(dt)}>')
        # the slice is flat in buffer order (largest stride first). keep that dim order: it is what
        # dot_general and XLA want, and elementwise ops realign through broadcast_in_dim.
        shaped = self.fresh()
        self.emit(f'{shaped} = "stablehlo.reshape"({src}) : (tensor<{total}x{mlir_dtype(dt)}>) -> '
                  f'{self.tstr(dt, tuple(self.extent[d] for d in order))}')
        keep = [d for d in dims if strides.get(d, 0) != 0]
        out = Val(shaped, dt, tuple(order))
        if len(keep) != len(dims): out = self.bcast(out, dims)
        self.vals[u] = out
        return out
    # general gather: one element per lane, clamped so predicated loads never read out of bounds
    buf = self.flat(ptr.slot, dt)
    idx = self.as_val(self.ev(ptr.offset))
    if idx.dims != dims: idx = self.bcast(idx, dims)
    m = self.prod_shape(dims)
    flat = self.reshape_val(self.cast(idx, dtypes.int32), (m,))
    one = self.fresh()
    self.emit(f'{one} = "stablehlo.reshape"({flat}) : (tensor<{m}xi32>) -> tensor<{m}x1xi32>')
    lo, hi = self.splat(0, dtypes.int32, (m, 1)), self.splat(buf.n-1, dtypes.int32, (m, 1))
    cl = self.fresh(); t1 = f"tensor<{m}x1xi32>"
    self.emit(f'{cl} = "stablehlo.maximum"({one}, {lo}) : ({t1}, {t1}) -> {t1}')
    cl2 = self.fresh()
    self.emit(f'{cl2} = "stablehlo.minimum"({cl}, {hi}) : ({t1}, {t1}) -> {t1}')
    g = self.fresh()
    self.emit(f'{g} = "stablehlo.gather"({buf.ssa}, {cl2}) {{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], '
              f'start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>, indices_are_sorted = false, unique_indices = false}} : '
              f'({self.tstr(dt, (buf.n,))}, {t1}) -> tensor<{m}x{mlir_dtype(dt)}>')
    if dims:
      name = self.fresh()
      self.emit(f'{name} = "stablehlo.reshape"({g}) : (tensor<{m}x{mlir_dtype(dt)}>) -> {self.tstr(dt, self.shape_of(dims))}')
    else:
      name = self.fresh()
      self.emit(f'{name} = "stablehlo.reshape"({g}) : (tensor<1x{mlir_dtype(dt)}>) -> {self.tstr(dt, ())}')
    out = Val(name, dt, dims)
    self.vals[u] = out
    return out
  def as_val(self, x:Val|Buf|Ptr) -> Val:
    if isinstance(x, Val): return x
    raise RuntimeError(f"expected a value, got {x}")

  # ***** evaluation *****
  def ev(self, u:UOp) -> Val|Buf|Ptr:
    if u.op is Ops.CONST:
      return self.const(u.arg, self.dtype_of(u))
    if u.op is Ops.RANGE:
      n = self.extent[u]
      name = self.fresh()
      self.emit(f'{name} = "stablehlo.iota"() {{iota_dimension = 0 : i64}} : () -> tensor<{n}xi32>')
      return Val(name, dtypes.int32, (u,))
    if u.op is Ops.PARAM:
      if str(u.addrspace) == "AddrSpace.ALU": return Val(self.argnames[u.arg.slot], self.dtype_of(u), ())
      return Buf(u.arg.slot, u.dtype)
    if u.op is Ops.INDEX:
      return self.load(u, self.ptr(u))
    if u.op in self.vals: return self.vals[u]

    if u.op is Ops.REDUCE:
      if u.arg[0] is Ops.ADD and (dot:=self.try_dot_reduce(u)) is not None:
        self.vals[u] = dot
        return dot
      v = self.as_val(self.ev(u.src[0]))
      axes = [s for s in u.src[1:] if s.op is Ops.RANGE]
      assert axes and all(a in v.dims for a in axes), f"reduce axes {axes} not in {v.dims}"
      rdims = [v.dims.index(a) for a in axes]
      out_dims = tuple(d for d in v.dims if d not in axes)
      red = {Ops.ADD: "add", Ops.MUL: "multiply", Ops.MAX: "maximum"}[u.arg[0]]
      ident = {Ops.ADD: 0, Ops.MUL: 1, Ops.MAX: -math.inf if is_float(v.dtype) else v.dtype.min}[u.arg[0]]
      init = self.const(ident, v.dtype)
      name = self.fresh(); ts = self.tstr(v.dtype, ())
      self.emit(f'{name} = "stablehlo.reduce"({v.ssa}, {init.ssa}) ({{')
      self.lines.append(f'^bb0(%ra: {ts}, %rb: {ts}):')
      r = self.fresh()
      self.lines.append(f'  {r} = "stablehlo.{red}"(%ra, %rb) : ({ts}, {ts}) -> {ts}')
      self.lines.append(f'  "stablehlo.return"({r}) : ({ts}) -> ()')
      self.lines.append(f'}}) {{dimensions = array<i64: {", ".join(map(str, rdims))}>}} : '
                        f'({self.tstr(v.dtype, self.shape_of(v.dims))}, {ts}) -> {self.tstr(v.dtype, self.shape_of(out_dims))}')
      out = Val(name, v.dtype, out_dims)
      self.vals[u] = out
      return out

    if u.op is Ops.CAST:
      out = self.cast(self.as_val(self.ev(u.src[0])), self.dtype_of(u))
      self.vals[u] = out
      return out
    if u.op is Ops.BITCAST:
      v = self.as_val(self.ev(u.src[0])); dt = self.dtype_of(u)
      assert v.dtype.itemsize == dt.itemsize, f"BITCAST {v.dtype} -> {dt} sizes differ"
      name = self.fresh()
      self.emit(f'{name} = "stablehlo.bitcast_convert"({v.ssa}) : ({self.tstr(v.dtype, self.shape_of(v.dims))}) -> '
                f'{self.tstr(dt, self.shape_of(v.dims))}')
      out = Val(name, dt, v.dims)
      self.vals[u] = out
      return out
    if u.op is Ops.WHERE:
      c = self.as_val(self.ev(u.src[0])); x = self.as_val(self.ev(u.src[1])); y = self.as_val(self.ev(u.src[2]))
      dims = tuple(sorted(set(c.dims)|set(x.dims)|set(y.dims), key=lambda d: self.pos[d]))
      dt = self.dtype_of(u)
      c, x, y = self.cast(self.bcast(c, dims), dtypes.bool), self.cast(self.bcast(x, dims), dt), self.cast(self.bcast(y, dims), dt)
      name = self.fresh(); t = self.tstr(dt, self.shape_of(dims)); tb = self.tstr(dtypes.bool, self.shape_of(dims))
      self.emit(f'{name} = "stablehlo.select"({c.ssa}, {x.ssa}, {y.ssa}) : ({tb}, {t}, {t}) -> {t}')
      out = Val(name, dt, dims); self.vals[u] = out; return out
    if u.op is Ops.THREEFRY:
      x = self.as_val(self.ev(u.src[0])); key = self.as_val(self.ev(u.src[1]))
      dims = tuple(sorted(set(x.dims)|set(key.dims), key=lambda d: self.pos[d]))
      out = self.threefry(self.bcast(x, dims), self.bcast(key, dims), dims)
      self.vals[u] = out; return out
    if u.op is Ops.MULACC:
      a = self.as_val(self.ev(u.src[0])); b = self.as_val(self.ev(u.src[1])); c = self.as_val(self.ev(u.src[2]))
      dims = tuple(sorted(set(a.dims)|set(b.dims)|set(c.dims), key=lambda d: self.pos[d]))
      out = self.binop("add", self.binop("multiply", self.bcast(a, dims), self.bcast(b, dims)), self.bcast(c, dims))
      self.vals[u] = out; return out
    if u.op in GroupOp.Comparison:
      a = self.as_val(self.ev(u.src[0])); b = self.as_val(self.ev(u.src[1]))
      dims = tuple(sorted(set(a.dims)|set(b.dims), key=lambda d: self.pos[d]))
      dt = least_upper_dtype(a.dtype, b.dtype)
      a, b = self.cast(self.bcast(a, dims), dt), self.cast(self.bcast(b, dims), dt)
      cmp = {Ops.CMPLT: "LT", Ops.CMPNE: "NE", Ops.CMPEQ: "EQ"}[u.op]
      name = self.fresh(); t = self.tstr(a.dtype, self.shape_of(dims)); tb = self.tstr(dtypes.bool, self.shape_of(dims))
      self.emit(f'{name} = stablehlo.compare {cmp}, {a.ssa}, {b.ssa}, {cmp_type(a.dtype)} : ({t}, {t}) -> {tb}')
      out = Val(name, dtypes.bool, dims); self.vals[u] = out; return out
    if u.op in GroupOp.Unary:
      out = self.unary(u.op, self.as_val(self.ev(u.src[0])))
      self.vals[u] = out; return out
    if u.op in GroupOp.Binary:
      a = self.as_val(self.ev(u.src[0])); b = self.as_val(self.ev(u.src[1]))
      dims = tuple(sorted(set(a.dims)|set(b.dims), key=lambda d: self.pos[d]))
      dt = self.dtype_of(u)
      out = self.binop_map(u.op, self.cast(self.bcast(a, dims), dt), self.cast(self.bcast(b, dims), dt))
      self.vals[u] = out; return out
    raise RuntimeError(f"StableHLO lowering does not support {u.op}: {u.render_uir()}")

  # ***** dot detection: reduce(add, mul(a, b)) over one axis is a matmul/einsum *****
  def permute(self, v:Val, dims:tuple[UOp, ...]) -> Val:
    if v.dims == dims: return v
    assert set(v.dims) == set(dims), f"permute {v.dims} -> {dims}"
    perm = tuple(v.dims.index(d) for d in dims)
    name = self.fresh()
    self.emit(f'{name} = "stablehlo.transpose"({v.ssa}) {{permutation = array<i64: {", ".join(map(str, perm))}>}} : '
              f'({self.tstr(v.dtype, self.shape_of(v.dims))}) -> {self.tstr(v.dtype, self.shape_of(dims))}')
    return Val(name, v.dtype, dims)
  def try_dot_reduce(self, u:UOp) -> Val|None:
    axes = [s for s in u.src[1:] if s.op is Ops.RANGE]
    if len(axes) != 1: return None
    k = axes[0]
    # mixed precision (e.g. bf16 matmul) is cast(mul(bf16, bf16)) -> f32 reduce: dot in the operand dtype
    mul = u.src[0]
    while mul.op is Ops.CAST: mul = mul.src[0]
    if mul.op is not Ops.MUL: return None
    a, b = self.as_val(self.ev(mul.src[0])), self.as_val(self.ev(mul.src[1]))
    if a.dtype != b.dtype or not is_float(a.dtype): return None
    if k not in a.dims or k not in b.dims: return None
    # operands stay in the order the loads produced (buffer layout). dot_general takes explicit dims,
    # so no transposes are needed around the matmul: XLA folds the layouts into the convolution.
    batch = tuple(d for d in a.dims if d in b.dims and d is not k)
    a_free = tuple(d for d in a.dims if d not in batch and d is not k)
    b_free = tuple(d for d in b.dims if d not in batch and d is not k)
    res_dims = batch + a_free + b_free
    lhs_batch = [a.dims.index(d) for d in batch]; rhs_batch = [b.dims.index(d) for d in batch]
    lhs_contract = [a.dims.index(k)]; rhs_contract = [b.dims.index(k)]
    name = self.fresh()
    def alist(x): return "[" + ", ".join(map(str, x)) + "]"
    self.emit(f'{name} = "stablehlo.dot_general"({a.ssa}, {b.ssa}) {{dot_dimension_numbers = #stablehlo.dot<'
              f'lhs_batching_dimensions = {alist(lhs_batch)}, rhs_batching_dimensions = {alist(rhs_batch)}, '
              f'lhs_contracting_dimensions = {alist(lhs_contract)}, rhs_contracting_dimensions = {alist(rhs_contract)}>}} : '
              f'({self.tstr(a.dtype, self.shape_of(a.dims))}, {self.tstr(b.dtype, self.shape_of(b.dims))}) -> '
              f'{self.tstr(a.dtype, self.shape_of(res_dims))}')
    all_dims = tuple(sorted(set(a.dims)|set(b.dims), key=lambda d: self.pos[d]))
    out_dims = tuple(d for d in all_dims if d is not k)
    res = self.permute(Val(name, a.dtype, res_dims), out_dims)
    return self.cast(res, self.dtype_of(u))

  # ***** ALU *****
  def binop(self, op:str, a:Val, b:Val) -> Val:
    assert a.dims == b.dims and a.dtype == b.dtype
    name = self.fresh(); t = self.tstr(a.dtype, self.shape_of(a.dims))
    self.emit(f'{name} = "stablehlo.{op}"({a.ssa}, {b.ssa}) : ({t}, {t}) -> {t}')
    return Val(name, a.dtype, a.dims)
  def binop_map(self, op:Ops, a:Val, b:Val) -> Val:
    if op in (Ops.ADD, Ops.SUB, Ops.MUL, Ops.MAX, Ops.OR, Ops.AND, Ops.XOR):
      return self.binop({Ops.ADD:"add", Ops.SUB:"subtract", Ops.MUL:"multiply", Ops.MAX:"maximum",
                         Ops.OR:"or", Ops.AND:"and", Ops.XOR:"xor"}[op], a, b)
    if op in (Ops.FDIV, Ops.TRUNCDIV): return self.binop("divide", a, b)
    if op is Ops.TRUNCMOD: return self.binop("remainder", a, b)
    if op is Ops.DIV: return self.floordiv(a, b)
    if op is Ops.MOD: return self.floormod(a, b)
    if op is Ops.SHL: return self.binop("shift_left", a, b)
    if op is Ops.SHR: return self.binop("shift_right_logical" if dtypes.is_unsigned(a.dtype) else "shift_right_arithmetic", a, b)
    if op is Ops.POW: return self.binop("power", a, b)
    raise RuntimeError(f"no StableHLO mapping for {op}")
  def cmp_lt(self, v:Val, dt:DType) -> Val:
    z = self.bcast(self.const(0, dt), v.dims); name = self.fresh()
    t = self.tstr(dt, self.shape_of(v.dims)); tb = self.tstr(dtypes.bool, self.shape_of(v.dims))
    self.emit(f'{name} = stablehlo.compare LT, {v.ssa}, {z.ssa}, {cmp_type(dt)} : ({t}, {t}) -> {tb}')
    return Val(name, dtypes.bool, v.dims)
  def cmp_ne(self, v:Val, dt:DType) -> Val:
    z = self.bcast(self.const(0, dt), v.dims); name = self.fresh()
    t = self.tstr(dt, self.shape_of(v.dims)); tb = self.tstr(dtypes.bool, self.shape_of(v.dims))
    self.emit(f'{name} = stablehlo.compare NE, {v.ssa}, {z.ssa}, {cmp_type(dt)} : ({t}, {t}) -> {tb}')
    return Val(name, dtypes.bool, v.dims)
  def floordiv(self, a:Val, b:Val) -> Val:
    q, r = self.binop("divide", a, b), self.binop("remainder", a, b)
    if not dtypes.is_int(a.dtype) or dtypes.is_unsigned(a.dtype): return q
    corr = self.binop("and", self.cmp_ne(r, a.dtype), self.binop("xor", self.cmp_lt(r, a.dtype), self.cmp_lt(b, a.dtype)))
    one = self.bcast(self.const(1, a.dtype), a.dims); zero = self.bcast(self.const(0, a.dtype), a.dims)
    name = self.fresh(); t = self.tstr(a.dtype, self.shape_of(a.dims)); tb = self.tstr(dtypes.bool, self.shape_of(a.dims))
    self.emit(f'{name} = "stablehlo.select"({corr.ssa}, {one.ssa}, {zero.ssa}) : ({tb}, {t}, {t}) -> {t}')
    return self.binop("subtract", q, Val(name, a.dtype, a.dims))
  def floormod(self, a:Val, b:Val) -> Val:
    r = self.binop("remainder", a, b)
    if not dtypes.is_int(a.dtype) or dtypes.is_unsigned(a.dtype): return r
    corr = self.binop("and", self.cmp_ne(r, a.dtype), self.binop("xor", self.cmp_lt(r, a.dtype), self.cmp_lt(b, a.dtype)))
    zero = self.bcast(self.const(0, a.dtype), a.dims)
    name = self.fresh(); t = self.tstr(a.dtype, self.shape_of(a.dims)); tb = self.tstr(dtypes.bool, self.shape_of(a.dims))
    self.emit(f'{name} = "stablehlo.select"({corr.ssa}, {b.ssa}, {zero.ssa}) : ({tb}, {t}, {t}) -> {t}')
    return self.binop("add", r, Val(name, a.dtype, a.dims))
  def unary(self, op:Ops, v:Val) -> Val:
    t = self.tstr(v.dtype, self.shape_of(v.dims)); name = self.fresh()
    if op is Ops.NEG: self.emit(f'{name} = "stablehlo.negate"({v.ssa}) : ({t}) -> {t}')
    elif op is Ops.SQRT: self.emit(f'{name} = "stablehlo.sqrt"({v.ssa}) : ({t}) -> {t}')
    elif op is Ops.SIN: self.emit(f'{name} = "stablehlo.sine"({v.ssa}) : ({t}) -> {t}')
    elif op is Ops.EXP2:
      e = self.binop("multiply", v, self.bcast(self.const(math.log(2.0), v.dtype), v.dims))
      self.emit(f'{name} = "stablehlo.exponential"({e.ssa}) : ({t}) -> {t}')
    elif op is Ops.LOG2:
      l = self.fresh(); self.emit(f'{l} = "stablehlo.log"({v.ssa}) : ({t}) -> {t}')
      self.emit(f'{name} = "stablehlo.divide"({l}, {self.bcast(self.const(math.log(2.0), v.dtype), v.dims).ssa}) : ({t}, {t}) -> {t}')
    elif op is Ops.RECIP:
      one = self.bcast(self.const(1, v.dtype), v.dims)
      self.emit(f'{name} = "stablehlo.divide"({one.ssa}, {v.ssa}) : ({t}, {t}) -> {t}')
    elif op is Ops.TRUNC:
      if not is_float(v.dtype): return v
      fl, ce = self.fresh(), self.fresh()
      self.emit(f'{fl} = "stablehlo.floor"({v.ssa}) : ({t}) -> {t}')
      self.emit(f'{ce} = "stablehlo.ceil"({v.ssa}) : ({t}) -> {t}')
      neg = self.cmp_lt(v, v.dtype)
      self.emit(f'{name} = "stablehlo.select"({neg.ssa}, {ce}, {fl}) : ({self.tstr(dtypes.bool, self.shape_of(v.dims))}, {t}, {t}) -> {t}')
    else: raise RuntimeError(f"no StableHLO mapping for {op}")
    return Val(name, v.dtype, v.dims)

  # ***** threefry2x32 *****
  def threefry(self, x:Val, key:Val, dims:tuple[UOp, ...]) -> Val:
    u32, u64 = dtypes.uint32, dtypes.uint64
    x, key = self.cast(x, u64), self.cast(key, u64)
    t64, t32 = self.tstr(u64, self.shape_of(dims)), self.tstr(u32, self.shape_of(dims))
    def lo(v:Val) -> Val:
      n = self.fresh(); self.emit(f'{n} = "stablehlo.convert"({v.ssa}) : ({t64}) -> {t32}'); return Val(n, u32, dims)
    def hi(v:Val) -> Val:
      s = self.bcast(self.const(32, u64), dims); n = self.fresh()
      self.emit(f'{n} = "stablehlo.shift_right_logical"({v.ssa}, {s.ssa}) : ({t64}, {t64}) -> {t64}')
      return lo(Val(n, u64, dims))
    x0, x1, k0, k1 = lo(x), hi(x), lo(key), hi(key)
    c = lambda v: self.bcast(self.const(v, u32), dims)
    ks = [k1, self.binop("xor", k0, self.binop("xor", k1, c(0x1BD11BDA))), k0]
    a, b = self.binop("add", x0, ks[2]), self.binop("add", x1, ks[0])
    for i in range(5):
      for r in ([13, 15, 26, 6], [17, 29, 16, 24])[i % 2]:
        a = self.binop("add", a, b)
        rot = self.binop("or", self.binop("shift_left", b, c(r)), self.binop("shift_right_logical", b, c(32-r)))
        b = self.binop("xor", a, rot)
      a = self.binop("add", a, ks[i % 3])
      b = self.binop("add", self.binop("add", b, ks[(i+1) % 3]), c(i+1))
    c64 = lambda v: self.bcast(self.const(v, u64), dims)
    return self.binop("or", self.binop("shift_left", self.cast(b, u64), c64(32)), self.cast(a, u64))

  # ***** stores *****
  def store(self, ptr:Ptr, val:Val) -> None:
    dt = ptr.dtype
    dims = tuple(sorted(ptr.offset.ranges, key=lambda r: self.pos[r]))
    val = self.bcast(self.cast(val, dt), dims)
    n = self.params[ptr.slot].max_numel()
    aff = self.affine(ptr.offset)
    if aff is not None:
      base, strides = aff
      dense = self.dense_order(dims, strides)
      if dense is not None:
        order, total = dense
        if base == 0 and total == n and all(strides.get(d, 0) != 0 for d in dims):
          cand = tuple(self.extent[d] for d in order)
          if len(cand) > 1 and ptr.slot not in self.inferred and ptr.slot not in self.flat_slots: self.inferred[ptr.slot] = cand
          # full dense write: this value is the new buffer, no scatter
          if order != list(dims):
            perm = tuple(dims.index(d) for d in order)
            name = self.fresh()
            self.emit(f'{name} = "stablehlo.transpose"({val.ssa}) {{permutation = array<i64: {", ".join(map(str, perm))}>}} : '
                      f'({self.tstr(dt, self.shape_of(dims))}) -> {self.tstr(dt, tuple(self.extent[d] for d in order))}')
            flat = self.fresh()
            self.emit(f'{flat} = "stablehlo.reshape"({name}) : ({self.tstr(dt, tuple(self.extent[d] for d in order))}) -> '
                      f'tensor<{n}x{mlir_dtype(dt)}>')
          else:
            flat = self.reshape_val(val, (n,))
          self.cur[ptr.slot] = Flat(flat, dt, n)
          return
    base_val = self.cur.get(ptr.slot) or self.flat(ptr.slot, dt)
    idx = self.as_val(self.ev(ptr.offset))
    if idx.dims != dims: idx = self.bcast(idx, dims)
    m = self.prod_shape(dims)
    one = self.fresh()
    self.emit(f'{one} = "stablehlo.reshape"({self.reshape_val(self.cast(idx, dtypes.int32), (m,))}) : (tensor<{m}xi32>) -> tensor<{m}x1xi32>')
    upd = self.reshape_val(val, (m,))
    name = self.fresh(); t = self.tstr(dt, (n,)); tu = self.tstr(dt, (m,)); ts = self.tstr(dt, ())
    self.emit(f'{name} = "stablehlo.scatter"({base_val.ssa}, {one}, {upd}) ({{')
    self.lines.append(f'^bb0(%sa: {ts}, %sb: {ts}):')
    self.lines.append(f'  "stablehlo.return"(%sb) : ({ts}) -> ()')
    self.lines.append(f'}}) {{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [], inserted_window_dims = [0], '
                      f'scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}} : '
                      f'({t}, tensor<{m}x1xi32>, {tu}) -> {t}')
    self.cur[ptr.slot] = Flat(name, dt, n)

  # ***** module *****
  def build(self) -> tuple[str, ProgramInfo]:
    for ptr, val in self.stores: self.store(ptr, val)
    outs = tuple(sorted(set(self.info.outs)))
    rets = []
    for slot in outs:
      p = self.params[slot]
      f = self.cur.get(slot) or self.flat(slot, p.dtype)
      if f.dtype != p.dtype:
        assert f.dtype.itemsize == p.dtype.itemsize
        name = self.fresh()
        self.emit(f'{name} = "stablehlo.bitcast_convert"({f.ssa}) : (tensor<{f.n}x{mlir_dtype(f.dtype)}>) -> tensor<{f.n}x{mlir_dtype(p.dtype)}>')
        f = Flat(name, p.dtype, f.n)
      pshape = self.param_shape(slot)
      if pshape != (f.n,):
        name = self.fresh()
        self.emit(f'{name} = "stablehlo.reshape"({f.ssa}) : ({self.tstr(f.dtype, (f.n,))}) -> {self.tstr(f.dtype, pshape)}')
        rets.append((name, f.dtype, pshape))
      else: rets.append((f.ssa, f.dtype, pshape))
    args = []
    for slot, p in sorted(self.params.items()):
      if str(p.addrspace) == "AddrSpace.ALU": args.append(f"{self.argnames[slot]}: {self.tstr(self.dtype_of(p), ())}")
      else: args.append(f"{self.argnames[slot]}: {self.tstr(p.dtype, self.param_shape(slot))}")
    ret_types = ", ".join(self.tstr(dt, shp) for _, dt, shp in rets)
    lines = ["module {", f"  func.func @main({', '.join(args)}) -> ({ret_types}) {{"]
    lines += ["    " + l for l in self.lines]
    lines += ["    return " + ", ".join(ssa for ssa, _, _ in rets) + " : " + ret_types]
    lines += ["  }", "}"]
    shapes = tuple((self.param_shape(p.arg.slot) if str(p.addrspace) != "AddrSpace.ALU" else None) for p in self.info.params)
    return "\n".join(lines), replace(self.info, param_shapes=shapes)

class StableHLORenderer(Renderer):
  has_local = False
  has_shared = False
  global_max = (1, 0, 0)
  local_max = (1, 0, 0)
  def __init__(self, target:Target): self.target = target
  def render(self, uops:list[UOp]) -> str: raise RuntimeError("StableHLORenderer lowers whole kernels, it never sees linear uops")
  def supported_dtypes(self) -> set[DType]: return set(dtypes.all) - {dtypes.double, *dtypes.fp8s}
  def lower_sink(self, sink:UOp) -> UOp|None:
    if not isinstance(sink.arg, KernelInfo): return None
    if any(u.op is Ops.CALL for u in sink.toposort()): return None
    em = StableHLOEmitter(sink, self.target)
    for u in sink.toposort():
      if u.op is Ops.STORE:
        ptr = em.ptr(u.src[0])
        em.stores.append((ptr, em.as_val(em.ev(u.src[1]))))
    src, info = em.build()
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=()), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=src.encode())), arg=info)
