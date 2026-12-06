"""Sparse gradient compression and collection wire format.

This is the tinygrad-side subset of StellaTrain's gradient path: select a
small set of indices, keep fp32 (or wire fp16) values, and merge sparse
payloads by index.  It deliberately has no Torch or CUDA dependency.
"""
from __future__ import annotations
from dataclasses import dataclass
import math, struct
import numpy as np

_FLAG_IDX16 = 0x01
_FLAG_VAL16 = 0x02
_HEADER = struct.Struct("<BBQQ")  # flags, reserved, count, numel
DENSE_MERGE_MAX = 1 << 24
_IDX32 = np.dtype("<u4")
_IDX16 = np.dtype("<u2")
_VAL32 = np.dtype("<f4")
_VAL16 = np.dtype("<f2")

@dataclass
class SparseGradient:
  indices: np.ndarray
  values: np.ndarray
  numel: int

  def __post_init__(self):
    self.indices = np.ascontiguousarray(self.indices, dtype=np.uint32)
    self.values = np.ascontiguousarray(self.values, dtype=np.float32)
    if self.indices.ndim != 1 or self.indices.shape != self.values.shape:
      raise ValueError(f"indices/values must be 1-D and equal length, got {self.indices.shape} and {self.values.shape}")
    if self.numel < 0 or (self.indices.size and int(self.indices.max()) >= self.numel):
      raise ValueError(f"index out of bounds for numel={self.numel}")

  def __len__(self) -> int: return int(self.indices.size)

  def pack(self, force_idx32:bool=False, value_fp16:bool=False) -> bytes:
    count, numel = int(self.indices.size), int(self.numel)
    idx = self.indices.astype(_IDX32, copy=False)
    val = self.values
    flags = 0
    if not force_idx32 and numel <= 0xFFFF:
      idx = self.indices.astype(_IDX16, copy=False); flags |= _FLAG_IDX16
    if value_fp16:
      val = self.values.astype(_VAL16, copy=False); flags |= _FLAG_VAL16
    val = np.ascontiguousarray(val)
    return _HEADER.pack(flags, 0, count, numel) + idx.tobytes() + val.tobytes()

  @staticmethod
  def unpack(buf:bytes|memoryview) -> "SparseGradient":
    buf = memoryview(buf)
    if len(buf) < _HEADER.size: raise ValueError("truncated sparse payload header")
    flags, _, count, numel = _HEADER.unpack_from(buf, 0)
    off = _HEADER.size
    idx_dt, idx_size = (_IDX16, 2) if flags & _FLAG_IDX16 else (_IDX32, 4)
    val_dt, val_size = (_VAL16, 2) if flags & _FLAG_VAL16 else (_VAL32, 4)
    end_idx = off + count * idx_size
    end_val = end_idx + count * val_size
    if end_val != len(buf): raise ValueError(f"sparse payload length mismatch: expected {end_val}, got {len(buf)}")
    idx = np.frombuffer(buf, dtype=idx_dt, count=count, offset=off).astype(np.uint32, copy=True)
    val = np.frombuffer(buf, dtype=val_dt, count=count, offset=end_idx).astype(np.float32, copy=True)
    return SparseGradient(idx, val, int(numel))

  def dense(self) -> np.ndarray:
    out = np.zeros((self.numel,), dtype=np.float32)
    out[self.indices] = self.values
    return out

def _select_topk(accum:np.ndarray, ratio:float) -> np.ndarray:
  n = accum.size
  if n == 0: raise ValueError("cannot compress an empty gradient")
  k = max(1, min(n, int((1.0 - ratio) * n)))
  if k >= n: return np.arange(n, dtype=np.uint32)
  scores = np.abs(accum)
  # partition first, then make ties deterministic by index
  cand = np.argpartition(scores, n-k)[n-k:]
  return cand[np.lexsort((cand, -scores[cand]))].astype(np.uint32)

def compress_topk(grad:np.ndarray, ratio:float, residual:np.ndarray|None=None) -> tuple[SparseGradient, np.ndarray]:
  """Select the largest-|g| elements, returning (sparse, new_residual).

  `accum = grad + residual` is compressed.  Selected elements are zeroed in
  the returned residual so an unselected gradient is not lost forever.
  """
  if not 0 <= ratio <= 1: raise ValueError(f"compression ratio must be in [0, 1], got {ratio}")
  flat = np.ascontiguousarray(grad, dtype=np.float32).reshape(-1)
  if residual is not None:
    residual = np.ascontiguousarray(residual, dtype=np.float32).reshape(-1)
    if residual.shape != flat.shape: raise ValueError(f"residual shape {residual.shape} != grad shape {flat.shape}")
    accum = flat + residual
  else:
    accum = flat.copy()
  idx = _select_topk(accum, ratio)
  sparse = SparseGradient(idx, accum[idx], flat.size)
  new_residual = accum.copy()
  new_residual[idx] = 0
  return sparse, new_residual

def compress_blocks(grad:np.ndarray, ratio:float, block:int=16, residual:np.ndarray|None=None) -> tuple[SparseGradient, np.ndarray]:
  """Cache-aware compression: select whole contiguous `block` blocks.

  This mirrors StellaTrain's threshold-v16 intent: sparse SGD then touches
  every element of a selected cache line instead of one element per line.
  """
  if block <= 0: raise ValueError("block must be positive")
  flat = np.ascontiguousarray(grad, dtype=np.float32).reshape(-1)
  if residual is not None:
    residual = np.ascontiguousarray(residual, dtype=np.float32).reshape(-1)
    if residual.shape != flat.shape: raise ValueError(f"residual shape {residual.shape} != grad shape {flat.shape}")
    accum = flat + residual
  else:
    accum = flat.copy()
  nblocks = flat.size // block
  if nblocks == 0: return compress_topk(flat, ratio, residual)
  k = max(1, min(flat.size, int((1.0 - ratio) * flat.size)))
  nsel = max(1, min(nblocks, int(math.ceil(k / block))))
  scores = np.abs(accum[:nblocks*block]).reshape(nblocks, block).sum(axis=1)
  chosen = np.argsort(-scores, kind="stable")[:nsel]
  idx = (chosen[:, None] * block + np.arange(block)[None, :]).reshape(-1).astype(np.uint32)
  idx.sort()
  sparse = SparseGradient(idx, accum[idx], flat.size)
  new_residual = accum.copy()
  new_residual[idx] = 0
  return sparse, new_residual

def merge_sparse(grads:list[SparseGradient], op:str="sum", average:bool=False) -> SparseGradient:
  if not grads: raise ValueError("need at least one sparse gradient")
  numel = grads[0].numel
  if any(g.numel != numel for g in grads): raise ValueError("cannot merge sparse gradients with different numel")
  idx = np.concatenate([g.indices for g in grads]).astype(np.uint32, copy=False)
  vals = np.concatenate([g.values for g in grads]).astype(np.float32, copy=False)
  if op == "sum" and numel <= max(1 << 20, 4 * idx.size):
    # Dense bincount beats unique+add.at when the union is a large fraction of numel.
    dense = np.bincount(idx.astype(np.intp, copy=False), weights=vals, minlength=numel).astype(np.float32, copy=False)
    if average: dense /= len(grads)
    nz = np.flatnonzero(dense).astype(np.uint32)
    return SparseGradient(nz, dense[nz], numel)
  uniq, inverse = np.unique(idx, return_inverse=True)
  if op == "sum":
    out = np.zeros((uniq.size,), dtype=np.float32)
    np.add.at(out, inverse, vals)
    if average: out /= len(grads)
  elif op == "max":
    out = np.full((uniq.size,), -np.inf, dtype=np.float32)
    np.maximum.at(out, inverse, vals)
  elif op == "min":
    out = np.full((uniq.size,), np.inf, dtype=np.float32)
    np.minimum.at(out, inverse, vals)
  else: raise ValueError(f"unknown sparse merge op {op!r}")
  return SparseGradient(uniq, out, numel)


def _use_dense_merge(numel:int, op:str) -> bool:
  return op == "sum" and numel <= DENSE_MERGE_MAX


def _dense_merge_musa(idx, vals, numel:int, count:int, average:bool, divisor:int):
  """Atomic scatter-add into a dense buffer, compiled as a MUSA source kernel.

  This is the fast path for sparse payloads whose numel fits the dense merge
  bound; the kernel does one atomicAdd per input entry and never stages the
  payload on the host.
  """
  from tinygrad import Tensor, Device
  from tinygrad.uop.ops import UOp, KernelInfo, Ops
  from tinygrad.runtime.support.compiler_musa import MTRTCCompiler
  threads = 256
  grid = (count + threads - 1) // threads
  src = f"""
#include <musa_runtime.h>
extern "C" __global__ void sparse_atomic_merge(float* __restrict__ out, const int* __restrict__ idx, const float* __restrict__ vals) {{
  int i = blockIdx.x * {threads} + threadIdx.x;
  if (i < {count}) atomicAdd(&out[idx[i]], vals[i]);
}}
"""
  arch = Device[idx.device].renderer.target.arch
  lib = MTRTCCompiler(arch, f"sparse_atomic_merge_{count}").compile_cached(src)
  def fxn(out:UOp, idxv:UOp, valsv:UOp) -> UOp:
    sink = UOp.sink(UOp.special(grid, "gidx0"), UOp.special(threads, "lidx0"), out, idxv, valsv,
                    arg=KernelInfo(name="sparse_atomic_merge"))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))
  out = Tensor.zeros(numel, dtype="float32", device=idx.device).custom_kernel(idx, vals, fxn=fxn)[0]
  if average: out = out / divisor
  return DeviceSparseGradient(Tensor.arange(numel, dtype="int32").to(idx.device), out, numel)

def _merge_sparse_device(grads:list["DeviceSparseGradient"], op:str="sum", average:bool=False) -> "DeviceSparseGradient":
  """Merge device-backed sparse gradients without a payload round trip.

  Dense-bounded sums use scatter-add (a MUSA atomic source kernel on device,
  or a tinygrad scatter on CPU).  The general path sorts by index and performs
  a segmented scatter-reduce; only a scalar unique-count is synchronized to
  choose the result's static shape.  Indices and values never leave the device.
  """
  from tinygrad import Tensor
  if not grads: raise ValueError("need at least one sparse gradient")
  numel, device = grads[0].numel, grads[0].device
  if any(g.numel != numel for g in grads): raise ValueError(f"device sparse gradients must share numel: {numel} vs {[g.numel for g in grads]}")
  if op not in ("sum", "max", "min"): raise ValueError(f"unknown sparse merge op {op!r}")
  idxs, vals = [g.indices.cast("int32") for g in grads], [g.values.cast("float32") for g in grads]
  idx = (idxs[0] if len(idxs) == 1 else Tensor.cat(*idxs)).contiguous().realize()
  vals = (vals[0] if len(vals) == 1 else Tensor.cat(*vals)).contiguous().realize()
  total = int(idx.numel())
  if total == 0: return DeviceSparseGradient(Tensor.empty(0, dtype="int32", device=device), Tensor.empty(0, dtype="float32", device=device), numel)
  if _use_dense_merge(numel, op):
    if str(device).startswith("MUSA"): return _dense_merge_musa(idx, vals, numel, total, average, len(grads))
    dense = Tensor.zeros(numel, dtype="float32", device=device).scatter_reduce(0, idx, vals, "sum", include_self=True)
    if average: dense = dense / len(grads)
    return DeviceSparseGradient(Tensor.arange(numel, dtype="int32").to(device), dense, numel)
  sidx, order = idx.sort()
  svals = vals.gather(0, order)
  starts = Tensor([1], dtype="bool", device=device).cat(sidx[1:] != sidx[:-1])
  seg = starts.cast("int32").cumsum(0) - 1
  count = int(seg[-1].item()) + 1  # scalar control sync only; no payload leaves the device
  uniq = Tensor.zeros(count, dtype="int32", device=device).scatter(0, seg, sidx)
  if op == "sum":
    out = Tensor.zeros(count, dtype="float32", device=device).scatter_reduce(0, seg, svals, "sum", include_self=True)
    if average: out = out / len(grads)
  elif op == "max":
    out = Tensor.full((count,), float("-inf"), dtype="float32", device=device).scatter_reduce(0, seg, svals, "amax", include_self=True)
  else:
    out = Tensor.full((count,), float("inf"), dtype="float32", device=device).scatter_reduce(0, seg, svals, "amin", include_self=True)
  return DeviceSparseGradient(uniq, out, numel)

def merge_sparse_device(grads:list["DeviceSparseGradient"], op:str="sum", average:bool=False) -> "DeviceSparseGradient":
  """Public device merge entry point.

  The segmented path builds a large sort/scatter graph.  Keep lowering in the
  parent process: multiprocessing pickling of that graph can exceed Python's
  recursion limit under MPI.
  """
  from tinygrad import Context
  # Keep lowering in the parent: multiprocessing pickling of the scatter/sort graph can exceed
  # Python's recursion limit under MPI.  Result kernels are cached after the first step.
  with Context(PARALLEL=0):
    out = _merge_sparse_device(grads, op=op, average=average)
    out.indices.realize(); out.values.realize()
    return out

class SparseSGD:
  """Stateful sparse SGD with residual compensation.

  The residual is kept per parameter so a gradient element that was not
  selected this iteration still participates in a later top-k selection.
  """
  def __init__(self, lr:float=1e-3, momentum:float=0.0, ratio:float=0.99):
    if lr < 0: raise ValueError("lr must be non-negative")
    if not 0 <= momentum < 1: raise ValueError("momentum must be in [0, 1)")
    if not 0 <= ratio <= 1: raise ValueError("ratio must be in [0, 1]")
    self.lr, self.momentum, self.ratio = lr, momentum, ratio
    self._residual: dict[str, np.ndarray] = {}
    self._velocity: dict[str, np.ndarray] = {}

  def compress(self, key:str, grad:np.ndarray) -> SparseGradient:
    flat = np.ascontiguousarray(grad, dtype=np.float32).reshape(-1)
    residual = self._residual.get(key)
    if residual is not None and residual.shape != flat.shape: raise ValueError(f"residual shape for {key!r} changed")
    sparse, residual = compress_topk(flat, self.ratio, residual)
    self._residual[key] = residual
    return sparse

  def apply(self, key:str, param:np.ndarray, sparse:SparseGradient) -> None:
    flat = np.ascontiguousarray(param, dtype=np.float32).reshape(-1)
    if not np.shares_memory(flat, param): raise ValueError("param must be a writable contiguous float32 array")
    if sparse.numel != flat.size: raise ValueError(f"sparse numel {sparse.numel} != param size {flat.size}")
    if self.momentum:
      v = self._velocity.get(key)
      if v is None: v = self._velocity[key] = np.zeros_like(flat)
      v[sparse.indices] = self.momentum * v[sparse.indices] + sparse.values
      flat[sparse.indices] -= self.lr * v[sparse.indices]
    else:
      flat[sparse.indices] -= self.lr * sparse.values

  def step(self, key:str, param:np.ndarray, grad:np.ndarray) -> SparseGradient:
    sparse = self.compress(key, grad)
    self.apply(key, param, sparse)
    return sparse

class TensorSparseCodec:
  """Tensor-native top-k codec; the selection/reduction is a tinygrad graph.

  This keeps the training path out of Python element loops.  The bitonic
  topk is exact but O(n log^2 n); for very large gradients a threshold-based
  UOp kernel can replace it later.
  """
  def __init__(self, ratio:float=0.99):
    if not 0 <= ratio <= 1: raise ValueError("ratio must be in [0, 1]")
    self.ratio = ratio

  def compress(self, grad, residual=None):
    from tinygrad import Tensor
    flat = grad.flatten().cast("float32")
    numel = int(flat.numel())
    if numel == 0: raise ValueError("cannot compress an empty gradient")
    if residual is None: residual = Tensor.zeros_like(flat)
    else:
      residual = residual.flatten().cast("float32")
      if residual.numel() != numel: raise ValueError(f"residual shape mismatch: {residual.shape} != {flat.shape}")
    accum = flat + residual
    k = max(1, min(numel, int((1.0 - self.ratio) * numel)))
    if k >= numel:
      # all-select fast path: avoid compiling a sort/topk kernel
      idx = Tensor.arange(numel, dtype="int32").to(accum.device)
      return idx, accum.realize(), Tensor.zeros_like(accum)
    _, idx = accum.abs().topk(k)
    vals = accum.gather(0, idx).realize()
    mask = Tensor.zeros(numel, dtype=accum.dtype).scatter(0, idx, 1.0)
    return idx, vals, (accum * (1.0 - mask)).realize()

class TensorSparseSGD:
  """Sparse SGD over tinygrad Tensors with residual and momentum state."""
  def __init__(self, lr:float=1e-3, momentum:float=0.0, ratio:float=0.99):
    if lr < 0: raise ValueError("lr must be non-negative")
    if not 0 <= momentum < 1: raise ValueError("momentum must be in [0, 1)")
    self.codec = TensorSparseCodec(ratio)
    self.lr, self.momentum = lr, momentum
    self._residual: dict[str, object] = {}
    self._velocity: dict[str, object] = {}

  def compress(self, key:str, grad):
    idx, vals, residual = self.codec.compress(grad, self._residual.get(key))
    self._residual[key] = residual
    return idx, vals

  def apply(self, key:str, param, indices, values):
    val = param.gather(0, indices)
    if self.momentum:
      from tinygrad import Tensor
      v = self._velocity.get(key)
      if v is None: v = self._velocity[key] = Tensor.zeros_like(param)
      updated = v.gather(0, indices) * self.momentum + values
      v[indices] = updated
      param[indices] = val - self.lr * updated
    else:
      param[indices] = val - self.lr * values
    return param

  def step(self, key:str, param, grad):
    idx, vals = self.compress(key, grad)
    return self.apply(key, param, idx, vals)

class DeviceSparseGradient:
  """Sparse payload backed by tinygrad Tensors.

  Selection/scatter stay on the device.  `pack()` uses the backend's pinned
  host staging (`Tensor.data()`) for the generic fallback; the MUSA runtime
  transport consumes the device buffers directly and merges them on-device.
  """
  def __init__(self, indices, values, numel:int):
    from tinygrad import Tensor
    if not isinstance(indices, Tensor) or not isinstance(values, Tensor): raise TypeError("indices/values must be Tensors")
    if indices.ndim != 1 or values.ndim != 1 or indices.shape != values.shape: raise ValueError("indices/values must be equal-length 1-D Tensors")
    self.indices, self.values, self.numel = indices, values, int(numel)

  @property
  def device(self) -> str: return self.indices.realize().device or self.values.realize().device

  @classmethod
  def from_sparse(cls, sparse:SparseGradient, device:str) -> "DeviceSparseGradient":
    from tinygrad import Tensor, dtypes
    return cls(Tensor(sparse.indices.tolist(), dtype=dtypes.uint32, device=device),
               Tensor(sparse.values.tolist(), dtype=dtypes.float32, device=device), sparse.numel)

  def pack(self, force_idx32:bool=False, value_fp16:bool=False) -> bytes:
    import struct
    from tinygrad import dtypes
    idx_dt = dtypes.uint32 if force_idx32 or self.numel > 0xFFFF else dtypes.uint16
    val_dt = dtypes.float16 if value_fp16 else dtypes.float32
    idx, vals = self.indices.cast(idx_dt).contiguous().realize(), self.values.cast(val_dt).contiguous().realize()
    # Tensor.data() routes MUSA through the allocator's pinned host staging.
    idx_bytes, val_bytes = bytes(idx.data()), bytes(vals.data())
    flags = (0 if idx_dt is dtypes.uint32 else _FLAG_IDX16) | (_FLAG_VAL16 if value_fp16 else 0)
    return _HEADER.pack(flags, 0, int(idx.numel()), self.numel) + idx_bytes + val_bytes

  def to_host(self) -> SparseGradient: return SparseGradient.unpack(self.pack())

  def __len__(self) -> int: return int(self.indices.numel())
