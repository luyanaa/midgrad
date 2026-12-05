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
