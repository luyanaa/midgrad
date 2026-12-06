"""Minimal versioned sparse training runtime.

This is the training-loop integration point for the StellaTrain-style path:
a parameter slot owns its sparse residual/optimizer state and a monotonically
increasing version.  Forward waits for a version that satisfies the configured
staleness bound; step applies a sparse (optionally all-reduced) update.
"""
from __future__ import annotations
from dataclasses import dataclass
import threading
from tinygrad import Tensor
from tinygrad.runtime.support.sparse import DeviceSparseGradient, SparseGradient, TensorSparseSGD

@dataclass
class ParamSlot:
  param: Tensor
  version: int = 0
  last_forward_iter: int | None = None

class SparseTrainingRuntime:
  def __init__(self, *, comm=None, topology=None, plan=None, lr:float=1e-3, momentum:float=0.0, ratio:float=0.99, staleness:int=1):
    if staleness < 0: raise ValueError("staleness must be non-negative")
    self.comm, self.topology, self.plan, self.staleness = comm, topology, plan, staleness
    self.sgd = TensorSparseSGD(lr=lr, momentum=momentum, ratio=ratio)
    self._slots: dict[str, ParamSlot] = {}
    self._cond = threading.Condition()

  def register(self, name:str, param:Tensor) -> ParamSlot:
    if name in self._slots: raise ValueError(f"parameter {name!r} already registered")
    if param.ndim != 1: raise ValueError("SparseTrainingRuntime currently requires 1-D parameters")
    slot = ParamSlot(param)
    self._slots[name] = slot
    return slot

  def version(self, name:str) -> int: return self._slots[name].version

  def begin_forward(self, name:str, iteration:int, *, wait:bool=True, timeout:float|None=None) -> None:
    """Wait until this slot is fresh enough for `iteration` (staleness bound)."""
    slot = self._slots[name]
    required = max(0, iteration - self.staleness)
    with self._cond:
      if slot.version < required:
        if not wait: raise RuntimeError(f"{name!r} version {slot.version} < required {required}")
        if not self._cond.wait_for(lambda: slot.version >= required, timeout=timeout):
          raise TimeoutError(f"timed out waiting for {name!r} version {required}")
      slot.last_forward_iter = iteration

  def end_forward(self, name:str, iteration:int) -> None:
    slot = self._slots[name]
    with self._cond:
      if slot.last_forward_iter is not None and slot.last_forward_iter > iteration:
        raise ValueError("forward iteration moved backwards")
      slot.last_forward_iter = None

  def step(self, name:str, grad:Tensor) -> None:
    slot = self._slots[name]
    idx, vals = self.sgd.compress(name, grad)
    if self.comm is not None:
      plan = self.plan
      if plan is None and self.topology is not None:
        plan = self.topology.plan(int(idx.numel()) * 8)
      dev_sparse = DeviceSparseGradient(idx, vals, int(slot.param.numel()))
      if plan is not None and plan.kind in ("p2p", "p2p-ring") and str(slot.param.device).startswith("MUSA"):
        merged = self.comm.sparse_allreduce_musa_p2p(dev_sparse, average=True)
      else:
        merged = self.comm.sparse_allreduce_device(dev_sparse, average=True, mode=plan.kind if plan is not None else None)
      if isinstance(merged, DeviceSparseGradient):
        idx, vals = merged.indices.cast(idx.dtype), merged.values.cast(slot.param.dtype)
      else:
        idx = Tensor(merged.indices.tolist(), dtype=idx.dtype, device=slot.param.device)
        vals = Tensor(merged.values.tolist(), dtype=slot.param.dtype, device=slot.param.device)
    self.sgd.apply(name, slot.param, idx, vals)
    with self._cond:
      slot.version += 1
      self._cond.notify_all()
