from __future__ import annotations
import itertools
from dataclasses import dataclass
from typing import Callable

from tinygrad.dtype import DType, dtypes, AddrSpace
from tinygrad.helpers import ceildiv, prod, strides_for_shape
from tinygrad.uop.ops import UOp
from tinygrad.plan.device import (
  DevicePlan, DmaOp, DmaSegment, KernelFn, KernelTask, LocalBuffer, LockOp, PlanError, TargetProfile, TileGrid,
)

BodyBuilder = Callable[[str, int], UOp]


@dataclass(frozen=True)
class Tile:
  index: tuple[int, ...]
  offset: tuple[int, ...]
  shape: tuple[int, ...]
  flat_offset: int

  @property
  def numel(self) -> int:
    return prod(self.shape)


def tiles_for(shape: tuple[int, ...], tile: tuple[int, ...]) -> list[Tile]:
  """Enumerate a row-major tile grid. `flat_offset` is in elements, not bytes."""
  if len(shape) != len(tile):
    raise PlanError(f"shape rank {len(shape)} != tile rank {len(tile)}")
  if any(s <= 0 for s in shape) or any(t <= 0 for t in tile):
    raise PlanError(f"shape and tile must be positive, got {shape=} {tile=}")
  grid = tuple(ceildiv(s, t) for s, t in zip(shape, tile))
  strides = strides_for_shape(shape)
  ret: list[Tile] = []
  for idx in itertools.product(*(range(g) for g in grid)):
    offset = tuple(i * t for i, t in zip(idx, tile))
    ext = tuple(min(t, s - o) for s, o, t in zip(shape, offset, tile))
    flat = sum(o * st for o, st in zip(offset, strides))
    ret.append(Tile(idx, offset, ext, flat))
  return ret


def contiguous_tiles(shape: tuple[int, ...], tile: tuple[int, ...]) -> bool:
  """Phase 2 only handles tiles that are contiguous in the row-major global buffer.

  That means all trailing dimensions are covered in full; only the leading dimension may be split.
  Strided/multi-segment DMA is a later phase.
  """
  return len(shape) == 1 or all(s == t for s, t in zip(shape[1:], tile[1:]))


class SimpleTilePlanner:
  """Phase 2 planner: flat global buffers, per-tile local buffers, DMA in/out.

  It is intentionally a simple planner, not a general optimizer. It exists to prove the DevicePlan
  dataflow and the mock runtime before per-tile LLVM codegen (Phase 3).
  """

  def __init__(self, target: TargetProfile, tile: tuple[int, ...], double_buffer: bool = False, segmented: bool = False):
    self.target, self.tile, self.double_buffer, self.segmented = target, tile, double_buffer, segmented

  def plan(self, shape: tuple[int, ...], dtype: DType, inputs: tuple[bytes, ...],
           kernel_fn: KernelFn | None = None, kernel_name: str = "kernel",
           kernel_body: BodyBuilder | None = None) -> DevicePlan:
    if (kernel_fn is None) == (kernel_body is None):
      raise PlanError("provide exactly one of kernel_fn or kernel_body")
    if len(shape) != len(self.tile):
      raise PlanError(f"shape rank {len(shape)} != tile rank {len(self.tile)}")
    if not self.segmented and not contiguous_tiles(shape, self.tile):
      raise PlanError(f"contiguous planner rejects {shape=} {self.tile=}; pass segmented=True")
    numel = prod(shape)
    nbytes = numel * dtype.itemsize
    if not inputs:
      raise PlanError("at least one input is required")
    for i, data in enumerate(inputs):
      if len(data) != nbytes:
        raise PlanError(f"input {i} has {len(data)} bytes, expected {nbytes}")

    tiles = tiles_for(shape, self.tile)
    n_sets = 2 if self.double_buffer else 1
    ids = itertools.count(1)
    buffers: list[LocalBuffer] = []
    dmas: list[DmaOp] = []
    locks: list[LockOp] = []
    kernels: list[KernelTask] = []

    # Flat global buffers. The mock runtime treats GLOBAL and LOCAL uniformly.
    buffers.append(LocalBuffer("g_out", dtype, (numel,), AddrSpace.GLOBAL, align=self.target.align))
    for i in range(len(inputs)):
      buffers.append(LocalBuffer(f"g_in{i}", dtype, (numel,), AddrSpace.GLOBAL, align=self.target.align))

    # Local per-tile buffers, optionally double buffered.
    for s in range(n_sets):
      for i in range(len(inputs)):
        buffers.append(LocalBuffer(f"l_in{i}_{s}", dtype, self.tile, align=self.target.align))
      buffers.append(LocalBuffer(f"l_out_{s}", dtype, self.tile, align=self.target.align))

    # Bring host bytes into global buffers first.
    init_ids: list[int] = []
    for i, data in enumerate(inputs):
      iid = next(ids)
      dmas.append(DmaOp(iid, data, f"g_in{i}", len(data), name=f"load_in{i}"))
      init_ids.append(iid)

    last_use: list[tuple[int, int] | None] = [None] * n_sets
    for ti, t in enumerate(tiles):
      s = ti % n_sets
      tile_bytes = t.numel * dtype.itemsize
      src_bytes = t.flat_offset * dtype.itemsize
      tag = ti + 1

      # Reusing a local set must wait for the previous kernel and its output DMA.
      reuse = last_use[s]
      in_deps = tuple(init_ids) + (() if reuse is None else reuse)
      in_ids: list[int] = []
      segs_in: tuple[DmaSegment, ...] = ()
      segs_out: tuple[DmaSegment, ...] = ()
      if self.segmented and not contiguous_tiles(shape, self.tile):
        gstrides, lstrides = strides_for_shape(shape), strides_for_shape(t.shape)
        segs_in, segs_out = [], []
        seg_bytes = t.shape[-1] * dtype.itemsize
        for outer in itertools.product(*(range(d) for d in t.shape[:-1])):
          g = t.flat_offset + sum(o*st for o, st in zip(outer, gstrides))
          l = sum(o*st for o, st in zip(outer, lstrides))
          segs_in.append(DmaSegment(g*dtype.itemsize, l*dtype.itemsize, seg_bytes))
          segs_out.append(DmaSegment(l*dtype.itemsize, g*dtype.itemsize, seg_bytes))
        segs_in, segs_out = tuple(segs_in), tuple(segs_out)
      for i in range(len(inputs)):
        iid = next(ids)
        dmas.append(DmaOp(iid, f"g_in{i}", f"l_in{i}_{s}", tile_bytes, src_offset=src_bytes, dst_offset=0,
                          tag=tag, deps=in_deps, name=f"dma_in{i}_t{ti}", segments=segs_in))
        in_ids.append(iid)

      wid = next(ids)
      locks.append(LockOp(wid, "wait", lock_id=tag, deps=tuple(in_ids)))
      kid = next(ids)
      bufs = tuple([f"l_in{i}_{s}" for i in range(len(inputs))] + [f"l_out_{s}"])
      if kernel_body is not None:
        kernels.append(KernelTask(kid, f"{kernel_name}_t{ti}", body=kernel_body(kernel_name, prod(self.tile)),
                                  bufs=bufs, deps=(wid,)))
      else:
        kernels.append(KernelTask(kid, f"{kernel_name}_t{ti}", fn=kernel_fn,
                                  bufs=bufs, args=(t.numel,), deps=(wid,)))
      oid = next(ids)
      dmas.append(DmaOp(oid, f"l_out_{s}", "g_out", tile_bytes, src_offset=0, dst_offset=src_bytes,
                        tag=tag, deps=(kid,), name=f"dma_out_t{ti}", segments=segs_out))
      last_use[s] = (kid, oid)

    plan = DevicePlan(
      target=self.target,
      tiles=TileGrid(grid=tuple(ceildiv(s, t) for s, t in zip(shape, self.tile)), tile=self.tile),
      buffers=buffers, dmas=dmas, locks=locks, kernels=kernels,
    )
    plan.verify()
    return plan
