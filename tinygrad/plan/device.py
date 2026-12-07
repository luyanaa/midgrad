from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol, TypeAlias

from tinygrad.uop.ops import UOp, Ops
from tinygrad.dtype import DType, dtypes, AddrSpace
from tinygrad.helpers import prod

TaskId: TypeAlias = int
BufferRef: TypeAlias = str | bytes | memoryview
KernelFn: TypeAlias = Callable[[tuple[memoryview, ...], tuple[Any, ...]], None]


class PlanError(ValueError):
  pass


@dataclass(frozen=True)
class TargetProfile:
  """Static target capabilities the planner consults. The real profile lives with the renderer later."""
  name: str = "mock"
  device: str = "CPU"
  target_class: str = "SINGLE_CORE_VLIW"
  local_memory: int = 0
  vector_bytes: int = 1
  align: int = 1
  # Simple cost-model parameters. Units are abstract; use one time unit consistently.
  dma_bandwidth: float = 1.0       # bytes per time unit
  dma_latency: float = 0.0         # time units per DMA
  compute_bandwidth: float = 1.0   # elements per time unit
  compute_latency: float = 0.0     # fixed compute work time per kernel
  kernel_launch_latency: float = 0.0 # launch overhead per kernel
  lock_latency: float = 0.0        # time units per lock operation
  dma_segment_latency: float = 0.0 # extra setup per non-contiguous segment
  l2_line_bytes: int = 64
  l2_bytes: int = 0
  l2_bandwidth: float = 0.0        # 0 disables the cache-hit discount
  prefetch_latency: float = 0.0
  prefetch_bandwidth: float = 0.0


@dataclass(frozen=True)
class TileGrid:
  grid: tuple[int, ...] = (1,)
  tile: tuple[int, ...] = (1,)
  order: tuple[int, ...] = ()


@dataclass(frozen=True)
class LocalBuffer:
  name: str
  dtype: DType
  shape: tuple[int, ...]
  addrspace: AddrSpace = AddrSpace.LOCAL
  align: int = 1

  @property
  def nbytes(self) -> int:
    return prod(self.shape) * self.dtype.itemsize


@dataclass(frozen=True)
class DmaSegment:
  src_offset: int
  dst_offset: int
  nbytes: int


@dataclass(frozen=True)
class DmaOp:
  id: TaskId
  src: BufferRef
  dst: BufferRef
  nbytes: int
  src_offset: int = 0
  dst_offset: int = 0
  tag: int = 0
  stream: str = "dma"
  deps: tuple[TaskId, ...] = ()
  name: str = ""
  segments: tuple[DmaSegment, ...] = ()
  prefetch: bool = False

  def iter_segments(self):
    return self.segments or (DmaSegment(self.src_offset, self.dst_offset, self.nbytes),)

  @property
  def segment_count(self) -> int:
    return len(self.segments) if self.segments else 1


@dataclass(frozen=True)
class LockOp:
  id: TaskId
  kind: Literal["acquire", "release", "barrier", "wait", "signal"]
  lock_id: int = 0
  count: int = 1
  stream: str = "compute"
  deps: tuple[TaskId, ...] = ()


@dataclass(frozen=True)
class KernelTask:
  id: TaskId
  name: str
  body: UOp | None = None
  fn: KernelFn | None = None
  bufs: tuple[str, ...] = ()
  args: tuple[Any, ...] = ()
  grid: tuple[int, ...] = (1,)
  stream: str = "compute"
  deps: tuple[TaskId, ...] = ()


Task: TypeAlias = DmaOp | LockOp | KernelTask


@dataclass
class DevicePlan:
  target: TargetProfile = field(default_factory=TargetProfile)
  tiles: TileGrid = field(default_factory=TileGrid)
  buffers: list[LocalBuffer] = field(default_factory=list)
  dmas: list[DmaOp] = field(default_factory=list)
  locks: list[LockOp] = field(default_factory=list)
  kernels: list[KernelTask] = field(default_factory=list)
  streams: list[str] = field(default_factory=lambda: ["compute", "dma"])

  @property
  def tasks(self) -> list[Task]:
    return [*self.dmas, *self.locks, *self.kernels]

  def _buffer_map(self) -> dict[str, LocalBuffer]:
    ret: dict[str, LocalBuffer] = {}
    for b in self.buffers:
      if b.name in ret:
        raise PlanError(f"duplicate buffer {b.name!r}")
      ret[b.name] = b
    return ret

  def _topo_order(self) -> list[Task]:
    by_id: dict[TaskId, Task] = {}
    for t in self.tasks:
      if t.id in by_id:
        raise PlanError(f"duplicate task id {t.id}")
      by_id[t.id] = t
    for t in self.tasks:
      for d in t.deps:
        if d not in by_id:
          raise PlanError(f"task {t.id} depends on unknown task {d}")
        if d == t.id:
          raise PlanError(f"task {t.id} depends on itself")
    indeg = {t.id: len(t.deps) for t in self.tasks}
    children: dict[TaskId, list[TaskId]] = {t.id: [] for t in self.tasks}
    for t in self.tasks:
      for d in t.deps:
        children[d].append(t.id)
    queue = [t.id for t in self.tasks if indeg[t.id] == 0]
    out: list[Task] = []
    while queue:
      i = queue.pop(0)
      out.append(by_id[i])
      for c in children[i]:
        indeg[c] -= 1
        if indeg[c] == 0:
          queue.append(c)
    if len(out) != len(self.tasks):
      raise PlanError("task dependency cycle")
    return out

  def verify(self) -> None:
    bufs = self._buffer_map()
    if self.target.local_memory and sum(b.nbytes for b in self.buffers if b.addrspace is AddrSpace.LOCAL) > self.target.local_memory:
      raise PlanError("local buffer memory exceeds target.local_memory")
    for b in self.buffers:
      if b.nbytes <= 0:
        raise PlanError(f"buffer {b.name!r} has zero bytes")
    for t in self.tasks:
      if t.stream not in self.streams:
        raise PlanError(f"task {t.id} uses unknown stream {t.stream!r}")
    for t in self.dmas:
      segs = t.iter_segments()
      if t.segments and not segs:
        raise PlanError(f"dma {t.id} has an empty segment list")
      if t.segments and sum(s.nbytes for s in segs) != t.nbytes:
        raise PlanError(f"dma {t.id} segment bytes do not add up to nbytes")
      for seg in segs:
        if seg.nbytes < 0:
          raise PlanError(f"dma {t.id} has a negative segment size")
        for ref, off in ((t.src, seg.src_offset), (t.dst, seg.dst_offset)):
          if isinstance(ref, str) and ref not in bufs:
            raise PlanError(f"dma {t.id} refers to unknown buffer {ref!r}")
          if off < 0:
            raise PlanError(f"dma {t.id} has negative offset")
          if isinstance(ref, str) and off + seg.nbytes > bufs[ref].nbytes:
            raise PlanError(f"dma {t.id} exceeds buffer {ref!r}")
      if t.tag < 0:
        raise PlanError(f"dma {t.id} has negative tag")
    for k in self.kernels:
      if (k.body is None) == (k.fn is None):
        raise PlanError(f"kernel {k.id} needs exactly one of body/fn")
      for n in k.bufs:
        if n not in bufs:
          raise PlanError(f"kernel {k.id} refers to unknown buffer {n!r}")
    self._topo_order()

  def lower(self) -> UOp:
    """Lower the plan to an executable LINEAR. Raw bytes are mock-only; real plans use buffer names."""
    self.verify()
    bufs = {b.name: UOp.alloc(b.shape, b.dtype, slot=i, addrspace=b.addrspace, device=self.target.device, name=b.name)
            for i, b in enumerate(self.buffers)}
    id_map: dict[TaskId, UOp] = {}
    cmds: list[UOp] = []
    for t in self._topo_order():
      if isinstance(t, DmaOp):
        def ref(r):
          if isinstance(r, str): return bufs[r]
          if isinstance(r, (bytes, bytearray, memoryview)): return UOp(Ops.BINARY, arg=bytes(r))
          raise PlanError(f"unsupported dma ref {type(r).__name__}")
        deps = tuple(id_map[d] for d in t.deps)
        prev = None
        for seg in t.iter_segments():
          cmd = UOp.native("plan_dma").call(
            ref(t.src), ref(t.dst), UOp.const(seg.nbytes, dtypes.uint32),
            UOp.const(seg.src_offset, dtypes.uint32), UOp.const(seg.dst_offset, dtypes.uint32), UOp.const(t.tag, dtypes.uint32),
          )
          cmd = cmd.after(*deps, *([prev] if prev is not None else []))
          cmds.append(cmd)
          prev = cmd
        id_map[t.id] = prev
        continue
      elif isinstance(t, LockOp):
        cmd = UOp.native(f"plan_lock_{t.kind}").call(UOp.const(t.lock_id, dtypes.uint32), UOp.const(t.count, dtypes.uint32))
      else:
        if t.body is None:
          raise PlanError(f"kernel {t.id} has no body; mock fn cannot be lowered")
        cmd = t.body.call(*[bufs[n] for n in t.bufs], *t.args)
      cmd = cmd.after(*(id_map[d] for d in t.deps))
      id_map[t.id] = cmd
      cmds.append(cmd)
    return UOp(Ops.LINEAR, src=tuple(cmds))


class DevicePlanner(Protocol):
  def plan(self, linear: UOp, target: TargetProfile) -> DevicePlan | None:
    ...
