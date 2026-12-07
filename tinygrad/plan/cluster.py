from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeAlias

from tinygrad.uop.ops import UOp
from tinygrad.plan.device import DevicePlan, PlanError

TaskId: TypeAlias = int


@dataclass(frozen=True)
class Link:
  src: str
  dst: str
  kind: str = "pcie"
  bandwidth: float = 0.0
  latency: float = 0.0


@dataclass(frozen=True)
class DeviceInfo:
  name: str
  kind: str = "mock"
  memory: int = 0
  local_memory: int = 0
  compute: float = 0.0


@dataclass(frozen=True)
class Topology:
  devices: dict[str, DeviceInfo] = field(default_factory=dict)
  links: tuple[Link, ...] = ()

  def verify(self) -> None:
    for link in self.links:
      if link.src not in self.devices:
        raise PlanError(f"link source {link.src!r} is not in topology")
      if link.dst not in self.devices:
        raise PlanError(f"link destination {link.dst!r} is not in topology")

  def neighbors(self, dev: str) -> list[str]:
    self.verify()
    return [link.dst for link in self.links if link.src == dev]


@dataclass(frozen=True)
class ShardSpec:
  name: str
  tensor: UOp | None = None
  mesh: tuple[int, ...] = (1,)
  slices: dict[str, UOp] = field(default_factory=dict)
  replicated: bool = False


@dataclass(frozen=True)
class CommTask:
  id: TaskId
  kind: Literal["send", "recv", "allreduce", "allgather", "reducescatter", "alltoall", "broadcast"]
  srcs: tuple[str, ...]
  dsts: tuple[str, ...]
  nbytes: int
  tag: int = 0
  algo: str = "ring"
  stream: str = "comm"
  deps: tuple[TaskId, ...] = ()


@dataclass
class ClusterPlan:
  topology: Topology = field(default_factory=Topology)
  shards: list[ShardSpec] = field(default_factory=list)
  comms: list[CommTask] = field(default_factory=list)
  devices: dict[str, DevicePlan] = field(default_factory=dict)
  streams: list[str] = field(default_factory=lambda: ["compute", "dma", "comm"])

  def verify(self) -> None:
    self.topology.verify()
    for name in self.devices:
      if name not in self.topology.devices:
        raise PlanError(f"device plan {name!r} is not in topology")
    for shard in self.shards:
      for name in shard.slices:
        if name not in self.topology.devices:
          raise PlanError(f"shard {shard.name!r} targets unknown device {name!r}")
    for comm in self.comms:
      for name in (*comm.srcs, *comm.dsts):
        if name not in self.topology.devices:
          raise PlanError(f"comm {comm.id} targets unknown device {name!r}")
      if comm.kind not in ("send", "recv", "allreduce", "allgather", "reducescatter", "alltoall", "broadcast"):
        raise PlanError(f"unknown comm kind {comm.kind!r}")
      if comm.stream not in self.streams:
        raise PlanError(f"comm {comm.id} uses unknown stream {comm.stream!r}")
    for device, plan in self.devices.items():
      plan.verify()

  def lower(self) -> UOp:
    raise NotImplementedError("ClusterPlan.lower lands in Phase 4")


class ClusterPlanner(Protocol):
  def plan(self, linear: UOp, topology: Topology) -> ClusterPlan | None:
    ...
