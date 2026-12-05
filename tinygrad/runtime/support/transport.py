"""Measure backend copy paths for the topology planner.

The MUSA probe is intentionally separate from the MPI planner: it measures
device-to-device peer copy and pinned host staging, then returns Link values
that can be inserted into TopologyGraph.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
from tinygrad import Device, Tensor
from tinygrad.runtime.support.comm import Link

@dataclass(frozen=True)
class CopyMeasurement:
  kind: str
  device_src: str
  device_dst: str
  nbytes: int
  bandwidth_gbps: float
  latency_us: float = 0.0

  def link(self, src:int, dst:int) -> Link:
    return Link(src, dst, self.kind, self.bandwidth_gbps, self.latency_us)

def _sync(device:str) -> None: Device[device].synchronize()

def _time(numel:int, device_src:str, device_dst:str, repeats:int, via_cpu:bool) -> float:
  src = Tensor.ones(numel, dtype="float32", device=device_src).realize()
  def copy():
    (src.to("CPU").to(device_dst) if via_cpu else src.to(device_dst)).realize()
    _sync(device_dst)
  copy()
  t0 = time.perf_counter()
  for _ in range(repeats): copy()
  return (time.perf_counter() - t0) / repeats

def measure_copy(device_src:str, device_dst:str, *, numel:int=1<<20, repeats:int=3,
                 kind:str="copy", via_cpu:bool=False) -> CopyMeasurement:
  if numel <= 0 or repeats <= 0: raise ValueError("numel/repeats must be positive")
  small = _time(8, device_src, device_dst, repeats, via_cpu)
  large = _time(numel, device_src, device_dst, repeats, via_cpu)
  latency_us = small * 1e6
  bandwidth_gbps = max((numel * 4 * 8.0) / (max(large - small, 1e-9) * 1e6) / 1e9, 1e-9)
  return CopyMeasurement(kind, device_src, device_dst, numel * 4, bandwidth_gbps, latency_us)

def measure_musa_transports(*, numel:int=1<<20, repeats:int=3) -> dict[str, CopyMeasurement]:
  """Measure MUSA peer copy and pinned staging between MUSA:0 and MUSA:1.

  Returns an empty dict when fewer than two MUSA devices are available.
  """
  try:
    if Device["MUSA"].count() < 2: return {}
  except Exception: return {}
  src, dst = "MUSA:0", "MUSA:1"
  return {
    "p2p": measure_copy(src, dst, numel=numel, repeats=repeats, kind="p2p"),
    "pinned": measure_copy(src, dst, numel=numel, repeats=repeats, kind="pinned", via_cpu=True),
  }

def write_measurements(graph, measurements:dict[str, CopyMeasurement], src_rank:int=0, dst_rank:int=1,
                       kind:str|None=None) -> CopyMeasurement:
  """Write the selected measured copy path into a TopologyGraph."""
  if not measurements: raise ValueError("no measurements to write")
  if kind is None: kind = max(measurements, key=lambda k: measurements[k].bandwidth_gbps)
  if kind not in measurements: raise KeyError(f"measurement {kind!r} not found")
  m = measurements[kind]
  graph.add_link(src_rank, dst_rank, m.kind, m.bandwidth_gbps, m.latency_us)
  return m
