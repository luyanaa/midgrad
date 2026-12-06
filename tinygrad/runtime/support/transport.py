"""Measure backend copy paths for the topology planner.

The MUSA probe is intentionally separate from the MPI planner: it measures
device-to-device peer copy and pinned host staging, then returns Link values
that can be inserted into TopologyGraph.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
from tinygrad import Context, Device, Tensor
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
  with Context(ALLOW_DEVICE_USAGE=1):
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
  bandwidth_gbps = max((numel * 4 * 8.0) / max(large, 1e-9) / 1e9, 1e-9)
  return CopyMeasurement(kind, device_src, device_dst, numel * 4, bandwidth_gbps, latency_us)

def _device_ptr(t:Tensor) -> int:
  buf = t.realize().uop.buffer
  ptr = buf.get_buf(t.device)
  return int(ptr.value if hasattr(ptr, "value") else ptr)

def measure_musa_raw_p2p(src:str="MUSA:0", dst:str="MUSA:1", *, numel:int=1<<20, repeats:int=3) -> CopyMeasurement:
  """Measure muMemcpyPeerAsync directly, without tinygrad graph dispatch."""
  from tinygrad.runtime.ops_musa import muCtxEnablePeerAccess, muCtxSetCurrent, muMemcpyPeerAsync, muStreamSynchronize
  with Context(ALLOW_DEVICE_USAGE=1):
    src_t = Tensor.ones(numel, dtype="float32", device=src).realize()
    dst_t = Tensor.empty(numel, dtype="float32", device=dst).realize()
    src_dev, dst_dev = Device[src], Device[dst]
    dst_ctx, src_ctx = dst_dev.context, src_dev.context
    stream = dst_dev.streams[1]
    dst_ptr, src_ptr = _device_ptr(dst_t), _device_ptr(src_t)
    # Best-effort peer access setup; duplicate-enabled is harmless for this probe.
    try:
      muCtxSetCurrent(src_ctx); muCtxEnablePeerAccess(dst_ctx, 0)
      muCtxSetCurrent(dst_ctx); muCtxEnablePeerAccess(src_ctx, 0)
    except Exception: pass
    muCtxSetCurrent(dst_ctx)
    def copy(n:int):
      muMemcpyPeerAsync(dst_ptr, dst_ctx, src_ptr, src_ctx, n * 4, stream)
      muStreamSynchronize(stream)
    copy(8); t0 = time.perf_counter()
    for _ in range(repeats): copy(numel)
    large = (time.perf_counter() - t0) / repeats
    t0 = time.perf_counter()
    for _ in range(repeats): copy(8)
    small = (time.perf_counter() - t0) / repeats
    return CopyMeasurement("p2p-raw", src, dst, numel * 4,
                           max((numel * 4 * 8.0) / max(large, 1e-9) / 1e9, 1e-9),
                           small * 1e6)

def measure_musa_transports(*, src:str="MUSA:0", dst:str="MUSA:1", numel:int=1<<20,
                            repeats:int=3, raw_p2p:bool=True) -> dict[str, CopyMeasurement]:
  """Measure MUSA peer copy and pinned staging between two devices."""
  try:
    if Device["MUSA"].count() < 2: return {}
  except Exception: return {}
  out = {
    "p2p": measure_copy(src, dst, numel=numel, repeats=repeats, kind="p2p"),
    "pinned": measure_copy(src, dst, numel=numel, repeats=repeats, kind="pinned", via_cpu=True),
  }
  if raw_p2p: out["p2p-raw"] = measure_musa_raw_p2p(src, dst, numel=numel, repeats=repeats)
  return out

def measure_musa_topology(*, numel:int=1<<16, repeats:int=2) -> "TopologyGraph":
  """Measure all directed GPU pairs in one process and build a local topology."""
  from tinygrad.runtime.support.comm import TopologyGraph
  try: n = Device["MUSA"].count()
  except Exception: return TopologyGraph(1, 1)
  topo = TopologyGraph(max(n, 1), max(n, 1))
  if n < 2: return topo
  for src in range(n):
    for dst in range(n):
      if src == dst: continue
      ms = measure_musa_transports(src=f"MUSA:{src}", dst=f"MUSA:{dst}", numel=numel, repeats=repeats)
      write_measurements(topo, ms, src, dst)
  return topo

def write_measurements(graph, measurements:dict[str, CopyMeasurement], src_rank:int=0, dst_rank:int=1,
                       kind:str|None=None) -> CopyMeasurement:
  """Write the selected measured copy path into a TopologyGraph."""
  if not measurements: raise ValueError("no measurements to write")
  if kind is None: kind = max(measurements, key=lambda k: measurements[k].bandwidth_gbps)
  if kind not in measurements: raise KeyError(f"measurement {kind!r} not found")
  m = measurements[kind]
  graph.add_link(src_rank, dst_rank, m.kind, m.bandwidth_gbps, m.latency_us)
  return m
