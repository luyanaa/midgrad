"""Measure backend copy paths for the topology planner.

The MUSA probe is intentionally separate from the MPI planner: it measures
device-to-device peer copy and pinned host staging, then returns Link values
that can be inserted into TopologyGraph.
"""
from __future__ import annotations
from dataclasses import dataclass
import os, time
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
  buf = t._buffer()
  ptr = buf.get_buf(t.device)
  return int(ptr.value if hasattr(ptr, "value") else ptr)

class MUSAPeerCopier:
  """Direct muMemcpyPeerAsync copy between two live device Tensors."""
  def __init__(self, src:str, dst:str):
    self.src, self.dst = src, dst
    self.src_dev, self.dst_dev = Device[src], Device[dst]
    self.stream = self.dst_dev.streams[1]
    try:
      from tinygrad.runtime.ops_musa import muCtxEnablePeerAccess, muCtxSetCurrent
      muCtxSetCurrent(self.src_dev.context); muCtxEnablePeerAccess(self.dst_dev.context, 0)
      muCtxSetCurrent(self.dst_dev.context); muCtxEnablePeerAccess(self.src_dev.context, 0)
    except Exception: pass

  def copy(self, src_t:Tensor, dst_t:Tensor) -> Tensor:
    from tinygrad.runtime.ops_musa import muCtxSetCurrent, muMemcpyPeerAsync, muStreamSynchronize
    with Context(ALLOW_DEVICE_USAGE=1):
      src_t, dst_t = src_t.realize(), dst_t.realize()
      nbytes = src_t.numel() * src_t.dtype.itemsize
      if dst_t.numel() * dst_t.dtype.itemsize != nbytes: raise ValueError("peer copy size mismatch")
      muCtxSetCurrent(self.dst_dev.context)
      rc = muMemcpyPeerAsync(_device_ptr(dst_t), self.dst_dev.context, _device_ptr(src_t), self.src_dev.context, nbytes, self.stream)
      if rc != 0: raise RuntimeError(f"muMemcpyPeerAsync failed: {rc}")
      muStreamSynchronize(self.stream)
      return dst_t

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

def measure_musa_direct_p2p(*, src:str="MUSA:0", dst:str="MUSA:1", numel:int=1<<20, repeats:int=3) -> CopyMeasurement:
  copier = MUSAPeerCopier(src, dst)
  with Context(ALLOW_DEVICE_USAGE=1):
    src_t = Tensor.ones(numel, dtype="float32", device=src).realize()
    dst_t = Tensor.empty(numel, dtype="float32", device=dst).realize()
    def run(n:int) -> float:
      t0 = time.perf_counter()
      for _ in range(repeats): copier.copy(src_t, dst_t)
      return (time.perf_counter() - t0) / repeats
    large, small = run(numel), run(8)
  return CopyMeasurement("p2p-direct", src, dst, numel * 4,
                         max((numel * 4 * 8.0) / max(large, 1e-9) / 1e9, 1e-9), small * 1e6)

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
  if raw_p2p:
    out["p2p-raw"] = measure_musa_raw_p2p(src, dst, numel=numel, repeats=repeats)
    out["p2p-direct"] = measure_musa_direct_p2p(src=src, dst=dst, numel=numel, repeats=repeats)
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

def execute_p2p_plan(plan, src:Tensor, dst:Tensor) -> Tensor:
  """Execute an explicit P2P plan with a direct raw peer copy."""
  if plan.kind not in ("p2p", "p2p-ring"): raise ValueError(f"plan kind {plan.kind!r} is not P2P")
  return MUSAPeerCopier(src.device, dst.device).copy(src, dst)

class MusaP2PTransport:
  """Cross-process sparse transport using MUSA runtime IPC + peer copies.

  Each rank stages its wire payload in a runtime-owned device buffer, exports
  the IPC handle, then imported peer buffers are copied with
  musaMemcpyPeerAsync into local runtime buffers.  Device-backed payloads are
  copied into local tinygrad buffers and merged on the device; host packing is
  retained as a fallback for older hardware or unsupported D2D paths.
  """
  _RUNTIME = os.path.join(os.getenv("MUSA_HOME", "/usr/local/musa"), "lib", "libmusart.so")

  def __init__(self, comm, device:str|None=None):
    import ctypes
    self.ctypes, self.comm = ctypes, comm
    self.device = device or f"MUSA:{comm.rank}"
    self.lib = ctypes.CDLL(self._RUNTIME)
    self.lib.musaSetDevice.argtypes=[ctypes.c_int]; self.lib.musaSetDevice.restype=ctypes.c_int
    self.lib.musaMalloc.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t]; self.lib.musaMalloc.restype=ctypes.c_int
    self.lib.musaFree.argtypes=[ctypes.c_void_p]; self.lib.musaFree.restype=ctypes.c_int
    self.lib.musaMemcpy.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]; self.lib.musaMemcpy.restype=ctypes.c_int
    self.lib.musaMemcpyPeerAsync.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_int,ctypes.c_size_t,ctypes.c_void_p]
    self.lib.musaMemcpyPeerAsync.restype=ctypes.c_int
    self.lib.musaStreamCreate.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_uint]; self.lib.musaStreamCreate.restype=ctypes.c_int
    self.lib.musaStreamSynchronize.argtypes=[ctypes.c_void_p]; self.lib.musaStreamSynchronize.restype=ctypes.c_int
    self.lib.musaIpcGetMemHandle.argtypes=[ctypes.POINTER(self._handle_t()),ctypes.c_void_p]; self.lib.musaIpcGetMemHandle.restype=ctypes.c_int
    self.lib.musaIpcOpenMemHandle.argtypes=[ctypes.POINTER(ctypes.c_void_p),self._handle_t(),ctypes.c_uint]; self.lib.musaIpcOpenMemHandle.restype=ctypes.c_int
    self.lib.musaIpcCloseMemHandle.argtypes=[ctypes.c_void_p]; self.lib.musaIpcCloseMemHandle.restype=ctypes.c_int
    self.cur = int(self.device.split(":")[-1])
    self._src = None; self._src_n = 0; self._src_handle = None
    self._device_d2d_ok = True
    self._peers: dict[int, dict] = {}
    self.lib.musaSetDevice(self.cur)

  def _handle_t(self):
    import ctypes
    if not hasattr(self, "_H"):
      self._H = type("H", (ctypes.Structure,), {"_fields_": [("reserved", ctypes.c_char*64)]})
    return self._H

  def _set(self, dev:int) -> None:
    rc = self.lib.musaSetDevice(dev)
    if rc != 0: raise RuntimeError(f"musaSetDevice({dev}) failed: {rc}")

  def _malloc(self, n:int) -> "object":
    p = self.ctypes.c_void_p()
    if (rc:=self.lib.musaMalloc(self.ctypes.byref(p), n)) != 0: raise RuntimeError(f"musaMalloc failed: {rc}")
    return p

  def _h2d(self, ptr, data:bytes) -> None:
    buf = self.ctypes.create_string_buffer(data)
    if (rc:=self.lib.musaMemcpy(ptr, buf, len(data), 1)) != 0: raise RuntimeError(f"musa H2D failed: {rc}")

  def _d2d(self, dst, src, n:int) -> None:
    if (rc:=self.lib.musaMemcpy(dst, src, n, 3)) != 0: raise RuntimeError(f"musa D2D failed: {rc}")

  def _d2h(self, data:bytearray, ptr) -> None:
    buf = self.ctypes.create_string_buffer(len(data))
    if (rc:=self.lib.musaMemcpy(buf, ptr, len(data), 2)) != 0: raise RuntimeError(f"musa D2H failed: {rc}")
    data[:] = buf.raw

  def _ensure_src(self, n:int):
    if self._src is None or self._src_n < n:
      if self._src is not None: self.lib.musaFree(self._src)
      self._src = self._malloc(n); self._src_n = n; self._src_handle = None
    if self._src_handle is None:
      h = self._handle_t()()
      if (rc:=self.lib.musaIpcGetMemHandle(self.ctypes.byref(h), self._src)) != 0: raise RuntimeError(f"musaIpcGetMemHandle failed: {rc}")
      self._src_handle = self.ctypes.string_at(self.ctypes.addressof(h), 64)
    return self._src, self._src_handle

  def _ensure_peer(self, peer:int, hb:bytes, n:int):
    ent = self._peers.get(peer)
    if ent is not None and ent["handle"] == hb:
      if ent["dst_n"] < n:
        self.lib.musaFree(ent["dst"]); ent["dst"] = self._malloc(n); ent["dst_n"] = n
      return ent
    if ent is not None:
      self.lib.musaIpcCloseMemHandle(ent["remote"]); self.lib.musaFree(ent["dst"])
    self._set(peer)
    remote = self.ctypes.c_void_p()
    if (rc:=self.lib.musaIpcOpenMemHandle(self.ctypes.byref(remote), self._handle_t().from_buffer_copy(hb), 1)) != 0:
      raise RuntimeError(f"musaIpcOpenMemHandle({peer}) failed: {rc}")
    self._set(self.cur)
    dst = self._malloc(n); stream = self.ctypes.c_void_p()
    if (rc:=self.lib.musaStreamCreate(self.ctypes.byref(stream), 0)) != 0: raise RuntimeError(f"musaStreamCreate failed: {rc}")
    ent = {"handle": hb, "remote": remote, "dst": dst, "dst_n": n, "stream": stream}
    self._peers[peer] = ent
    return ent

  def close(self) -> None:
    for ent in self._peers.values():
      self.lib.musaIpcCloseMemHandle(ent["remote"]); self.lib.musaFree(ent["dst"])
    self._peers.clear()
    if self._src is not None: self.lib.musaFree(self._src); self._src = None; self._src_n = 0; self._src_handle = None

  def _exchange(self, wire:bytes) -> list[bytes]:
    import pickle
    self._set(self.cur)
    src, src_handle = self._ensure_src(len(wire))
    self._h2d(src, wire)
    meta = pickle.dumps((src_handle, len(wire), self.comm.rank))
    metas = [pickle.loads(x) for x in self.comm._gather_payloads(meta, list(range(self.comm.size)), tag=1500)]
    received = [wire]
    for hb, n, peer in metas:
      if peer == self.comm.rank: continue
      ent = self._ensure_peer(peer, hb, n)
      if (rc:=self.lib.musaMemcpyPeerAsync(ent["dst"], self.cur, ent["remote"], peer, n, ent["stream"])) != 0:
        raise RuntimeError(f"musaMemcpyPeerAsync failed: {rc}")
      if (rc:=self.lib.musaStreamSynchronize(ent["stream"])) != 0: raise RuntimeError(f"musaStreamSynchronize failed: {rc}")
      out = bytearray(n); self._d2h(out, ent["dst"]); received.append(bytes(out))
    return received

  def _allreduce_device(self, sparse, op:str, average:bool):
    from tinygrad import Tensor
    from tinygrad.runtime.support import sparse as sp
    idx = sparse.indices.clone().contiguous().realize(); vals = sparse.values.clone().contiguous().realize()
    count, numel = int(idx.numel()), int(sparse.numel)
    flags = (sp._FLAG_IDX16 if idx.dtype.itemsize == 2 else 0) | (sp._FLAG_VAL16 if vals.dtype.itemsize == 2 else 0)
    hdr = sp._HEADER.pack(flags, 0, count, numel)
    idx_bytes, val_bytes = count * idx.dtype.itemsize, count * vals.dtype.itemsize
    total = len(hdr) + idx_bytes + val_bytes
    self._set(self.cur); src, _ = self._ensure_src(total)
    self._h2d(src, hdr)
    try:
      self._d2d(self.ctypes.c_void_p(src.value + len(hdr)), _device_ptr(idx), idx_bytes)
      self._d2d(self.ctypes.c_void_p(src.value + len(hdr) + idx_bytes), _device_ptr(vals), val_bytes)
    except Exception:
      self._device_d2d_ok = False
    if not self._device_d2d_ok: return self._allreduce_host(sparse.to_host(), op, average)
    # The source handle is stable for the cached runtime buffer; exchange metadata and peer-copy it.
    handle = self._src_handle
    import pickle
    meta = pickle.dumps((handle, total, self.comm.rank, count, numel, flags))
    metas = [pickle.loads(x) for x in self.comm._gather_payloads(meta, list(range(self.comm.size)), tag=1500)]
    grads = [sparse]
    for hb, n, peer, peer_count, peer_numel, peer_flags in metas:
      if peer == self.comm.rank: continue
      ent = self._ensure_peer(peer, hb, n)
      if (rc:=self.lib.musaMemcpyPeerAsync(ent["dst"], self.cur, ent["remote"], peer, n, ent["stream"])) != 0:
        raise RuntimeError(f"musaMemcpyPeerAsync failed: {rc}")
      if (rc:=self.lib.musaStreamSynchronize(ent["stream"])) != 0: raise RuntimeError(f"musaStreamSynchronize failed: {rc}")
      idx_dt = "uint16" if peer_flags & sp._FLAG_IDX16 else "uint32"
      val_dt = "float16" if peer_flags & sp._FLAG_VAL16 else "float32"
      idx_t = Tensor.empty(peer_count, dtype=idx_dt, device=sparse.device).realize()
      val_t = Tensor.empty(peer_count, dtype=val_dt, device=sparse.device).realize()
      idx_off, idx_n = sp._HEADER.size, peer_count * idx_t.dtype.itemsize
      val_off, val_n = idx_off + idx_n, peer_count * val_t.dtype.itemsize
      self._d2d(_device_ptr(idx_t), self.ctypes.c_void_p(ent["dst"].value + idx_off), idx_n)
      self._d2d(_device_ptr(val_t), self.ctypes.c_void_p(ent["dst"].value + val_off), val_n)
      grads.append(sp.DeviceSparseGradient(idx_t, val_t, peer_numel))
    # All ranks finish reading peer source buffers before any rank reuses its staging buffer.
    self.comm.barrier()
    return sp.merge_sparse_device(grads, op=op, average=average)

  def _allreduce_host(self, sparse, op:str, average:bool):
    from tinygrad.runtime.support.sparse import SparseGradient, merge_sparse
    payload = (sparse.to_host() if hasattr(sparse, "to_host") else sparse).pack()
    return merge_sparse([SparseGradient.unpack(x) for x in self._exchange(payload)], op=op, average=average)

  def allreduce(self, sparse, op:str="sum", average:bool=False):
    if self.comm.size == 1: return sparse
    if hasattr(sparse, "indices") and hasattr(sparse, "values"): return self._allreduce_device(sparse, op, average)
    return self._allreduce_host(sparse, op, average)
