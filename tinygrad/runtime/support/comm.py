"""Process-group communication primitives.

The collective algorithms live here, not in MPI: MPI is only used for rank
discovery and point-to-point byte transport.  This keeps the transport
replaceable (peer copy, RDMA, MPI) without depending on a vendor CCL.
"""
from __future__ import annotations
import ctypes, ctypes.util, os, struct
from dataclasses import dataclass
from typing import Callable

def _mpi_lib():
  for name in ("libmpi.dylib", "libmpi.so", ctypes.util.find_library("mpi")):
    if not name: continue
    try: return ctypes.CDLL(name)
    except OSError: pass
  raise RuntimeError("no MPI shared library found")


@dataclass(frozen=True)
class Link:
  src: int
  dst: int
  kind: str
  bandwidth_gbps: float
  latency_us: float
  def transfer_us(self, nbytes:int) -> float:
    return self.latency_us + (nbytes * 8.0) / (self.bandwidth_gbps * 1e9) * 1e6

@dataclass(frozen=True)
class TransportPlan:
  name: str
  kind: str
  payload_bytes: int
  est_us: float
  hops: int
  links: tuple[Link, ...] = ()
  @property
  def hierarchical(self) -> bool: return self.kind == "hier"

class TopologyGraph:
  """Small measured-link graph used to choose a sparse collective plan.

  This is the lightweight tinygrad-side analogue of ThunderCCL's XML path
  database: links carry measured bandwidth/latency, and plans are selected by
  estimated transfer time rather than by rank count alone.
  """
  def __init__(self, world_size:int, local_size:int):
    if world_size <= 0 or local_size <= 0 or world_size % local_size: raise ValueError("invalid world/local size")
    self.world_size, self.local_size = world_size, local_size
    self.links: dict[tuple[int, int], Link] = {}

  def add_link(self, src:int, dst:int, kind:str, bandwidth_gbps:float, latency_us:float) -> None:
    if not (0 <= src < self.world_size and 0 <= dst < self.world_size) or src == dst: raise ValueError("invalid link endpoint")
    if bandwidth_gbps <= 0 or latency_us < 0: raise ValueError("invalid link performance")
    self.links[(src, dst)] = Link(src, dst, kind, bandwidth_gbps, latency_us)

  def add_bidirectional(self, src:int, dst:int, kind:str, bandwidth_gbps:float, latency_us:float) -> None:
    self.add_link(src, dst, kind, bandwidth_gbps, latency_us); self.add_link(dst, src, kind, bandwidth_gbps, latency_us)

  def best_link(self, src:int, dst:int, nbytes:int) -> Link:
    link = self.links.get((src, dst))
    if link is not None: return link
    # Conservative fallback keeps planning usable before measurement completes.
    return Link(src, dst, "unknown", 1.0, 100.0)

  def plan(self, payload_bytes:int, local_size:int|None=None) -> TransportPlan:
    if payload_bytes < 0: raise ValueError("payload_bytes must be non-negative")
    local_size = self.local_size if local_size is None else local_size
    if local_size <= 0 or self.world_size % local_size: raise ValueError("local_size must divide world_size")
    n_nodes = self.world_size // local_size
    ring = [self.best_link(i, (i+1)%self.world_size, payload_bytes) for i in range(self.world_size)]
    flat_us = sum(l.transfer_us(payload_bytes) for l in ring[:max(0, self.world_size-1)])
    flat = TransportPlan("flat-ring", "flat", payload_bytes, flat_us, max(0, self.world_size-1), tuple(ring))
    if n_nodes == 1: return flat
    local_links, remote_links = [], []
    for src in range(self.world_size):
      for dst in range((src//local_size)*local_size, (src//local_size+1)*local_size):
        if src != dst: local_links.append(self.best_link(src, dst, payload_bytes))
    leaders = [i*local_size for i in range(n_nodes)]
    for i, src in enumerate(leaders): remote_links.append(self.best_link(src, leaders[(i+1)%n_nodes], payload_bytes))
    local_us = sum(l.transfer_us(payload_bytes) for l in local_links[:local_size-1]) if local_links else 0.0
    remote_us = sum(l.transfer_us(payload_bytes) for l in remote_links[:n_nodes-1]) if remote_links else 0.0
    hier_us = local_us * 2 + remote_us  # gather + broadcast locally, ring across node leaders
    hier = TransportPlan("hier-local-ring", "hier", payload_bytes, hier_us, 2*(local_size-1)+max(0, n_nodes-1), tuple(local_links+remote_links))
    return flat if flat_us <= hier_us else hier

@dataclass
class MPIComm:
  """Open MPI/MPICH-compatible ctypes transport.

  Only sendrecv, barrier and rank/size are used.  allreduce is implemented as
  reduce-scatter + allgather over sendrecv.
  """
  lib: ctypes.CDLL | None = None
  world: int | None = None
  rank: int = 0
  size: int = 1
  _initialized: bool = False
  _byte: int | None = None
  local_size: int | None = None

  def __post_init__(self):
    if self.lib is None: self.lib = _mpi_lib()
    lib = self.lib
    lib.MPI_Initialized.argtypes = [ctypes.POINTER(ctypes.c_int)]; lib.MPI_Initialized.restype = ctypes.c_int
    initialized = ctypes.c_int()
    lib.MPI_Initialized(ctypes.byref(initialized))
    if not initialized.value:
      lib.MPI_Init.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_char_p)]
      lib.MPI_Init.restype = ctypes.c_int
      if (rc:=lib.MPI_Init(None, None)) != 0: raise RuntimeError(f"MPI_Init failed: {rc}")
      self._initialized = True
    lib.MPI_Comm_f2c.argtypes = [ctypes.c_int]; lib.MPI_Comm_f2c.restype = ctypes.c_void_p
    lib.MPI_Comm_rank.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]; lib.MPI_Comm_rank.restype = ctypes.c_int
    lib.MPI_Comm_size.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]; lib.MPI_Comm_size.restype = ctypes.c_int
    lib.MPI_Type_f2c.argtypes = [ctypes.c_int]; lib.MPI_Type_f2c.restype = ctypes.c_void_p
    lib.MPI_Sendrecv.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_void_p]
    lib.MPI_Sendrecv.restype = ctypes.c_int
    lib.MPI_Barrier.argtypes = [ctypes.c_void_p]; lib.MPI_Barrier.restype = ctypes.c_int
    lib.MPI_Finalize.argtypes = []; lib.MPI_Finalize.restype = ctypes.c_int
    self.world = lib.MPI_Comm_f2c(0)
    rank, size = ctypes.c_int(), ctypes.c_int()
    lib.MPI_Comm_rank(self.world, ctypes.byref(rank)); lib.MPI_Comm_size(self.world, ctypes.byref(size))
    self.rank, self.size, self._byte = rank.value, size.value, lib.MPI_Type_f2c(1)
    env_local = os.getenv("MPI_LOCAL_SIZE") or os.getenv("OMPI_COMM_WORLD_LOCAL_SIZE")
    self.local_size = int(self.local_size if self.local_size is not None else (env_local or self.size))
    if self.local_size <= 0 or self.size % self.local_size: raise ValueError(f"local_size={self.local_size} does not divide world size={self.size}")
    self.num_nodes, self.node_id, self.local_rank = self.size // self.local_size, self.rank // self.local_size, self.rank % self.local_size

  def __del__(self):
    if self._initialized and self.lib is not None:
      try: self.lib.MPI_Finalize()
      except Exception: pass

  def barrier(self) -> None:
    if (rc:=self.lib.MPI_Barrier(self.world)) != 0: raise RuntimeError(f"MPI_Barrier failed: {rc}")

  def sendrecv(self, send:memoryview, recv:memoryview, dst:int, src:int, tag:int=0) -> None:
    if not send.c_contiguous or not recv.c_contiguous: raise ValueError("send/recv buffers must be contiguous")
    send_ptr = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(send)))
    recv_ptr = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(recv)))
    rc = self.lib.MPI_Sendrecv(send_ptr, send.nbytes, self._byte, dst, tag, recv_ptr, recv.nbytes, self._byte, src, tag, self.world, None)
    if rc != 0: raise RuntimeError(f"MPI_Sendrecv failed: {rc}")

  def sendrecv_bytes(self, send:bytes, dst:int, src:int, tag:int=0) -> bytes:
    """Variable-length sendrecv: a length header followed by the payload."""
    hdr = bytearray(struct.pack("<Q", len(send)))
    recv_hdr = bytearray(8)
    self.sendrecv(memoryview(hdr), memoryview(recv_hdr), dst, src, tag)
    n = struct.unpack("<Q", recv_hdr)[0]
    send_body = bytearray(send) if send else bytearray(1)
    recv_body = bytearray(max(n, 1))
    self.sendrecv(memoryview(send_body), memoryview(recv_body), dst, src, tag+1)
    return bytes(recv_body[:n])

  def _gather_payloads(self, payload:bytes, members:list[int], tag:int) -> list[bytes]:
    """Ring-gather one payload per member; every member returns all payloads."""
    payloads = [payload]
    send, at = payload, members.index(self.rank)
    for step in range(len(members)-1):
      recv = self.sendrecv_bytes(send, members[(at+1)%len(members)], members[(at-1)%len(members)], tag=tag+2*step)
      payloads.append(recv)
      send = recv
    return payloads

  def _sparse_scale(self, sparse, factor:float, op:str):
    from tinygrad.runtime.support.sparse import SparseGradient
    if op != "sum": raise ValueError("average is only supported for sum")
    return SparseGradient(sparse.indices, sparse.values / factor, sparse.numel)

  def sparse_allreduce_hier(self, sparse, op:str="sum", average:bool=False, tag:int=300):
    """Hierarchical sparse allreduce: merge local ranks, ring node results, broadcast."""
    from tinygrad.runtime.support.sparse import SparseGradient, merge_sparse
    if self.size == 1: return sparse
    base, members = self.node_id*self.local_size, [self.node_id*self.local_size+i for i in range(self.local_size)]
    local_payload = sparse.pack()
    local_payloads = self._gather_payloads(local_payload, members, tag)
    local_merged = merge_sparse([SparseGradient.unpack(p) for p in local_payloads], op=op)
    if self.num_nodes == 1: final = local_merged
    elif self.local_rank == 0:
      leaders = [i*self.local_size for i in range(self.num_nodes)]
      node_payloads = self._gather_payloads(local_merged.pack(), leaders, tag+1000)
      final = merge_sparse([SparseGradient.unpack(p) for p in node_payloads], op=op)
    else: final = None
    if self.local_size == 1:
      if average: final = self._sparse_scale(final, float(self.size), op)
      return final
    if self.local_rank == 0:
      if average: final = self._sparse_scale(final, float(self.size), op)
      final_payload = final.pack()
      for dst in members[1:]:
        self.sendrecv_bytes(final_payload, dst, dst, tag=tag+2000+dst)
      return final
    recv = self.sendrecv_bytes(b"", base, base, tag=tag+2000+self.rank)
    return SparseGradient.unpack(recv)

  def sparse_allreduce(self, sparse, op:str="sum", average:bool=False, tag:int=300, hierarchical:bool|None=None):
    """Ring exchange of sparse (index, value) payloads, then merge by index."""
    from tinygrad.runtime.support.sparse import SparseGradient, merge_sparse
    if not isinstance(sparse, SparseGradient): raise TypeError(f"expected SparseGradient, got {type(sparse)}")
    if self.size == 1: return sparse
    if hierarchical is None: hierarchical = self.local_size > 1 and self.num_nodes > 1
    if hierarchical: return self.sparse_allreduce_hier(sparse, op=op, average=average, tag=tag)
    payloads = [sparse.pack()]
    send = payloads[0]
    for step in range(self.size-1):
      recv = self.sendrecv_bytes(send, (self.rank+1)%self.size, (self.rank-1)%self.size, tag=tag+2*step)
      payloads.append(recv)
      send = recv
    return merge_sparse([SparseGradient.unpack(p) for p in payloads], op=op, average=average)

  def topology(self, *, local_gbps:float=20.0, remote_gbps:float=1.0,
               local_latency_us:float=2.0, remote_latency_us:float=100.0) -> TopologyGraph:
    """Build a measured-link graph; callers can overwrite links with benchmarks."""
    topo = TopologyGraph(self.size, self.local_size)
    for src in range(self.size):
      for dst in range(src+1, self.size):
        same_node = src // self.local_size == dst // self.local_size
        topo.add_bidirectional(src, dst, "p2p" if same_node else "net",
                               local_gbps if same_node else remote_gbps,
                               local_latency_us if same_node else remote_latency_us)
    return topo

  def sparse_allreduce_device(self, sparse, op:str="sum", average:bool=False, tag:int=300, hierarchical:bool|None=None):
    """Sparse collective from a device-backed payload.

    The payload uses pinned host staging on the current backend and can be
    switched to direct device pointers once a GPU-aware MPI is verified.
    """
    from tinygrad.runtime.support.sparse import DeviceSparseGradient
    if not isinstance(sparse, DeviceSparseGradient): raise TypeError(f"expected DeviceSparseGradient, got {type(sparse)}")
    return self.sparse_allreduce(sparse.to_host(), op=op, average=average, tag=tag, hierarchical=hierarchical)

  def allreduce_auto(self, data, *, op:str="sum", average:bool=False, dtype:str="f", sparse:bool|None=None, ratio:float=0.99):
    """Unified dense/sparse collective entry.

    SparseGradient (or a dense array with sparse=True) uses the sparse ring;
    a dense memoryview uses the dense ring.  The sparse residual is owned by
    the caller; when compressing a dense array here it is deliberately dropped.
    """
    import numpy as np
    from tinygrad.runtime.support.sparse import SparseGradient, compress_topk
    if sparse is None: sparse = isinstance(data, SparseGradient)
    if sparse:
      if isinstance(data, SparseGradient): sparse_grad = data
      else:
        sparse_grad, _ = compress_topk(np.asarray(data, dtype=np.float32).reshape(-1), ratio)
      return self.sparse_allreduce(sparse_grad, op=op, average=average)
    if isinstance(data, SparseGradient): raise TypeError("sparse gradient requires sparse=True")
    if average: raise ValueError("average is only supported for the sparse path")
    if not isinstance(data, memoryview): data = memoryview(np.ascontiguousarray(data))
    self.allreduce(data, op=op, dtype=dtype)
    return data

  def allreduce(self, buf:memoryview, op:str|Callable="sum", dtype:str="f") -> None:
    """In-place ring allreduce over a writable contiguous buffer."""
    flat = buf.cast("B").cast(dtype)
    n = len(flat)
    if n % self.size: raise ValueError(f"allreduce requires element count divisible by world size ({n} % {self.size})")
    sizes = [n//self.size + (1 if i < n % self.size else 0) for i in range(self.size)]
    starts = [sum(sizes[:i]) for i in range(self.size+1)]
    chunks = [flat[starts[i]:starts[i+1]] for i in range(self.size)]
    import operator
    red = {"sum": operator.add, "max": max, "min": min}[op] if isinstance(op, str) else op
    # reduce-scatter; after this rank r owns chunk (r+1) % size
    for step in range(self.size-1):
      send_idx = (self.rank - step) % self.size
      recv_idx = (self.rank - step - 1) % self.size
      recv_chunk = memoryview(bytearray(chunks[recv_idx].nbytes)).cast(dtype)
      self.sendrecv(chunks[send_idx], recv_chunk, (self.rank+1)%self.size, (self.rank-1)%self.size, 100+step)
      for j, v in enumerate(recv_chunk): chunks[recv_idx][j] = red(chunks[recv_idx][j], v)
    # allgather
    for step in range(self.size-1):
      send_idx = (self.rank - step + 1) % self.size
      recv_idx = (self.rank - step) % self.size
      recv_chunk = memoryview(bytearray(chunks[recv_idx].nbytes)).cast(dtype)
      self.sendrecv(chunks[send_idx], recv_chunk, (self.rank+1)%self.size, (self.rank-1)%self.size, 200+step)
      chunks[recv_idx][:] = recv_chunk
