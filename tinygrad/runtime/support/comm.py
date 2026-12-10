"""Process-group communication primitives.

The collective algorithms live here, not in MPI: MPI is only used for rank
discovery and point-to-point byte transport.  This keeps the transport
replaceable (peer copy, RDMA, MPI) without depending on a vendor CCL.
"""
from __future__ import annotations
import atexit, ctypes, ctypes.util, os, pickle, struct, time
from dataclasses import dataclass
from typing import Callable

def _mpi_lib():
  for name in ("libmpi.dylib", "libmpi.so", ctypes.util.find_library("mpi")):
    if not name: continue
    try: return ctypes.CDLL(name)
    except OSError: pass
  raise RuntimeError("no MPI shared library found")

# dense collectives draw tags from a high range so they cannot match the fixed tags of the sparse paths
_DENSE_TAG_BASE, _DENSE_TAG_SPAN = 1 << 22, 1 << 24
_REDUCE_UFS = {"sum": "add", "max": "maximum", "min": "minimum", "prod": "multiply"}
# the op a scheduled collective passes as a const: a call can only carry consts, never a python object
REDUCE_OPS: tuple[str, ...] = tuple(_REDUCE_UFS)

# A scheduled collective is a NATIVE call, and a call can only carry consts and buffers. Process groups register
# their communicator here and pass the id, so the exec rule can find the transport without the graph holding it.
_COMMS: dict[int, MPIComm] = {}
def register_comm(comm:"MPIComm") -> int:
  cid = max(_COMMS, default=-1) + 1
  _COMMS[cid] = comm
  return cid
def comm_by_id(cid:int) -> "MPIComm":
  if (comm:=_COMMS.get(cid)) is None: raise RuntimeError(f"no communicator is registered with id {cid}")
  return comm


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

  def plan(self, payload_bytes:int, local_size:int|None=None, rank:int=0,
           one_shot_limit:int=64*1024) -> TransportPlan:
    if payload_bytes < 0: raise ValueError("payload_bytes must be non-negative")
    local_size = self.local_size if local_size is None else local_size
    if local_size <= 0 or self.world_size % local_size: raise ValueError("local_size must divide world_size")
    n_nodes = self.world_size // local_size
    ring = [self.best_link(i, (i+1)%self.world_size, payload_bytes) for i in range(self.world_size)]
    flat_us = sum(l.transfer_us(payload_bytes) for l in ring[:max(0, self.world_size-1)])
    candidates = [TransportPlan("flat-ring", "flat", payload_bytes, flat_us, max(0, self.world_size-1), tuple(ring))]
    # one-shot all-to-all: latency-bound for small sparse payloads
    peer_links = [self.best_link(rank, dst, payload_bytes) for dst in range(self.world_size) if dst != rank]
    one_us = (max((l.transfer_us(payload_bytes) for l in peer_links), default=0.0) if payload_bytes <= one_shot_limit
              else sum(l.transfer_us(payload_bytes) for l in peer_links))
    candidates.append(TransportPlan("one-shot", "one-shot", payload_bytes, one_us, self.world_size-1, tuple(peer_links)))
    if n_nodes == 1:
      p2p = TransportPlan("p2p-ring", "p2p", payload_bytes, flat_us, max(0, self.world_size-1), tuple(ring))
      candidates = [p2p, candidates[0], candidates[1]]
    else:
      local_links, remote_links = [], []
      for src in range(self.world_size):
        for dst in range((src//local_size)*local_size, (src//local_size+1)*local_size):
          if src != dst: local_links.append(self.best_link(src, dst, payload_bytes))
      leaders = [i*local_size for i in range(n_nodes)]
      for i, src in enumerate(leaders): remote_links.append(self.best_link(src, leaders[(i+1)%n_nodes], payload_bytes))
      local_us = sum(l.transfer_us(payload_bytes) for l in local_links[:local_size-1]) if local_links else 0.0
      remote_us = sum(l.transfer_us(payload_bytes) for l in remote_links[:n_nodes-1]) if remote_links else 0.0
      hier_us = local_us * 2 + remote_us
      candidates.append(TransportPlan("hier-local-ring", "hier", payload_bytes, hier_us,
                                       2*(local_size-1)+max(0, n_nodes-1), tuple(local_links+remote_links)))
    return min(candidates, key=lambda p:p.est_us)

@dataclass
class MPIComm:
  """Open MPI/MPICH-compatible ctypes transport.

  Only sendrecv, nonblocking p2p, barrier, rank/size and communicator splitting are used: every collective is
  built here out of those, so the transport stays replaceable without depending on a vendor CCL.  Reductions
  run as whole-buffer numpy ufuncs, never per element.
  """
  lib: ctypes.CDLL | None = None
  world: int | None = None
  rank: int = 0
  size: int = 1
  _initialized: bool = False
  _byte: int | None = None
  local_size: int | None = None
  # a communicator made by split(): it has a handle already and must not re-init MPI or finalize it
  parent: "MPIComm | None" = None
  world_rank: int | None = None
  world_size: int | None = None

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
    lib.MPI_Isend.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                              ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.MPI_Isend.restype = ctypes.c_int
    lib.MPI_Irecv.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                              ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.MPI_Irecv.restype = ctypes.c_int
    lib.MPI_Waitall.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    lib.MPI_Waitall.restype = ctypes.c_int
    lib.MPI_Barrier.argtypes = [ctypes.c_void_p]; lib.MPI_Barrier.restype = ctypes.c_int
    for name, extra in (("MPI_Send", ()), ("MPI_Recv", (ctypes.c_void_p,))):
      getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, *extra]
      getattr(lib, name).restype = ctypes.c_int
    lib.MPI_Comm_split.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    lib.MPI_Comm_split.restype = ctypes.c_int
    lib.MPI_Comm_free.argtypes = [ctypes.c_void_p]; lib.MPI_Comm_free.restype = ctypes.c_int
    lib.MPI_Finalized.argtypes = [ctypes.POINTER(ctypes.c_int)]; lib.MPI_Finalized.restype = ctypes.c_int
    lib.MPI_Finalize.argtypes = []; lib.MPI_Finalize.restype = ctypes.c_int
    if self.world is None: self.world = lib.MPI_Comm_f2c(0)
    rank, size = ctypes.c_int(), ctypes.c_int()
    lib.MPI_Comm_rank(self.world, ctypes.byref(rank)); lib.MPI_Comm_size(self.world, ctypes.byref(size))
    self.rank, self.size, self._byte = rank.value, size.value, lib.MPI_Type_f2c(1)
    if self.parent is None: self.world_rank, self.world_size = self.rank, self.size
    else: self.world_rank, self.world_size = self.parent.world_rank, self.parent.world_size
    env_local = os.getenv("MPI_LOCAL_SIZE") or os.getenv("OMPI_COMM_WORLD_LOCAL_SIZE")
    self.local_size = int(self.local_size if self.local_size is not None else (env_local or self.size))
    if self.local_size <= 0 or self.size % self.local_size: raise ValueError(f"local_size={self.local_size} does not divide world size={self.size}")
    self.num_nodes, self.node_id, self.local_rank = self.size // self.local_size, self.rank // self.local_size, self.rank % self.local_size
    self._seq = 0
    # the process group registry keeps the initializing communicator alive past the last reference, so __del__
    # would run during module teardown, too late for MPI to accept the finalize. Hook shutdown directly instead.
    if self._initialized: atexit.register(self.finalize)

  def finalize(self) -> None:
    """End MPI once, from the communicator that started it. Safe to call more than once."""
    if self.lib is None or self.parent is not None or not self._initialized: return
    done = ctypes.c_int()
    self.lib.MPI_Finalized(ctypes.byref(done))
    if not done.value: self.lib.MPI_Finalize()

  def __del__(self):
    try: self.finalize()
    except Exception: pass

  def split(self, color:int, key:int|None=None, local_size:int|None=None) -> "MPIComm":
    """Split this communicator into disjoint sub-communicators, one per `color`.

    `color` < 0 leaves the rank out of every new communicator (MPI_UNDEFINED). Ranks with the same color are
    ordered by `key` (their rank in this communicator by default), which is what makes a sub-communicator's
    rank ordering the caller's responsibility rather than MPI's.

    `local_size` defaults to 1 for a sub-communicator: the number of group ranks per node is only uniform for
    the world, so a sub-group cannot assume a hierarchy and falls back to the flat algorithms.
    """
    new = ctypes.c_void_p()
    if (rc:=self.lib.MPI_Comm_split(self.world, color, self.rank if key is None else key, ctypes.byref(new))) != 0:
      raise RuntimeError(f"MPI_Comm_split failed: {rc}")
    return MPIComm(lib=self.lib, world=new.value, parent=self, local_size=1 if local_size is None else local_size)

  def barrier(self) -> None:
    if (rc:=self.lib.MPI_Barrier(self.world)) != 0: raise RuntimeError(f"MPI_Barrier failed: {rc}")

  _empty_byte = bytearray(1)  # a pointer MPI may pass with count 0; from_buffer rejects zero-sized views
  @classmethod
  def _ptr(cls, mv:memoryview) -> ctypes.c_void_p:
    return ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(mv if mv.nbytes else cls._empty_byte)))

  def sendrecv(self, send:memoryview, recv:memoryview, dst:int, src:int, tag:int=0) -> None:
    if not send.c_contiguous or not recv.c_contiguous: raise ValueError("send/recv buffers must be contiguous")
    rc = self.lib.MPI_Sendrecv(self._ptr(send), send.nbytes, self._byte, dst, tag, self._ptr(recv), recv.nbytes, self._byte,
                               src, tag, self.world, None)
    if rc != 0: raise RuntimeError(f"MPI_Sendrecv failed: {rc}")

  def send(self, buf:memoryview, dst:int, tag:int=0) -> None:
    """One-way blocking send of a contiguous buffer."""
    if not buf.c_contiguous: raise ValueError("send buffer must be contiguous")
    if (rc:=self.lib.MPI_Send(self._ptr(buf), buf.nbytes, self._byte, dst, tag, self.world)) != 0: raise RuntimeError(f"MPI_Send failed: {rc}")

  def recv(self, buf:memoryview, src:int, tag:int=0) -> None:
    """One-way blocking receive into a contiguous buffer."""
    if not buf.c_contiguous: raise ValueError("recv buffer must be contiguous")
    if (rc:=self.lib.MPI_Recv(self._ptr(buf), buf.nbytes, self._byte, src, tag, self.world, None)) != 0: raise RuntimeError(f"MPI_Recv failed: {rc}")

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

  def _waitall(self, reqs) -> None:
    arr = (ctypes.c_void_p * len(reqs))(*reqs)
    if (rc:=self.lib.MPI_Waitall(len(reqs), arr, None)) != 0: raise RuntimeError(f"MPI_Waitall failed: {rc}")

  def _pair_tag(self, base:int, peer:int) -> int:
    return base + 2 * (min(self.rank, peer) * self.size + max(self.rank, peer))

  def _exchange_one_shot(self, payload:bytes, base_tag:int) -> list[bytes]:
    """Post a true all-to-all payload exchange (nonblocking point-to-point)."""
    peers = [p for p in range(self.size) if p != self.rank]
    if not peers: return []
    hdr_send = memoryview(bytearray(struct.pack("<Q", len(payload))))
    hdr_recv = [memoryview(bytearray(8)) for _ in peers]
    reqs = []
    for i, peer in enumerate(peers):
      req = ctypes.c_void_p(); reqs.append(req)
      rc = self.lib.MPI_Irecv(ctypes.addressof(ctypes.c_char.from_buffer(hdr_recv[i])), 8, self._byte, peer,
                              self._pair_tag(base_tag, peer), self.world, ctypes.byref(reqs[-1]))
      if rc != 0: raise RuntimeError(f"MPI_Irecv header failed: {rc}")
    for peer in peers:
      req = ctypes.c_void_p(); reqs.append(req)
      rc = self.lib.MPI_Isend(ctypes.addressof(ctypes.c_char.from_buffer(hdr_send)), 8, self._byte, peer,
                              self._pair_tag(base_tag, peer), self.world, ctypes.byref(reqs[-1]))
      if rc != 0: raise RuntimeError(f"MPI_Isend header failed: {rc}")
    self._waitall(reqs)
    bodies = [bytearray(max(struct.unpack("<Q", bytes(mv))[0], 1)) for mv in hdr_recv]
    send_body = memoryview(bytearray(payload) if payload else bytearray(1))
    reqs = []
    for i, peer in enumerate(peers):
      req = ctypes.c_void_p(); reqs.append(req)
      rc = self.lib.MPI_Irecv(ctypes.addressof(ctypes.c_char.from_buffer(bodies[i])), bodies[i].__len__(), self._byte, peer,
                              self._pair_tag(base_tag, peer)+1, self.world, ctypes.byref(reqs[-1]))
      if rc != 0: raise RuntimeError(f"MPI_Irecv payload failed: {rc}")
    for peer in peers:
      req = ctypes.c_void_p(); reqs.append(req)
      rc = self.lib.MPI_Isend(ctypes.addressof(ctypes.c_char.from_buffer(send_body)), send_body.nbytes, self._byte, peer,
                              self._pair_tag(base_tag, peer)+1, self.world, ctypes.byref(reqs[-1]))
      if rc != 0: raise RuntimeError(f"MPI_Isend payload failed: {rc}")
    self._waitall(reqs)
    return [bytes(b[:struct.unpack("<Q", bytes(mv))[0]]) for b, mv in zip(bodies, hdr_recv)]

  def sparse_allreduce_one_shot(self, sparse, op:str="sum", average:bool=False, tag:int=300):
    """All-to-all sparse exchange; useful for small latency-bound payloads."""
    from tinygrad.runtime.support.sparse import SparseGradient, merge_sparse
    payloads = [sparse.pack()] + self._exchange_one_shot(sparse.pack(), tag)
    return merge_sparse([SparseGradient.unpack(p) for p in payloads], op=op, average=average)

  def measure_link(self, src:int, dst:int, nbytes:int=1<<20, repeats:int=3) -> Link|None:
    """Measure one pair. Both endpoints must call; other ranks return None."""
    if src == dst: raise ValueError("cannot measure a self link")
    if self.rank not in (src, dst): return None
    peer = dst if self.rank == src else src
    if nbytes <= 0 or repeats <= 0: raise ValueError("nbytes/repeats must be positive")
    send = bytearray(max(nbytes, 8)); recv = bytearray(max(nbytes, 8))
    def run(size:int, tag:int) -> float:
      self.sendrecv(memoryview(send[:size]), memoryview(recv[:size]), peer, peer, tag=tag)
      t = time.perf_counter()
      for _ in range(repeats): self.sendrecv(memoryview(send[:size]), memoryview(recv[:size]), peer, peer, tag=tag)
      return (time.perf_counter() - t) / repeats * 1e6
    small_us, large_us = run(8, 700 + src * self.size + dst), run(nbytes, 800 + src * self.size + dst)
    bandwidth_gbps = max((nbytes * 8.0) / max(large_us, 1e-9) / 1e3, 1e-6)
    kind = "p2p" if src // self.local_size == dst // self.local_size else "net"
    return Link(src, dst, kind, bandwidth_gbps, small_us)

  def measure_ring_links(self, nbytes:int=1<<20, repeats:int=3) -> dict[tuple[int, int], Link]:
    """Measure rank->next on every rank; safe to call collectively."""
    if nbytes <= 0 or repeats <= 0: raise ValueError("nbytes/repeats must be positive")
    next_rank, prev_rank = (self.rank+1)%self.size, (self.rank-1)%self.size
    send = bytearray(max(nbytes, 8)); recv = bytearray(max(nbytes, 8))
    def run(size:int, tag:int) -> float:
      self.sendrecv(memoryview(send[:size]), memoryview(recv[:size]), next_rank, prev_rank, tag=tag)
      t = time.perf_counter()
      for _ in range(repeats): self.sendrecv(memoryview(send[:size]), memoryview(recv[:size]), next_rank, prev_rank, tag=tag)
      return (time.perf_counter() - t) / repeats * 1e6
    small_us, large_us = run(8, 900), run(nbytes, 901)
    bandwidth_gbps = max((nbytes * 8.0) / max(large_us, 1e-9) / 1e3, 1e-6)
    kind = "p2p" if self.rank // self.local_size == next_rank // self.local_size else "net"
    return {(self.rank, next_rank): Link(self.rank, next_rank, kind, bandwidth_gbps, small_us)}

  def measure_all_links(self, nbytes:int=1<<20, repeats:int=3) -> dict[tuple[int, int], Link]:
    """Measure all directed pairs; all ranks must call in the same order."""
    links = {}
    for src in range(self.size):
      for dst in range(self.size):
        if src == dst: continue
        link = self.measure_link(src, dst, nbytes=nbytes, repeats=repeats)
        if link is not None: links[(src, dst)] = link
        self.barrier()
    # Each rank owns the outgoing links for which it was an endpoint; gather them.
    payload = pickle.dumps(links)
    for p in self._gather_payloads(payload, list(range(self.size)), tag=1200):
      links.update(pickle.loads(p))
    return links

  def measured_topology(self, *, all_pairs:bool=True, **kwargs) -> TopologyGraph:
    topo = self.topology()
    links = self.measure_all_links(**kwargs) if all_pairs else self.measure_ring_links(**kwargs)
    for (src, dst), link in links.items(): topo.add_link(src, dst, link.kind, link.bandwidth_gbps, link.latency_us)
    return topo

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

  def sparse_allreduce(self, sparse, op:str="sum", average:bool=False, tag:int=300, hierarchical:bool|None=None, mode:str|None=None):
    """Sparse allreduce; mode selects flat, hier, one-shot, or p2p."""
    from tinygrad.runtime.support.sparse import SparseGradient, merge_sparse
    if not isinstance(sparse, SparseGradient): raise TypeError(f"expected SparseGradient, got {type(sparse)}")
    if self.size == 1: return sparse
    if mode == "one-shot": return self.sparse_allreduce_one_shot(sparse, op=op, average=average, tag=tag)
    if mode in ("flat", "p2p"): hierarchical = False
    elif hierarchical is None: hierarchical = self.local_size > 1 and self.num_nodes > 1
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

  def sparse_allreduce_musa_p2p(self, sparse, op:str="sum", average:bool=False):
    """Cross-process MUSA sparse allreduce over runtime IPC peer copies."""
    from tinygrad.runtime.support.transport import MusaP2PTransport
    if (transport:=getattr(self, "_musa_p2p_transport", None)) is None:
      transport = self._musa_p2p_transport = MusaP2PTransport(self)
    return transport.allreduce(sparse, op=op, average=average)

  def sparse_allreduce_device(self, sparse, op:str="sum", average:bool=False, tag:int=300, hierarchical:bool|None=None, mode:str|None=None):
    """Sparse collective from a device-backed payload.

    The MUSA P2P path keeps the payload device-resident and merges on-device.
    Other backends use pinned host staging until GPU-aware MPI is verified.
    """
    from tinygrad.runtime.support.sparse import DeviceSparseGradient
    if not isinstance(sparse, DeviceSparseGradient): raise TypeError(f"expected DeviceSparseGradient, got {type(sparse)}")
    return self.sparse_allreduce(sparse.to_host(), op=op, average=average, tag=tag, hierarchical=hierarchical, mode=mode)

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

  # ***** dense collectives *****
  # every collective below is in-place over writable contiguous memoryviews and reduces with a whole-buffer
  # numpy ufunc. tags come from a per-communicator counter rather than a fixed base: SPMD guarantees every rank
  # reaches the collectives in the same order, so the counter stays in sync and two interleaved collectives on
  # the same communicator cannot match each other's messages.

  def _bounds(self, n:int) -> list[tuple[int, int]]:
    """Chunk boundaries of `n` elements over this communicator, at most one element of remainder."""
    sizes = [n//self.size + (1 if i < n % self.size else 0) for i in range(self.size)]
    starts = [0]
    for s in sizes: starts.append(starts[-1]+s)
    return [(starts[i], starts[i+1]) for i in range(self.size)]

  def _next_tag(self) -> int:
    """A tag base for one collective: the stride leaves room for every step and every peer tag of a single call."""
    self._seq += 1
    return _DENSE_TAG_BASE + ((self._seq * 4 * self.size) % _DENSE_TAG_SPAN)

  @staticmethod
  def _reduce(op:str|Callable, dtype):
    """(reduction, numpy dtype) for a buffer: a numpy ufunc for the named ops, element-wise for a python callable."""
    import numpy as np
    dt = np.dtype(dtype)
    if isinstance(op, str):
      if op not in _REDUCE_UFS: raise ValueError(f"unknown reduce op {op!r}, expected one of {sorted(_REDUCE_UFS)}")
      return getattr(np, _REDUCE_UFS[op]), dt
    return (lambda a, b, out: np.fromiter((op(x, y) for x, y in zip(a, b)), dtype=dt, count=a.size)), dt

  def _reduce_scatter_ring(self, arr, red, tag:int) -> None:
    """In-place ring reduce-scatter over `arr`: afterwards rank r holds the reduced chunk (r+1) % size."""
    import numpy as np
    bounds = self._bounds(arr.size)
    nxt, prv = (self.rank+1) % self.size, (self.rank-1) % self.size
    tmp = np.empty(max(e-s for s, e in bounds), dtype=arr.dtype)
    for step in range(self.size-1):
      s0, s1 = bounds[(self.rank-step) % self.size]
      r0, r1 = bounds[(self.rank-step-1) % self.size]
      recv = tmp[:r1-r0]
      self.sendrecv(arr[s0:s1].data, recv.data, nxt, prv, tag+step)
      red(arr[r0:r1], recv, out=arr[r0:r1])

  def _allgather_ring(self, arr, off:int, tag:int) -> None:
    """In-place ring allgather into `arr`; rank r already holds the fully reduced block at `(r+off) % size`.

    `off` is 0 when every rank starts from its own block (a plain allgather) and 1 after a ring reduce-scatter,
    which leaves the reduced block one position ahead.
    """
    import numpy as np
    bounds = self._bounds(arr.size)
    nxt, prv = (self.rank+1) % self.size, (self.rank-1) % self.size
    tmp = np.empty(max(e-s for s, e in bounds), dtype=arr.dtype)
    for step in range(self.size-1):
      s0, s1 = bounds[(self.rank+off-step) % self.size]
      r0, r1 = bounds[(self.rank+off-step-1) % self.size]
      recv = tmp[:r1-r0]
      self.sendrecv(arr[s0:s1].data, recv.data, nxt, prv, tag+step)
      arr[r0:r1] = recv

  def allreduce(self, buf:memoryview, op:str|Callable="sum", dtype:str="f") -> None:
    """In-place allreduce over a writable contiguous buffer (ring reduce-scatter then ring allgather)."""
    import numpy as np
    if self.size == 1: return
    flat = buf.cast("B").cast(dtype)
    red, dt = self._reduce(op, dtype)
    arr = np.frombuffer(flat, dtype=dt, count=len(flat))
    if arr.size == 0: return
    tag = self._next_tag()
    self._reduce_scatter_ring(arr, red, tag)
    self._allgather_ring(arr, 1, tag+self.size)

  def reduce_scatter(self, sendbuf:memoryview, recvbuf:memoryview, op:str|Callable="sum", dtype:str="f") -> None:
    """Reduce over the group and keep only this rank's chunk: `sendbuf` is reduced in place, `recvbuf` gets the slice."""
    import numpy as np
    send = sendbuf.cast("B").cast(dtype)
    recv = recvbuf.cast("B").cast(dtype)
    if self.size == 1:
      recv[:] = send
      return
    red, dt = self._reduce(op, dtype)
    arr = np.frombuffer(send, dtype=dt, count=len(send))
    if arr.size: self._reduce_scatter_ring(arr, red, self._next_tag())
    s0, s1 = self._bounds(arr.size)[(self.rank+1) % self.size]
    np.frombuffer(recv, dtype=dt, count=len(recv))[:] = arr[s0:s1]

  def allgather(self, sendbuf:memoryview, recvbuf:memoryview, dtype:str="f") -> None:
    """Gather this rank's block into `recvbuf` on every rank, ordered by rank."""
    import numpy as np
    send = sendbuf.cast("B").cast(dtype)
    recv = recvbuf.cast("B").cast(dtype)
    dt = np.dtype(dtype)
    arr = np.frombuffer(recv, dtype=dt, count=len(recv))
    s0, s1 = self._bounds(arr.size)[self.rank]
    if self.size == 1:
      recv[:] = send
      return
    arr[s0:s1] = np.frombuffer(send, dtype=dt, count=len(send))
    self._allgather_ring(arr, 0, self._next_tag())

  def broadcast(self, buf:memoryview, root:int=0, dtype:str="f") -> None:
    """In-place broadcast from `root` over a binomial tree (log2(size) rounds, one message per rank per round)."""
    import numpy as np
    if self.size == 1: return
    if not 0 <= root < self.size: raise ValueError(f"root {root} out of range for size {self.size}")
    flat = buf.cast("B").cast(dtype)
    arr = np.frombuffer(flat, dtype=np.dtype(dtype), count=len(flat))
    tag, rel, step = self._next_tag(), (self.rank-root) % self.size, 1
    # recursive halving: rel < step already has the data and forwards to rel+step, the next `step` ranks receive
    while step < self.size:
      if rel < step:
        if rel+step < self.size: self.send(arr.data, (rel+step+root) % self.size, tag+step)
      elif rel < 2*step:
        self.recv(arr.data, (rel-step+root) % self.size, tag+step)
      step <<= 1

  def alltoall(self, sendbuf:memoryview, recvbuf:memoryview, dtype:str="f") -> None:
    """Equal-size all-to-all: block j of `sendbuf` goes to rank j, block i of `recvbuf` comes from rank i."""
    import numpy as np
    if self.size == 1:
      recvbuf[:] = sendbuf
      return
    send, recv = sendbuf.cast("B").cast(dtype), recvbuf.cast("B").cast(dtype)
    dt = np.dtype(dtype)
    sarr, rarr = np.frombuffer(send, dtype=dt, count=len(send)), np.frombuffer(recv, dtype=dt, count=len(recv))
    if sarr.size % self.size or rarr.size % self.size: raise ValueError("alltoall needs both buffers divisible by world size")
    sn, rn = sarr.size//self.size, rarr.size//self.size
    tag = self._next_tag()
    peers = [p for p in range(self.size) if p != self.rank]
    reqs = []
    # the tag identifies the destination, not the peer: a receiver only ever posts one source per tag, so
    # keying on the destination lets both sides compute the same tag without a symmetric pair function
    for p in peers:
      req = ctypes.c_void_p(); reqs.append(req)
      if (rc:=self.lib.MPI_Irecv(rarr[p*rn:(p+1)*rn].ctypes.data_as(ctypes.c_void_p), rn*dt.itemsize, self._byte, p,
                                  tag+self.rank, self.world, ctypes.byref(reqs[-1]))) != 0: raise RuntimeError(f"MPI_Irecv failed: {rc}")
    for p in peers:
      req = ctypes.c_void_p(); reqs.append(req)
      if (rc:=self.lib.MPI_Isend(sarr[p*sn:(p+1)*sn].ctypes.data_as(ctypes.c_void_p), sn*dt.itemsize, self._byte, p,
                                  tag+p, self.world, ctypes.byref(reqs[-1]))) != 0: raise RuntimeError(f"MPI_Isend failed: {rc}")
    self._waitall(reqs)
    rarr[self.rank*rn:(self.rank+1)*rn] = sarr[self.rank*sn:(self.rank+1)*sn]

