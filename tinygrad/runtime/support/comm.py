"""Process-group communication primitives.

The collective algorithms live here, not in MPI: MPI is only used for rank
discovery and point-to-point byte transport.  This keeps the transport
replaceable (peer copy, RDMA, MPI) without depending on a vendor CCL.
"""
from __future__ import annotations
import ctypes, ctypes.util, struct
from dataclasses import dataclass
from typing import Callable

def _mpi_lib():
  for name in ("libmpi.dylib", "libmpi.so", ctypes.util.find_library("mpi")):
    if not name: continue
    try: return ctypes.CDLL(name)
    except OSError: pass
  raise RuntimeError("no MPI shared library found")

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

  def sparse_allreduce(self, sparse, op:str="sum", average:bool=False, tag:int=300):
    """Ring exchange of sparse (index, value) payloads, then merge by index."""
    from tinygrad.runtime.support.sparse import SparseGradient, merge_sparse
    if not isinstance(sparse, SparseGradient): raise TypeError(f"expected SparseGradient, got {type(sparse)}")
    if self.size == 1: return sparse
    payloads = [sparse.pack()]
    send = payloads[0]
    for step in range(self.size-1):
      recv = self.sendrecv_bytes(send, (self.rank+1)%self.size, (self.rank-1)%self.size, tag=tag+2*step)
      payloads.append(recv)
      send = recv
    return merge_sparse([SparseGradient.unpack(p) for p in payloads], op=op, average=average)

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
