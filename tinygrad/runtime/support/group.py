"""Process groups and rank algebra over MPI sub-communicators.

StepTron expresses TP/PP/CP/EP/DP as a rank mesh built with einops. This is the same idea without the
dependency: a `RankMesh` is a row-major grid over named axes, and each axis turns into a `ProcessGroup` --
the set of ranks that vary along it with every other coordinate held fixed. A `ProcessGroup` owns a
sub-communicator, so collectives inside it never involve ranks outside it.

One process owns one device: `devices[i]` is the device of group rank `i`. That keeps the mapping between
"which rank" and "which GPU" explicit, which is what tensor parallelism and gradient reduction both need.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Sequence

from tinygrad.dtype import dtypes
from tinygrad.helpers import argsort, canonicalize_device_name
from tinygrad.runtime.support.comm import MPIComm, REDUCE_OPS, register_comm
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import Ops, UOp


def _storage(t:Tensor|UOp, what:str, device:str) -> Tensor:
  """`t` realized. The transport moves bytes, so the tensor has to own one contiguous buffer, and it has to
  already be on the group device: reducing a copy would silently leave the caller's value alone."""
  u = t.uop if isinstance(t, Tensor) else t
  if u.device is None or isinstance(u.device, tuple): raise ValueError(f"{what} takes a single-device tensor, got {u.device}")
  if u.device != device: raise ValueError(f"{what} runs on the group device {device}, but the tensor is on {u.device}")
  t = Tensor(u, device=u.device).contiguous().realize()
  b = t.uop.buf_uop
  if t.uop.op not in (Ops.BUFFER, Ops.ALLOC, Ops.PARAM, Ops.RESHAPE) or b.numel() != t.numel():
    raise ValueError(f"{what} needs a tensor that owns one contiguous buffer, got {t.uop.op} of {t.numel()} over {b.numel()} elements")
  return t

def _is_storage(u:UOp) -> bool:
  # a reshape is only storage when it views storage: treating a lazy value under a reshape as storage would
  # let `_storage` realize it in place, splicing the graph and severing the gradient path to its producer
  if u.op is Ops.RESHAPE: return _is_storage(u.src[0])
  return u.op in (Ops.BUFFER, Ops.ALLOC, Ops.PARAM) and u.buf_uop.numel() == u.numel()

def _capture(t:Tensor, what:str, device:str) -> Tensor:
  """`t` as a tensor the transport can take, with autograd intact either way.

  A plain storage tensor is used directly. A lazy value is written into fresh storage with `assign`: the
  clone/assign gradient rule forwards the gradient to the stored value, so the collective stays a graph node
  and its identity adjoint (`_no_grad` on the call) sees the gradient of the value it was given. The value
  has to be consumed out of the capture, and the gradient built before anything realizes -- realizing a
  store replaces the captured tensor with its buffer and severs the stored-value link."""
  u = t.uop
  if u.device is None or isinstance(u.device, tuple): raise ValueError(f"{what} takes a single-device tensor, got {u.device}")
  if u.device != device: raise ValueError(f"{what} runs on the group device {device}, but the tensor is on {u.device}")
  if _is_storage(u): return Tensor(u, device=u.device).contiguous().realize()
  return t.zeros_like().contiguous().realize().assign(t).contiguous()

def _collect_arg(t:Tensor|UOp, what:str, device:str) -> Tensor:
  """The transport argument for a collective when a lazy input is allowed."""
  if isinstance(t, UOp): t = Tensor(t)
  if _is_storage(t.uop): return _storage(t, what, device)
  return _capture(t, what, device)

def _after(buf:UOp, call:UOp, shape:tuple[int, ...], device:str) -> Tensor:
  """The value of `buf` once `call` has run."""
  return Tensor(buf.after(call), device=device).reshape(shape)

def _empty(shape:tuple[int, ...], dtype, device:str) -> UOp:
  """Fresh storage for a collective's output; the transport writes all of it."""
  return UOp.alloc(shape, dtype, device=device).base

def _no_grad(g, call) -> tuple[None, ...]:
  """Backward for a value every rank consumes identically: the gradient stays where it was produced."""
  return (None,) * (len(call.src) - 1)

def _axis0(x:Tensor, axis:int) -> tuple[Tensor, tuple[int, ...]|None]:
  """Move `axis` to the front, where a flat chunk of the buffer is a slice along it. None means no permute."""
  if len(x.shape) == 0: raise ValueError("a collective needs at least one axis")
  axis = x._resolve_dim(axis)
  if axis == 0: return x, None
  order = (axis,) + tuple(i for i in range(len(x.shape)) if i != axis)
  return x.permute(order), tuple(argsort(order))


@dataclass(frozen=True)
class ProcessGroup:
  """A set of ranks with a communicator restricted to them, and one device per rank."""
  name: str
  comm: MPIComm
  ranks: tuple[int, ...]    # world ranks in group order
  devices: tuple[str, ...]  # device of each group rank, same order as `ranks`
  comm_id: int = field(init=False, repr=False, compare=False)  # where `comm` sits in the registry exec rules read

  def __post_init__(self):
    if len(self.ranks) != len(self.devices): raise ValueError(f"{len(self.ranks)} ranks but {len(self.devices)} devices")
    if len(set(self.ranks)) != len(self.ranks): raise ValueError(f"duplicate ranks in {self.ranks}")
    if self.comm.size != len(self.ranks):
      raise ValueError(f"communicator has {self.comm.size} ranks but the group lists {len(self.ranks)}")
    if self.comm.world_rank not in self.ranks: raise ValueError(f"world rank {self.comm.world_rank} is not in {self.ranks}")
    # `CPU:0` and `CPU` are the same device, so compare and store the spelled-out form
    object.__setattr__(self, "devices", tuple(canonicalize_device_name(d) for d in self.devices))
    object.__setattr__(self, "comm_id", register_comm(self.comm))

  @property
  def size(self) -> int: return len(self.ranks)
  @property
  def rank(self) -> int: return self.ranks.index(self.comm.world_rank)
  @property
  def world_rank(self) -> int: return self.comm.world_rank
  @property
  def device(self) -> str: return self.devices[self.rank]
  @property
  def is_local(self) -> bool:
    """True when every group rank runs in this process, so the group is an in-process device tuple."""
    return self.size == 1

  def rank_of(self, group_rank: int) -> int: return self.ranks[group_rank]
  def device_of(self, group_rank: int) -> str: return self.devices[group_rank]
  def barrier(self) -> None: self.comm.barrier()

  @staticmethod
  def world(comm: MPIComm, devices: Sequence[str] | None = None, name: str = "world") -> "ProcessGroup":
    """The group of every rank in `comm`."""
    if devices is None: devices = [f"CPU:{i}" for i in range(comm.size)]
    return ProcessGroup(name, comm, tuple(range(comm.world_size)), tuple(devices))

  def split(self, name: str, members: Sequence[int]) -> "ProcessGroup":
    """The sub-group of `members` (world ranks), ordered by world rank.

    Every rank of this group must call this, each with the member list of the sub-group it belongs to.
    A rank outside `members` cannot be given a group: MPI hands it a null communicator, so it is an error
    rather than something to paper over.
    """
    members = tuple(sorted(members))
    if self.world_rank not in members:
      raise ValueError(f"world rank {self.world_rank} is not in the member list of {name!r}")
    if any(m not in self.ranks for m in members): raise ValueError(f"{name!r} members {members} are not all in {self.ranks}")
    # the color has to be identical for every member of the same sub-group, so it comes from the member list
    # rather than from this rank's position in it
    sub = self.comm.split(color=min(members), key=self.world_rank)
    return ProcessGroup(name, sub, members, tuple(self.devices[self.ranks.index(m)] for m in members))

  def shard(self, x:Tensor, axis:int|None=None) -> Tensor:
    """This rank's slice of a tensor every rank holds whole, on this rank's device.

    Loading a full checkpoint into a tensor-parallel run is the intended use: every rank reads the same
    weights and keeps only its slice along `axis`. `axis=None` just places the tensor on the group device.
    """
    t = x.to(self.device)
    if axis is None or self.size == 1: return t
    axis = t._resolve_dim(axis)
    if t.shape[axis] % self.size: raise ValueError(f"cannot shard {t.shape[axis]} along axis {axis} over {self.size} ranks")
    step = t.shape[axis] // self.size
    return t.shrink(tuple((self.rank*step, (self.rank+1)*step) if i == axis else None for i in range(t.ndim))).contiguous()

  # ***** tensor collectives *****
  # Each collective is a host-side CALL on a NATIVE body: the graph carries the node, the CPU runs it between
  # kernels, and the value is that node's result AFTER the call. The state a collective reads is its own call
  # argument, so the scheduler orders it after whatever produced that value. Every rank of the group has to run
  # the same collectives in the same order, which SPMD training gives for free.
  #
  # Backward follows the Megatron mappings. allreduce/broadcast produce a value every rank consumes identically,
  # so their gradient is the identity. allgather/reduce_scatter/alltoall produce a value a per-rank loss
  # consumes, so the total is the sum over ranks and the adjoints are reduce_scatter/allgather/alltoall.

  def allreduce(self, x:Tensor, op:str="sum") -> Tensor:
    """Reduce `x` across the group; every rank ends with the same value.

    This is data-parallel gradient sync and the tensor-parallel row-linear sum: each rank contributes its own
    value and gets the sum back. A plain contiguous tensor is reduced in place; a lazy value is captured into
    fresh storage first and stays differentiable (the Megatron identity adjoint).
    """
    if self.size == 1: return x
    if op not in REDUCE_OPS: raise ValueError(f"unknown reduce op {op!r}, expected one of {REDUCE_OPS}")
    t = _collect_arg(x, "allreduce", self.device)
    call = UOp.native("pg_allreduce").call(UOp.const(self.comm_id, dtypes.uint32), t.uop,
                                           UOp.const(REDUCE_OPS.index(op), dtypes.uint32), grad_fxn=_no_grad)
    return _after(t.uop, call, tuple(t.shape), t.device)

  def sync_grad(self, x:Tensor) -> Tensor:
    """Identity in the forward, the group sum of the gradient in the backward.

    A replicated tensor feeds every rank's local (tensor-parallel) branch, so its true gradient is the sum of
    the per-rank partial gradients. Wrap the value once where the local branches start: the forward is exactly
    `x` with no transport, and the backward runs one allreduce over the incoming gradient. The AFTER rule
    already passes that gradient through unchanged, so the call's contribution is `allreduce(g) - g`."""
    if self.size == 1: return x
    t = _collect_arg(x, "sync_grad", self.device)

    def backward(g, call):
      gt = g if isinstance(g, Tensor) else Tensor(g)
      return (None, (self.allreduce(gt) - gt).uop)

    call = UOp.native("pg_identity").call(UOp.const(self.comm_id, dtypes.uint32), t.uop, grad_fxn=backward)
    return _after(t.uop, call, tuple(t.shape), t.device)

  def broadcast(self, x:Tensor, root:int=0) -> Tensor:
    """Copy rank `root`'s `x` to every rank.

    The gradient is the identity like allreduce: broadcast a replicated value every rank consumes the same.
    """
    if self.size == 1: return x
    if not 0 <= root < self.size: raise ValueError(f"root {root} is not in the group of {self.size}")
    t = _storage(x, "broadcast", self.device)
    call = UOp.native("pg_broadcast").call(UOp.const(self.comm_id, dtypes.uint32), t.uop,
                                           UOp.const(root, dtypes.uint32), grad_fxn=_no_grad)
    return _after(t.uop, call, tuple(t.shape), t.device)

  def allgather(self, x:Tensor, axis:int=0) -> Tensor:
    """Gather every rank's `x` along `axis`, in rank order, on every rank.

    Backward is a reduce_scatter: each rank only owns its slice of the gathered value.
    """
    if self.size == 1: return x
    xp, inv = _axis0(x, axis)
    t = _collect_arg(xp, "allgather", self.device)
    out_shape = (t.shape[0] * self.size, *t.shape[1:])

    def backward(g, call):
      gt = _collect_arg(g, "allgather backward", self.device)
      rbuf = _empty(tuple(t.shape), gt.dtype, gt.device)
      bcall = UOp.native("pg_reduce_scatter").call(UOp.const(self.comm_id, dtypes.uint32), gt.uop, rbuf,
                                                   UOp.const(REDUCE_OPS.index("sum"), dtypes.uint32))
      return (None, _after(rbuf, bcall, tuple(t.shape), gt.device).uop, None)

    rbuf = _empty(out_shape, t.dtype, t.device)
    call = UOp.native("pg_allgather").call(UOp.const(self.comm_id, dtypes.uint32), t.uop, rbuf, grad_fxn=backward)
    out = _after(rbuf, call, tuple(out_shape), t.device)
    return out if inv is None else out.permute(inv)

  def allgather_local(self, x:Tensor, axis:int=0) -> Tensor:
    """Allgather whose backward is this rank's slice of the downstream gradient, not reduce_scatter.

    `allgather` assumes every rank's loss copy is a distinct loss (DDP: the backward sums them). When
    the gathered value feeds one logical loss replicated on every rank -- expert-parallel token order,
    for example -- each rank's contribution gets exactly its own slice, no cross-rank sum.
    """
    if self.size == 1: return x
    xp, inv = _axis0(x, axis)
    t = _collect_arg(xp, "allgather", self.device)
    out_shape = (t.shape[0] * self.size, *t.shape[1:])

    def backward(g, call):
      lo = self.rank * t.shape[0]
      gout = Tensor(g).reshape((t.shape[0] * self.size,) + tuple(t.shape[1:]))
      return (None, gout.shrink(((lo, lo + t.shape[0]),) + (None,) * (len(t.shape) - 1)).uop, None)

    rbuf = _empty(out_shape, t.dtype, t.device)
    call = UOp.native("pg_allgather").call(UOp.const(self.comm_id, dtypes.uint32), t.uop, rbuf, grad_fxn=backward)
    out = _after(rbuf, call, tuple(out_shape), t.device)
    return out if inv is None else out.permute(inv)

  def reduce_scatter(self, x:Tensor, axis:int=0, op:str="sum") -> Tensor:
    """Reduce `x` across the group, keeping this rank's `1/size` slice along `axis`.

    This is the adjoint of allgather and the sequence-parallel shard of a tensor-parallel activation.
    """
    if self.size == 1: return x
    if op not in REDUCE_OPS: raise ValueError(f"unknown reduce op {op!r}, expected one of {REDUCE_OPS}")
    xp, inv = _axis0(x, axis)
    t = _collect_arg(xp, "reduce_scatter", self.device)
    if t.shape[0] % self.size: raise ValueError(f"reduce_scatter needs {t.shape[0]} along axis {axis} divisible by {self.size}")
    out_shape = (t.shape[0] // self.size, *t.shape[1:])

    def backward(g, call):
      gt = _collect_arg(g, "reduce_scatter backward", self.device)
      full = _empty(tuple(t.shape), gt.dtype, gt.device)
      bcall = UOp.native("pg_allgather").call(UOp.const(self.comm_id, dtypes.uint32), gt.uop, full)
      return (None, _after(full, bcall, tuple(t.shape), gt.device).uop, None, None)

    rbuf = _empty(out_shape, t.dtype, t.device)
    call = UOp.native("pg_reduce_scatter").call(UOp.const(self.comm_id, dtypes.uint32), t.uop, rbuf,
                                                UOp.const(REDUCE_OPS.index(op), dtypes.uint32), grad_fxn=backward)
    out = _after(rbuf, call, tuple(out_shape), t.device)
    return out if inv is None else out.permute(inv)

  def alltoall(self, x:Tensor, axis:int=0) -> Tensor:
    """Exchange equal blocks: block j of this rank's `x` goes to rank j, block i arrives from rank i.

    This is what an expert-parallel dispatch/combine needs. It is its own adjoint.
    """
    if self.size == 1: return x
    xp, inv = _axis0(x, axis)
    t = _collect_arg(xp, "alltoall", self.device)
    if t.shape[0] % self.size: raise ValueError(f"alltoall needs {t.shape[0]} along axis {axis} divisible by {self.size}")

    def backward(g, call):
      gt = _collect_arg(g, "alltoall backward", self.device)
      rbuf = _empty(tuple(t.shape), gt.dtype, gt.device)
      bcall = UOp.native("pg_alltoall").call(UOp.const(self.comm_id, dtypes.uint32), gt.uop, rbuf)
      return (None, _after(rbuf, bcall, tuple(t.shape), gt.device).uop, None)

    rbuf = _empty(tuple(t.shape), t.dtype, t.device)
    call = UOp.native("pg_alltoall").call(UOp.const(self.comm_id, dtypes.uint32), t.uop, rbuf, grad_fxn=backward)
    out = _after(rbuf, call, tuple(t.shape), t.device)
    return out if inv is None else out.permute(inv)


@dataclass(frozen=True)
class RankMesh:
  """A row-major grid of ranks over named parallel axes, outermost axis first.

  `RankMesh.create(("pp", 2), ("dp", 2), ("tp", 2))` puts pipeline stages outermost and tensor parallel
  innermost, matching the usual Megatron/StepTron ordering where a TP group is contiguous in rank space.
  """
  names: tuple[str, ...]
  sizes: tuple[int, ...]

  def __post_init__(self):
    if len(self.names) != len(self.sizes): raise ValueError("names and sizes must have the same length")
    if len(set(self.names)) != len(self.names): raise ValueError(f"duplicate axis names in {self.names}")
    if any(s <= 0 for s in self.sizes): raise ValueError(f"axis sizes must be positive, got {self.sizes}")

  @staticmethod
  def create(*axes: tuple[str, int]) -> "RankMesh": return RankMesh(tuple(n for n, _ in axes), tuple(s for _, s in axes))

  @property
  def world_size(self) -> int:
    out = 1
    for s in self.sizes: out *= s
    return out

  def _strides(self) -> tuple[int, ...]:
    strides, acc = [], 1
    for s in reversed(self.sizes):
      strides.append(acc); acc *= s
    return tuple(reversed(strides))

  def coords(self, rank: int) -> tuple[int, ...]:
    if not 0 <= rank < self.world_size: raise ValueError(f"rank {rank} outside mesh of size {self.world_size}")
    return tuple((rank // st) % s for st, s in zip(self._strides(), self.sizes))

  def rank_of(self, coords: Sequence[int]) -> int:
    if len(coords) != len(self.sizes): raise ValueError(f"expected {len(self.sizes)} coords, got {len(coords)}")
    return sum(c * st for c, st in zip(coords, self._strides()))

  def axis_size(self, name: str) -> int: return self.sizes[self.names.index(name)]
  def axis_index(self, name: str, rank: int) -> int: return self.coords(rank)[self.names.index(name)]

  def axis_ranks(self, name: str, rank: int) -> tuple[int, ...]:
    """The ranks that vary along `name` with every other coordinate of `rank` held fixed."""
    if name not in self.names: raise ValueError(f"no axis {name!r} in mesh {self.names}")
    i, coords = self.names.index(name), list(self.coords(rank))
    return tuple(self.rank_of(coords[:i] + [c] + coords[i+1:]) for c in range(self.sizes[i]))

  def build_groups(self, comm: MPIComm, devices: Sequence[str] | None = None) -> dict[str, ProcessGroup]:
    """One `ProcessGroup` per axis, each containing this rank. Every rank must call this, in the same order."""
    if comm.world_size != self.world_size:
      raise ValueError(f"mesh has {self.world_size} ranks but the communicator has {comm.world_size}")
    if devices is None: devices = [f"CPU:{i}" for i in range(comm.world_size)]
    if len(devices) != comm.world_size: raise ValueError(f"expected one device per world rank, got {len(devices)}")
    world = ProcessGroup.world(comm, devices)
    return {name: world.split(name, self.axis_ranks(name, comm.world_rank)) for name in self.names}
