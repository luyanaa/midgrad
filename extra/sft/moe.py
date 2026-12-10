"""Expert-parallel MoE feed-forward: capacity-based alltoall dispatch/combine.

Mirrors StepTron's `MoEBlock` + `TokenDispatcher`: a replicated router scores every token; each
rank owns one token shard, and that shard's top-k (expert, weight) pairs are alltoall'd to the ranks
owning those experts; each rank runs its local experts (gate/up merged like `w13`); a second alltoall
brings the results back, the origin rank applies the router weights and sums the k slots, and an
allgather restores the full token order.

Shapes are static: each destination gets a fixed `capacity`-row segment (GShard/Megatron capacity
semantics, pairs beyond it are dropped), so dispatch/combine are ordinary lazy `alltoall`s whose
adjoints carry the gradient, and the routing weights stay differentiable.

The token axis is the split one, so per-rank gradients are partial in two places: the input stream
feeds every rank's shard (`sync_grad` sums it) and the replicated router only ever sees the local
shard (`ep_grad_sum_ids`, the trainer sums it like the tp branch norms). Expert weights get complete
gradients for their own rows — the capacity segments are the only group-split layout.
"""
import math
from typing import TYPE_CHECKING

from tinygrad import Tensor, dtypes

if TYPE_CHECKING:
  from tinygrad.runtime.support.group import ProcessGroup


class ExpertParallelMoE:
  def __init__(self, dim:int, hidden_dim:int, n_experts:int, top_k:int, ep:"ProcessGroup|None"=None,
               capacity_factor:float=1.0, norm_expert_weight:bool=True, dtype=dtypes.float32):
    n = ep.size if ep is not None else 1
    if n_experts % n: raise ValueError(f"{n_experts} experts do not split over {n} ep ranks")
    self.ep, self.n_experts, self.n_local, self.top_k = ep, n_experts, n_experts // n, top_k
    self.expert_start = (ep.rank if ep is not None else 0) * self.n_local
    self.capacity_factor = capacity_factor
    self.norm_expert_weight = norm_expert_weight
    self.dtype = dtype
    # the router is replicated; the experts are this rank's contiguous slice (StepTron's GroupedExperts)
    self.gate = Tensor.normal(n_experts, dim, mean=0.0, std=0.02).cast(dtype)
    self.w1 = Tensor.normal(self.n_local, hidden_dim * 2, dim, mean=0.0, std=0.02).cast(dtype)
    self.w2 = Tensor.normal(self.n_local, dim, hidden_dim, mean=0.0, std=0.02).cast(dtype)
    # roles the trainer needs: expert weights own complete local gradients, so the global grad norm sums
    # their squares across the group like tp shards; the router only ever sees this rank's token shard,
    # so its gradient is a per-rank partial and sums over the group like the tp branch norms
    self.ep_sharded_ids = frozenset(id(t) for t in (self.w1, self.w2))
    self.ep_grad_sum_ids = frozenset(id(t) for t in (self.gate,))

  def __call__(self, x:Tensor) -> Tensor:
    seq_len, dim = x.shape
    n = self.ep.size if self.ep is not None else 1
    if seq_len % n: raise ValueError(f"{seq_len} tokens do not split over {n} ep ranks")
    shard, rank = seq_len // n, (self.ep.rank if self.ep is not None else 0)
    pairs = shard * self.top_k
    # the residual stream is replicated but each rank routes only its token shard, so the input gradient
    # is a per-rank partial: sync_grad sums the whole router+dispatch path across the group
    xb = x if self.ep is None else self.ep.sync_grad(x)
    logits = xb.float() @ self.gate.float().T
    probs = logits.softmax(-1)
    s0 = rank * shard
    top = logits[s0:s0 + shard].topk(self.top_k, dim=-1)[1]
    w = probs[s0:s0 + shard].gather(-1, top)
    if self.norm_expert_weight: w = w / w.sum(-1, keepdim=True)
    # each pair rides with its expert id relative to the owner rank
    flat = top.reshape(-1)
    tok = (xb.arange(shard) + s0).unsqueeze(1).expand(shard, self.top_k).reshape(-1)
    packed = xb[tok].cat((flat % self.n_local).cast(x.dtype).unsqueeze(-1), dim=1)
    capacity = math.ceil(pairs / n * self.capacity_factor)
    # dispatch permutation: segment d holds the pairs routed to rank d's experts, in token order;
    # pairs beyond `capacity` are dropped (capacity semantics)
    dest = flat // self.n_local
    segs = []
    for d in range(n):
      mine = dest == d
      pos = mine.cast(dtypes.float32).cumsum(0).cast(dtypes.int32) - 1
      keep = mine & (pos < capacity)
      seg = pos.clamp(0, capacity - 1).one_hot(capacity).cast(x.dtype) * keep.cast(x.dtype).unsqueeze(-1)
      segs.append(seg.T)
    perm = segs[0].unsqueeze(0) if n == 1 else segs[0].stack(*segs[1:], dim=0)
    perm = perm.reshape(n * capacity, pairs)
    send = perm @ packed
    recv = send if self.ep is None else self.ep.alltoall(send, axis=0)
    # local experts on whatever pairs arrived; padding rows are all-zero and bias-free SwiGLU maps 0 to 0
    xr = recv[:, :dim]
    er = recv[:, dim].cast(dtypes.int32).clamp(0, self.n_local - 1)
    y = (xr.unsqueeze(1) @ self.w1[er].transpose(1, 2)).squeeze(1)
    y = (y[:, :y.shape[-1] // 2].silu() * y[:, y.shape[-1] // 2:]).unsqueeze(1) @ self.w2[er].transpose(1, 2)
    eo = y.squeeze(1)
    out = perm.T @ (eo if self.ep is None else self.ep.alltoall(eo, axis=0))
    # origin side: weight each slot by its router probability; the gather restores full token order
    out = (out.reshape(shard, self.top_k, dim) * w.unsqueeze(-1)).sum(1).cast(self.dtype)
    # every rank holds the same logical loss, so the gather's backward is this rank's slice only
    return out if self.ep is None else self.ep.allgather_local(out, axis=0)
