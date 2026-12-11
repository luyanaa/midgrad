"""Training-shaped transformer over packed sequences.

Extracted from `examples/mlperf/models/flat_llama.py` (which is inference/pretrain-shaped: it hardcodes
`is_causal=True` and sequential RoPE) with two changes needed for SFT on packed data:
  - attention takes an explicit block-diagonal mask instead of `is_causal=True`
  - RoPE frequencies are gathered per token from `position_id` instead of sliced `0..T`
"""
import math
from typing import TYPE_CHECKING

from tinygrad import Tensor, dtypes, nn
from extra.llama_kernels.rmsnorm import rmsnorm
from extra.models.llama import apply_rotary_emb, precompute_freqs_cis
from extra.sft.moe import ExpertParallelMoE

if TYPE_CHECKING:
  from tinygrad.runtime.support.group import ProcessGroup


class PackedTransformer:
  def __init__(self, dim:int, hidden_dim:int, n_heads:int, n_layers:int, norm_eps:float, vocab_size:int, n_kv_heads:int|None=None,
               rope_theta:int=10000, max_context:int=1024, dtype=dtypes.bfloat16, tp:"ProcessGroup | None"=None,
               ep:"ProcessGroup | None"=None, n_experts:int=0, top_k:int=2, moe_capacity_factor:float=1.0,
               value_head:bool=False):
    self.vocab_size = vocab_size
    self.max_context = max_context
    self.n_layers = n_layers
    self.n_heads = n_heads
    self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_heads
    self.head_dim = dim // n_heads
    self.n_rep = self.n_heads // self.n_kv_heads
    self.norm_eps = norm_eps
    self.dtype = dtype
    self.tp = tp
    self.ep = ep
    if n_experts and tp is not None: raise ValueError("moe layers with tp are not supported yet")
    if ep is not None and not n_experts: raise ValueError("an ep group needs moe layers, pass n_experts")
    if value_head and tp is not None: raise ValueError("a value-head critic does not support tp yet")

    scaled_std = 0.02 / math.sqrt(2 * n_layers)

    self.wqkv = self.lin_per_layer(dim, self.n_heads * self.head_dim + self.n_kv_heads * self.head_dim * 2)
    self.wo = self.lin_per_layer(self.n_heads * self.head_dim, dim, std=scaled_std)
    self.moe: list[ExpertParallelMoE] | None = None
    if n_experts:
      # one expert-parallel ffn per layer: the router is replicated, the experts are this rank's slice
      self.moe = [ExpertParallelMoE(dim, hidden_dim, n_experts, top_k, ep=ep, capacity_factor=moe_capacity_factor, dtype=dtype)
                  for _ in range(n_layers)]
      # roles the trainer needs for the global grad norm: the expert weights own complete local gradients,
      # so their squares sum over the group; the router only ever sees this rank's token shard, so its
      # gradient is a per-rank partial and sums over the group like the tp branch norms
      self.ep_sharded_ids = frozenset().union(*(m.ep_sharded_ids for m in self.moe))
      self.ep_grad_sum_ids = frozenset().union(*(m.ep_grad_sum_ids for m in self.moe))
    else:
      self.w13 = self.lin_per_layer(dim, hidden_dim * 2)
      self.w2 = self.lin_per_layer(hidden_dim, dim, std=scaled_std)

    self.attention_norm = Tensor.ones(n_layers, dim).contiguous().cast(dtype)
    self.ffn_norm = Tensor.ones(n_layers, dim).contiguous().cast(dtype)

    self.norm = nn.RMSNorm(dim, norm_eps)
    self.tok_embeddings = nn.Embedding(vocab_size, dim)
    self.tok_embeddings.weight = Tensor.normal(vocab_size, dim, mean=0.0, std=0.02, dtype=dtype)
    # a critic swaps the vocab head for a scalar head with the tiny init StepTron uses (`tie_embedding=False`)
    self.value_head = None
    if value_head:
      self.value_head = Tensor.normal(1, 1, dim, mean=0.0, std=1e-5).cast(dtype)
    else:
      self.output = Tensor.normal(1, vocab_size, dim, mean=0.0, std=0.02, dtype=dtype)
    self.freqs_cis = precompute_freqs_cis(self.head_dim, max_context, rope_theta).clone().is_param_(False)
    self.tp_vocab_start = 0
    # the norms stay replicated: every rank runs them on the same values; the vocab axis splits with tp
    if tp is not None: self.shard_tp(tp)
  def lin_per_layer(self, in_features:int, out_features:int, std:float=0.02) -> Tensor:
    return Tensor.normal(self.n_layers, out_features, in_features, mean=0.0, std=std).cast(self.dtype)

  def shard_tp(self, tp:"ProcessGroup") -> None:
    """Keep this rank's slice of the tensor-parallel weights, lazy until the trainer realizes them.

    wqkv rows are kv-major, so a contiguous row chunk is a whole number of kv groups (each with all its query
    heads); `wo` takes the matching attention columns. `w13` pairs this rank's gate rows with its up rows
    (StepTron's FFNMergeGateUp) so the silu hadamard never crosses ranks, and `w2` splits its input dim."""
    t = tp.size
    if self.n_kv_heads % t: raise ValueError(f"{self.n_kv_heads} kv heads do not split over {t} tp ranks")
    if self.w13.shape[1] // 2 % t: raise ValueError(f"hidden dim {self.w13.shape[1] // 2} does not split over {t} tp ranks")
    if self.vocab_size % t: raise ValueError(f"vocab size {self.vocab_size} does not split over {t} tp ranks")
    r, hd = tp.rank, self.head_dim
    qkv_local = (self.n_kv_heads // t) * (self.n_rep + 2) * hd
    self.wqkv = self.wqkv.shrink((None, (r*qkv_local, (r+1)*qkv_local), None)).contiguous()
    wo_cols = self.wo.shape[2] // t
    self.wo = self.wo.shrink((None, None, (r*wo_cols, (r+1)*wo_cols))).contiguous()
    hidden = self.w13.shape[1] // 2
    h = hidden // t
    self.w13 = Tensor.cat(self.w13.shrink((None, (r*h, (r+1)*h), None)),
                          self.w13.shrink((None, (hidden + r*h, hidden + (r+1)*h), None)), dim=1).contiguous()
    w2_cols = self.w2.shape[2] // t
    self.w2 = self.w2.shrink((None, None, (r*w2_cols, (r+1)*w2_cols))).contiguous()
    # vocab parallel: the embedding and the lm head split their vocab axis; tokens map to exactly one rank
    v_local = self.vocab_size // t
    self.tp_vocab_start = r * v_local
    self.tok_embeddings.weight = self.tok_embeddings.weight.shrink(((r*v_local, (r+1)*v_local), None)).contiguous()
    self.output = self.output.shrink((None, (r*v_local, (r+1)*v_local), None)).contiguous()
    # roles the trainer needs: sharded weights own local partial gradients, and the norms used inside the
    # branches are replicated but every rank sees only its own partial, so their gradients sum over the group.
    # ids, not the tensors: extra tensor attributes would show up in the state dict a second time
    self.tp_sharded_ids = frozenset(id(t) for t in (self.wqkv, self.wo, self.w13, self.w2,
                                                    self.tok_embeddings.weight, self.output))
    # the final norm is also branch-internal to a sharded computation: with the vocab-parallel lm head its
    # gradient comes from each rank's logits slice and must be summed like the per-layer branch norms
    self.tp_grad_sum_ids = frozenset(id(t) for t in (self.attention_norm, self.ffn_norm, self.norm.weight))

  def attention(self, x:Tensor, freqs_cis:Tensor, attn_mask:Tensor, *, attention_norm:Tensor, wqkv:Tensor, wo:Tensor) -> Tensor:
    bsz, seqlen, _ = x.shape
    # local head count follows the local weight: with tp this rank owns a whole number of kv groups
    n_kv = wqkv.shape[-2] // ((self.n_rep + 2) * self.head_dim)
    x_normed, _ = rmsnorm(x, self.norm_eps)
    xqkv = (x_normed * attention_norm) @ wqkv.T
    xqkv = xqkv.reshape(bsz, seqlen, n_kv, self.n_rep + 2, self.head_dim)
    xq = xqkv[:, :, :, :self.n_rep].reshape(bsz, seqlen, n_kv * self.n_rep, self.head_dim)
    xk = xqkv[:, :, :, self.n_rep]
    xv = xqkv[:, :, :, self.n_rep + 1]
    xq, xk = apply_rotary_emb(xq, xk, freqs_cis)
    xq, xk, xv = (z.cast(self.dtype).transpose(1, 2) for z in (xq, xk, xv))
    attn = xq.scaled_dot_product_attention(xk, xv, attn_mask=attn_mask, enable_gqa=True).transpose(1, 2)
    out = attn.reshape(bsz, seqlen, -1) @ wo.T
    return out if self.tp is None else self.tp.allreduce(out)  # row parallel: sum the partial products

  def feed_forward(self, x:Tensor, *, ffn_norm:Tensor, w13:Tensor, w2:Tensor) -> Tensor:
    x_normed, _ = rmsnorm(x, self.norm_eps)
    x_w13 = (x_normed * ffn_norm) @ w13.T
    hidden = x_w13.shape[-1] // 2
    out = (x_w13[..., :hidden].silu() * x_w13[..., hidden:]) @ w2.T
    return out if self.tp is None else self.tp.allreduce(out)  # row parallel: sum the partial products

  def moe_forward(self, x:Tensor, *, ffn_norm:Tensor, moe:ExpertParallelMoE) -> Tensor:
    """The expert-parallel ffn branch: the norm is replicated, the dispatch and local experts live in `moe`."""
    x_normed, _ = rmsnorm(x, self.norm_eps)
    xin = x_normed * ffn_norm
    bsz, seqlen, dim = xin.shape
    return moe(xin.reshape(-1, dim)).reshape(bsz, seqlen, dim)

  def hidden(self, tokens:Tensor, position_id:Tensor, attn_mask:Tensor) -> Tensor:
    """The final normed hidden state both heads read."""
    if self.tp is None:
      h = self.tok_embeddings(tokens)
    else:
      # vocab-parallel lookup: exactly one rank owns each token's row, the group sum rebuilds the embedding
      w = self.tok_embeddings.weight
      idx = tokens - self.tp_vocab_start
      owned = (idx >= 0) & (idx < w.shape[0])
      h = self.tp.allreduce(w[idx.clamp(0, w.shape[0] - 1)] * owned.cast(w.dtype).unsqueeze(-1))
    freqs_cis = self.freqs_cis[0][position_id].unsqueeze(0)
    for i in range(self.n_layers):
      # the replicated stream feeds every rank's sharded branches, so its gradient is the group sum of the
      # per-rank partials; one sync per layer covers both branches
      hb = h if self.tp is None else self.tp.sync_grad(h)
      h = h + self.attention(hb, freqs_cis, attn_mask, attention_norm=self.attention_norm[i], wqkv=self.wqkv[i], wo=self.wo[i])
      if self.moe is None:
        h = h + self.feed_forward(hb, ffn_norm=self.ffn_norm[i], w13=self.w13[i], w2=self.w2[i])
      else:
        # the dispatch routes only this rank's token shard through its local experts; `moe` sums the input
        # gradient over the ep group itself, and everything outside it runs replicated on every rank
        h = h + self.moe_forward(hb, ffn_norm=self.ffn_norm[i], moe=self.moe[i])
    # with the vocab-parallel lm head each rank only sees its slice of the logits, so the last hidden state
    # needs the same group sum before the (replicated) final norm
    hb = h if self.tp is None else self.tp.sync_grad(h)
    return self.norm(hb)

  def __call__(self, tokens:Tensor, position_id:Tensor, attn_mask:Tensor) -> Tensor:
    """Vocab logits (1, S, V) from the language-model head."""
    if self.value_head is not None: raise ValueError("a value-head critic has no vocab logits, call `values`")
    return self.hidden(tokens, position_id, attn_mask) @ self.output[0].T

  def values(self, tokens:Tensor, position_id:Tensor, attn_mask:Tensor) -> Tensor:
    """Per-position scalar values (1, S) from the critic's value head."""
    if self.value_head is None: raise ValueError("this model has no value head, construct it with value_head=True")
    return (self.hidden(tokens, position_id, attn_mask) @ self.value_head[0].T)[..., 0]
