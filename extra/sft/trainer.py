"""SFT trainer: single-device, or data-parallel over a `ProcessGroup`.

The step mechanics (fp32 grad buffers, accumulate -> clip -> AdamW -> zero) are lifted from
`examples/mlperf/model_train.py`'s `train_llama3`, with the loss replaced by a mask-aware one and the
input replaced by a packed batch carrying its own attention mask and position ids.
"""
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_parameters, get_state_dict, load_state_dict, safe_load, safe_save

from examples.mlperf.lr_schedulers import CosineAnnealingLRWithWarmup
from examples.mlperf.optim import GradAccClipAdamW, clip_grads
from extra.sft.dataloader import block_causal_mask
from extra.sft.loss import masked_cross_entropy, vocab_parallel_masked_cross_entropy

if TYPE_CHECKING:
  from tinygrad.runtime.support.group import ProcessGroup


@dataclass
class SFTConfig:
  seq_len: int
  grad_acc: int = 1
  lr: float = 1e-5
  min_lr: float = 1e-6
  warmup_steps: int = 1
  decay_steps: int = 1000
  clip_norm: float = 1.0
  weight_decay: float = 0.0


class SFTTrainer:
  def __init__(self, model, dataloader, cfg: SFTConfig, group: "ProcessGroup | None" = None):
    self.model, self.dataloader, self.cfg = model, dataloader, cfg
    # a group of one is just local training; keep None so the step has one code path
    self.group = group if group is not None and group.size > 1 else None
    # model parallelism lives inside the model; the trainer only needs the group to norm the per-rank pieces
    self.tp = getattr(model, "tp", None)
    if self.tp is not None and self.tp.size == 1: self.tp = None
    self.tp_sharded_ids = getattr(model, "tp_sharded_ids", frozenset())
    self.tp_grad_sum_ids = getattr(model, "tp_grad_sum_ids", frozenset())
    # expert parallelism: sharded expert weights and the replicated router with per-rank partial gradients
    self.ep = getattr(model, "ep", None)
    if self.ep is not None and self.ep.size == 1: self.ep = None
    self.ep_sharded_ids = getattr(model, "ep_sharded_ids", frozenset())
    self.ep_grad_sum_ids = getattr(model, "ep_grad_sum_ids", frozenset())
    if self.tp is not None and self.ep is not None:
      raise NotImplementedError("tp and ep together need one gradient norm over both axes")
    # fused=False: fstep feeds per-parameter grads, and the fused path builds a single flat state tensor instead
    self.optim = GradAccClipAdamW(get_parameters(model), lr=cfg.lr, grad_acc=cfg.grad_acc, clip_norm=cfg.clip_norm,
                                  weight_decay=cfg.weight_decay, fused=False)
    self.scheduler = CosineAnnealingLRWithWarmup(self.optim, cfg.lr, cfg.min_lr, cfg.warmup_steps, cfg.decay_steps)
    # optim.params drops non-parameter tensors such as the RoPE table, so grads must be built from it
    self.params = self.optim.params
    if self.group is not None:
      off = sorted({p.device for p in self.params if p.device != self.group.device})
      if off: raise ValueError(f"data parallel runs on {self.group.device}, but the model has params on {off}")
    self.grads = [p.zeros_like().contiguous() for p in self.params]
    self.loss_acc = Tensor.zeros(1, dtype=dtypes.float32)
    self.step_idx = 0
    Tensor.realize(*self.params, *self.grads, self.loss_acc)

  @property
  def world_size(self) -> int: return self.group.size if self.group is not None else 1

  def batch_tensors(self, batch: dict[str, np.ndarray]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    tokens = Tensor(batch["tokens"]).reshape(1, -1)
    labels = Tensor(batch["labels"]).reshape(1, -1)
    loss_mask = Tensor(batch["loss_mask"]).reshape(1, -1)
    position_id = Tensor(batch["position_id"])
    attn_mask = Tensor(block_causal_mask(batch["cu_seqlens"], self.cfg.seq_len)).reshape(1, 1, self.cfg.seq_len, self.cfg.seq_len)
    return tokens, labels, loss_mask, position_id, attn_mask

  def microbatch(self, batch: dict[str, np.ndarray]) -> None:
    tokens, labels, loss_mask, position_id, attn_mask = self.batch_tensors(batch)
    logits = self.model(tokens, position_id, attn_mask)
    if self.tp is not None:
      # the lm head is vocab parallel: each rank holds the logits of its vocab slice
      loss = vocab_parallel_masked_cross_entropy(logits, labels, loss_mask, self.tp, self.model.tp_vocab_start)
    else:
      loss = masked_cross_entropy(logits, labels, loss_mask)
    for g, new_g in zip(self.grads, loss.gradient(*self.params)):
      g.assign(g + new_g.cast(g.dtype))
    self.loss_acc.assign(self.loss_acc + loss.detach())
    loss.realize(*self.grads)

  def optim_step(self) -> tuple[float, float, float]:
    # data parallel: each rank holds the gradient of its own batches, so the group sum over this rank's
    # accumulated gradients is the global-batch sum. clip_grads normalizes by the global accumulation
    # count, which turns that into the mean gradient over the global batch. The loss has the same split.
    grads = [self.group.allreduce(g) for g in self.grads] if self.group is not None else self.grads
    # tp shards every weight and ep shards only the experts: both need the same treatment, a group sum over
    # the per-rank gradient pieces and one global norm built from the shard squares
    mp = self.tp if self.tp is not None else self.ep
    if mp is not None:
      sharded_ids = self.tp_sharded_ids if self.tp is not None else self.ep_sharded_ids
      sum_ids = self.tp_grad_sum_ids if self.tp is not None else self.ep_grad_sum_ids
      # replicated params whose gradient is a per-rank partial (tp branch norms, the ep router) get one
      # contribution per rank; the group sum makes every rank's copy the full gradient so the replicas stay
      # in sync. Use the returned tensors, never assign the collective result back into its own source: that
      # store cycles in the scheduler
      grads = [mp.allreduce(g) if id(p) in sum_ids else g for p, g in zip(self.params, grads)]
      for g in grads: g.assign(g / (self.cfg.grad_acc * self.world_size))
      # each rank holds a shard of the weights, so the norm comes from the squared shard norms summed over
      # the group; full replicated gradients would be counted once per rank, so they are scaled first
      squares = Tensor.stack(*[g.float().square().sum() if id(p) in sharded_ids else
                               g.float().square().sum() / mp.size for p, g in zip(self.params, grads)]).sum().contiguous()
      grad_norm = mp.allreduce(squares).sqrt()
      # run the collective now: inside fstep's sink the norm's capture store cycles with the update stores
      Tensor.realize(grad_norm)
      # every rank then scales its own shards by the same global factor
      for g in grads: g.assign((g * (self.cfg.clip_norm / (grad_norm + 1e-6)).clamp(max_=1.0)).cast(g.dtype))
    else:
      grad_norm = clip_grads(grads, self.cfg.grad_acc * self.world_size, self.cfg.clip_norm)
    self.optim.fstep(grads, grad_norm)
    self.scheduler.step()
    for g in self.grads: g.assign(0)
    grad_norm_cpu, loss = grad_norm.float().to("CPU"), self.loss_acc
    if self.group is not None: loss = self.group.allreduce(loss)
    lr_cpu = self.optim.lr.float().to("CPU")
    # read the loss before zeroing the accumulator: on CPU the to("CPU") is a no-op view of the same tensor, so a
    # store first would clobber what item() sees. Realizing now also orders the zero store after the collective.
    Tensor.realize(lr_cpu, grad_norm_cpu, loss)
    lr_val, grad_norm_val = lr_cpu.item(), grad_norm_cpu.item()
    loss_val = loss.item() / (self.cfg.grad_acc * self.world_size)
    loss.assign(0)
    Tensor.realize(loss, *self.grads)
    return lr_val, grad_norm_val, loss_val

  def step(self) -> dict[str, float]:
    """One optimizer step over `cfg.grad_acc` packed batches. Returns the metrics for logging."""
    st = time.perf_counter()
    for _ in range(self.cfg.grad_acc):
      self.microbatch(next(self.dataloader))
    lr, grad_norm, loss = self.optim_step()
    self.step_idx += 1
    return {"step": self.step_idx, "loss": loss, "lr": lr, "grad_norm": grad_norm, "step_time": time.perf_counter() - st}

  def save(self, path: str) -> None:
    safe_save(get_state_dict(self.model), path)
    safe_save(get_state_dict(self.scheduler), path.replace(".safe", "_optim.safe"))

  def load(self, path: str) -> None:
    load_state_dict(self.model, safe_load(path), realize=False)
    load_state_dict(self.scheduler, safe_load(path.replace(".safe", "_optim.safe")), realize=False)
