from typing import TYPE_CHECKING

from tinygrad import Tensor

if TYPE_CHECKING:
  from tinygrad.runtime.support.group import ProcessGroup


def masked_cross_entropy(logits: Tensor, labels: Tensor, loss_mask: Tensor) -> Tensor:
  """Per-token cross entropy averaged over the positions where `loss_mask` is non-zero.

  Mirrors StepTron's `NTPTrainerConfig.apply_loss_mask`: masked positions are dropped before the mean
  rather than averaged in, so a batch that is mostly prompt contributes only its answer tokens.
  """
  nll = -logits.float().log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
  nll = loss_mask.ne(0).where(nll, 0)
  return nll.sum() / loss_mask.sum().maximum(1e-8)


def vocab_parallel_masked_cross_entropy(logits: Tensor, labels: Tensor, loss_mask: Tensor, tp:"ProcessGroup",
                                        vocab_start:int) -> Tensor:
  """`masked_cross_entropy` over a vocab-parallel logits shard: column j here is vocab id `vocab_start + j`.

  The log-softmax normalizer is decomposed into its max and sum-exp (both allreduced, so every rank holds the
  full value) and the target logit is contributed by the rank that owns the label, following Megatron's
  `_VocabParallelCrossEntropy`. Same reduction as the dense version: masked positions are dropped before the mean.
  """
  logits = logits.float()
  v_local = logits.shape[-1]
  lmax = tp.allreduce(logits.detach().max(-1), op="max")  # detached: its gradient cancels in the composition
  sum_exp = tp.allreduce((logits - lmax.unsqueeze(-1)).exp().sum(-1))
  idx = labels - vocab_start
  owned = (idx >= 0) & (idx < v_local)
  target = owned.where(logits.gather(-1, idx.clamp(0, v_local - 1).unsqueeze(-1)).squeeze(-1), 0)
  nll = lmax + sum_exp.log() - tp.allreduce(target)
  nll = loss_mask.ne(0).where(nll, 0)
  return nll.sum() / loss_mask.sum().maximum(1e-8)
