"""PPO / RLVR math, ported from SteptronOss.

GAE and advantage normalization are numpy (`steptronoss/utils/rl_utils.py:compute_gae`,
`ppo_trainer.py:normalize_advantages`); the losses are tinygrad and follow
`playground/rlvr/qwen3_1p5b_rlvr_math.py` exactly: advantage clamp to [-5, 4.5] inside the loss,
`ratio = exp(new - old)`, `-min(ratio*A, clamp(ratio, 1+-0.2)*A)` plus the k1 log-ratio KL against the
reference, and critic MSE against GAE returns on the generated-token positions.
"""
from __future__ import annotations

import numpy as np
from tinygrad import Tensor

from extra.rl.data import PackedPPO


def compute_gae(values: np.ndarray, rewards: np.ndarray, lambd: float, gamma: float) -> tuple[np.ndarray, np.ndarray]:
  """Generalized advantage estimation over one response. `values` are per generated token."""
  lastgae = 0.0
  adv_rev = []
  T = len(values)
  for t in reversed(range(T)):
    nextvalue = values[t + 1] if t < T - 1 else 0.0
    delta = rewards[t] + gamma * nextvalue - values[t]
    lastgae = delta + gamma * lambd * lastgae
    adv_rev.append(lastgae)
  advantages = np.asarray(adv_rev[::-1], dtype=np.float32)
  return advantages, advantages + values.astype(np.float32)


def response_gae(packed: PackedPPO, values: np.ndarray, lambd: float, gamma: float) -> tuple[np.ndarray, np.ndarray]:
  """GAE per sample: the reward lands on the last generated token, values sit on the response predictions."""
  vals = np.asarray(values, dtype=np.float32)[packed.gen_positions]
  adv = np.zeros_like(vals)
  ret = np.zeros_like(vals)
  pos = 0
  for count, reward in zip(packed.gen_counts, packed.rewards):
    if count == 0: continue
    rewards = np.zeros(count, dtype=np.float32)
    rewards[-1] = reward
    a, r = compute_gae(vals[pos:pos + count], rewards, lambd, gamma)
    adv[pos:pos + count], ret[pos:pos + count] = a, r
    pos += count
  return adv, ret


def normalize_advantages(advs: list[np.ndarray], std_floor: float = 0.01,
                         group=None) -> tuple[list[np.ndarray], float, float]:
  """Z-score over every response position of the iteration, with the shared std floored (StepTron: clip 0.01).

  With a data-parallel `group` the statistics are the iteration's global ones: each rank allreduces its
  `[count, sum, sum of squares]` triple (StepTron's `get_normalizer`), so every rank standardizes with the
  same mean and std and the advantages stay comparable across the ranks' packed samples.
  """
  cat = np.concatenate(advs)
  if cat.size == 0: raise ValueError("no generated tokens to normalize advantages over")
  n, total, sumsq = float(cat.size), float(cat.sum()), float(np.square(cat).sum())
  if group is not None and group.size > 1:
    stats = group.allreduce(Tensor([n, total, sumsq])).to("CPU")
    Tensor.realize(stats)
    n, total, sumsq = (float(v) for v in stats.tolist())
  if not (n > 0 and np.isfinite(total) and np.isfinite(sumsq)):
    raise ValueError(f"non-finite advantages (n={n}, sum={total}, sumsq={sumsq})")
  mean = total / n
  # population std (ddof=0), from moments so one allreduced triple carries the whole statistic
  std = max(float(np.sqrt(max(sumsq / n - mean * mean, 0.0))), std_floor)
  return [(a - mean) / std for a in advs], mean, std


def token_logprobs(logits: Tensor, labels: Tensor, temperature: float = 1.0) -> Tensor:
  """Log-probability of each label under the logits: (1, S, V) logits and (S,) labels -> (S,).

  Sign matters for the PPO ratio: StepTron writes `-CE(logits/T, labels)`, which is this quantity, not the NLL.
  """
  if temperature <= 0: raise ValueError("temperature must be positive")
  return (logits.float() / temperature).log_softmax(-1).gather(-1, labels.reshape(1, -1).unsqueeze(-1)).squeeze(-1).reshape(-1)


def ppo_actor_loss(new_logprobs: Tensor, old_logprobs: Tensor, advantages: Tensor, ref_logprobs: Tensor, mask: Tensor,
                   ppo_clip: float = 0.2, advantage_clip: tuple[float, float] = (-5.0, 4.5),
                   ref_kl_loss_coeff: float = 0.05, sample_kl_coeff: float = 0.0) -> tuple[Tensor, Tensor, Tensor]:
  """The clipped surrogate plus k1 reference KL, as a masked mean over the response positions.

  `new_logprobs` is the only value carrying a gradient; `old_logprobs`, `advantages` and `ref_logprobs` are
  per-position constants with zero in the prompt and pad slots, where `mask` (a float 0/1 tensor) drops them.
  Returns (loss, kl with the reference, clip fraction).
  """
  m = mask.float()
  denom = m.sum().maximum(1e-8)
  adv = advantages.clamp(*advantage_clip)
  ratio = (new_logprobs - old_logprobs).exp()
  surrogate1 = ratio * adv
  surrogate2 = ratio.clamp(1 - ppo_clip, 1 + ppo_clip) * adv
  pg_loss = -(surrogate1.minimum(surrogate2) * m).sum() / denom
  kl = ((new_logprobs - ref_logprobs) * m).sum() / denom
  loss = pg_loss + ref_kl_loss_coeff * kl
  if sample_kl_coeff > 0:
    loss = loss + sample_kl_coeff * (((new_logprobs - old_logprobs) * m).sum() / denom)
  clipfrac = (((ratio - 1).abs() > ppo_clip).cast(m.dtype) * m).sum() / denom
  return loss, kl, clipfrac


def critic_mse(values: Tensor, returns: Tensor, mask: Tensor) -> Tensor:
  """MSE between the critic's values and the GAE returns, masked to the response positions."""
  m = mask.float()
  return (((values - returns).square() * m).sum() / m.sum().maximum(1e-8))
