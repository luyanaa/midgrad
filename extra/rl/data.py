"""RL trajectories and the packed layout PPO trains on.

Ported from SteptronOss `steptronoss/exp/rl.py` (`EnvTrajectory`, `PPOSample`, `PackedPPOSamples.from_samples`).
A trajectory is prompt ids followed by generated ids, with `is_gen_mask` marking the generated ones and the
sampler's per-token logprobs in generation order. Packing is per sample: labels are `shift_left(trajectory)`
(position t predicts token t+1 inside the sample, zero at the sample end) and the label mask is
`shift_left(is_gen_mask)`, so the True positions are exactly the generated tokens' predictions -- the same
positions `logprobs` aligns with. Unlike StepTron this pads with a dedicated zero segment up to a fixed
`seq_len`, matching the SFT packer's dense-mask convention.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class EnvTrajectory:
  """One rollout of a policy: the ids, which of them were generated, and their sampling logprobs."""
  trajectory: list[int]
  is_gen_mask: list[bool]
  logprobs: list[float]
  raw_reward: float = 0.0

  def __post_init__(self):
    if len(self.trajectory) != len(self.is_gen_mask):
      raise ValueError(f"{len(self.trajectory)} tokens but {len(self.is_gen_mask)} gen-mask entries")
    if len(self.logprobs) != sum(self.is_gen_mask):
      raise ValueError(f"{len(self.logprobs)} logprobs but {sum(self.is_gen_mask)} generated tokens")
    if self.is_gen_mask and self.is_gen_mask[0]: raise ValueError("the first token is a prompt token")

  @property
  def prompt_len(self) -> int: return len(self.trajectory) - sum(self.is_gen_mask)


@dataclass
class PackedPPO:
  """A fixed-width pack of trajectories plus the per-response pieces PPO consumes."""
  tokens: np.ndarray        # (S,) int32, every sample's ids followed by a zero pad segment
  labels: np.ndarray        # (S,) int32, shift_left per sample
  gen_mask: np.ndarray      # (S,) bool, True where the label is a generated token
  position_id: np.ndarray   # (S,) int32, position within the sample (RoPE)
  cu_seqlens: np.ndarray    # (k+1,) int32 segment boundaries, the pad being its own segment
  logprobs: np.ndarray      # (R,) float32 sampling logprobs, ordered like gen_mask's True positions
  rewards: np.ndarray       # (n,) float32 raw reward per sample
  gen_counts: np.ndarray    # (n,) int32 generated tokens per sample

  @property
  def seq_len(self) -> int: return len(self.tokens)
  @property
  def num_samples(self) -> int: return len(self.rewards)

  @property
  def gen_positions(self) -> np.ndarray:
    """Flat positions of the response predictions, in sample order."""
    return np.flatnonzero(self.gen_mask)


def pack_group(samples: list[EnvTrajectory], seq_len: int) -> PackedPPO:
  tokens: list[int] = []
  labels: list[int] = []
  gen_mask: list[bool] = []
  position_id: list[int] = []
  logprobs: list[float] = []
  rewards: list[float] = []
  gen_counts: list[int] = []
  bounds = [0]
  for s in samples:
    n = len(s.trajectory)
    shifted = s.is_gen_mask[1:] + [False]
    if sum(shifted) != len(s.logprobs):
      raise ValueError(f"shifted gen mask selects {sum(shifted)} tokens but the sample carries {len(s.logprobs)} logprobs")
    tokens.extend(s.trajectory)
    labels.extend(s.trajectory[1:])
    labels.append(0)
    gen_mask.extend(shifted)
    position_id.extend(range(n))
    logprobs.extend(s.logprobs)
    rewards.append(s.raw_reward)
    gen_counts.append(sum(shifted))
    bounds.append(bounds[-1] + n)
  if (pad := seq_len - len(tokens)) > 0:
    tokens.extend([0] * pad)
    labels.extend([0] * pad)
    gen_mask.extend([False] * pad)
    position_id.extend(range(pad))
    bounds.append(seq_len)
  return PackedPPO(tokens=np.asarray(tokens, dtype=np.int32), labels=np.asarray(labels, dtype=np.int32),
                   gen_mask=np.asarray(gen_mask, dtype=np.bool_), position_id=np.asarray(position_id, dtype=np.int32),
                   cu_seqlens=np.asarray(bounds, dtype=np.int32), logprobs=np.asarray(logprobs, dtype=np.float32),
                   rewards=np.asarray(rewards, dtype=np.float32), gen_counts=np.asarray(gen_counts, dtype=np.int32))


def group_trajectories(trajs: list[EnvTrajectory], seq_len: int, divisible_by: int = 1) -> tuple[list[list[EnvTrajectory]], int]:
  """Greedy first-fit grouping into `seq_len`-wide packs. Too-long samples are dropped.

  StepTron's `_group_samples`: keeping a sample whole inside one pack is what lets GAE run per sample without
  crossing segment boundaries. Trailing packs are dropped so the pack count is a multiple of `divisible_by`,
  which is what lets every DP rank receive the same number of packs.
  """
  kept, dropped = [], 0
  for t in trajs:
    if len(t.trajectory) > seq_len: dropped += 1
    else: kept.append(t)
  if not kept: raise ValueError(f"every trajectory is longer than seq_len {seq_len}")
  groups: list[list[EnvTrajectory]] = [[]]
  sizes = [0]
  for t in kept:
    if sizes[-1] + len(t.trajectory) > seq_len:
      groups.append([t])
      sizes.append(len(t.trajectory))
    else:
      groups[-1].append(t)
      sizes[-1] += len(t.trajectory)
  if (extra := len(groups) % divisible_by) != 0:
    dropped += sum(len(g) for g in groups[-extra:])
    groups = groups[:-extra]
  return groups, dropped


def pack_trajectories(trajs: list[EnvTrajectory], seq_len: int) -> tuple[list[PackedPPO], int]:
  """Single-process convenience: group and pad every pack to `seq_len`."""
  groups, dropped = group_trajectories(trajs, seq_len)
  return [pack_group(g, seq_len) for g in groups], dropped


def balanced_split(groups: list[list[EnvTrajectory]], buckets: int) -> list[list[list[EnvTrajectory]]]:
  """Split packs across `buckets` ranks, largest first, each going to the rank with the fewest tokens so far.

  StepTron's `balanced_list_split` (number_balance=False): the global pack list is identical on every rank
  and the greedy is deterministic, so every rank computes the same split and keeps its own bucket.
  """
  if buckets < 1: raise ValueError("buckets must be positive")
  if len(groups) < buckets: raise ValueError(f"{len(groups)} packs cannot fill {buckets} rank buckets")
  weights = [sum(len(t.trajectory) for t in g) for g in groups]
  out: list[list[list[EnvTrajectory]]] = [[] for _ in range(buckets)]
  load = [0] * buckets
  for i in np.argsort(weights)[::-1]:
    dst = load.index(min(load))
    out[dst].append(groups[i])
    load[dst] += weights[i]
  if any(not b for b in out): raise ValueError("balanced split left a rank without packs")
  return out
