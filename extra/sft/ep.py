"""Expert-parallel checkpoint layout for `PackedTransformer` MoE layers.

The expert axis is what ep splits: `moe.<i>.w1` and `moe.<i>.w2` keep one contiguous block of experts per rank
(StepTron's GroupedExperts layout), while the router `moe.<i>.gate` and every non-moe weight are replicated
byte-for-byte. `ep_shard_state_dict` / `ep_merge_state_dict` convert between one full state dict and one per
rank, the same contract as `tp.py`.
"""
import numpy as np


def _expert_weight(k:str) -> bool:
  return k.startswith("moe.") and (k.endswith(".w1") or k.endswith(".w2"))


def ep_shard_state_dict(sd:dict[str, np.ndarray], ep_size:int) -> list[dict[str, np.ndarray]]:
  """Split a full `PackedTransformer` state dict into one per-rank dict, in rank order."""
  if ep_size < 1: raise ValueError(f"ep_size must be positive, got {ep_size}")
  out: list[dict[str, np.ndarray]] = [{} for _ in range(ep_size)]
  for k, v in sd.items():
    if _expert_weight(k):
      if v.shape[0] % ep_size: raise ValueError(f"{k} shape {v.shape} does not split over {ep_size} ep ranks")
      for r, part in enumerate(np.split(v, ep_size, axis=0)): out[r][k] = np.ascontiguousarray(part)
    else:
      for r in range(ep_size): out[r][k] = v.copy()
  return out


def ep_merge_state_dict(shards:list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
  """Rebuild the full `PackedTransformer` state dict from per-rank dicts in rank order."""
  if not shards: raise ValueError("no shards to merge")
  out: dict[str, np.ndarray] = {}
  for k in shards[0]:
    if _expert_weight(k):
      out[k] = np.concatenate([s[k] for s in shards], axis=0)
    else:
      out[k] = shards[0][k].copy()
      if any(not np.array_equal(s[k], out[k]) for s in shards[1:]): raise ValueError(f"replicated parameter {k!r} differs between ranks")
  return out
