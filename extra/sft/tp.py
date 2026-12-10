"""Tensor-parallel checkpoint layout for `PackedTransformer`.

Mirrors StepTron's reshape ops on the packed weights:
  - `wqkv` splits by kv group (contiguous rows: kv-major, each group carries all its query heads),
  - `wo` and `w2` split their input dim (row parallel),
  - `w13` pairs each rank's gate rows with its up rows (FFNMergeGateUp), so the silu product never needs a
    cross-rank gather,
  - the embedding and the lm head split their vocab axis (vocab parallel; the loss combines the shard logits),
  - everything else (norms) is replicated byte-for-byte (Duplicate).

`tp_shard_state_dict` / `tp_merge_state_dict` convert between one full state dict and one state dict per rank,
so a single-device checkpoint can drive a tp run and a tp run can be saved back as a full checkpoint.
"""
import numpy as np


def _split(a:np.ndarray, n:int, axis:int, name:str) -> list[np.ndarray]:
  if a.shape[axis] % n: raise ValueError(f"{name} shape {a.shape} does not split over {n} ranks on axis {axis}")
  return [np.ascontiguousarray(p) for p in np.split(a, n, axis=axis)]


def tp_shard_state_dict(sd:dict[str, np.ndarray], tp_size:int) -> list[dict[str, np.ndarray]]:
  """Split a full `PackedTransformer` state dict into one per-rank dict, in rank order."""
  if tp_size < 1: raise ValueError(f"tp_size must be positive, got {tp_size}")
  out: list[dict[str, np.ndarray]] = [{} for _ in range(tp_size)]
  for k, v in sd.items():
    if k == "wqkv":
      for r, part in enumerate(_split(v, tp_size, 1, k)): out[r][k] = part
    elif k == "wo":
      for r, part in enumerate(_split(v, tp_size, 2, k)): out[r][k] = part
    elif k == "w13":
      hidden = v.shape[1] // 2
      gate, up = _split(v[:, :hidden], tp_size, 1, k), _split(v[:, hidden:], tp_size, 1, k)
      for r in range(tp_size): out[r][k] = np.ascontiguousarray(np.concatenate([gate[r], up[r]], axis=1))
    elif k == "w2":
      for r, part in enumerate(_split(v, tp_size, 2, k)): out[r][k] = part
    elif k == "tok_embeddings.weight":
      for r, part in enumerate(_split(v, tp_size, 0, k)): out[r][k] = part
    elif k == "output":
      for r, part in enumerate(_split(v, tp_size, 1, k)): out[r][k] = part
    else:
      for r in range(tp_size): out[r][k] = v.copy()
  return out


def tp_merge_state_dict(shards:list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
  """Rebuild the full `PackedTransformer` state dict from per-rank dicts in rank order."""
  if not shards: raise ValueError("no shards to merge")
  out: dict[str, np.ndarray] = {}
  for k in shards[0]:
    if k == "wqkv":
      out[k] = np.concatenate([s[k] for s in shards], axis=1)
    elif k == "wo":
      out[k] = np.concatenate([s[k] for s in shards], axis=2)
    elif k == "w13":
      halves = [(s[k][:, :s[k].shape[1]//2], s[k][:, s[k].shape[1]//2:]) for s in shards]
      out[k] = np.concatenate([np.concatenate([g for g, _ in halves], axis=1),
                               np.concatenate([u for _, u in halves], axis=1)], axis=1)
    elif k == "w2":
      out[k] = np.concatenate([s[k] for s in shards], axis=2)
    elif k == "tok_embeddings.weight":
      out[k] = np.concatenate([s[k] for s in shards], axis=0)
    elif k == "output":
      out[k] = np.concatenate([s[k] for s in shards], axis=1)
    else:
      out[k] = shards[0][k].copy()
      if any(not np.array_equal(s[k], out[k]) for s in shards[1:]): raise ValueError(f"replicated parameter {k!r} differs between ranks")
  return out
