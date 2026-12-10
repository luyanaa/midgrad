"""Packed dataloader.

Ported from SteptronOss `steptronoss/data/dataloader/packed_dataloader.py` plus the `pack` transform
from `playground/data/sft/oss260312/step_sft_data_config0311.py`.

One deviation from StepTron: a packed batch is padded to a fixed `seq_len` instead of to a multiple of
`seqlen_divisible_by`. StepTron feeds varlen attention, so its length can float; this port uses a dense
block-diagonal mask, so a static length keeps the mask shape (and therefore the TinyJit specialization)
constant across steps.
"""
from typing import Any, Callable, Literal

import numpy as np

from extra.sft.nextable import LazyUpdateNextable
from extra.sft.packing import PackingResult, pack
from extra.sft.samplers import LoopedSequentialSampler, LoopedShuffleSampler, WeightedRandomSampler


def pack_batch(pieces: list[dict], seq_len: int) -> dict[str, np.ndarray]:
  """Flatten packed samples into fixed-length token/label/mask arrays plus segment boundaries."""
  sizes = [len(p["tokens"]) - 1 for p in pieces]
  total = sum(sizes)
  if total > seq_len:
    raise ValueError(f"packed batch of {total} positions exceeds seq_len {seq_len}")
  if (pad := seq_len - total) > 0:
    pieces = [*pieces, {"tokens": np.zeros(pad + 1, dtype=np.int32), "loss_mask": np.zeros(pad + 1, dtype=np.float32)}]
    sizes.append(pad)

  tokens = np.concatenate([p["tokens"][:-1] for p in pieces]).astype(np.int32)
  labels = np.concatenate([p["tokens"][1:] for p in pieces]).astype(np.int32)
  loss_mask = np.concatenate([p["loss_mask"][1:] for p in pieces]).astype(np.float32)
  cu_seqlens = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32)
  position_id = (np.arange(seq_len, dtype=np.int32) - np.repeat(cu_seqlens[:-1], np.diff(cu_seqlens))).astype(np.int32)

  return {"tokens": tokens, "labels": labels, "loss_mask": loss_mask, "cu_seqlens": cu_seqlens, "position_id": position_id}


def block_causal_mask(cu_seqlens: np.ndarray, seq_len: int) -> np.ndarray:
  """Dense stand-in for varlen attention: causal within each packed segment, blocked across segments."""
  segment = np.zeros(seq_len, dtype=np.int32)
  for i, (start, end) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
    segment[start:end] = i
  return (segment[:, None] == segment[None, :]) & (np.arange(seq_len)[None, :] <= np.arange(seq_len)[:, None])


class MixedPackedDataloader(LazyUpdateNextable):
  def __init__(self, datasets: list, epochs: list[float], max_length: int, oversize_policy: Literal["drop", "extend"] = "extend",
               transform: Callable | None = None,
               dataset_sampling: (Literal["sequential", "random"] | list[Literal["sequential", "random"]]) = "random"):
    if len(datasets) == 0:
      raise ValueError("datasets cannot be empty.")
    if len(datasets) != len(epochs):
      raise ValueError("datasets and epochs must have the same length.")

    self.datasets = datasets
    self.ds_epochs = epochs
    self.transform = transform
    self.dataset_sampling = self._normalize_dataset_sampling(dataset_sampling, len(datasets))

    self.piece_order, self.packing_result = self._schedule_all(max_length=max_length, oversize_policy=oversize_policy)
    self._pack_ranges = self.packing_result.packed_sample_ranges
    if len(self._pack_ranges) == 0:
      raise ValueError("packed dataset is empty.")
    self.data_idx = 0
    self._pending_pack_idx: int | None = None

  @staticmethod
  def _normalize_dataset_sampling(dataset_sampling, num_datasets: int) -> list[str]:
    normalized = [dataset_sampling] * num_datasets if isinstance(dataset_sampling, str) else list(dataset_sampling)
    if len(normalized) != num_datasets:
      raise ValueError("dataset_sampling list must have the same length as datasets.")
    invalid = [s for s in normalized if s not in {"sequential", "random"}]
    if invalid:
      raise ValueError(f"dataset_sampling contains unsupported strategy: {invalid[0]!r}")
    return normalized

  @staticmethod
  def _build_in_domain_sampler(sampling_strategy: str, size: int, idx: int) -> LoopedShuffleSampler | LoopedSequentialSampler:
    if sampling_strategy == "random":
      return LoopedShuffleSampler(size=size, base_seed=1234 + idx)
    return LoopedSequentialSampler(size=size)

  def _schedule_all(self, max_length: int, oversize_policy: str = "drop") -> tuple[list[tuple[int, int]], PackingResult]:
    in_domain_samplers: list[LoopedShuffleSampler | LoopedSequentialSampler] = []
    sample_sizes, _weights = [], []

    for idx, (dataset, epoch, sampling_strategy) in enumerate(zip(self.datasets, self.ds_epochs, self.dataset_sampling, strict=True)):
      size = len(dataset)
      if size <= 0:
        raise ValueError("Dataset is empty.")
      if float(epoch) <= 0:
        raise ValueError("Epoch must be positive.")
      sample_sizes.append(dataset.get_sample_sizes())
      in_domain_samplers.append(self._build_in_domain_sampler(sampling_strategy, size=size, idx=idx))
      weight = float(epoch) * float(size)  # use weight = N_sample x Epoch
      if weight <= 0:
        raise ValueError("Sampling weight must be positive.")
      _weights.append(weight)

    inter_domain_sampler = WeightedRandomSampler(size=len(self.datasets), base_seed=1234, weights=_weights)

    scheduled_piece_order: list[tuple[int, int]] = []
    scheduled_piece_sizes: list[int] = []
    for _i in range(int(sum(_weights))):
      domain_idx = next(inter_domain_sampler)
      in_domain_idx = next(in_domain_samplers[domain_idx])
      scheduled_piece_order.append((domain_idx, in_domain_idx))
      scheduled_piece_sizes.append(sample_sizes[domain_idx][in_domain_idx])

    packing_result = pack(scheduled_piece_sizes, max_len=max_length, oversize_policy=oversize_policy)
    if packing_result.num_droped:
      print(f"{packing_result.num_droped} sample droped for oversize!")
    return scheduled_piece_order, packing_result

  def __len__(self):
    return len(self._pack_ranges)

  def get(self) -> Any:
    if self._pending_pack_idx is None:
      self._pending_pack_idx = self.data_idx % len(self._pack_ranges)
    start, count = self._pack_ranges[self._pending_pack_idx]
    packed_items = [self.datasets[domain_idx][in_domain_idx] for domain_idx, in_domain_idx in self.piece_order[start:start + count]]
    return self.transform(packed_items) if self.transform else packed_items

  def update(self) -> None:
    if self._pending_pack_idx is None:
      self._pending_pack_idx = self.data_idx % len(self._pack_ranges)
    self._pending_pack_idx = None
    self.data_idx += 1

  def state_dict(self) -> dict[str, Any]:
    return {"data_idx": self.data_idx}

  def load_state_dict(self, state_dict: dict[str, Any]) -> None:
    if "data_idx" in state_dict:
      self.data_idx = state_dict["data_idx"]
    self._pending_pack_idx = None
