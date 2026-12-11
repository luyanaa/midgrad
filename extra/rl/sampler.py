"""In-process rollout sampler.

StepTron generates with vLLM behind a router service; this is the synchronous stand-in that keeps the port
self-contained. Each step refeeds the whole sequence, so sampling is exact and deterministic under
`Tensor.manual_seed` -- slower than a KV cache, but the interface (prompt ids in, `EnvTrajectory` out, with
the sampling logprobs the PPO ratio needs) matches what the trainer consumes.
"""
from __future__ import annotations

import numpy as np
from tinygrad import Tensor

from extra.rl.data import EnvTrajectory


class LocalSampler:
  def __init__(self, model, max_new_tokens: int, temperature: float = 1.0, stop_ids: tuple[int, ...] = (),
               max_context: int | None = None):
    if temperature <= 0: raise ValueError("temperature must be positive")
    self.model = model
    self.max_new_tokens = max_new_tokens
    self.temperature = temperature
    self.stop_ids = tuple(stop_ids)
    self.max_context = max_context

  def _forward(self, ids: list[int]) -> Tensor:
    n = len(ids)
    position = Tensor(np.arange(n, dtype=np.int32))
    mask = Tensor(np.arange(n)[None, :] <= np.arange(n)[:, None]).reshape(1, 1, n, n)
    return self.model(Tensor(np.asarray(ids, dtype=np.int32)).reshape(1, -1), position, mask)

  def sample(self, prompt: list[int]) -> EnvTrajectory:
    if not prompt: raise ValueError("an empty prompt has nothing to condition on")
    ids = list(prompt)
    is_gen_mask = [False] * len(ids)
    logprobs: list[float] = []
    for _ in range(self.max_new_tokens):
      if self.max_context is not None and len(ids) >= self.max_context: break
      logp = (self._forward(ids)[0, -1].float() / self.temperature).log_softmax(-1)
      token = int(logp.exp().multinomial()[0].item())
      logprobs.append(float(logp[token].item()))
      ids.append(token)
      is_gen_mask.append(True)
      if token in self.stop_ids: break
    return EnvTrajectory(trajectory=ids, is_gen_mask=is_gen_mask, logprobs=logprobs)
