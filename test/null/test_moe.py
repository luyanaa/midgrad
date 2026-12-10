import unittest

import numpy as np

from tinygrad import Tensor, dtypes

from extra.sft.moe import ExpertParallelMoE


def dense_moe(x:Tensor, gate:Tensor, w1:Tensor, w2:Tensor, top_k:int, norm_expert_weight:bool=True) -> Tensor:
  """Replicated-expert MoE with a per-expert loop: the reference the EP dispatcher must reproduce."""
  out = Tensor.zeros(x.shape[0], x.shape[1], dtype=dtypes.float32, device=x.device)
  logits = x.float() @ gate.float().T
  probs = logits.softmax(-1)
  idx = logits.topk(top_k, dim=-1)[1]
  w = probs.gather(-1, idx)
  if norm_expert_weight: w = w / w.sum(-1, keepdim=True)
  for e in range(gate.shape[0]):
    coef = (idx == e).cast(dtypes.float32).mul(w).sum(-1, keepdim=True)
    h = x.float() @ w1[e].float().T
    y = (h[:, :h.shape[-1] // 2].silu() * h[:, h.shape[-1] // 2:]) @ w2[e].float().T
    out = out + coef * y
  return out


class TestExpertParallelMoE(unittest.TestCase):
  dim, hidden, n_experts, top_k, seq_len = 16, 32, 4, 2, 8

  def _weights(self):
    np.random.seed(0)
    return {
      "gate": (np.random.randn(self.n_experts, self.dim) * 0.3).astype(np.float32),
      "w1": (np.random.randn(self.n_experts, self.hidden * 2, self.dim) * 0.2).astype(np.float32),
      "w2": (np.random.randn(self.n_experts, self.dim, self.hidden) * 0.2).astype(np.float32),
      "x": np.random.randn(self.seq_len, self.dim).astype(np.float32),
      "proj": np.random.randn(self.seq_len, self.dim).astype(np.float32),
    }

  def _check(self, norm_expert_weight):
    wts = self._weights()
    x, gate, w1, w2 = (Tensor(wts[k]) for k in ("x", "gate", "w1", "w2"))
    ref = dense_moe(x, gate, w1, w2, self.top_k, norm_expert_weight)
    # a single "rank" still goes through the dispatcher; capacity_factor=n leaves room for every pair
    moe = ExpertParallelMoE(self.dim, self.hidden, self.n_experts, self.top_k, None,
                            capacity_factor=float(self.n_experts), norm_expert_weight=norm_expert_weight)
    moe.gate.assign(gate)
    moe.w1.assign(w1)
    moe.w2.assign(w2)
    got = moe(x)
    # gradients must be built before either side is realized
    proj = Tensor(wts["proj"])
    gl, rl = (got * proj).sum(), (ref * proj).sum()
    gg = gl.gradient(x, moe.gate, moe.w1, moe.w2)
    rg = rl.gradient(x, gate, w1, w2)
    np.testing.assert_allclose(got.numpy(), ref.numpy(), rtol=1e-5, atol=1e-6)
    for a, b, name in zip(gg, rg, ("x", "gate", "w1", "w2")):
      np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-5, atol=1e-6, err_msg=name)

  def test_matches_dense(self): self._check(norm_expert_weight=True)
  def test_matches_dense_no_norm(self): self._check(norm_expert_weight=False)

  def test_capacity_drops_stay_finite(self):
    wts = self._weights()
    # a tiny capacity drops most pairs: the output is wrong but shaped and finite (GShard semantics)
    moe = ExpertParallelMoE(self.dim, self.hidden, self.n_experts, self.top_k, None, capacity_factor=0.1)
    moe.gate.assign(Tensor(wts["gate"]))
    moe.w1.assign(Tensor(wts["w1"]))
    moe.w2.assign(Tensor(wts["w2"]))
    out = moe(Tensor(wts["x"]))
    self.assertEqual(out.shape, (self.seq_len, self.dim))
    self.assertTrue(np.isfinite(out.numpy()).all())
