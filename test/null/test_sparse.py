import unittest
import numpy as np
from tinygrad import Tensor
from tinygrad.runtime.support.sparse import (DeviceSparseGradient, SparseGradient, SparseSGD, TensorSparseCodec, TensorSparseSGD,
                                            compress_topk, compress_blocks, merge_sparse, merge_sparse_device)
from tinygrad.runtime.support.comm import TopologyGraph
from tinygrad.runtime.support.trainer import SparseTrainingRuntime

class TestSparseCodec(unittest.TestCase):
  def test_topk_roundtrip(self):
    grad = np.array([5, -3, 1, 4, -2, 0.5], dtype=np.float32)
    sparse, residual = compress_topk(grad, ratio=0.5)  # 3 of 6
    self.assertEqual(len(sparse), 3)
    self.assertEqual(set(sparse.indices.tolist()), {0, 1, 3})
    np.testing.assert_array_equal(sparse.values, grad[sparse.indices])
    np.testing.assert_array_equal(residual[sparse.indices], 0)
    self.assertAlmostEqual(float(np.abs(grad).sum()), float(np.abs(sparse.values).sum() + np.abs(residual).sum()))

  def test_topk_uses_residual(self):
    grad = np.array([1, 0, 0, 0], dtype=np.float32)
    sparse, residual = compress_topk(grad, ratio=0.75)
    self.assertEqual(sparse.indices.tolist(), [0])
    np.testing.assert_array_equal(residual, [0, 0, 0, 0])
    second, residual = compress_topk(np.zeros_like(grad), ratio=0.75, residual=residual)
    self.assertEqual(len(second), 1)  # compression keeps a minimum of one element

  def test_block_selection_is_cache_aligned(self):
    grad = np.zeros(64, dtype=np.float32)
    grad[17] = 10.0
    grad[33] = 9.0
    sparse, residual = compress_blocks(grad, ratio=0.5, block=16)  # two blocks
    self.assertEqual(len(sparse), 32)
    self.assertEqual(set((sparse.indices // 16).tolist()), {1, 2})
    self.assertIn(17, sparse.indices.tolist())
    self.assertIn(33, sparse.indices.tolist())
    self.assertTrue(np.all(residual[sparse.indices] == 0))

  def test_pack_unpack_idx16(self):
    sparse = SparseGradient(np.array([2, 7], dtype=np.uint32), np.array([1.5, -2.0], dtype=np.float32), 100)
    got = SparseGradient.unpack(sparse.pack())
    np.testing.assert_array_equal(got.indices, [2, 7])
    np.testing.assert_array_equal(got.values, [1.5, -2.0])
    self.assertEqual(got.numel, 100)

  def test_pack_unpack_idx32_fp16(self):
    sparse = SparseGradient(np.array([70000], dtype=np.uint32), np.array([1.5], dtype=np.float32), 200000)
    got = SparseGradient.unpack(sparse.pack(value_fp16=True))
    np.testing.assert_array_equal(got.indices, [70000])
    self.assertAlmostEqual(float(got.values[0]), 1.5)

  def test_merge_sum_and_average(self):
    a = SparseGradient(np.array([1, 3], dtype=np.uint32), np.array([1, 2], dtype=np.float32), 8)
    b = SparseGradient(np.array([3, 5], dtype=np.uint32), np.array([4, 5], dtype=np.float32), 8)
    merged = merge_sparse([a, b])
    np.testing.assert_array_equal(merged.indices, [1, 3, 5])
    np.testing.assert_array_equal(merged.values, [1, 6, 5])
    avg = merge_sparse([a, b], average=True)
    np.testing.assert_array_equal(avg.values, [0.5, 3, 2.5])

  def test_sparse_sgd_residual_and_update(self):
    sgd = SparseSGD(lr=1.0, ratio=0.5)
    param = np.zeros(4, dtype=np.float32)
    grad = np.array([1, -2, 3, -4], dtype=np.float32)
    sparse = sgd.compress("w", grad)
    self.assertEqual(sorted(sparse.indices.tolist()), [2, 3])
    sgd.apply("w", param, sparse)
    np.testing.assert_array_equal(param, [0, 0, -3, 4])
    # the residual keeps the unselected elements for the next update
    sparse = sgd.compress("w", np.zeros_like(grad))
    self.assertEqual(sorted(sparse.indices.tolist()), [0, 1])
    sgd.apply("w", param, sparse)
    np.testing.assert_array_equal(param, [-1, 2, -3, 4])

  def test_sparse_sgd_momentum(self):
    sgd = SparseSGD(lr=0.1, momentum=0.9, ratio=0.0)
    param = np.zeros(2, dtype=np.float32)
    one = np.ones(2, dtype=np.float32)
    sgd.step("w", param, one)
    np.testing.assert_allclose(param, [-0.1, -0.1])
    sgd.step("w", param, one)
    np.testing.assert_allclose(param, [-0.29, -0.29])

  def test_merge_max(self):
    a = SparseGradient(np.array([1], dtype=np.uint32), np.array([-2], dtype=np.float32), 4)
    b = SparseGradient(np.array([1], dtype=np.uint32), np.array([3], dtype=np.float32), 4)
    np.testing.assert_array_equal(merge_sparse([a, b], op="max").values, [3])

class TestTopologyPlanner(unittest.TestCase):
  def test_prefers_hierarchical_with_slow_remote_links(self):
    g = TopologyGraph(8, 2)
    for src in range(8):
      for dst in range(8):
        if src == dst: continue
        same = src//2 == dst//2
        g.add_link(src, dst, "p2p" if same else "net", 20.0 if same else 1.0, 2.0 if same else 100.0)
    plan = g.plan(1 << 20)
    self.assertTrue(plan.hierarchical)
    self.assertGreater(plan.est_us, 0)

  def test_one_shot_for_small_payloads(self):
    g = TopologyGraph(4, 2)
    for src in range(4):
      for dst in range(4):
        if src != dst: g.add_link(src, dst, "p2p" if src//2 == dst//2 else "net", 10.0 if src//2 == dst//2 else 1.0, 1.0 if src//2 == dst//2 else 100.0)
    self.assertEqual(g.plan(128).kind, "one-shot")

  def test_explicit_p2p_for_single_node(self):
    g = TopologyGraph(4, 4)
    for src in range(4):
      for dst in range(4):
        if src != dst: g.add_link(src, dst, "p2p", 10.0, 1.0)
    self.assertEqual(g.plan(1 << 20, one_shot_limit=0).kind, "p2p")

  def test_prefers_flat_when_local_links_are_the_bottleneck(self):
    g = TopologyGraph(8, 4)
    for src in range(8):
      for dst in range(8):
        if src == dst: continue
        same = src//4 == dst//4
        g.add_link(src, dst, "p2p" if same else "net", 1.0 if same else 100.0, 100.0 if same else 2.0)
    self.assertFalse(g.plan(1 << 20).hierarchical)

class TestSparseTrainingRuntime(unittest.TestCase):
  def test_versions_and_staleness(self):
    rt = SparseTrainingRuntime(lr=0.1, ratio=0.5, staleness=1)
    p = Tensor([1.0, 2.0, 3.0, 4.0])
    rt.register("w", p)
    self.assertEqual(rt.version("w"), 0)
    rt.begin_forward("w", 1, wait=False); rt.end_forward("w", 1)
    rt.step("w", Tensor([5.0, -3.0, 1.0, 4.0]))
    self.assertEqual(rt.version("w"), 1)
    rt.begin_forward("w", 2, wait=False)  # version 1 >= 2 - staleness
    with self.assertRaises(RuntimeError): rt.begin_forward("w", 3, wait=False)
    np.testing.assert_allclose(p.numpy(), [0.5, 2.0, 3.0, 3.6], rtol=1e-6)

class TestTensorSparseCodec(unittest.TestCase):
  def test_tensor_topk_and_residual(self):
    codec = TensorSparseCodec(ratio=0.5)
    grad = Tensor([5.0, -3.0, 1.0, 4.0])
    idx, vals, residual = codec.compress(grad)
    self.assertEqual(sorted(idx.tolist()), [0, 3])
    np.testing.assert_array_equal(vals.numpy(), [5.0, 4.0])
    np.testing.assert_array_equal(residual.numpy(), [0.0, -3.0, 1.0, 0.0])

  def test_tensor_sparse_sgd(self):
    sgd = TensorSparseSGD(lr=0.1, ratio=0.5)
    param = Tensor([1.0, 2.0, 3.0, 4.0])
    grad = Tensor([5.0, -3.0, 1.0, 4.0])
    sgd.step("w", param, grad)
    np.testing.assert_allclose(param.numpy(), [0.5, 2.0, 3.0, 3.6], rtol=1e-6)
    # residual drives the next update even if this step's grad is zero
    sgd.step("w", param, Tensor.zeros(4))
    np.testing.assert_allclose(param.numpy(), [0.5, 2.3, 2.9, 3.6], rtol=1e-6)

  def test_device_payload_roundtrip(self):
    dev = DeviceSparseGradient(Tensor([2, 7], dtype="uint32"), Tensor([1.5, -2.0]), 100)
    host = dev.to_host()
    np.testing.assert_array_equal(host.indices, [2, 7])
    np.testing.assert_array_equal(host.values, [1.5, -2.0])
    self.assertEqual(host.numel, 100)

  def test_merge_sparse_device_dense_and_segmented(self):
    a = DeviceSparseGradient(Tensor([0, 2, 5], dtype="int32"), Tensor([1.0, 2.0, 3.0]), 8)
    b = DeviceSparseGradient(Tensor([2, 5, 7], dtype="int32"), Tensor([4.0, 5.0, 6.0]), 8)
    merged = merge_sparse_device([a, b], average=True)
    dense = np.zeros(8, dtype=np.float32)
    dense[merged.indices.numpy()] = merged.values.numpy()
    np.testing.assert_allclose(dense, [0.5, 0, 3, 0, 0, 4, 0, 3])
    # Force the segmented path: numel is above the dense-merge bound, indices are not.
    a, b = (DeviceSparseGradient(Tensor([0, 2, 5], dtype="int32"), Tensor([1.0, 2.0, 3.0]), 20_000_000),
            DeviceSparseGradient(Tensor([2, 5, 7], dtype="int32"), Tensor([4.0, 5.0, 6.0]), 20_000_000))
    merged = merge_sparse_device([a, b])
    np.testing.assert_array_equal(merged.indices.numpy(), [0, 2, 5, 7])
    np.testing.assert_array_equal(merged.values.numpy(), [1, 6, 8, 6])

  def test_tensor_sparse_sgd_momentum(self):
    sgd = TensorSparseSGD(lr=0.1, momentum=0.9, ratio=0.0)
    param = Tensor([0.0, 0.0])
    one = Tensor([1.0, 1.0])
    sgd.step("w", param, one)
    np.testing.assert_allclose(param.numpy(), [-0.1, -0.1], rtol=1e-6)
    sgd.step("w", param, one)
    np.testing.assert_allclose(param.numpy(), [-0.29, -0.29], rtol=1e-6)

if __name__ == "__main__":
  unittest.main()
