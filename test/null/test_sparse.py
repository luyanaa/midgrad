import unittest
import numpy as np
from tinygrad.runtime.support.sparse import SparseGradient, SparseSGD, compress_topk, compress_blocks, merge_sparse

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

if __name__ == "__main__":
  unittest.main()
