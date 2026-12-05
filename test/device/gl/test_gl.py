import unittest
import numpy as np
from tinygrad import Device, Tensor, dtypes

class TestGL(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.dev = Device["GL"]
    cls.tier = cls.dev.tier
    cls.dtypes = cls.dev.renderer.supported_dtypes()

  def test_context(self):
    self.assertIn(self.tier, {"compute", "image", "texel", "float"})
    self.assertTrue(self.dev.arch.startswith("gl,"))

  def test_float32_elementwise(self):
    x = np.arange(32, dtype=np.float32)
    got = (Tensor(x, device="GL") + 2).numpy()
    np.testing.assert_allclose(got, x + 2)

  def test_int32_elementwise(self):
    if dtypes.int32 not in self.dtypes: self.skipTest("int32 memory is unavailable in this GL tier")
    x = np.arange(32, dtype=np.int32)
    got = (Tensor(x, device="GL") + 2).numpy()
    np.testing.assert_array_equal(got, x + 2)

  def test_gemm(self):
    a = np.arange(64, dtype=np.float32).reshape(8, 8) / 8
    got = (Tensor(a, device="GL") @ Tensor(a, device="GL")).numpy()
    np.testing.assert_allclose(got, a @ a, rtol=1e-4, atol=1e-4)

  def test_views_and_copies(self):
    x = Tensor(np.arange(32, dtype=np.float32), device="GL").contiguous().realize()
    y = (x[8:24] + 1).contiguous().realize()
    np.testing.assert_allclose(y.numpy(), np.arange(8, 24, dtype=np.float32) + 1)

  def test_batched_dispatch(self):
    x = Tensor.ones(64, device="GL").contiguous().realize()
    for _ in range(8): x = (x + 1).realize()
    np.testing.assert_allclose(x.numpy(), np.full(64, 9, dtype=np.float32))

if __name__ == "__main__":
  unittest.main()
