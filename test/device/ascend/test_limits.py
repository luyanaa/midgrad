"""Where the vector tier stops today, pinned so a fix shows up as a failing test.

These came out of running the `examples/` models (`extra/ascend/compat.py`): every one of them failed on a
backend limit rather than on its own code, and each is one line of tinygrad. When one of these tests starts
passing, the limit is gone -- delete the test and the note in ARCHS.md, do not "fix" the assertion.

The three findings:

* `relu` on 49152 elements needs 393216B of UB and this part has 253952B, while `a + b` on the same 49152
  elements is fine. Binary elementwise is chunked and unary is not, which is why an activation on a normal
  training batch is the thing that breaks a model here.
* `exp` fails at every size -- 4096 elements is a ccec error, not a UB error.
* a 3-D local shape (`permute(0,2,1)` of a (4,3,3)) hits "cannot limit dim dims=(4,3,3), max_sizes=(32,1,1)".
"""
import unittest
import numpy as np
from tinygrad import Device, Tensor

def _dev_ready() -> bool:
  try:
    dev = Device["ASCEND"]
    return not getattr(dev, "mock", False)
  except Exception:
    return False

DEV = _dev_ready()
WHY = "needs the ASCEND device"

@unittest.skipUnless(DEV, WHY)
class TestVectorLimits(unittest.TestCase):
  def test_unary_elementwise_fits_16k_but_not_49k(self):
    # 16384 fp32 is 64KB per buffer, which fits; 49152 needs two 192KB buffers and cannot be split
    Tensor.rand(16384, device="ASCEND").relu().numpy()
    with self.assertRaises(AssertionError) as cm:
      Tensor.rand(49152, device="ASCEND").relu().numpy()
    self.assertIn("bytes of UB", str(cm.exception))

  def test_binary_elementwise_at_the_same_size_is_chunked(self):
    # the asymmetry is the finding: 49152 works here and not in the test above
    a = Tensor.rand(49152, device="ASCEND")
    got = (a + a).numpy()
    self.assertEqual(got.shape, (49152,))
    self.assertTrue(np.allclose(got, 2 * a.numpy(), rtol=1e-6, atol=1e-6))

  def test_exp_is_not_available_here(self):
    # small enough that UB is not the question: this is the compiler, not the buffer budget
    with self.assertRaises(Exception) as cm:
      Tensor.rand(4096, device="ASCEND").exp().numpy()
    self.assertNotIn("bytes of UB", str(cm.exception))

  def test_a_three_dimensional_local_shape_is_not_emitted(self):
    with self.assertRaises(RuntimeError) as cm:
      Tensor.rand(4, 3, 3, device="ASCEND").permute(0, 2, 1).contiguous().numpy()
    self.assertIn("cannot limit dim", str(cm.exception))

  def test_a_reduce_over_the_whole_tensor_works(self):
    # so the tensor size by itself is not the limit -- it is which kernel the emitter can split
    v = Tensor.rand(49152, device="ASCEND").sum().numpy()
    self.assertEqual(np.shape(v), ())

if __name__ == "__main__":
  unittest.main()
