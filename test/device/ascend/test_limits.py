"""The three backend limits the `examples/` run turned up, pinned as tests.

They came out of running the models in `extra/ascend/compat.py`: every one of them failed on a backend limit
rather than on its own code, and each is one line of tinygrad. All three are fixed now, so these are the
regression tests for the fixes rather than a list of gaps:

* `relu` on 49152 elements used to need 393216B of UB on a part with 253952B. The per-lane walk is chunked
  now, so a unary map of any size fits.
* `exp` used to fail at every size: a plain `static inline` helper is not callable from an `[aicore]`
  kernel, and `[aicore] static inline` is.
* a 3-D local shape (`permute(0,2,1)` of a (4,3,3)) used to hit "cannot limit dim"; the lane limit is
  3-dimensional now.

See `extra/ascend/ARCHS.md` for the measurements behind each.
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
  def test_a_unary_map_chunks_past_the_ub_size(self):
    # 49152 fp32 is 192KB per buffer, 393216B in and out: more than the 253952B this part has
    rng = np.random.default_rng(0)
    for n in (16384, 49152, 131072):
      a = rng.random(n, dtype=np.float32) - 0.5
      got = Tensor(a, device="ASCEND").relu().numpy()
      self.assertTrue(np.allclose(got, np.maximum(a, 0), atol=0), f"{n} elements came back wrong")

  def test_a_kernel_that_addresses_one_buffer_at_two_bases_needs_the_whole_buffer(self):
    # `Tensor.rand(131072)` fills two halves of one buffer in the same block: the body stores at
    # `gb*32 + lid` and at `65536 + gb*32 + lid`, so its UB indices are absolute and a per-block slice
    # cannot hold them (measured: slot 0 has two g-strides, 32 and 65568). No chunk size fixes an
    # absolute index, so this needs the whole 524288B and this part has 253952B. Pinned so the real fix --
    # remapping UB indices per access -- shows up as a failing test.
    with self.assertRaises(AssertionError) as cm:
      Tensor.rand(131072, device="ASCEND").numpy()
    self.assertIn("bytes of UB", str(cm.exception))

  def test_binary_elementwise_at_the_same_size_is_chunked(self):
    a = Tensor.rand(49152, device="ASCEND")
    got = (a + a).numpy()
    self.assertEqual(got.shape, (49152,))
    self.assertTrue(np.allclose(got, 2 * a.numpy(), rtol=1e-6, atol=1e-6))

  def test_math_helpers_are_callable_from_a_kernel(self):
    # plain `static inline` is not: ccec wants the [aicore] attribute (see ARCHS.md)
    x = (Tensor.rand(4096, device="ASCEND").numpy() - 0.5) * 4
    self.assertTrue(np.allclose(Tensor(x, device="ASCEND").exp().numpy(), np.exp(x), rtol=1e-4, atol=1e-4))

  def test_a_three_dimensional_local_shape_works(self):
    a = Tensor.rand(4, 3, 3, device="ASCEND").numpy()
    got = Tensor(a, device="ASCEND").permute(0, 2, 1).contiguous().numpy()
    self.assertTrue(np.allclose(got, a.transpose(0, 2, 1), atol=0))

  def test_a_reduce_over_the_whole_tensor_works(self):
    # so the tensor size by itself is not the limit -- it is which kernel the emitter can split
    v = Tensor.rand(49152, device="ASCEND").sum().numpy()
    self.assertEqual(np.shape(v), ())

if __name__ == "__main__":
  unittest.main()
