import unittest
from tinygrad import Tensor, Device, dtypes

class TestMUSA(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    try: Device["MUSA"].synchronize()
    except Exception as e: raise unittest.SkipTest(f"MUSA unavailable: {e}")

  def test_add(self):
    a = Tensor.ones(4, device="MUSA").realize()
    self.assertEqual((a + 1).tolist(), [2.0, 2.0, 2.0, 2.0])

  def test_matmul(self):
    a = Tensor.ones(8, 8, device="MUSA").realize()
    self.assertEqual((a @ a).tolist()[0][0], 8.0)

  def test_to_cpu(self):
    a = Tensor.ones(4, device="MUSA").realize()
    self.assertEqual(a.to("CPU").tolist(), [1.0, 1.0, 1.0, 1.0])

  def test_half(self):
    a = Tensor.ones(4, dtype=dtypes.half, device="MUSA").realize()
    self.assertEqual((a + a).tolist(), [2.0, 2.0, 2.0, 2.0])
    self.assertEqual((a.reshape(2, 2) @ a.reshape(2, 2)).tolist()[0][0], 2.0)

  def test_bfloat16(self):
    a = Tensor.ones(4, dtype=dtypes.bfloat16, device="MUSA").realize()
    self.assertEqual((a + a).tolist(), [2.0, 2.0, 2.0, 2.0])
    self.assertEqual((a.reshape(2, 2) @ a.reshape(2, 2)).tolist()[0][0], 2.0)

  def test_fp8(self):
    for dt in (dtypes.fp8e4m3, dtypes.fp8e5m2):
      a = Tensor.ones(4, dtype=dt, device="MUSA").realize()
      self.assertEqual((a + a).float().tolist(), [2.0, 2.0, 2.0, 2.0])

  def test_device_count(self):
    self.assertGreaterEqual(Device["MUSA"].count(), 1)

if __name__ == "__main__":
  unittest.main()
