import unittest
from tinygrad import Tensor, Device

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

if __name__ == "__main__":
  unittest.main()
