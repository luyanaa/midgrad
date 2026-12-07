import unittest

from tinygrad.dtype import dtypes
from tinygrad.helpers import Target
from tinygrad.renderer import Renderer
from tinygrad.runtime.ops_dsp import DSPRenderer


class TestRendererCapabilities(unittest.TestCase):
  def test_defaults_keep_existing_behavior(self):
    ren = Renderer(Target("CPU"))
    self.assertFalse(ren.vector_alu)
    self.assertEqual(ren.vector_dtypes, ())
    self.assertEqual(ren.vector_bytes, 0)
    self.assertEqual(ren.overread, 0)
    self.assertIsNone(ren.late_matcher)

  def test_dsp_capabilities(self):
    self.assertTrue(DSPRenderer.vector_alu)
    self.assertEqual(DSPRenderer.vector_bytes, 128)
    self.assertEqual(DSPRenderer.vector_dtypes, dtypes.ints + (dtypes.bool,))
    self.assertEqual(DSPRenderer.overread, 512)


if __name__ == "__main__":
  unittest.main()
