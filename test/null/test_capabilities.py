import unittest
from dataclasses import replace
from tinygrad.runtime.support.capabilities import build_capabilities, detect_gl, GL_FEATURES, VK_FEATURES, select_tier, GL_TIERS, VK_TIERS

class TestCapabilities(unittest.TestCase):
  def test_gl_versions(self):
    c = detect_gl((4, 3), set(), "Mesa", "Mesa Intel(R) UHD", {})
    self.assertEqual(c.tier, "compute")
    self.assertTrue(c.has("compute", "ssbo", "image_load_store", "fp64"))
    c = detect_gl((4, 2), set(), "Mesa", "Mesa Intel(R) HD Graphics 4000", {})
    self.assertEqual(c.tier, "image")
    self.assertTrue(c.has("image_load_store"))
    self.assertFalse(c.has("compute"))
    self.assertIn("mesa_crocus_gl42", c.quirks)
    c = detect_gl((3, 3), set(), "Mesa", "llvmpipe", {})
    self.assertEqual(c.tier, "texel")
    self.assertIn("llvmpipe_no_subgroup", c.quirks)

  def test_gl_legacy_extensions(self):
    exts = {"GL_ARB_texture_float", "GL_EXT_framebuffer_object", "GL_ARB_color_buffer_float"}
    c = detect_gl((2, 1), exts, "Mesa", "Mesa", {})
    self.assertEqual(c.tier, "float")
    self.assertTrue(c.has("texture_float", "fbo", "color_buffer_float"))
    self.assertEqual(detect_gl((2, 1), set(), "Mesa", "Mesa", {}).tier, "")

  def test_gl_extension_aliases(self):
    # int64 is extension-only on every desktop GL version
    self.assertNotIn("int64", detect_gl((4, 5), set(), "Mesa", "Mesa", {}).features)
    self.assertIn("int64", detect_gl((4, 2), {"GL_ARB_gpu_shader_int64"}, "Mesa", "Mesa", {}).features)
    # ARB and KHR subgroup aliases are the same feature
    a = detect_gl((4, 5), {"GL_KHR_shader_subgroup"}, "Mesa", "Mesa", {})
    b = detect_gl((4, 5), {"GL_ARB_shader_ballot"}, "Mesa", "Mesa", {})
    self.assertTrue(a.has("subgroup") and b.has("subgroup"))

  def test_vulkan_core_bits(self):
    c = build_capabilities("vulkan", (1, 2), frozenset(), frozenset({"shaderInt64", "storageBuffer16BitAccess"}),
                           "intel", "Mesa", "Intel(R) HD Graphics 4000")
    self.assertTrue(c.has("shader_i64", "storage_buffer_16bit", "compute"))
    self.assertFalse(c.has("storage_buffer_8bit", "shader_f64"))
    self.assertEqual(c.tier, "compute")
    self.assertIn("mesa_hasvk_incomplete", c.quirks)

  def test_vulkan_requires_bits(self):
    # a promoted core version without the feature bit is not enough
    c = build_capabilities("vulkan", (1, 2), frozenset(), frozenset(), "amd", "radv", "")
    self.assertFalse(c.has("storage_buffer_16bit", "shader_f16", "descriptor_indexing"))
    self.assertTrue(c.has("compute", "subgroup"))

  def test_key_stable_across_aliases(self):
    a = build_capabilities("gl", (4, 3), frozenset({"GL_ARB_compute_shader", "GL_ARB_shader_storage_buffer_object"}),
                           vendor="Mesa", driver="Mesa")
    b = build_capabilities("gl", (4, 3), frozenset(), vendor="Mesa", driver="Mesa")
    self.assertEqual(a.key(), b.key())
    self.assertEqual(a.features, b.features)
    self.assertEqual(a.key(), a.key())

  def test_vulkan_coopmat_tier(self):
    c = build_capabilities("vulkan", (1, 2), frozenset({"VK_KHR_cooperative_matrix"}),
                           frozenset({"cooperativeMatrix"}), "intel", "Mesa", "test")
    self.assertEqual(c.tier, "compute")
    c = replace(c, features=c.features | {"coopmat_shape"})
    self.assertEqual(select_tier(VK_TIERS, c), "coopmat")

  def test_forced_tier(self):
    c = detect_gl((4, 3), set(), "Mesa", "Mesa", {})
    self.assertEqual(select_tier(GL_TIERS, c, "image"), "image")
    self.assertEqual(select_tier(GL_TIERS, c, "texel"), "texel")
    c42 = detect_gl((4, 2), set(), "Mesa", "Mesa", {})
    with self.assertRaises(ValueError):
      select_tier(GL_TIERS, c42, "compute")
    with self.assertRaises(ValueError):
      select_tier(GL_TIERS, c, "nope")

  def test_feature_tables_are_consistent(self):
    for name, f in GL_FEATURES.items():
      self.assertEqual(f.name, name)
      self.assertTrue(f.core is not None or f.aliases, name)
    for name, f in VK_FEATURES.items():
      self.assertEqual(f.name, name)
      self.assertTrue(f.core is not None or f.aliases, name)

if __name__ == "__main__":
  unittest.main()
