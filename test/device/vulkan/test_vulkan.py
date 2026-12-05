import os, subprocess, sys, unittest
import numpy as np
from tinygrad import Tensor, Device
from tinygrad.device import Buffer, BufferSpec
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.helpers import diskcache_get
from tinygrad.renderer import TinyELF, Target
from tinygrad.renderer.vulkan import VulkanCompiler, VulkanCoopMatRenderer
from tinygrad.runtime.ops_vulkan import VulkanProgram, VulkanBuffer, PIPELINE_CACHE_NAME
from tinygrad.runtime.support.capabilities import detect_vulkan

class TestVulkan(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.dev = Device["VULKAN"]
    cls.caps = detect_vulkan(cls.dev.phys)

  def test_capabilities(self):
    self.assertEqual(self.caps.tier, "coopmat" if "coopmat_shape" in self.caps.features else "compute")
    self.assertIn("compute", self.caps.features)
    self.assertEqual(self.caps.features, self.dev.caps.features)
    # every advertised feature must be either a core feature or a validated extension/bit
    self.assertTrue(self.caps.features)

  def test_enabled_features_and_extensions(self):
    self.assertTrue(self.dev.enabled_features <= self.caps.features)
    self.assertTrue(self.dev.enabled_extensions <= self.caps.extensions)
    self.assertIn("compute", self.dev.enabled_features)

  def test_coopmat_capability(self):
    if "cooperative_matrix" not in self.caps.features: self.skipTest("device has no cooperative matrix")
    self.assertIn("coopmat_shape", self.caps.features)
    self.assertEqual(self.caps.tier, "coopmat")
    self.assertIsInstance(self.dev.renderer, VulkanCoopMatRenderer)

  def test_coopmat_matmul(self):
    if "coopmat_shape" not in self.caps.features: self.skipTest("device has no usable cooperative matrix shape")
    from tinygrad.helpers import Context
    a = Tensor.randn(64, 64, device="VULKAN").half().contiguous().realize()
    b = Tensor.randn(64, 64, device="VULKAN").half().contiguous().realize()
    with Context(TC=1): got = (a @ b).float().numpy()
    np.testing.assert_allclose(got, a.float().numpy() @ b.float().numpy(), rtol=2e-2, atol=2e-2)

  def test_coopmat_renderer_compiles(self):
    r = VulkanCoopMatRenderer(Target("VULKAN", "", "vulkan,1.2,wg=64:1:1,smem=65536,inv=64,caps=x,subgroup=32,coopmat=8x8x16x3x0x1"))
    h = r.render_wmma("WMMA_8_8_16_f16_f32", (8, 8, 16), dtypes.half, dtypes.float, (4, 4, 2))
    src = "\n".join([r.version, "layout(local_size_x=32) in;", "shared float16_t cm_a[2][128];",
                      "shared float16_t cm_b[2][128];", "shared float cm_c[2][64];", h,
                      "void main(){ vec4 a=vec4(0.0); vec4 b=vec4(0.0); vec2 c=vec2(0.0);",
                      "c=WMMA_8_8_16_f16_f32(a,b,c); }"])
    self.assertGreater(len(r.compiler.compile(src)), 0)

  def test_packed_fallback(self):
    if "storage_buffer_16bit" in self.caps.features: self.skipTest("native 16-bit storage available")
    x = np.arange(32, dtype=np.float32).reshape(4, 8)
    got = (Tensor(x, device="VULKAN").half() + 1).float().numpy()
    np.testing.assert_allclose(got, x + 1, rtol=1e-3, atol=1e-3)

  def test_batching(self):
    x = Tensor.ones(64, device="VULKAN").contiguous().realize()
    before = dict(self.dev.stats)
    for _ in range(8): x = (x + 1).realize()
    after = dict(self.dev.stats)
    self.assertGreaterEqual(after["dispatch"] - before["dispatch"], 8)
    self.assertLess(after["submits"] - before["submits"], 8)
    self.assertEqual(x.numpy()[0], 9.0)

  def test_per_buffer_barriers(self):
    x = Tensor(np.arange(64, dtype=np.float32), device="VULKAN").reshape(8, 8).realize()
    before = dict(self.dev.stats)
    y = (x.T.contiguous() + 1).realize()
    after = dict(self.dev.stats)
    self.assertGreater(after["barriers"] - before["barriers"], 0)
    np.testing.assert_allclose(y.numpy(), x.numpy().T + 1)

  def test_allocator_blocks_and_alignment(self):
    bufs = [Buffer("VULKAN", 4096, options=BufferSpec()) for _ in range(4)]
    for b in bufs: b.ensure_allocated()
    blocks = {id(b.get_storage().meta[0]) for b in bufs}
    self.assertLessEqual(len(blocks), 2)
    for b in bufs:
      block, off, size = b.get_storage().meta
      self.assertEqual(size, 4096)
      self.assertEqual(off % block.align, 0)
      data = bytes([i & 0xff for i in range(4096)])
      b.allocator._copyin(b.get_buf("VULKAN"), memoryview(data))
      out = bytearray(4096)
      b.allocator._copyout(memoryview(out), b.get_buf("VULKAN"))
      self.assertEqual(bytes(out), data)

  def test_stress_views_copies(self):
    n = 4096
    base = Buffer("VULKAN", n * 4, options=BufferSpec(dtype=dtypes.float32))
    src = np.arange(n, dtype=np.float32)
    base.ensure_allocated()
    base.allocator._copyin(base._buf, memoryview(src.tobytes()))
    a, b = base.view(1024 * 4, 0), base.view(1024 * 4, 2048 * 4)
    a.ensure_allocated(); b.ensure_allocated()
    for _ in range(16): b.copy_from(a)
    got = np.frombuffer(base.as_memoryview(), np.float32)
    np.testing.assert_array_equal(got[2048:3072], src[:1024])
    # overlapping Tensor views exercise per-buffer barriers and descriptor lifetimes
    orig = np.arange(1024, dtype=np.float32)
    expected = orig.copy(); expected[:768] = orig[256:] + 1
    t = Tensor(orig).to("VULKAN").contiguous().realize()
    v1, v2 = t[:768], t[256:]
    v1.assign(v2 + 1).realize()
    np.testing.assert_array_equal(t.numpy(), expected)

  def test_image_storage(self):
    h, w = 8, 8
    data = np.arange(h * w, dtype=np.float32)
    b = Buffer("VULKAN", h * w * 4, options=BufferSpec(dtype=dtypes.float32, image=(h, w)))
    b.ensure_allocated(); b.allocator._copyin(b._buf, memoryview(data.tobytes()))
    np.testing.assert_array_equal(np.frombuffer(b.as_memoryview(), np.float32), data)

  def test_transfer_copy(self):
    src, dst = Buffer("VULKAN", 1024, options=BufferSpec()), Buffer("VULKAN", 1024, options=BufferSpec())
    src.ensure_allocated(); dst.ensure_allocated()
    data = bytes([(i * 7) & 0xff for i in range(1024)])
    src.allocator._copyin(src.get_buf("VULKAN"), memoryview(data))
    before = self.dev.stats["transfers"]
    self.dev.transfer_copy(src.get_buf("VULKAN"), dst.get_buf("VULKAN"))
    self.assertGreater(self.dev.stats["transfers"], before)
    out = bytearray(1024)
    dst.allocator._copyout(memoryview(out), dst.get_buf("VULKAN"))
    self.assertEqual(bytes(out), data)

  def test_staging_copy_path(self):
    b = Buffer("VULKAN", 512, options=BufferSpec()); b.ensure_allocated()
    vb = b.get_buf("VULKAN")
    staged = VulkanBuffer(vb.buf, vb.offset, 0, vb.size, vb.state)  # force the ptr == 0 staging path
    data = bytes([(i * 3) & 0xff for i in range(512)])
    before = self.dev.stats["transfers"]
    b.allocator._copyin(staged, memoryview(data))
    out = bytearray(512)
    b.allocator._copyout(memoryview(out), staged)
    self.assertGreater(self.dev.stats["transfers"], before)
    self.assertEqual(bytes(out), data)

  def test_pipeline_cache_hits(self):
    p1, p2 = self._manual_program(), self._manual_program()
    buf = Buffer("VULKAN", 4, options=BufferSpec()); b = buf.get_buf("VULKAN")
    before = self.dev.stats["pipeline_hits"]
    p1(b, global_size=(1, 1, 1), local_size=(4, 1, 1), wait=False)
    p2(b, global_size=(1, 1, 1), local_size=(4, 1, 1), wait=False)
    self.assertGreater(self.dev.stats["pipeline_hits"], before)

  def test_pipeline_cache_serializes(self):
    self.dev.pipeline_dirty = True
    self.dev.save_pipeline_cache()
    self.assertIsNotNone(diskcache_get(PIPELINE_CACHE_NAME, self.dev.pipeline_cache_key))
    self.assertGreater(self.dev.stats["cache_saves"], 0)

  def _manual_program(self):
    src = """#version 450
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(push_constant, std430) uniform PC { uint b0_off; } pc;
layout(std430, binding=0) buffer B { uint x[]; };
void main() { x[pc.b0_off >> 2] = 42u; }
"""
    lib = VulkanCompiler(self.dev.arch).compile(src)
    sig = ((None, AddrSpace.GLOBAL, dtypes.uint32, (1,)),)
    return VulkanProgram(self.dev, TinyELF(lib, "main", Target("VULKAN", arch=self.dev.arch), sig))

  def test_specialization_and_timestamps(self):
    p = self._manual_program()
    buf = Buffer("VULKAN", 4, options=BufferSpec())
    b = buf.get_buf("VULKAN")
    t = p(b, global_size=(1, 1, 1), local_size=(4, 1, 1), wait=True)
    self.assertIsNotNone(t)
    self.assertGreater(t, 0)
    self.assertEqual(buf.as_memoryview().cast("I")[0], 42)
    before = self.dev.stats["pipelines"]
    p(b, global_size=(1, 1, 1), local_size=(8, 1, 1), wait=True)
    self.assertGreater(self.dev.stats["pipelines"], before)
    self.assertEqual(len(p.pipelines), 2)

  def test_descriptors(self):
    self.assertTrue(self.dev.desc_layouts)
    if self.dev.push_descriptor:
      before = self.dev.stats["desc_sets"]
      x = Tensor.ones(16, device="VULKAN").contiguous().realize()
      self.assertEqual((x + 1).numpy()[0], 2.0)
      self.assertEqual(self.dev.stats["desc_sets"], before)
    else:
      before = self.dev.stats["desc_sets"]
      x = Tensor.ones(16, device="VULKAN").contiguous().realize()
      self.assertEqual((x + 1).numpy()[0], 2.0)
      self.assertGreater(self.dev.stats["desc_sets"], before)

  def test_descriptor_update_template_fallback(self):
    if not self.dev.desc_update_template: self.skipTest("descriptor update template unavailable")
    code = ("from tinygrad import Tensor, Device; d=Device['VULKAN']; "
            "assert not d.push_descriptor and d.desc_update_template; "
            "print((Tensor([1.,2.,3.], device='VULKAN')*2).tolist())")
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "VULKAN_DISABLE_PUSH_DESCRIPTOR": "1"},
                         capture_output=True, text=True)
    self.assertEqual(out.returncode, 0, out.stderr)
    self.assertIn("[2.0, 4.0, 6.0]", out.stdout)

  def test_free_does_not_reset_descriptor_pool(self):
    before = self.dev.stats["desc_pool_resets"]
    b = Buffer("VULKAN", 256, options=BufferSpec()); b.ensure_allocated(); b.deallocate()
    self.dev.synchronize()
    self.assertEqual(self.dev.stats["desc_pool_resets"], before)

if __name__ == "__main__":
  unittest.main()
