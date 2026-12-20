"""What the cube generator emits, checked without a card.

These are the contracts the on-card rungs pinned down, in the form that can run anywhere: the numbers are in
`test_cube.py`, the source shapes are here, because a wrong source shape is what the last three rounds were
spent on and it is cheap to keep shut.

The one that cost the most: **int8 must not use the transpose load**. `LoadDataWithTranspose` spreads its non-k
axis by two on this part (measured: the diag probe lands its ones at [i, 2i] instead of the diagonal), so int8
takes B n-major with a plain `LoadData` and the caller hands over `b.T`. A stray `ifTranspose = true` in int8
source would put that whole detour back.
"""
import unittest
from tinygrad.renderer.cce_cube import K0_OF, cube_mm_bytes, cube_mm_src, dtype_pairs

class TestCubeSource(unittest.TestCase):
  def f16(self, dtype_out: str = "float32", **kw) -> str:
    return cube_mm_src("k", m=16, n=16, k=16, dtype_in="float16", dtype_out=dtype_out, **kw)
  def i8(self, k: int = 32, **kw) -> str:
    return cube_mm_src("k", m=16, n=16, k=k, dtype_in="int8", dtype_out="int32", layout="rowmajor", **kw)

  def test_k0_per_dtype(self):
    # GetHwK0() from the installed AscendC header: 16 for fp16 with an fp32 accumulator, 32 for int8
    self.assertEqual(K0_OF, {"float16": 16, "bfloat16": 16, "int8": 32})

  def test_int8_never_uses_the_transpose_load(self):
    self.assertNotIn("ifTranspose = true", self.i8())

  def test_f16_b_does_use_the_transpose_load(self):
    # B arrives k-major for fp16 and the cube wants n-major in L0B; that load is fine at 16 lanes
    src = self.f16(layout="rowmajor")
    self.assertIn("ld.ifTranspose = true", src)

  def test_int8_accumulator_is_int32(self):
    src = self.i8()
    self.assertIn("LocalTensor<int32_t> l0c", src)
    self.assertIn("__gm__ int32_t* c", src)

  def test_int8_mad_covers_k0(self):
    self.assertIn("MmadParams m0_0(16, 16, 32, 0, false, true)", self.i8())

  def test_int8_k_slices_step_by_512_bytes(self):
    # one k slice is 16*32 int8 = 512B, so the second slice starts at element 512. Using FRACTAL*FRACTAL (256)
    # would land it halfway into the first one -- and k=32 has a single slice, so only k=64 can see it
    src = self.i8(k=64)
    self.assertIn("LoadData(l0a[512], l1a[512], ld)", src)
    self.assertIn("LoadData(l0b[512], l1b[512], ld)", src)
    self.assertNotIn("l0a[256], l1a[256]", src)

  def test_k_alignment_follows_k0(self):
    cube_mm_src("k", m=16, n=16, k=32, dtype_in="int8", dtype_out="int32")     # 32 is fine
    with self.assertRaises(NotImplementedError): cube_mm_src("k", m=16, n=16, k=16, dtype_in="int8", dtype_out="int32")
    with self.assertRaises(NotImplementedError): cube_mm_src("k", m=16, n=16, k=24, dtype_in="float16", dtype_out="float32")

  def test_m_and_n_must_be_whole_fractals(self):
    with self.assertRaises(NotImplementedError): self.i8_and(8, 16)
    with self.assertRaises(NotImplementedError): self.i8_and(16, 8)

  def i8_and(self, m: int, n: int):
    return cube_mm_src("k", m=m, n=n, k=32, dtype_in="int8", dtype_out="int32")

  def test_the_fixpipe_pairs_it_can_do(self):
    # int32 accumulator out as int8 needs a dequant scale this generator does not emit; asking for it must be a
    # refusal, not a silently different number
    with self.assertRaises(NotImplementedError):
      cube_mm_src("k", m=16, n=16, k=32, dtype_in="int8", dtype_out="int8")
    # fp16 out of an fp32 accumulator is the F322F16 quantiser, and bf16 is the measured F322BF16
    self.assertIn("F322F16", self.f16(dtype_out="float16"))
    self.assertIn("F322BF16", self.f16(dtype_out="bfloat16"))

  def test_bf16_operands(self):
    src = cube_mm_src("k", m=16, n=16, k=16, dtype_in="bfloat16", dtype_out="float32")
    self.assertIn("bfloat16_t", src)
    self.assertIn("ld.ifTranspose = true", src)     # k-major B, same as fp16

  def test_on_chip_budget_matches_the_tile(self):
    # cube_mm sizes its buffers from this; a mismatch is a truncated result, not an error
    for m, n, k, dt in ((16, 16, 16, "float16"), (32, 32, 64, "bfloat16"), (16, 16, 32, "int8")):
      self.assertGreater(cube_mm_bytes(m, n, k, dt), 0)
    # 16x16x16 fp16: 3072B = the two 512B operand tiles doubled (L1 and L0) plus one 1KB fp32 accumulator
    self.assertEqual(cube_mm_bytes(16, 16, 16, "float16"), 4 * 512 + 1024)

  def test_the_dtype_pairs_are_the_measured_ones(self):
    pairs = set(dtype_pairs())
    self.assertIn(("int8", "int32"), pairs)          # S82S32, measured bit-exact
    self.assertIn(("float16", "float32"), pairs)
    self.assertIn(("bfloat16", "bfloat16"), pairs)   # F322BF16, measured
    self.assertNotIn(("int8", "int8"), pairs)        # needs a dequant scale this generator does not emit

if __name__ == "__main__":
  unittest.main()
