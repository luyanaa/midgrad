"""The cube backend, measured on the card.

Everything here was first pinned down by hand in `extra/ascend/oncard.py`, one rung at a time; these tests are the
promoted form, so the numbers stay checked without re-walking the ladder. The rung table is still where a shape
gets *explored* -- new work goes there first, and lands here once it is known good.

What is covered:

* `cube_mm` for every operand type the generator emits: fp16, bf16 and int8, with fp32, bf16 and int32 output.
* the shapes that caught real bugs: k=64 has two k fractals per L0 tile (where a k0 mistake hides), and
  32x32x64 is more than one m and n fragment.
* the refusals, because a generator that quietly accepts k=16 for int8 produces a different *number* rather
  than an error.
* the matmul hook and its fp32 fallthrough, in a child process: both gates are read through tinygrad's cached
  `getenv`, and the device is opened at import, so setting them inside a running test is too late.

Skips unless the cube is really there (`ASCEND` on `A_ARCH=dav-m300`), so a machine without the card still runs
the suite and reports 0 failures.
"""
import os, subprocess, sys, unittest
import numpy as np
from tinygrad import Device, Tensor, dtypes

def _cube_ready() -> bool:
  """Is this process on the cube: the ASCEND device opens, and its arch has a cube?

  Opening the device is the check, not `Device.DEFAULT`: pytest may run with the default still on CPU and the
  cube is addressable by name either way.
  """
  try:
    dev = Device["ASCEND"]
    if getattr(dev, "mock", False): return False
    return "m300" in (dev.arch or "")
  except Exception:
    return False

CUBE = _cube_ready()
WHY = "needs the ASCEND device on the cube arch (A_ARCH=dav-m300)"

# test/device/ascend/test_cube.py -> the repo root; the child processes need it as their cwd to import tinygrad
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

def _ints(m: int, k: int, n: int, sa: int = 5, sb: int = 7):
  """Small non-negative integers: exact in fp16 and bf16, so no rounding can hide a tiling mistake."""
  i, j = np.indices((m, k))
  kk, ll = np.indices((k, n))
  return (i * 3 + j) % sa, (kk + ll * 2) % sb

def from_bf16(bits) -> "np.ndarray":
  """bf16 *bits* -> fp32. Reading a bf16 tensor as values would ask the vector path for a bf16->fp32 cast, and
  that path's scalar bf16 math is the older limitation this part still has; the bits are a bitcast, so no
  arithmetic is emitted."""
  return (np.asarray(bits, np.uint32) << 16).view(np.float32)

def to_bf16(x) -> "np.ndarray":
  """fp32 -> bf16 *bits*, round to nearest even: numpy has no bfloat16, and a device cast would be one more
  thing to be wrong. Nothing is cast on the device side; the kernel multiplies these exact bits."""
  u = np.asarray(x, np.float32).view(np.uint32)
  return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

@unittest.skipUnless(CUBE, WHY)
class TestCubeMm(unittest.TestCase):
  def test_fp16_matches_an_exact_reference(self):
    from extra.ascend.cube_tensor import cube_mm
    for m, n, k in ((16, 16, 16), (16, 32, 32), (32, 32, 64)):
      a, b = _ints(m, k, n)
      want = a.astype(np.float32) @ b.astype(np.float32)
      got = cube_mm(Tensor(a.astype(np.float16), device="ASCEND"),
                    Tensor(b.astype(np.float16), device="ASCEND")).numpy()
      self.assertTrue(np.array_equal(got, want), f"{m}x{n}x{k} fp16: max err {np.abs(got - want).max()}")

  def test_int8_accumulates_in_int32(self):
    from extra.ascend.cube_tensor import cube_mm
    for m, n, k in ((16, 16, 32), (32, 32, 64)):
      a, b = _ints(m, k, n)
      a, b = (a - 2).astype(np.int8), (b - 3).astype(np.int8)     # signed, and out of int8 range once summed
      want = (a.astype(np.int64) @ b.astype(np.int64)).astype(np.int32)
      got = cube_mm(Tensor(a, device="ASCEND"), Tensor(b, device="ASCEND"))
      self.assertEqual(got.dtype, dtypes.int32)
      out = got.numpy()
      self.assertTrue(np.array_equal(out, want), f"{m}x{n}x{k} int8: {np.count_nonzero(out != want)} of {m*n} off")

  def test_int8_k_is_32_per_fractal(self):
    # k=32 is one fractal row of 32 int8; k=16 is not a smaller version of the same thing, it is a different
    # number, so asking for it has to be refused
    from extra.ascend.cube_tensor import cube_mm
    z = Tensor(np.zeros((16, 16), np.int8), device="ASCEND")
    with self.assertRaises(NotImplementedError): cube_mm(z, z)

  def test_bf16_operands(self):
    from extra.ascend.cube_tensor import cube_mm
    a, b = _ints(32, 32, 32)
    want = a.astype(np.float32) @ b.astype(np.float32)
    # a uint16 buffer is passed through as bf16 bits: dtype_in says how to read it, nothing is cast
    got = cube_mm(Tensor(to_bf16(a), device="ASCEND"), Tensor(to_bf16(b), device="ASCEND"),
                  dtype_in="bfloat16").numpy()
    self.assertTrue(np.array_equal(got, want), f"bf16 in: max err {np.abs(got - want).max()}")

  def test_bf16_out_of_the_fixpipe(self):
    from extra.ascend.cube_tensor import cube_mm
    # values small enough that the product is an integer bf16 can hold (8 mantissa bits), so the comparison is
    # exact rather than "within a rounding"
    for m, n, k in ((16, 16, 16), (16, 32, 32)):
      a, b = _ints(m, k, n, 3, 4)
      want = a.astype(np.float32) @ b.astype(np.float32)
      out = cube_mm(Tensor(to_bf16(a), device="ASCEND"), Tensor(to_bf16(b), device="ASCEND"),
                    dtype_in="bfloat16", dtype_out=dtypes.bfloat16)
      self.assertEqual(out.dtype, dtypes.bfloat16)
      got = from_bf16(out.bitcast(dtypes.uint16).numpy())
      self.assertTrue(np.array_equal(got, want), f"{m}x{n}x{k} bf16 out: max err {np.abs(got - want).max()}")

  def test_shapes_outside_the_tile_are_refused(self):
    from extra.ascend.cube_tensor import cube_mm
    with self.assertRaises(NotImplementedError):        # m is not a whole fractal
      cube_mm(Tensor(np.zeros((8, 16), np.float16), device="ASCEND"),
              Tensor(np.zeros((16, 16), np.float16), device="ASCEND"))
    with self.assertRaises(NotImplementedError):        # the cube does not multiply fp32
      cube_mm(Tensor(np.zeros((16, 16), np.float32), device="ASCEND"),
              Tensor(np.zeros((16, 16), np.float32), device="ASCEND"))

  def test_two_calls_do_not_share_a_result(self):
    # the output buffers come from a small ring and the kernel is registered once per symbol; if a second call
    # returned the first call's numbers, the only way to see it is to change the input
    from extra.ascend.cube_tensor import cube_mm
    a, b = _ints(16, 16, 16)
    first = cube_mm(Tensor(a.astype(np.float16), device="ASCEND"),
                    Tensor(b.astype(np.float16), device="ASCEND")).numpy()
    a2 = (a + 1) % 5
    second = cube_mm(Tensor(a2.astype(np.float16), device="ASCEND"),
                     Tensor(b.astype(np.float16), device="ASCEND")).numpy()
    self.assertTrue(np.array_equal(first, a.astype(np.float32) @ b.astype(np.float32)))
    self.assertTrue(np.array_equal(second, a2.astype(np.float32) @ b.astype(np.float32)))

MATMUL = """
import os
os.environ['A_CUBE_MM'] = '1'
import numpy as np
from tinygrad import Device, Tensor
from extra.ascend.cube_tensor import install_matmul_hook
install_matmul_hook()
i, j = np.indices((32, 32))
a = ((i * 3 + j) % 5).astype(np.float16)
b = ((i + j * 2) % 7).astype(np.float16)
want = a.astype(np.float32) @ b.astype(np.float32)
got = (Tensor(a, device="ASCEND") @ Tensor(b, device="ASCEND")).numpy()
assert np.array_equal(got, want), f"max err {np.abs(got - want).max()}"
"""

FALLTHROUGH = """
import os
os.environ['A_CUBE_MM'] = '1'
from tinygrad import Tensor
from extra.ascend.cube_tensor import _cube_ok
a = Tensor.ones(16, 16, device='ASCEND')
assert not _cube_ok(a, a), 'an fp32 matmul must fall through to the vector path'
"""

@unittest.skipUnless(CUBE, WHY)
class TestCubeGates(unittest.TestCase):
  """The two gates are process-wide and cached, so each one gets a child process."""

  def _run(self, body: str) -> "subprocess.CompletedProcess":
    return subprocess.run([sys.executable, "-c", body], cwd=ROOT, capture_output=True, text=True)

  def test_matmul_hook_takes_an_fp16_matmul_to_the_cube(self):
    r = self._run(MATMUL)
    self.assertEqual(r.returncode, 0, r.stderr[-2000:])

  def test_the_hook_leaves_fp32_alone(self):
    # a hook that swallowed every matmul looks identical on the shapes that pass, so the refusal is checked too
    r = self._run(FALLTHROUGH)
    self.assertEqual(r.returncode, 0, r.stderr[-2000:])

if __name__ == "__main__":
  unittest.main()
