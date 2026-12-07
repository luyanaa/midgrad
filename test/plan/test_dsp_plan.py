import os
import shutil
import struct
import unittest

from tinygrad import Context
from tinygrad.dtype import dtypes
from tinygrad.helpers import getenv
from tinygrad.uop.ops import KernelInfo, UOp
from tinygrad.plan import DSPPlanRuntime, SimpleTilePlanner, TargetProfile


def pack(vals):
  return struct.pack(f"{len(vals)}i", *vals)


def add_body(name, numel):
  a, b, out = [UOp.param(i, dtypes.int32, (numel,)) for i in range(3)]
  i = UOp.range(numel, 0)
  return out[i].store(a[i] + b[i]).end(i).sink(arg=KernelInfo(name=name, opts_to_apply=()))


class TestDSPPlan(unittest.TestCase):
  def test_dsp_llvm_plan_mock(self):
    if shutil.which("qemu-hexagon-static") is None:
      self.skipTest("qemu-hexagon-static not available")
    plan = SimpleTilePlanner(TargetProfile(device="DSP", local_memory=1 << 20), (4,), double_buffer=True).plan(
      (10,), dtypes.int32, (pack(range(10)), pack([10] * 10)), kernel_body=add_body,
    )
    os.environ["MOCKDSP"] = "1"
    getenv.cache_clear()
    try:
      with Context(DEV="DSP:LLVM"):
        rt = DSPPlanRuntime(mock=True, prefetch="tile", overlap=True)
        out = rt.run(plan)
    finally:
      os.environ.pop("MOCKDSP", None)
      getenv.cache_clear()
    self.assertEqual(rt.prefetch_count, 6)
    self.assertIn("_t0_", rt.prefetch_log[0])
    self.assertIn("_t1_", rt.prefetch_log[2])
    self.assertEqual(list(out["g_out"].cast("i")), [10 + i for i in range(10)])

  def test_dsp_segmented_plan_mock(self):
    if shutil.which("qemu-hexagon-static") is None:
      self.skipTest("qemu-hexagon-static not available")
    plan = SimpleTilePlanner(TargetProfile(device="DSP", local_memory=1 << 20), (2, 2),
                             double_buffer=False, segmented=True).plan(
      (3, 4), dtypes.int32, (pack(range(12)), pack([10] * 12)), kernel_body=add_body,
    )
    self.assertTrue(any(d.segments for d in plan.dmas))
    os.environ["MOCKDSP"] = "1"
    getenv.cache_clear()
    try:
      with Context(DEV="DSP:LLVM"):
        out = DSPPlanRuntime(mock=True).run(plan)
    finally:
      os.environ.pop("MOCKDSP", None)
      getenv.cache_clear()
    self.assertEqual(list(out["g_out"].cast("i")), [10 + i for i in range(12)])


if __name__ == "__main__":
  unittest.main()
