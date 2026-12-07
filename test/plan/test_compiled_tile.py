import struct
import unittest

from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import KernelInfo, Ops, UOp
from tinygrad.plan import (
  CompiledDeviceRuntime, DevicePlan, DmaOp, KernelTask, LocalBuffer, PlanError, SimpleTilePlanner, TargetProfile,
)


def pack(vals):
  return struct.pack(f"{len(vals)}i", *vals)


def add_body(name, numel):
  a, b, out = [UOp.param(i, dtypes.int32, (numel,)) for i in range(3)]
  i = UOp.range(numel, 0)
  return out[i].store(a[i] + b[i]).end(i).sink(arg=KernelInfo(name=name, opts_to_apply=()))


def add_kernel(bufs, args):
  a, b, out = (mv.cast("i") for mv in bufs)
  for i in range(args[0]):
    out[i] = a[i] + b[i]


class TestCompiledTile(unittest.TestCase):
  def test_plan_lowers_to_sink_call(self):
    body = add_body("kernel", 4)
    plan = DevicePlan(
      target=TargetProfile(local_memory=1 << 20),
      buffers=[
        LocalBuffer("g_in", dtypes.int32, (4,), AddrSpace.GLOBAL),
        LocalBuffer("l_in", dtypes.int32, (4,)),
        LocalBuffer("g_out", dtypes.int32, (4,), AddrSpace.GLOBAL),
        LocalBuffer("l_out", dtypes.int32, (4,)),
      ],
      dmas=[DmaOp(1, "g_in", "l_in", 16), DmaOp(2, "l_out", "g_out", 16, deps=(3,))],
      kernels=[KernelTask(3, "k", body=body, bufs=("l_in", "l_in", "l_out"), deps=(1,))],
    )
    lin = plan.lower()
    self.assertIs(lin.op, Ops.LINEAR)
    calls = [u for u in lin.toposort() if u.op is Ops.CALL]
    self.assertTrue(any(c.body.op is Ops.SINK for c in calls))
    self.assertTrue(any(c.body.op is Ops.NATIVE for c in calls))

  def test_compiled_single_buffer_add(self):
    plan = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (4,), double_buffer=False).plan(
      (10,), dtypes.int32, (pack(range(10)), pack([10] * 10)), kernel_body=add_body,
    )
    out = CompiledDeviceRuntime("CPU").run(plan)["g_out"].cast("i")
    self.assertEqual(list(out), [10 + i for i in range(10)])

  def test_compiled_double_buffer_add(self):
    plan = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (4,), double_buffer=True).plan(
      (10,), dtypes.int32, (pack(range(10)), pack([10] * 10)), kernel_body=add_body,
    )
    out = CompiledDeviceRuntime("CPU").run(plan)["g_out"].cast("i")
    self.assertEqual(list(out), [10 + i for i in range(10)])

  def test_compiled_2d_add(self):
    a, b = list(range(30)), [100] * 30
    plan = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (2, 6), double_buffer=True).plan(
      (5, 6), dtypes.int32, (pack(a), pack(b)), kernel_body=add_body,
    )
    out = CompiledDeviceRuntime("CPU").run(plan)["g_out"].cast("i")
    self.assertEqual(list(out), [a[i] + b[i] for i in range(30)])

  def test_body_and_fn_exclusive(self):
    planner = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (4,), double_buffer=False)
    with self.assertRaises(PlanError):
      planner.plan((10,), dtypes.int32, (pack(range(10)), pack([1] * 10)),
                   kernel_fn=add_kernel, kernel_body=add_body)
