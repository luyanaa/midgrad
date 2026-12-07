import struct
import unittest

from tinygrad.dtype import dtypes
from tinygrad.uop.ops import Ops, UOp
from tinygrad.plan import (
  DevicePlan, DmaOp, KernelTask, LocalBuffer, LockOp, MockDeviceRuntime, PlanError, TargetProfile, TileGrid,
)


def add_fn(bufs, args):
  a, b, out = (mv.cast("i") for mv in bufs)
  for i in range(len(out)):
    out[i] = a[i] + b[i]


def make_plan(fn=add_fn) -> DevicePlan:
  return DevicePlan(
    target=TargetProfile(local_memory=1 << 20),
    tiles=TileGrid(grid=(1,), tile=(4,)),
    buffers=[
      LocalBuffer("a", dtypes.int32, (4,)),
      LocalBuffer("b", dtypes.int32, (4,)),
      LocalBuffer("out", dtypes.int32, (4,)),
    ],
    dmas=[
      DmaOp(1, struct.pack("4i", 1, 2, 3, 4), "a", 16),
      DmaOp(2, struct.pack("4i", 10, 20, 30, 40), "b", 16),
    ],
    kernels=[
      KernelTask(3, "add", fn=fn, bufs=("a", "b", "out"), deps=(1, 2)),
    ],
    locks=[
      LockOp(4, "barrier", deps=(3,)),
    ],
  )


class TestDevicePlan(unittest.TestCase):
  def test_verify_ok(self):
    make_plan().verify()

  def test_duplicate_task_id(self):
    plan = make_plan()
    plan.dmas.append(DmaOp(1, "a", "out", 16))
    with self.assertRaises(PlanError):
      plan.verify()

  def test_missing_dep(self):
    plan = make_plan()
    plan.kernels[0] = KernelTask(3, "add", fn=add_fn, bufs=("a", "b", "out"), deps=(99,))
    with self.assertRaises(PlanError):
      plan.verify()

  def test_cycle(self):
    plan = make_plan()
    plan.locks = [LockOp(4, "barrier", deps=(5,)), LockOp(5, "barrier", deps=(4,))]
    with self.assertRaises(PlanError):
      plan.verify()

  def test_local_memory_limit(self):
    plan = make_plan()
    plan.target = TargetProfile(local_memory=8)
    with self.assertRaises(PlanError):
      plan.verify()

  def test_unknown_buffer(self):
    plan = make_plan()
    plan.kernels[0] = KernelTask(3, "add", fn=add_fn, bufs=("missing",), deps=(1, 2))
    with self.assertRaises(PlanError):
      plan.verify()

  def test_mock_runtime_add(self):
    rt = MockDeviceRuntime()
    out = rt.run(make_plan())
    self.assertEqual(list(out["out"].cast("i")), [11, 22, 33, 44])
    self.assertEqual(rt.log, [1, 2, 3, 4])

  def test_mock_runtime_lock_and_tag(self):
    plan = make_plan()
    plan.locks += [LockOp(5, "signal", lock_id=7, deps=(3,)), LockOp(6, "wait", lock_id=7, deps=(5,))]
    MockDeviceRuntime().run(plan)

  def test_lower_structure(self):
    body = UOp.sink()
    plan = DevicePlan(
      target=TargetProfile(local_memory=1 << 20),
      buffers=[LocalBuffer("a", dtypes.int32, (4,)), LocalBuffer("out", dtypes.int32, (4,))],
      dmas=[DmaOp(1, "a", "out", 16)],
      kernels=[KernelTask(2, "kernel", body=body, bufs=("out",), deps=(1,))],
    )
    lin = plan.lower()
    self.assertIs(lin.op, Ops.LINEAR)
    ops = [u.op for u in lin.toposort()]
    self.assertIn(Ops.ALLOC, ops)
    self.assertIn(Ops.CALL, ops)
    calls = [u for u in lin.toposort() if u.op is Ops.CALL]
    self.assertTrue(any(c.body.op is Ops.NATIVE for c in calls))
    self.assertTrue(any(c.body.op is Ops.SINK for c in calls))

  def test_lower_rejects_mock_fn(self):
    with self.assertRaises(PlanError):
      make_plan().lower()
