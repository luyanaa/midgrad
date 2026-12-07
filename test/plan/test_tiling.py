import struct
import unittest

from tinygrad.dtype import dtypes
from tinygrad.plan import (
  DevicePlan, KernelTask, LocalBuffer, LockOp, MockDeviceRuntime, PlanError, SimpleTilePlanner, TargetProfile, tiles_for,
)


def add_kernel(bufs, args):
  a, b, out = (mv.cast("i") for mv in bufs)
  n = args[0]
  for i in range(n):
    out[i] = a[i] + b[i]


def pack(vals):
  return struct.pack(f"{len(vals)}i", *vals)


class TestTiles(unittest.TestCase):
  def test_tiles_1d(self):
    tiles = tiles_for((10,), (4,))
    self.assertEqual([t.offset for t in tiles], [(0,), (4,), (8,)])
    self.assertEqual([t.shape for t in tiles], [(4,), (4,), (2,)])
    self.assertEqual([t.flat_offset for t in tiles], [0, 4, 8])

  def test_tiles_2d(self):
    tiles = tiles_for((5, 6), (2, 4))
    self.assertEqual([t.index for t in tiles], [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)])
    self.assertEqual([t.flat_offset for t in tiles], [0, 4, 12, 16, 24, 28])
    self.assertEqual([t.shape for t in tiles], [(2, 4), (2, 2), (2, 4), (2, 2), (1, 4), (1, 2)])


class TestSimpleTilePlanner(unittest.TestCase):
  def test_single_buffer_add(self):
    plan = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (4,), double_buffer=False).plan(
      (10,), dtypes.int32, (pack(range(10)), pack([10] * 10)), add_kernel,
    )
    out = MockDeviceRuntime().run(plan)["g_out"].cast("i")
    self.assertEqual(list(out), [10 + i for i in range(10)])

  def test_double_buffer_add(self):
    plan = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (4,), double_buffer=True).plan(
      (10,), dtypes.int32, (pack(range(10)), pack([10] * 10)), add_kernel,
    )
    out = MockDeviceRuntime().run(plan)["g_out"].cast("i")
    self.assertEqual(list(out), [10 + i for i in range(10)])

  def test_2d_add(self):
    a, b = list(range(30)), [100] * 30
    plan = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (2, 6), double_buffer=True).plan(
      (5, 6), dtypes.int32, (pack(a), pack(b)), add_kernel,
    )
    out = MockDeviceRuntime().run(plan)["g_out"].cast("i")
    self.assertEqual(list(out), [a[i] + b[i] for i in range(30)])

  def test_non_contiguous_tiles_rejected(self):
    planner = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (2, 4), double_buffer=False)
    with self.assertRaises(PlanError):
      planner.plan((5, 6), dtypes.int32, (pack(range(30)), pack([1] * 30)), add_kernel)

  def test_double_buffer_dependencies(self):
    plan = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (4,), double_buffer=True).plan(
      (16,), dtypes.int32, (pack(range(16)), pack([1] * 16)), add_kernel,
    )
    by_name = {d.name: d for d in plan.dmas}
    k0 = next(k for k in plan.kernels if k.name == "kernel_t0")
    out0 = by_name["dma_out_t0"]
    in1 = by_name["dma_in0_t1"]
    in2 = by_name["dma_in0_t2"]
    # tile 1 uses the other local set and can overlap with kernel 0
    self.assertNotIn(k0.id, in1.deps)
    self.assertNotIn(out0.id, in1.deps)
    # tile 2 reuses set 0 and must wait for kernel 0 and its output DMA
    self.assertIn(k0.id, in2.deps)
    self.assertIn(out0.id, in2.deps)

  def test_single_buffer_dependencies(self):
    plan = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (4,), double_buffer=False).plan(
      (16,), dtypes.int32, (pack(range(16)), pack([1] * 16)), add_kernel,
    )
    by_name = {d.name: d for d in plan.dmas}
    k0 = next(k for k in plan.kernels if k.name == "kernel_t0")
    out0 = by_name["dma_out_t0"]
    in1 = by_name["dma_in0_t1"]
    self.assertIn(k0.id, in1.deps)
    self.assertIn(out0.id, in1.deps)

  def test_local_memory_limit(self):
    planner = SimpleTilePlanner(TargetProfile(local_memory=8), (4,), double_buffer=False)
    with self.assertRaises(PlanError):
      planner.plan((10,), dtypes.int32, (pack(range(10)), pack([1] * 10)), add_kernel)

  def test_lock_acquire_release(self):
    def noop(bufs, args):
      pass

    plan = DevicePlan(
      target=TargetProfile(local_memory=1 << 20),
      buffers=[LocalBuffer("x", dtypes.int32, (4,))],
      locks=[LockOp(1, "acquire", lock_id=1), LockOp(2, "release", lock_id=1, deps=(1, 3))],
      kernels=[KernelTask(3, "k", fn=noop, bufs=("x",), deps=(1,))],
    )
    MockDeviceRuntime().run(plan)

  def test_dma_offsets(self):
    plan = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (4,), double_buffer=False).plan(
      (10,), dtypes.int32, (pack(range(10)), pack([10] * 10)), add_kernel,
    )
    by_name = {d.name: d for d in plan.dmas}
    self.assertEqual(by_name["dma_in0_t2"].src_offset, 8 * 4)
    self.assertEqual(by_name["dma_out_t2"].dst_offset, 8 * 4)
    self.assertEqual(by_name["dma_in0_t2"].nbytes, 2 * 4)


class TestSegmentedTilePlanner(unittest.TestCase):
  def test_segmented_2d_add(self):
    a, b = list(range(30)), [100] * 30
    plan = SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (2, 4), double_buffer=False, segmented=True).plan(
      (5, 6), dtypes.int32, (pack(a), pack(b)), add_kernel,
    )
    out = MockDeviceRuntime().run(plan)["g_out"].cast("i")
    self.assertEqual(list(out), [a[i] + b[i] for i in range(30)])
    in0 = next(d for d in plan.dmas if d.name == "dma_in0_t0")
    self.assertEqual(in0.segment_count, 2)
    self.assertEqual(in0.segments[0].src_offset, 0)
    self.assertEqual(in0.segments[1].src_offset, 6 * 4)
    self.assertEqual(in0.segments[0].dst_offset, 0)
    self.assertEqual(in0.segments[1].dst_offset, 4 * 4)
    self.assertEqual(sum(s.nbytes for s in in0.segments), in0.nbytes)

  def test_segmented_rejected_without_flag(self):
    with self.assertRaises(PlanError):
      SimpleTilePlanner(TargetProfile(local_memory=1 << 20), (2, 4)).plan(
        (5, 6), dtypes.int32, (pack(range(30)), pack([1] * 30)), add_kernel,
      )


class TestParallelRuntime(unittest.TestCase):
  def test_parallel_streams(self):
    import threading, time
    active = 0
    max_active = 0
    guard = threading.Lock()
    def work(bufs, args):
      nonlocal active, max_active
      with guard:
        active += 1
        max_active = max(max_active, active)
      time.sleep(0.05)
      with guard:
        active -= 1

    def plan():
      return DevicePlan(
        streams=["s0", "s1"],
        kernels=[KernelTask(1, "a", fn=work, stream="s0"), KernelTask(2, "b", fn=work, stream="s1")],
      )

    MockDeviceRuntime(parallel=True).run(plan())
    self.assertEqual(max_active, 2)
    max_active = 0
    MockDeviceRuntime(parallel=False).run(plan())
    self.assertEqual(max_active, 1)
