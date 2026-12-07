import struct
import unittest

from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.plan import (CostModel, DevicePlan, DmaOp, LocalBuffer, PlanError, SimpleTilePlanner, TargetProfile,
                           candidate_tiles, optimize_tiles)


def add_kernel(bufs, args):
  a, b, out = (mv.cast("i") for mv in bufs)
  for i in range(args[0]):
    out[i] = a[i] + b[i]


def pack(vals):
  return struct.pack(f"{len(vals)}i", *vals)


class TestCostModel(unittest.TestCase):
  def target(self, **kw):
    cfg = dict(local_memory=1 << 20, dma_bandwidth=100, dma_latency=10,
               compute_bandwidth=100, compute_latency=5, lock_latency=1)
    cfg.update(kw)
    return TargetProfile(**cfg)

  def plan(self, tile=(4,), double_buffer=False):
    return SimpleTilePlanner(self.target(), tile, double_buffer=double_buffer).plan(
      (16,), dtypes.int32, (pack(range(16)), pack([1] * 16)), add_kernel,
    )

  def test_counts_and_bytes(self):
    plan = self.plan()
    cost = CostModel.from_target(self.target()).evaluate(plan)
    self.assertEqual(cost.tasks, len(plan.tasks))
    self.assertEqual(cost.dma_bytes, sum(t.nbytes for t in plan.dmas))
    self.assertGreater(cost.total, 0)
    self.assertGreaterEqual(cost.total, cost.dma_time)
    self.assertGreaterEqual(cost.total, cost.compute_time)

  def test_double_buffer_reduces_latency(self):
    single = CostModel.from_target(self.target()).evaluate(self.plan(double_buffer=False))
    double = CostModel.from_target(self.target()).evaluate(self.plan(double_buffer=True))
    self.assertLess(double.total, single.total)

  def test_latency_changes_cost(self):
    plan = self.plan()
    slow = CostModel(dma_bandwidth=100, dma_latency=100, compute_bandwidth=100, compute_latency=5, lock_latency=1)
    fast = CostModel(dma_bandwidth=100, dma_latency=0, compute_bandwidth=100, compute_latency=5, lock_latency=1)
    self.assertGreater(slow.evaluate(plan).total, fast.evaluate(plan).total)

  def test_zero_bandwidth_is_infinite(self):
    cost = CostModel(dma_bandwidth=0).evaluate(self.plan())
    self.assertEqual(cost.total, float("inf"))

  def test_candidates_are_contiguous(self):
    target = self.target()
    candidates = candidate_tiles((8, 6), dtypes.int32, target, 2)
    self.assertTrue(candidates)
    for tile in candidates:
      self.assertEqual(tile[1:], (6,))

  def test_candidates_respect_local_memory(self):
    target = self.target(local_memory=3 * 8 * 4 * 2)
    candidates = candidate_tiles((32,), dtypes.int32, target, 2, double_buffer=True)
    self.assertNotIn((16,), candidates)
    self.assertIn((8,), candidates)

  def test_optimizer_prefers_large_tile_with_high_latency(self):
    target = self.target(dma_latency=100, dma_bandwidth=1000, compute_latency=1, compute_bandwidth=1000)
    choice = optimize_tiles((32,), dtypes.int32, (pack(range(32)), pack([1] * 32)), target,
                            kernel_fn=add_kernel, double_buffer=True)
    self.assertEqual(choice.tile, (32,))
    self.assertLessEqual(choice.cost.total, CostModel.from_target(target).evaluate(
      SimpleTilePlanner(target, (1,), double_buffer=True).plan(
        (32,), dtypes.int32, (pack(range(32)), pack([1] * 32)), add_kernel)).total)

  def test_optimizer_respects_local_memory(self):
    target = self.target(local_memory=3 * 8 * 4 * 2)
    choice = optimize_tiles((32,), dtypes.int32, (pack(range(32)), pack([1] * 32)), target,
                            kernel_fn=add_kernel, double_buffer=True)
    local_bytes = sum(b.nbytes for b in choice.plan.buffers if b.name.startswith("l_"))
    self.assertLessEqual(local_bytes, target.local_memory)
    self.assertLessEqual(choice.tile[0], 8)

  def test_empty_candidates(self):
    target = self.target(local_memory=1)
    with self.assertRaises(PlanError):
      optimize_tiles((32,), dtypes.int32, (pack(range(32)), pack([1] * 32)), target, kernel_fn=add_kernel)

  def test_unused_buffer_shape(self):
    # A plan with no tasks is valid and costs zero.
    self.assertEqual(CostModel().evaluate(DevicePlan()).total, 0)


class TestExtendedCost(unittest.TestCase):
  def target(self, **kw):
    cfg = dict(local_memory=1 << 20, dma_bandwidth=100, dma_latency=10,
               compute_bandwidth=100, compute_latency=5, lock_latency=1, vector_bytes=16,
               l2_line_bytes=16, l2_bandwidth=1000, dma_segment_latency=3)
    cfg.update(kw)
    return TargetProfile(**cfg)

  def test_instruction_estimate(self):
    from tinygrad.dtype import AddrSpace
    from tinygrad.plan import KernelEstimate, estimate_kernel
    from tinygrad.uop.ops import UOp
    a = UOp.param(0, dtypes.int32, (4,), addrspace=AddrSpace.ALU)
    b = UOp.param(1, dtypes.int32, (4,), addrspace=AddrSpace.ALU)
    body = UOp.sink(a + b)
    est = estimate_kernel(body, vector_bytes=16)
    self.assertGreaterEqual(est.vector_ops, 1)
    self.assertGreaterEqual(est.vector_work, 1)
    self.assertEqual(est.vector_utilization, 1.0)
    self.assertEqual(est.work, est.scalar_ops + est.vector_work)
    self.assertIsInstance(est, KernelEstimate)

  def test_segment_and_cache_cost(self):
    from tinygrad.plan import DmaSegment
    plan = DevicePlan(
      target=self.target(),
      buffers=[LocalBuffer("g", dtypes.int32, (16,), AddrSpace.GLOBAL),
               LocalBuffer("out", dtypes.int32, (16,), AddrSpace.GLOBAL)],
      dmas=[DmaOp(1, "g", "out", 32, segments=(DmaSegment(0, 0, 16), DmaSegment(16, 16, 16))),
            DmaOp(2, "g", "out", 32, deps=(1,))],
    )
    cost = CostModel.from_target(plan.target).evaluate(plan)
    self.assertEqual(cost.dma_segments, 3)
    self.assertGreaterEqual(cost.cache_hit_bytes, 0)

    cached = CostModel.from_target(plan.target).evaluate(plan)
    no_cache = CostModel.from_target(plan.target.__class__(**(plan.target.__dict__ | {"l2_bandwidth": 0}))).evaluate(plan)
    self.assertLessEqual(cached.total, no_cache.total)

  def test_prefetch_cost(self):
    target = self.target(prefetch_latency=0, prefetch_bandwidth=10000)
    plain = DevicePlan(target=target, buffers=[LocalBuffer("a", dtypes.int32, (16,), AddrSpace.GLOBAL),
                                               LocalBuffer("b", dtypes.int32, (16,), AddrSpace.GLOBAL)],
                       dmas=[DmaOp(1, "a", "b", 32)])
    pref = DevicePlan(target=target, buffers=plain.buffers, dmas=[DmaOp(1, "a", "b", 32, prefetch=True)])
    self.assertLess(CostModel.from_target(target).evaluate(pref).total,
                    CostModel.from_target(target).evaluate(plain).total)

  def test_jit_aot(self):
    from tinygrad.plan import TileAutotuner, optimize_tiles
    target = self.target(dma_latency=0, compute_latency=0)
    inputs = (pack(range(16)), pack([1] * 16))
    choices = optimize_tiles((16,), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                             candidates=[(4,), (8,)])
    other = optimize_tiles((16,), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                           candidates=[(4,), (8,)])
    self.assertIsNotNone(choices)
    self.assertIsNotNone(other)
    aot = TileAutotuner(target, mode="aot")
    aot.optimize((16,), dtypes.int32, inputs, kernel_fn=add_kernel, candidates=[(4,), (8,)])
    jit = TileAutotuner(target, mode="jit")
    jit.optimize((16,), dtypes.int32, inputs, kernel_fn=add_kernel, candidates=[(4,), (8,)])
    jit.observe((16,), dtypes.int32, inputs, choices, measured=0.01)
    self.assertEqual(jit.optimize((16,), dtypes.int32, inputs, kernel_fn=add_kernel, candidates=[(4,), (8,)]).tile,
                     choices.tile)


class TestNonContiguousSearch(unittest.TestCase):
  def test_candidates_include_cross_axis_split(self):
    from tinygrad.plan import candidate_tiles
    target = TargetProfile(local_memory=1 << 20)
    candidates = candidate_tiles((5, 6), dtypes.int32, target, 2, non_contiguous=True)
    self.assertIn((2, 4), candidates)
    self.assertIn((5, 6), candidates)
    self.assertGreater(len(candidates), 2)

  def test_optimizer_segmented_candidate(self):
    from tinygrad.plan import MockDeviceRuntime, candidate_tiles, optimize_tiles
    target = TargetProfile(local_memory=1 << 20, dma_segment_latency=1,
                           dma_bandwidth=100, dma_latency=0, compute_bandwidth=100, compute_latency=0)
    inputs = (pack(range(64)), pack([1] * 64))
    choice = optimize_tiles((8, 8), dtypes.int32, inputs, target,
                            kernel_fn=add_kernel, non_contiguous=True,
                            candidates=[(2, 4), (8, 8)])
    self.assertEqual(choice.plan.verify(), None)
    self.assertGreater(choice.cost.dma_segments, 0)
    out = MockDeviceRuntime().run(choice.plan)["g_out"].cast("i")
    self.assertEqual(list(out), [x + 1 for x in range(64)])
    self.assertIn((2, 4), candidate_tiles((8, 8), dtypes.int32, target, 2, non_contiguous=True))


class TestAnnealing(unittest.TestCase):
  def test_seeded_anneal_is_reproducible(self):
    target = TargetProfile(local_memory=1 << 20, dma_latency=100, dma_bandwidth=1000,
                           compute_latency=1, compute_bandwidth=1000)
    inputs = (pack(range(32)), pack([1] * 32))
    a = optimize_tiles((32,), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                       search="anneal", seed=11, max_iters=20, restarts=1)
    b = optimize_tiles((32,), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                       search="anneal", seed=11, max_iters=20, restarts=1)
    self.assertEqual(a.tile, b.tile)
    self.assertEqual(a.cost.total, b.cost.total)
    self.assertEqual(a.plan.verify(), None)

  def test_anneal_non_contiguous(self):
    target = TargetProfile(local_memory=1 << 20, dma_segment_latency=1,
                           dma_bandwidth=1000, dma_latency=0, compute_bandwidth=1000, compute_latency=0)
    inputs = (pack(range(64)), pack([1] * 64))
    choice = optimize_tiles((8, 8), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                            non_contiguous=True, search="anneal", seed=3, max_iters=10, restarts=1)
    self.assertEqual(choice.plan.verify(), None)
    self.assertGreater(choice.cost.dma_segments, 0)


class TestBranchAndBound(unittest.TestCase):
  def test_matches_exhaustive(self):
    target = TargetProfile(local_memory=1 << 20, dma_segment_latency=1,
                           dma_bandwidth=100, dma_latency=2, compute_bandwidth=100, compute_latency=1)
    inputs = (pack(range(30)), pack([1] * 30))
    exhaustive = optimize_tiles((5, 6), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                                non_contiguous=True)
    bounded = optimize_tiles((5, 6), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                             non_contiguous=True, search="branch_bound")
    self.assertEqual(bounded.cost.total, exhaustive.cost.total)
    self.assertEqual(bounded.plan.verify(), None)

  def test_deterministic(self):
    target = TargetProfile(local_memory=1 << 20, dma_segment_latency=1,
                           dma_bandwidth=100, dma_latency=2, compute_bandwidth=100, compute_latency=1)
    inputs = (pack(range(30)), pack([1] * 30))
    a = optimize_tiles((5, 6), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                       non_contiguous=True, search="branch_bound")
    b = optimize_tiles((5, 6), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                       non_contiguous=True, search="branch_bound")
    self.assertEqual(a.tile, b.tile)
    self.assertEqual(a.cost.total, b.cost.total)


class TestBeamDP(unittest.TestCase):
  def target(self):
    return TargetProfile(local_memory=1 << 20, dma_segment_latency=1,
                         dma_bandwidth=100, dma_latency=2, compute_bandwidth=100, compute_latency=1)

  def inputs(self):
    return (pack(range(30)), pack([1] * 30))

  def test_beam_matches_exhaustive(self):
    target = self.target()
    exhaustive = optimize_tiles((5, 6), dtypes.int32, self.inputs(), target, kernel_fn=add_kernel,
                                non_contiguous=True)
    beam = optimize_tiles((5, 6), dtypes.int32, self.inputs(), target, kernel_fn=add_kernel,
                          non_contiguous=True, search="beam", beam_width=1000)
    self.assertEqual(beam.cost.total, exhaustive.cost.total)
    self.assertEqual(beam.plan.verify(), None)

  def test_dp_matches_exhaustive(self):
    target = self.target()
    exhaustive = optimize_tiles((5, 6), dtypes.int32, self.inputs(), target, kernel_fn=add_kernel,
                                non_contiguous=True)
    dp = optimize_tiles((5, 6), dtypes.int32, self.inputs(), target, kernel_fn=add_kernel,
                        non_contiguous=True, search="dp", dp_width=1000)
    self.assertEqual(dp.cost.total, exhaustive.cost.total)
    self.assertEqual(dp.plan.verify(), None)

  def test_beam_dp_small_width_valid(self):
    target = self.target()
    for search, kwargs in (("beam", {"beam_width": 2}), ("dp", {"dp_width": 2})):
      choice = optimize_tiles((8, 8), dtypes.int32, (pack(range(64)), pack([1] * 64)), target,
                              kernel_fn=add_kernel, non_contiguous=True, search=search, **kwargs)
      self.assertEqual(choice.plan.verify(), None)


class TestSearchQuality(unittest.TestCase):
  def setUp(self):
    self.target = TargetProfile(local_memory=1 << 20, dma_segment_latency=1,
                                dma_bandwidth=100, dma_latency=2, compute_bandwidth=100, compute_latency=1)
    self.inputs = (pack(range(64)), pack([1] * 64))

  def test_beam_dp_not_better_than_exhaustive(self):
    exhaustive = optimize_tiles((8, 8), dtypes.int32, self.inputs, self.target, kernel_fn=add_kernel,
                                non_contiguous=True)
    beam = optimize_tiles((8, 8), dtypes.int32, self.inputs, self.target, kernel_fn=add_kernel,
                          non_contiguous=True, search="beam", beam_width=8)
    dp = optimize_tiles((8, 8), dtypes.int32, self.inputs, self.target, kernel_fn=add_kernel,
                        non_contiguous=True, search="dp", dp_width=8)
    self.assertGreaterEqual(beam.cost.total, exhaustive.cost.total)
    self.assertGreaterEqual(dp.cost.total, exhaustive.cost.total)
    self.assertEqual(beam.plan.verify(), None)
    self.assertEqual(dp.plan.verify(), None)

  def test_dp_local_memory_frontier(self):
    target = TargetProfile(local_memory=3 * 4 * 4 * 2, dma_bandwidth=100, dma_latency=1,
                           compute_bandwidth=100, compute_latency=1)
    choice = optimize_tiles((16, 16), dtypes.int32, (pack(range(256)), pack([1] * 256)), target,
                            kernel_fn=add_kernel, non_contiguous=True, search="dp", dp_width=8)
    local_bytes = sum(b.nbytes for b in choice.plan.buffers if b.name.startswith("l_"))
    self.assertLessEqual(local_bytes, target.local_memory)


class TestAutoWidth(unittest.TestCase):
  def test_auto_small_matches_exhaustive(self):
    target = TargetProfile(local_memory=1 << 20, dma_segment_latency=1,
                           dma_bandwidth=100, dma_latency=2, compute_bandwidth=100, compute_latency=1)
    inputs = (pack(range(30)), pack([1] * 30))
    exhaustive = optimize_tiles((5, 6), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                                non_contiguous=True)
    auto = optimize_tiles((5, 6), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                          non_contiguous=True, search="auto", auto_exhaustive_limit=64)
    self.assertEqual(auto.cost.total, exhaustive.cost.total)
    self.assertEqual(auto.plan.verify(), None)

  def test_auto_large_valid(self):
    target = TargetProfile(local_memory=1 << 20, dma_segment_latency=1,
                           dma_bandwidth=100, dma_latency=2, compute_bandwidth=100, compute_latency=1)
    inputs = (pack(range(100)), pack([1] * 100))
    auto = optimize_tiles((10, 10), dtypes.int32, inputs, target, kernel_fn=add_kernel,
                          non_contiguous=True, search="auto", auto_exhaustive_limit=8, auto_max_width=16)
    self.assertEqual(auto.plan.verify(), None)
