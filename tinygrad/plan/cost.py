from __future__ import annotations
from dataclasses import dataclass
import itertools
import math
import random
from typing import Literal

from tinygrad.dtype import DType
from tinygrad.helpers import DEBUG, VIZ, ceildiv, prod
from tinygrad.uop.ops import Ops, PatternMatcher, graph_rewrite
from tinygrad.plan.device import DevicePlan, DmaOp, KernelTask, LockOp, PlanError, TargetProfile
from tinygrad.plan.planner import BodyBuilder, SimpleTilePlanner, contiguous_tiles


def report_search(mode:str, shape:tuple[int, ...], choice:TileChoice) -> None:
  """Debug/viz hook shared by all deterministic and stochastic searches."""
  cost = choice.cost
  if DEBUG >= 4:
    print(f"[plan.search] mode={mode} shape={shape} tile={choice.tile} "
          f"total={cost.total:.6g} dma={cost.dma_time:.6g} compute={cost.compute_time:.6g} "
          f"segments={cost.dma_segments} tasks={cost.tasks} "
          f"vector_util={cost.vector_utilization:.3f}")
  if VIZ:
    try:
      graph_rewrite(choice.plan.lower(), PatternMatcher([]), name=f"View {mode} DevicePlan")
    except Exception as e:
      if DEBUG >= 4: print(f"[plan.viz] could not visualize {mode} plan: {e}")


@dataclass(frozen=True)
class KernelEstimate:
  """Instruction-level estimate from the kernel body.

  A vector op occupying N lanes costs ceil(N / vector_lanes) vector instructions.
  `work` is therefore scalar-equivalent instruction work.
  """
  ops: int
  scalar_ops: int
  vector_ops: int
  vector_elements: int
  lane_slots: int
  loads: int
  stores: int
  vector_work: int = 0

  @property
  def work(self) -> float:
    return float(self.scalar_ops + self.vector_work)

  @property
  def vector_utilization(self) -> float:
    return self.vector_elements / self.lane_slots if self.lane_slots else 0.0


@dataclass(frozen=True)
class PlanCost:
  """Resource-aware latency estimate.

  Tasks on one stream serialize; different streams may overlap when dependencies
  allow. The cache fields are aggregate counters for the estimated DmaOps.
  """
  total: float
  dma_time: float
  compute_time: float
  lock_time: float
  dma_bytes: int
  tasks: int
  dma_segments: int = 0
  cache_hit_bytes: int = 0
  kernel_ops: int = 0
  vector_ops: int = 0
  vector_utilization: float = 0.0


@dataclass(frozen=True)
class CostModel:
  """Latency, bandwidth, cache and instruction model for DevicePlan scheduling.

  Bandwidth/rate units are abstract; use one time unit consistently. A zero
  l2_bandwidth disables cache-hit discounts. A zero prefetch_bandwidth falls
  back to normal DMA bandwidth.
  """
  dma_bandwidth: float = 1.0
  dma_latency: float = 0.0
  dma_segment_latency: float = 0.0
  compute_bandwidth: float = 1.0
  compute_latency: float = 0.0
  kernel_launch_latency: float = 0.0
  lock_latency: float = 0.0
  vector_bytes: int = 1
  l2_line_bytes: int = 64
  l2_bytes: int = 0
  l2_bandwidth: float = 0.0
  prefetch_latency: float = 0.0
  prefetch_bandwidth: float = 0.0

  @classmethod
  def from_target(cls, target:TargetProfile) -> CostModel:
    return cls(dma_bandwidth=target.dma_bandwidth, dma_latency=target.dma_latency,
               dma_segment_latency=target.dma_segment_latency,
               compute_bandwidth=target.compute_bandwidth, compute_latency=target.compute_latency,
               kernel_launch_latency=target.kernel_launch_latency, lock_latency=target.lock_latency, vector_bytes=target.vector_bytes,
               l2_line_bytes=target.l2_line_bytes, l2_bytes=target.l2_bytes, l2_bandwidth=target.l2_bandwidth,
               prefetch_latency=target.prefetch_latency, prefetch_bandwidth=target.prefetch_bandwidth)

  def dma_cost(self, nbytes:int, segments:int=1, hit_bytes:int=0, prefetch:bool=False) -> float:
    setup = self.dma_latency + self.dma_segment_latency * max(1, segments)
    if prefetch:
      bandwidth = self.prefetch_bandwidth or self.dma_bandwidth
      setup += self.prefetch_latency
      hit_bytes = 0
    else:
      bandwidth = self.dma_bandwidth
    if bandwidth <= 0: return float("inf")
    hit_bytes = max(0, min(nbytes, hit_bytes))
    miss_bytes = nbytes - hit_bytes
    hit_bandwidth = self.l2_bandwidth if self.l2_bandwidth > 0 else bandwidth
    return setup + hit_bytes / hit_bandwidth + miss_bytes / bandwidth

  def kernel_cost(self, numel:int, body=None) -> float:
    if self.compute_bandwidth <= 0: return float("inf")
    work = estimate_kernel(body, self.vector_bytes).work if body is not None else numel
    return self.kernel_launch_latency + self.compute_latency + work / self.compute_bandwidth

  def evaluate(self, plan:DevicePlan) -> PlanCost:
    bufs = {b.name: b for b in plan.buffers}
    finish: dict[int, float] = {}
    resource_free: dict[str, float] = {}
    dma_time = compute_time = lock_time = 0.0
    dma_bytes = dma_segments = cache_hit_bytes = 0
    kernel_ops = vector_ops = 0
    vector_elements = lane_slots = 0
    cache: set[tuple[object, int]] = set()

    for task in plan._topo_order():
      ready = max((finish[d] for d in task.deps), default=0.0)
      start = max(ready, resource_free.get(task.stream, 0.0))
      if isinstance(task, DmaOp):
        hit_bytes = 0
        if self.l2_bandwidth > 0 and isinstance(task.src, str):
          line = max(1, self.l2_line_bytes)
          for seg in task.iter_segments():
            first, last = seg.src_offset // line, (seg.src_offset + seg.nbytes - 1) // line
            for line_no in range(first, last + 1):
              key = (task.src, line_no)
              if key in cache:
                hit_bytes += line
              else:
                cache.add(key)
          hit_bytes = min(task.nbytes, hit_bytes)
          cache_hit_bytes += hit_bytes
          if self.l2_bytes:
            while len(cache) * line > self.l2_bytes:
              cache.pop()
        duration = self.dma_cost(task.nbytes, task.segment_count, hit_bytes, task.prefetch)
        dma_time += duration
        dma_bytes += task.nbytes
        dma_segments += task.segment_count
      elif isinstance(task, KernelTask):
        numel = max((prod(bufs[n].shape) for n in task.bufs if n in bufs), default=1)
        estimate = estimate_kernel(task.body, self.vector_bytes) if task.body is not None else None
        duration = self.kernel_cost(numel, task.body)
        compute_time += duration
        if estimate is not None:
          kernel_ops += estimate.ops
          vector_ops += estimate.vector_ops
          vector_elements += estimate.vector_elements
          lane_slots += estimate.lane_slots
      elif isinstance(task, LockOp):
        duration = self.lock_latency
        lock_time += duration
      else:
        raise TypeError(f"unsupported task {type(task).__name__}")
      finish[task.id] = start + duration
      resource_free[task.stream] = finish[task.id]

    total = max(finish.values(), default=0.0)
    utilization = vector_elements / lane_slots if lane_slots else 0.0
    return PlanCost(total, dma_time, compute_time, lock_time, dma_bytes, len(plan.tasks),
                    dma_segments, cache_hit_bytes, kernel_ops, vector_ops, utilization)


_ESTIMATE_SKIP = frozenset({Ops.NOOP, Ops.CONST, Ops.PARAM, Ops.SINK, Ops.RANGE, Ops.END, Ops.BACKEDGE,
                            Ops.AFTER, Ops.IF, Ops.ENDIF, Ops.BARRIER})


def estimate_kernel(body, vector_bytes:int=1) -> KernelEstimate:
  """Count instructions and vector lane utilization in a kernel UOp body."""
  if body is None: return KernelEstimate(0, 0, 0, 0, 0, 0, 0)
  ops = scalar_ops = vector_ops = vector_elements = lane_slots = loads = stores = vector_work = 0
  for u in body.toposort():
    if u.op in _ESTIMATE_SKIP or u.dtype is None: continue
    ops += 1
    if u.op is Ops.LOAD: loads += 1
    if u.op is Ops.STORE: stores += 1
    if u.op in (Ops.CALL, Ops.WMMA) and u.dtype.itemsize == 0: continue
    lanes = max(1, vector_bytes // max(1, u.dtype.itemsize))
    n = u.max_numel()
    if n > 1:
      vector_ops += 1
      vector_elements += n
      vector_work += ceildiv(n, lanes)
      lane_slots += ceildiv(n, lanes) * lanes
    else:
      scalar_ops += 1
  return KernelEstimate(ops, scalar_ops, vector_ops, vector_elements, lane_slots, loads, stores, vector_work)


@dataclass(frozen=True)
class TileChoice:
  tile: tuple[int, ...]
  plan: DevicePlan
  cost: PlanCost


@dataclass(frozen=True)
class TuneSample:
  choice: TileChoice
  measured: float


def candidate_tiles(shape:tuple[int, ...], dtype:DType, target:TargetProfile, n_inputs:int,
                    double_buffer:bool=False, non_contiguous:bool=False,
                    max_candidates:int|None=4096) -> list[tuple[int, ...]]:
  """Tile candidates.

  The contiguous mode splits only the leading axis. The non-contiguous mode
  searches all axis splits when the full product is small, and falls back to
  single-axis splits when the shape is large.
  """
  if not shape or any(s <= 0 for s in shape): raise PlanError(f"shape must be non-empty and positive, got {shape}")
  if n_inputs <= 0: raise PlanError("at least one input is required")
  if max_candidates is not None and max_candidates <= 0: raise PlanError("max_candidates must be positive")
  n_sets = 2 if double_buffer else 1
  def fits(tile:tuple[int, ...]) -> bool:
    local_bytes = prod(tile) * dtype.itemsize * (n_inputs + 1) * n_sets
    return not target.local_memory or local_bytes <= target.local_memory

  if not non_contiguous:
    trailing = shape[1:]
    ret = [(leading,) + trailing for leading in range(1, shape[0] + 1)]
    return [tile for tile in ret if fits(tile)]

  total = prod(shape)
  tiles: list[tuple[int, ...]] = []
  if max_candidates is None or total <= max_candidates:
    tiles = list(itertools.product(*(range(1, s + 1) for s in shape)))
  else:
    # Deterministic bounded fallback: full tile + every single-axis split.
    seen = {shape}
    tiles.append(shape)
    for axis, size in enumerate(shape):
      for v in range(1, size + 1):
        tile = shape[:axis] + (v,) + shape[axis+1:]
        if tile not in seen:
          seen.add(tile)
          tiles.append(tile)
    if max_candidates is not None and len(tiles) > max_candidates:
      step = max(1, len(tiles) // max_candidates)
      tiles = tiles[::step][:max_candidates]
  return [tile for tile in tiles if fits(tile)]


def _tile_fits(shape:tuple[int, ...], dtype:DType, target:TargetProfile, n_inputs:int,
               double_buffer:bool, tile:tuple[int, ...]) -> bool:
  if len(tile) != len(shape) or any(t <= 0 or t > s for t, s in zip(tile, shape)): return False
  n_sets = 2 if double_buffer else 1
  local_bytes = prod(tile) * dtype.itemsize * (n_inputs + 1) * n_sets
  return not target.local_memory or local_bytes <= target.local_memory


def _build_choice(shape, dtype, inputs, target, tile, *, kernel_fn, kernel_name, kernel_body,
                  double_buffer, non_contiguous, model) -> TileChoice:
  segmented = non_contiguous or not contiguous_tiles(shape, tile)
  plan = SimpleTilePlanner(target, tile, double_buffer, segmented=segmented).plan(
    shape, dtype, inputs, kernel_fn=kernel_fn, kernel_name=kernel_name, kernel_body=kernel_body,
  )
  return TileChoice(tile, plan, model.evaluate(plan))


def optimize_tiles(shape:tuple[int, ...], dtype:DType, inputs:tuple[bytes, ...], target:TargetProfile, *,
                   kernel_fn=None, kernel_name:str="kernel", kernel_body:BodyBuilder|None=None,
                   double_buffer:bool=False, cost_model:CostModel|None=None,
                   candidates:list[tuple[int, ...]]|None=None,
                   non_contiguous:bool=False, search:Literal["exhaustive", "anneal", "branch_bound", "beam", "dp", "auto"]="exhaustive",
                   seed:int|None=None, max_iters:int=256, restarts:int=2,
                   beam_width:int=16, dp_width:int=64,
                   auto_exhaustive_limit:int=64, auto_max_width:int=64,
                   initial_temp:float|None=None, cooling:float=0.95) -> TileChoice:
  """Choose a tile with exhaustive search or seeded simulated annealing.

  The anneal search is for large shapes where enumerating every axis split is
  too expensive. It is deterministic for a fixed seed, but intentionally not
  guaranteed to find the global optimum.
  """
  if search not in ("exhaustive", "anneal", "branch_bound", "beam", "dp", "auto"):
    raise PlanError(f"unknown search mode {search!r}")
  if search == "auto":
    return auto_tiles(shape, dtype, inputs, target,
                      kernel_fn=kernel_fn, kernel_name=kernel_name, kernel_body=kernel_body,
                      double_buffer=double_buffer, cost_model=cost_model, candidates=candidates,
                      non_contiguous=non_contiguous, auto_exhaustive_limit=auto_exhaustive_limit,
                      auto_max_width=auto_max_width)
  if search == "beam":
    return beam_search_tiles(shape, dtype, inputs, target,
                             kernel_fn=kernel_fn, kernel_name=kernel_name, kernel_body=kernel_body,
                             double_buffer=double_buffer, cost_model=cost_model, candidates=candidates,
                             non_contiguous=non_contiguous, beam_width=beam_width)
  if search == "dp":
    return dp_tiles(shape, dtype, inputs, target,
                    kernel_fn=kernel_fn, kernel_name=kernel_name, kernel_body=kernel_body,
                    double_buffer=double_buffer, cost_model=cost_model,
                    non_contiguous=non_contiguous, dp_width=dp_width)
  if search == "branch_bound":
    return branch_bound_tiles(shape, dtype, inputs, target,
                              kernel_fn=kernel_fn, kernel_name=kernel_name, kernel_body=kernel_body,
                              double_buffer=double_buffer, cost_model=cost_model, candidates=candidates,
                              non_contiguous=non_contiguous)
  if search == "anneal":
    return anneal_tiles(shape, dtype, inputs, target,
                        kernel_fn=kernel_fn, kernel_name=kernel_name, kernel_body=kernel_body,
                        double_buffer=double_buffer, cost_model=cost_model, candidates=candidates,
                        non_contiguous=non_contiguous, seed=seed, max_iters=max_iters,
                        restarts=restarts, initial_temp=initial_temp, cooling=cooling)

  if candidates is None:
    candidates = candidate_tiles(shape, dtype, target, len(inputs), double_buffer, non_contiguous)
  if not candidates:
    raise PlanError("no tile candidate fits the target local memory")

  model = cost_model or CostModel.from_target(target)
  best: TileChoice|None = None
  for tile in candidates:
    try:
      choice = _build_choice(shape, dtype, inputs, target, tile, kernel_fn=kernel_fn,
                             kernel_name=kernel_name, kernel_body=kernel_body,
                             double_buffer=double_buffer, non_contiguous=non_contiguous, model=model)
    except PlanError:
      continue
    if best is None or (choice.cost.total, len(choice.plan.tasks), tile) < (best.cost.total, len(best.plan.tasks), best.tile):
      best = choice
  if best is None:
    raise PlanError("no tile candidate produced a valid plan")
  report_search("exhaustive", shape, best)
  return best


def lower_bound(shape:tuple[int, ...], dtype:DType, inputs:tuple[bytes, ...], target:TargetProfile,
                tile:tuple[int, ...], model:CostModel, double_buffer:bool=False) -> float:
  """Safe lower bound on the DevicePlan critical path for one tile shape."""
  n_tiles = prod(ceildiv(s, t) for s, t in zip(shape, tile))
  n_inputs = len(inputs)
  n_dma = n_tiles * (n_inputs + 1) + n_inputs
  total_bytes = (2 * n_inputs + 1) * prod(shape) * dtype.itemsize
  dma_bw = max(model.dma_bandwidth, model.l2_bandwidth if model.l2_bandwidth > 0 else 0.0)
  if dma_bw <= 0: return float("inf")
  dma_time = n_dma * (model.dma_latency + model.dma_segment_latency) + total_bytes / dma_bw
  compute_time = n_tiles * (model.kernel_launch_latency + model.compute_latency + model.lock_latency)
  return max(dma_time, compute_time)


def branch_bound_tiles(shape:tuple[int, ...], dtype:DType, inputs:tuple[bytes, ...], target:TargetProfile, *,
                       kernel_fn=None, kernel_name:str="kernel", kernel_body:BodyBuilder|None=None,
                       double_buffer:bool=False, cost_model:CostModel|None=None,
                       candidates:list[tuple[int, ...]]|None=None,
                       non_contiguous:bool=False) -> TileChoice:
  """Deterministic branch-and-bound over the bounded tile candidate set.

  Candidates are cheaply lower-bounded first; a full DevicePlan is built only
  when the lower bound cannot beat the current best. The lower bound is a
  resource-path bound, so pruning never removes the true best plan.
  """
  if candidates is None:
    candidates = candidate_tiles(shape, dtype, target, len(inputs), double_buffer, non_contiguous)
  if not candidates:
    raise PlanError("no tile candidate fits the target local memory")
  model = cost_model or CostModel.from_target(target)
  seen: set[tuple[int, ...]] = set()
  entries: list[tuple[float, int, tuple[int, ...]]] = []
  for tile in candidates:
    if tile in seen or not _tile_fits(shape, dtype, target, len(inputs), double_buffer, tile): continue
    seen.add(tile)
    n_tiles = prod(ceildiv(s, t) for s, t in zip(shape, tile))
    entries.append((lower_bound(shape, dtype, inputs, target, tile, model, double_buffer), n_tiles, tile))
  entries.sort()
  best: TileChoice|None = None
  for lb, _, tile in entries:
    if best is not None and lb > best.cost.total + 1e-12:
      break
    try:
      choice = _build_choice(shape, dtype, inputs, target, tile, kernel_fn=kernel_fn,
                             kernel_name=kernel_name, kernel_body=kernel_body,
                             double_buffer=double_buffer, non_contiguous=non_contiguous, model=model)
    except PlanError:
      continue
    if best is None or (choice.cost.total, len(choice.plan.tasks), tile) < (best.cost.total, len(best.plan.tasks), best.tile):
      best = choice
  if best is None:
    raise PlanError("branch-and-bound found no valid tile")
  report_search("branch_bound", shape, best)
  return best


def beam_search_tiles(shape:tuple[int, ...], dtype:DType, inputs:tuple[bytes, ...], target:TargetProfile, *,
                      kernel_fn=None, kernel_name:str="kernel", kernel_body:BodyBuilder|None=None,
                      double_buffer:bool=False, cost_model:CostModel|None=None,
                      candidates:list[tuple[int, ...]]|None=None, non_contiguous:bool=False,
                      beam_width:int=16) -> TileChoice:
  """Deterministic lower-bound beam over the candidate set."""
  if beam_width <= 0: raise PlanError("beam_width must be positive")
  if candidates is None:
    candidates = candidate_tiles(shape, dtype, target, len(inputs), double_buffer, non_contiguous)
  if not candidates: raise PlanError("no tile candidate fits the target local memory")
  model = cost_model or CostModel.from_target(target)
  entries = []
  seen = set()
  for tile in candidates:
    if tile in seen or not _tile_fits(shape, dtype, target, len(inputs), double_buffer, tile): continue
    seen.add(tile)
    entries.append((lower_bound(shape, dtype, inputs, target, tile, model, double_buffer), tile))
  entries.sort(key=lambda x: (x[0], x[1]))
  best: TileChoice|None = None
  for _, tile in entries[:beam_width]:
    try:
      choice = _build_choice(shape, dtype, inputs, target, tile, kernel_fn=kernel_fn,
                             kernel_name=kernel_name, kernel_body=kernel_body,
                             double_buffer=double_buffer, non_contiguous=non_contiguous, model=model)
    except PlanError:
      continue
    if best is None or (choice.cost.total, len(choice.plan.tasks), tile) < (best.cost.total, len(best.plan.tasks), best.tile):
      best = choice
  if best is None: raise PlanError("beam search found no valid tile")
  report_search("beam", shape, best)
  return best


def dp_tiles(shape:tuple[int, ...], dtype:DType, inputs:tuple[bytes, ...], target:TargetProfile, *,
             kernel_fn=None, kernel_name:str="kernel", kernel_body:BodyBuilder|None=None,
             double_buffer:bool=False, cost_model:CostModel|None=None,
             non_contiguous:bool=False, dp_width:int=64) -> TileChoice:
  """Width-limited dynamic programming over axis tile sizes.

  The frontier stores partial tile tuples, pruned by a lower bound computed by
  filling unassigned axes with the full shape. With a sufficiently large
  dp_width this becomes exact; with a small width it is a deterministic DP/beam
  hybrid that avoids enumerating the full Cartesian space.
  """
  if dp_width <= 0: raise PlanError("dp_width must be positive")
  if not shape or any(s <= 0 for s in shape): raise PlanError("shape must be non-empty and positive")
  model = cost_model or CostModel.from_target(target)
  states: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]
  for axis, size in enumerate(shape):
    choices = range(1, size + 1) if (non_contiguous or axis == 0) else (size,)
    nxt: list[tuple[float, tuple[int, ...]]] = []
    for _, partial in states:
      for value in choices:
        tile = partial + (value,)
        # A partial tile only needs to be pruned if even the smallest possible
        # completion (all remaining axes at 1) cannot fit local memory.
        min_tile = tile + (1,) * (len(shape) - len(tile))
        if not _tile_fits(shape, dtype, target, len(inputs), double_buffer, min_tile): continue
        full = tile + shape[axis+1:]
        nxt.append((lower_bound(shape, dtype, inputs, target, full, model, double_buffer), tile))
    nxt.sort(key=lambda x: (x[0], x[1]))
    states = nxt[:dp_width]
  best: TileChoice|None = None
  for _, tile in states:
    if not _tile_fits(shape, dtype, target, len(inputs), double_buffer, tile): continue
    try:
      choice = _build_choice(shape, dtype, inputs, target, tile, kernel_fn=kernel_fn,
                             kernel_name=kernel_name, kernel_body=kernel_body,
                             double_buffer=double_buffer, non_contiguous=non_contiguous, model=model)
    except PlanError:
      continue
    if best is None or (choice.cost.total, len(choice.plan.tasks), tile) < (best.cost.total, len(best.plan.tasks), best.tile):
      best = choice
  if best is None: raise PlanError("DP search found no valid tile")
  report_search("dp", shape, best)
  return best


def anneal_tiles(shape:tuple[int, ...], dtype:DType, inputs:tuple[bytes, ...], target:TargetProfile, *,
                 kernel_fn=None, kernel_name:str="kernel", kernel_body:BodyBuilder|None=None,
                 double_buffer:bool=False, cost_model:CostModel|None=None,
                 candidates:list[tuple[int, ...]]|None=None, non_contiguous:bool=False,
                 seed:int|None=None, max_iters:int=256, restarts:int=2,
                 initial_temp:float|None=None, cooling:float=0.95) -> TileChoice:
  """Seeded simulated annealing over tile shapes.

  This is useful when the Cartesian candidate space is too large. It still
  respects the same validity constraints as exhaustive search.
  """
  if max_iters < 0 or restarts <= 0: raise PlanError("max_iters must be >= 0 and restarts must be positive")
  if not shape or any(s <= 0 for s in shape): raise PlanError("shape must be non-empty and positive")
  model = cost_model or CostModel.from_target(target)
  rng = random.Random(seed)
  cache: dict[tuple[int, ...], TileChoice] = {}
  failures: list[Exception] = []

  def evaluate(tile:tuple[int, ...]) -> TileChoice|None:
    if not _tile_fits(shape, dtype, target, len(inputs), double_buffer, tile): return None
    if tile in cache: return cache[tile]
    try:
      choice = _build_choice(shape, dtype, inputs, target, tile, kernel_fn=kernel_fn,
                             kernel_name=kernel_name, kernel_body=kernel_body,
                             double_buffer=double_buffer, non_contiguous=non_contiguous, model=model)
    except PlanError as e:
      failures.append(e)
      return None
    cache[tile] = choice
    return choice

  starts: list[tuple[int, ...]] = []
  for tile in (candidates or [])[:16]:
    if tile not in starts: starts.append(tile)
  for tile in (shape, (1,) * len(shape)):
    if tile not in starts: starts.append(tile)

  def random_start() -> tuple[int, ...]|None:
    for _ in range(128):
      tile = tuple(rng.randint(1, s) for s in shape)
      if evaluate(tile) is not None: return tile
    return None

  initial = [c for c in (evaluate(t) for t in starts) if c is not None]
  best = min(initial, key=lambda c: c.cost.total) if initial else None
  for restart in range(max(1, restarts)):
    if restart == 0 and initial:
      tile, current = best.tile, best
    else:
      tile = random_start() or (best.tile if best is not None else None)
      current = evaluate(tile) if tile is not None else None
    if tile is None or current is None: continue
    if best is None or current.cost.total < best.cost.total: best = current
    temp = initial_temp if initial_temp is not None else max(1e-9, current.cost.total * 0.1)
    for _ in range(max_iters):
      nxt = list(tile)
      axis = rng.randrange(len(shape))
      if rng.random() < 0.5:
        nxt[axis] = max(1, min(shape[axis], nxt[axis] + rng.choice((-1, 1))))
      else:
        nxt[axis] = rng.randint(1, shape[axis])
      candidate = evaluate(tuple(nxt))
      if candidate is None: continue
      delta = candidate.cost.total - current.cost.total
      if delta <= 0 or (temp > 0 and rng.random() < math.exp(-delta / temp)):
        tile, current = candidate.tile, candidate
        if best is None or current.cost.total < best.cost.total: best = current
      temp *= cooling
  if best is None:
    if failures: raise failures[-1]
    raise PlanError("annealing found no valid tile")
  report_search("anneal", shape, best)
  return best


def tune_key(shape:tuple[int, ...], dtype:DType, n_inputs:int, double_buffer:bool,
             non_contiguous:bool=False) -> tuple:
  return (shape, dtype, n_inputs, double_buffer, non_contiguous)


def auto_tiles(shape:tuple[int, ...], dtype:DType, inputs:tuple[bytes, ...], target:TargetProfile, *,
               kernel_fn=None, kernel_name:str="kernel", kernel_body:BodyBuilder|None=None,
               double_buffer:bool=False, cost_model:CostModel|None=None,
               candidates:list[tuple[int, ...]]|None=None, non_contiguous:bool=False,
               auto_exhaustive_limit:int=64, auto_max_width:int=64) -> TileChoice:
  """Deterministic width auto-tuning for beam/DP.

  Small candidate sets stay exact. Larger sets use doubling beam/DP widths and
  return the best plan seen, bounded by auto_max_width.
  """
  if auto_exhaustive_limit <= 0 or auto_max_width <= 0:
    raise PlanError("auto_exhaustive_limit and auto_max_width must be positive")
  if candidates is None:
    candidates = candidate_tiles(shape, dtype, target, len(inputs), double_buffer, non_contiguous)
  if not candidates: raise PlanError("no tile candidate fits the target local memory")
  if len(candidates) <= auto_exhaustive_limit:
    return optimize_tiles(shape, dtype, inputs, target, kernel_fn=kernel_fn, kernel_name=kernel_name,
                          kernel_body=kernel_body, double_buffer=double_buffer, cost_model=cost_model,
                          candidates=candidates, non_contiguous=non_contiguous, search="exhaustive")
  model = cost_model or CostModel.from_target(target)
  best: TileChoice|None = None
  width = 1
  while True:
    w = min(width, len(candidates), auto_max_width)
    for search, fn in (("beam", beam_search_tiles), ("dp", dp_tiles)):
      try:
        if search == "beam":
          choice = fn(shape, dtype, inputs, target, kernel_fn=kernel_fn, kernel_name=kernel_name,
                      kernel_body=kernel_body, double_buffer=double_buffer, cost_model=model,
                      candidates=candidates, non_contiguous=non_contiguous, beam_width=w)
        else:
          choice = fn(shape, dtype, inputs, target, kernel_fn=kernel_fn, kernel_name=kernel_name,
                      kernel_body=kernel_body, double_buffer=double_buffer, cost_model=model,
                      non_contiguous=non_contiguous, dp_width=w)
      except PlanError:
        continue
      if best is None or (choice.cost.total, len(choice.plan.tasks), choice.tile) < (best.cost.total, len(best.plan.tasks), best.tile):
        best = choice
    if w >= len(candidates) or w >= auto_max_width: break
    width *= 2
  if best is None: raise PlanError("auto search found no valid tile")
  report_search("auto", shape, best)
  return best


class TileAutotuner:
  """AOT/JIT policy.

  AOT builds a static plan from the cost model. JIT reuses measured samples for the
  same shape/dtype/input-count/double-buffer key; until a sample exists it falls
  back to AOT. Measurements are deliberately kept outside the cost model so a
  device-specific calibration cannot silently change unrelated plans.
  """
  def __init__(self, target:TargetProfile, mode:Literal["aot", "jit"]="aot", cost_model:CostModel|None=None,
               search:Literal["exhaustive", "anneal", "branch_bound", "beam", "dp", "auto"]="exhaustive"):
    if mode not in ("aot", "jit"): raise ValueError(f"mode must be 'aot' or 'jit', got {mode!r}")
    if search not in ("exhaustive", "anneal", "branch_bound", "beam", "dp", "auto"): raise ValueError(f"search must be exhaustive, anneal, branch_bound, beam, dp, or auto, got {search!r}")
    self.target, self.mode, self.cost_model, self.search = target, mode, cost_model or CostModel.from_target(target), search
    self.samples: dict[tuple, list[TuneSample]] = {}

  def optimize(self, shape:tuple[int, ...], dtype:DType, inputs:tuple[bytes, ...], **kwargs) -> TileChoice:
    key = tune_key(shape, dtype, len(inputs), kwargs.get("double_buffer", False), kwargs.get("non_contiguous", False))
    samples = self.samples.get(key, [])
    if self.mode == "jit" and samples:
      choice = min(samples, key=lambda s: s.measured).choice
      report_search(f"jit:{self.search}", shape, choice)
      return choice
    return optimize_tiles(shape, dtype, inputs, self.target, cost_model=self.cost_model,
                          search=self.search, **kwargs)

  def observe(self, shape:tuple[int, ...], dtype:DType, inputs:tuple[bytes, ...], choice:TileChoice,
              measured:float, double_buffer:bool=False, non_contiguous:bool=False) -> None:
    key = tune_key(shape, dtype, len(inputs), double_buffer, non_contiguous)
    self.samples.setdefault(key, []).append(TuneSample(choice, measured))
