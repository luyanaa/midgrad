from __future__ import annotations
import concurrent.futures
import threading

from tinygrad.plan.device import DevicePlan, DmaOp, LockOp, KernelTask, BufferRef, Task


def _apply_lock(t: LockOp, locks: dict[int, threading.Lock], tags: set[int]) -> None:
  if t.kind == "acquire":
    locks.setdefault(t.lock_id, threading.Lock()).acquire()
  elif t.kind == "release":
    locks.setdefault(t.lock_id, threading.Lock()).release()
  elif t.kind == "signal":
    tags.add(t.lock_id)
  elif t.kind == "wait":
    if t.lock_id not in tags:
      raise RuntimeError(f"wait on unsignaled tag {t.lock_id}")
  elif t.kind == "barrier":
    pass


class MockDeviceRuntime:
  """Phase 1 executor: buffers are bytearrays, DMA is memcpy, locks are threading.Lock.

  KernelTask.fn is a test-only substitute for a compiled per-tile kernel. Phase 3 replaces it with
  KernelTask.body and the LLVM emitter.
  """

  def __init__(self, parallel: bool = False):
    self.parallel, self.log = parallel, []

  @staticmethod
  def _resolve(ref: BufferRef, bufs: dict[str, bytearray]) -> memoryview:
    if isinstance(ref, str):
      if ref not in bufs:
        raise KeyError(f"unknown buffer {ref!r}")
      return memoryview(bufs[ref])
    if isinstance(ref, (bytes, bytearray)):
      return memoryview(bytes(ref))
    if isinstance(ref, memoryview):
      return ref
    raise TypeError(f"unsupported buffer ref {type(ref).__name__}")

  def _run_task(self, t:Task, bufs:dict[str, bytearray], locks:dict[int, threading.Lock], tags:set[int]) -> None:
    if isinstance(t, DmaOp):
      src_all, dst_all = self._resolve(t.src, bufs), self._resolve(t.dst, bufs)
      for seg in t.iter_segments():
        src, dst = src_all[seg.src_offset:], dst_all[seg.dst_offset:]
        if seg.nbytes > len(src) or seg.nbytes > len(dst):
          raise ValueError(f"dma {t.id} segment copies {seg.nbytes} bytes, src={len(src)} dst={len(dst)}")
        if not t.prefetch: dst[:seg.nbytes] = src[:seg.nbytes]
      if t.tag:
        tags.add(t.tag)
    elif isinstance(t, LockOp):
      _apply_lock(t, locks, tags)
    elif isinstance(t, KernelTask):
      if t.fn is None:
        raise RuntimeError(f"kernel {t.id} has no mock fn")
      t.fn(tuple(self._resolve(n, bufs) for n in t.bufs), t.args)
    else:
      raise TypeError(f"unsupported task {type(t).__name__}")

  def run(self, plan: DevicePlan) -> dict[str, memoryview]:
    plan.verify()
    bufs = {b.name: bytearray(b.nbytes) for b in plan.buffers}
    locks: dict[int, threading.Lock] = {}
    tags: set[int] = set()
    self.log = []

    if not self.parallel:
      for t in plan._topo_order():
        self.log.append(t.id)
        self._run_task(t, bufs, locks, tags)
      return {name: memoryview(buf) for name, buf in bufs.items()}

    tasks = plan._topo_order()
    by_id = {t.id: t for t in tasks}
    remaining = set(by_id)
    completed: set[int] = set()
    busy: set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, len(plan.streams))) as pool:
      running: dict[concurrent.futures.Future, Task] = {}
      while remaining or running:
        started = False
        for t in [t for t in tasks if t.id in remaining]:
          if any(d not in completed for d in t.deps) or t.stream in busy: continue
          remaining.remove(t.id)
          busy.add(t.stream)
          running[pool.submit(self._run_task, t, bufs, locks, tags)] = t
          started = True
        if running:
          done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
          for fut in done:
            t = running.pop(fut)
            fut.result()
            completed.add(t.id)
            busy.remove(t.stream)
            self.log.append(t.id)
        elif not started and remaining:
          raise RuntimeError(f"parallel scheduler cannot make progress; remaining={sorted(remaining)}")
    return {name: memoryview(buf) for name, buf in bufs.items()}


class CompiledDeviceRuntime:
  """Phase 3 executor: real tinygrad Buffers, compiled per-tile KernelTask.body on a device.

  DMA and locks stay host-side for now. The per-tile body is compiled by the normal
  to_program path, so this is the handoff point to the LLVM emitter / CPU renderer.
  """

  def __init__(self, device: str = "CPU", renderer=None):
    self.device, self.renderer = device, renderer
    self.log: list[int] = []
    self._programs: dict[bytes, object] = {}

  def render_source(self, task: KernelTask) -> str:
    if task.body is None:
      raise RuntimeError(f"kernel {task.id} has no body")
    from tinygrad import Device
    from tinygrad.codegen import to_program
    return to_program(task.body, self.renderer or Device[self.device].renderer).src[2].arg

  def _program(self, task: KernelTask):
    if task.body is None:
      raise RuntimeError(f"kernel {task.id} has no body")
    key = task.body.key
    if key not in self._programs:
      from tinygrad import Device
      from tinygrad.codegen import to_program
      from tinygrad.renderer import TinyELF
      prg = to_program(task.body, self.renderer or Device[self.device].renderer)
      self._programs[key] = Device[self.device].runtime(TinyELF.from_program(prg))
    return self._programs[key]

  def run(self, plan: DevicePlan, on_task=None) -> dict[str, memoryview]:
    from tinygrad.device import Buffer, BufferSpec
    plan.verify()
    bufs = {b.name: Buffer(self.device, max(b.nbytes, 1), options=BufferSpec(cpu_access=True)) for b in plan.buffers}
    locks: dict[int, threading.Lock] = {}
    tags: set[int] = set()
    self.log = []

    def view(ref: BufferRef) -> memoryview:
      if isinstance(ref, str):
        return bufs[ref].host.view(fmt="B")
      if isinstance(ref, (bytes, bytearray)):
        return memoryview(bytes(ref))
      if isinstance(ref, memoryview):
        return ref
      raise TypeError(f"unsupported buffer ref {type(ref).__name__}")

    for t in plan._topo_order():
      self.log.append(t.id)
      if isinstance(t, DmaOp):
        src_all, dst_all = view(t.src), view(t.dst)
        for seg in t.iter_segments():
          src, dst = src_all[seg.src_offset:], dst_all[seg.dst_offset:]
          if seg.nbytes > len(src) or seg.nbytes > len(dst):
            raise ValueError(f"dma {t.id} segment copies {seg.nbytes} bytes, src={len(src)} dst={len(dst)}")
          if not t.prefetch: dst[:seg.nbytes] = src[:seg.nbytes]
        if t.tag:
          tags.add(t.tag)
      elif isinstance(t, LockOp):
        _apply_lock(t, locks, tags)
      elif isinstance(t, KernelTask):
        if on_task is not None:
          on_task(t, bufs)
        prog = self._program(t)
        prog(*[bufs[name].get_buf(self.device) for name in t.bufs])
      else:
        raise TypeError(f"unsupported task {type(t).__name__}")

    return {name: buf.host.mv for name, buf in bufs.items()}


class DSPPlanRuntime(CompiledDeviceRuntime):
  """CompiledDeviceRuntime specialized for DSP:LLVM.

  This is the supported plan path for DSP while run_plan/link_linear still rewrites buffer
  devices through the HCQ path. mock=True compiles and runs the qemu Hexagon path.
  """
  def __init__(self, mock: bool | None = None, renderer=None, prefetch: bool | str = False, overlap: bool = False):
    from tinygrad.helpers import Target, getenv
    from tinygrad.runtime.ops_dsp import DSPLLVMRenderer
    self.mock = getenv("MOCKDSP") if mock is None else mock
    if self.mock and not getenv("MOCKDSP"):
      raise RuntimeError("DSPPlanRuntime(mock=True) requires MOCKDSP=1 so DSPDevice opens the mock allocator")
    if prefetch not in (False, True, "tile"):
      raise ValueError(f"prefetch must be False, True, or 'tile', got {prefetch!r}")
    if overlap and not self.mock:
      raise RuntimeError("prefetch overlap is only supported for the mock DSP runtime")
    self.prefetch, self.overlap, self.prefetch_count, self._prefetched, self.prefetch_log = prefetch, overlap, 0, set(), []
    self._prefetch_thread, self._prefetch_error = None, None
    super().__init__("DSP", renderer=renderer or DSPLLVMRenderer(Target("DSP"), mock=self.mock))

  def run(self, plan: DevicePlan) -> dict[str, memoryview]:
    self.prefetch_count, self._prefetched, self.prefetch_log = 0, set(), []
    self._prefetch_thread, self._prefetch_error = None, None
    if self.prefetch == "tile":
      kernels = [t for t in plan._topo_order() if isinstance(t, KernelTask)]
      index = {t.id: i for i, t in enumerate(kernels)}
      if self.overlap:
        def on_task(task: KernelTask, bufs) -> None:
          self._join_prefetch()
          i = index[task.id]
          self._run_prefetch(self._prefetch_task(plan, task, bufs))
          if i + 1 < len(kernels):
            # compile in the main thread; only execute the qemu process in the worker
            jobs = self._prefetch_task(plan, kernels[i+1], bufs)
            self._prefetch_thread = threading.Thread(target=self._prefetch_worker, args=(jobs,), daemon=True)
            self._prefetch_thread.start()
      else:
        def on_task(task: KernelTask, bufs) -> None:
          i = index[task.id]
          self._run_prefetch(self._prefetch_task(plan, task, bufs))
          if i + 1 < len(kernels):
            self._run_prefetch(self._prefetch_task(plan, kernels[i+1], bufs))
      try:
        return super().run(plan, on_task=on_task)
      finally:
        self._join_prefetch()
    if not self.prefetch:
      return super().run(plan)
    prefetched = False
    def on_task(task: KernelTask, bufs) -> None:
      nonlocal prefetched
      if not prefetched:
        prefetched = True
        self._prefetch_inputs(plan, bufs)
    return super().run(plan, on_task=on_task)

  def _prefetch_worker(self, jobs) -> None:
    try:
      self._run_prefetch(jobs)
    except BaseException as e:
      self._prefetch_error = e

  def _join_prefetch(self) -> None:
    if self._prefetch_thread is None: return
    self._prefetch_thread.join()
    self._prefetch_thread = None
    if self._prefetch_error is not None:
      e, self._prefetch_error = self._prefetch_error, None
      raise e

  def _prefetch_inputs(self, plan: DevicePlan, bufs) -> None:
    from tinygrad.dtype import AddrSpace
    jobs = []
    for b in plan.buffers:
      if b.addrspace is AddrSpace.GLOBAL and b.name.startswith("g_in"):
        key = (b.name, 0, b.nbytes)
        if key in self._prefetched: continue
        self._prefetched.add(key)
        jobs.append(self._make_prefetch_job(bufs[b.name], b.dtype, b.nbytes, f"prefetch_{b.name}"))
    self._run_prefetch(jobs)

  def _prefetch_task(self, plan: DevicePlan, task: KernelTask, bufs) -> None:
    from tinygrad.dtype import AddrSpace
    tasks = {t.id: t for t in plan.tasks}
    lbufs = {b.name: b for b in plan.buffers}

    def input_dmas(t: Task):
      for dep in t.deps:
        d = tasks.get(dep)
        if isinstance(d, DmaOp):
          yield d
        elif d is not None:
          yield from input_dmas(d)

    jobs = []
    for d in input_dmas(task):
      if not isinstance(d.src, str): continue
      b = lbufs.get(d.src)
      if b is None or b.addrspace is not AddrSpace.GLOBAL: continue
      key = (d.src, d.src_offset, d.nbytes)
      if key in self._prefetched: continue
      self._prefetched.add(key)
      jobs.append(self._make_prefetch_job(bufs[d.src].view(d.nbytes, d.src_offset), b.dtype, d.nbytes,
                                          f"prefetch_{task.name}_{d.name}"))
    return jobs

  def _make_prefetch_job(self, buf, dtype, nbytes: int, name: str):
    from tinygrad.dtype import AddrSpace
    from tinygrad.uop.ops import KernelInfo, UOp
    param = UOp.param(0, dtype, (nbytes // dtype.itemsize,), addrspace=AddrSpace.GLOBAL)
    body = UOp.sink(param, self.renderer.l2fetch(param, nbytes), arg=KernelInfo(name=name, opts_to_apply=()))
    task = KernelTask(-1, name, body=body, bufs=("",))
    return self._program(task), buf.get_buf(self.device), name

  def _run_prefetch(self, jobs) -> None:
    for prog, buf, name in jobs:
      prog(buf)
      self.prefetch_count += 1
      self.prefetch_log.append(name)


def run_plan(plan: DevicePlan, var_vals: dict[str, int] | None = None) -> UOp:
  """Compile a plan's per-tile kernels and execute it through tinygrad's normal link/run path.

  This bypasses compile_linear's HCQ batching: plan_dma/plan_lock calls are ordinary native calls,
  so lower_and_compile + link_linear + run_linear is the correct path.
  """
  from tinygrad.uop.ops import UOp
  from tinygrad.codegen.compile import lower_and_compile
  from tinygrad.engine.realize import link_linear, run_linear
  linked = link_linear(lower_and_compile(plan.lower()))
  run_linear(linked, var_vals or {})
  return linked
