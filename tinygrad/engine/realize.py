from __future__ import annotations
from typing import cast, Iterator, Any, Sequence
import decimal, struct
from dataclasses import dataclass, replace, field
from tinygrad.helpers import colored, DEBUG, GlobalCounters, ansipad, Context, to_tuple, unwrap, dedup, pluralize, panic, to_name
from tinygrad.helpers import time_to_str, PROFILE, ProfilePointEvent, cpu_events, perf_counter_us, cpu_profile
from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat, sym_infer, GroupOp, graph_rewrite, exec_alu, rewrite_group
from tinygrad.device import Device, Buffer, ProfileGraphEntry, HOST_DEVS, BufferSpec, Compiled, HCQ_RUNTIME_DEV
from tinygrad.dtype import AddrSpace, dtypes, truncate
from tinygrad.renderer import TinyELF
from tinygrad.codegen import to_program
from tinygrad.codegen.compile import compile_linear
from tinygrad.codegen.hcq2 import unwrap_view, unwrap_lane, get_call_arg_uops, get_call_outs_ins, get_call_name, estimate_uop

# **************** Helpers ****************

def get_call_kernels(call:UOp) -> list[tuple[str, UOp, tuple|None]]:
  if call.arg.hcq is not None: # the submitter itself, then every kernel it enqueues
    kernels:list[tuple[str, UOp, tuple|None]] = [(Device[call.arg.hcq.device[0]].host, call, None)]
    return kernels + [(d, call, (name, estimates, key, bufs, io)) for d,name,estimates,_,key,bufs,io in call.arg.hcq.kernels]
  ast = call.body
  if ast.op is Ops.NATIVE and (ast.arg.code == "validate" or ast.arg.code.startswith("plan_")): return []
  return [(d, call, None) for d in to_tuple(call.device if ast.op is Ops.STORE else get_call_arg_uops(call)[0].device)]

# **************** Stat ****************

first_run_cache:set[bytes] = set()
def track_stats(ctx:ExecContext, call:UOp, st:decimal.Decimal, ets:list[float|None]):
  if ctx.update_stats:
    is_hcq = call.arg.hcq is not None
    estimates, n = estimate_uop(call), 1 if is_hcq else len(get_call_kernels(call))
    GlobalCounters.kernel_count += len(call.arg.hcq.kernels) if is_hcq else n
    GlobalCounters.global_ops += n*sym_infer(estimates.ops, ctx.var_vals)
    GlobalCounters.global_mem += n*sym_infer(estimates.mem, ctx.var_vals)
    GlobalCounters.time_sum_s += sum(et for et in ets if et is not None)
  if DEBUG < 2 and not PROFILE: return

  kernels = get_call_kernels(call) # everything below is the per kernel display: exec events for the profiler and DEBUG=2 lines
  args = [] if call.arg.hcq is not None else get_call_arg_uops(call)
  if args and call.body.op is Ops.PROGRAM: args = [call.src[1+g] for g in call.body.arg.globals]
  for i, (device, kcall, stats) in enumerate(kernels):
    et = ets[i] if i < len(ets) else None
    bufs = [_buffer(b, ctx.input_uops) for b in args] if stats is None else [cast(Buffer, ctx.input_uops[s].buffer) for s in stats[3]]
    display_name, estimates, key = (get_call_name(kcall, bufs, ctx.var_vals), estimate_uop(kcall), kcall.body.key) if stats is None else stats[:3]
    op_est, mem_est, lds_est = (sym_infer(x, ctx.var_vals) for x in (estimates.ops, estimates.mem, estimates.lds))
    if PROFILE: # backdate the event to the start of the call, the viz matches a device range with the exec event before it
      outputs, inputs = get_call_outs_ins(kcall) if stats is None else stats[4]
      cpu_events.append(ProfilePointEvent(device, "exec", len(cpu_events), {"program": key, "estimates": (op_est, mem_est, lds_est),
        "bufs": [b.trace_num for b in bufs], "name": display_name, "outputs": outputs, "inputs": inputs}, ts=st))
    if DEBUG < (3 if stats is None and call.arg.hcq is not None else 2) or not ctx.update_stats: continue
    if et is None and not (call.arg.hcq is not None and call.arg.hcq.skip_wait):
      Device[device].synchronize()
      et, st = float(perf_counter_us() - st)*1e-6, perf_counter_us()
      GlobalCounters.time_sum_s += et

    header_color = 'magenta' if ctx.jit else ('green' if key not in first_run_cache else None)
    ptm = colored(time_to_str(et, w=9), "yellow" if et > 0.01 else None) if et is not None else ""
    flops, membw, ldsbw = op_est/(et or 1e-20), mem_est/(et or 1e-20), lds_est/(et or 1e-20)
    flops_str = f"{flops*1e-9:7.0f} GFLOPS" if flops < 1e14 else colored(f"{flops*1e-12:7.0f} TFLOPS", 'green')
    mem_str = f"{membw*1e-9:4.0f}|{ldsbw*1e-9:<6.0f} GB/s" if membw < 1e13 and ldsbw < 1e15 else \
      colored(f"{membw*1e-12:4.0f}|{ldsbw*1e-12:<6.0f} TB/s", 'green')
    print(f"{colored(f'*** {device[:7]:7s} {GlobalCounters.kernel_count:4d}', header_color)}"+
      f" {ansipad(display_name, 46)} arg {len(bufs):2d} mem {GlobalCounters.mem_used/1e9:6.2f} GB"+
      ("" if et is None else f" tm {ptm}/{GlobalCounters.time_sum_s*1e3:9.2f}ms ({flops_str} {mem_str})"))
    first_run_cache.add(key)

# **************** runtime cache ****************

runtime_cache: dict[tuple[bytes, str], Any] = {}
def get_runtime(device:str, ast:UOp, cache=True):
  if (runtime:=runtime_cache.get(key:=(ast.key, device))) is None:
    links = {call.body.src[0].arg.function_name:get_runtime(device, call.body, cache)
             for call in ast.src[1].src if call.op is Ops.CALL and call.body.op is Ops.PROGRAM}
    runtime = Device[device].runtime(TinyELF.from_program(ast), links=links)
    if cache: runtime_cache[key] = runtime
  return runtime

# **************** run linear ****************

capturing: list = []  # put classes with an add_export method in here

@dataclass
class ExecContext:
  var_vals: dict[str, int] = field(default_factory=dict)
  input_uops: tuple[UOp, ...] = ()
  update_stats: bool = True
  jit: bool = False
  wait: bool = False
  timeout: int|None = None
  cache: bool = True
  plan_tags: set[int] = field(default_factory=set)

def _resolve(b:UOp, inputs:tuple[UOp, ...]) -> UOp:
  if b.op in (Ops.MSELECT, Ops.SHRINK, Ops.BITCAST, Ops.GETADDR): return b.replace(src=(_resolve(b.src[0], inputs), *b.src[1:]))
  if b.op is Ops.MSTACK: return b.replace(src=tuple(_resolve(x, inputs) for x in b.src))
  return inputs[b.arg.slot] if b.op is Ops.PARAM else b
def _buffer(b:UOp, inputs:tuple[UOp, ...]) -> Buffer: return cast(Buffer, _resolve(b, inputs).buffer)

def _copy_buffers(call:UOp, ctx:ExecContext) -> list[Buffer]:
  # body is the canonical STORE payload; linked args can have refs prepended. multi-device copies
  # are unwrapped before exec, so only accept real single-device Buffers here.
  for args in (get_call_arg_uops(call)[-2:], call.body.src[:2], get_call_arg_uops(call)[:2]):
    try: bufs = [_buffer(b, ctx.input_uops) for b in args]
    except (AttributeError, IndexError, KeyError, TypeError): continue
    if len(bufs) == 2 and all(isinstance(b, Buffer) for b in bufs): return [b.ensure_allocated() for b in bufs]
  raise RuntimeError(f"cannot resolve copy buffers for {call.render_uir()}")

def exec_copy(ctx:ExecContext, call:UOp, ast:UOp) -> list[float|None]:
  dest, src = _copy_buffers(call, ctx)
  if dest.get_storage().host is not None and src.get_storage().host is not None:
    for b in (dest, src): b.allocator.dev.synchronize()
    with cpu_profile(f"{src.device} -> {dest.device}", f"{src.device}:COPY"): dest.host[:] = src.host[:]
  elif (dest_mv:=dest._host_mv()) is not None: src.allocator._copyout(dest_mv, src._buf)
  elif (src_mv:=src._host_mv()) is not None: dest.allocator._copyin(dest._buf, src_mv)
  else: dest.allocator._copyin(dest._buf, src.as_memoryview(allow_zero_copy=True))
  return []

def exec_kernel(ctx:ExecContext, call:UOp, ast:UOp, device:str|None=None) -> list[float|None]:
  if device is None:
    device = to_tuple(get_call_arg_uops(call)[0].device)[0]
    if device.split(":")[0] in HOST_DEVS: Device[device].synchronize(ctx.timeout)
  prg_bufs = {i:_buffer(call.src[1+i], ctx.input_uops).ensure_allocated() for i in ast.arg.globals}
  rt = get_runtime(device, ast, cache=ctx.cache)
  def scalar(a:UOp): return ctx.var_vals[a.expr] if a.is_variable else _resolve(a, ctx.input_uops).val
  try:
    args = [scalar(call.scalar_arg(p)) if p.addrspace is AddrSpace.ALU else prg_bufs[p.arg.slot].get_buf(device) for p in ast.kernel_params]
    global_sz, local_sz = (tuple(sym_infer(x, ctx.var_vals) for x in dims) for dims in ast.arg.launch_dims(call))
  except KeyError as e: raise RuntimeError(f"unbound Variable {e}") from None
  return [rt(*args, global_size=global_sz, local_size=local_sz, wait=ctx.wait, timeout=ctx.timeout)]

def exec_validate(ctx:ExecContext, call:UOp, ast:UOp) -> list[float|None]:
  import numpy as np
  from tinygrad.dtype import _to_np_dtype
  Device["CPU"].synchronize(ctx.timeout)
  exec_kernel(ctx, call, prg:=to_program(ast.src[0], Device["CPU"].renderer)) # the shadows sit at the call's slots, so it runs like any call
  pos = [k for k, s in enumerate(call.src[1:]) if s.addrspace is not AddrSpace.ALU]
  args = [_buffer(b, ctx.input_uops) for b in get_call_arg_uops(call)]
  bufs, dev_bufs = dict(zip(pos, args[:len(args)//2])), dict(zip(pos, args[len(args)//2:]))
  for i in prg.arg.outs:
    dt = _to_np_dtype(call.src[1+i].dtype)
    assert dt is not None, f"no np dtype for {call.src[1+i].dtype}"
    np.testing.assert_allclose(np.frombuffer(dev_bufs[i].ensure_allocated().as_memoryview(), dt),
                               np.frombuffer(bufs[i].as_memoryview(), dt), rtol=1e-3, atol=1e-3)
  return []

def exec_hcq(ctx:ExecContext, call:UOp, ast:UOp) -> list[float|None]:
  info = call.arg.hcq
  ctx = replace(ctx, wait=ctx.wait and not info.skip_wait,
                var_vals={**ctx.var_vals, **{k: v for d in info.device for k, v in Device[d].var_vals.items()}})
  slots = {d: cast(Buffer, call.src[1 + i].buffer) for d, i in info.slots}
  if PROFILE:
    for d in {d for d, _, _, prof, *_ in info.kernels if prof and (slots[d], prof[0]) in Device[d].prof_ents}: Device[d].synchronize()
  ets = exec_kernel(ctx, call, ast, device=Device[info.device[0]].host)
  if not (ctx.wait or PROFILE): return ets

  for d, name, _, prof, pkey, *_ in info.kernels:
    if prof: Device[d].prof_ents[(slots[d], prof[0])] = ProfileGraphEntry(d, name, prof[0], prof[1], pkey)
  if ctx.wait:
    for device in info.device: Device[device].synchronize(timeout=ctx.timeout)
  def _prof_tm(device:str, prof:tuple[int, ...]) -> float:
    st, en = (slots[device].host.view(fmt='Q')[x] for x in prof)
    return float(en-st) / Device[device].timestamp_divider / 1e6
  return ets + [_prof_tm(d, prof) if ctx.wait else None for d, _, _, prof, *_ in info.kernels if prof]

def _plan_const(ctx:ExecContext, x:UOp) -> int:
  return int(_resolve(x, ctx.input_uops).val)

def _plan_view(ctx:ExecContext, u:UOp) -> memoryview:
  r = _resolve(u, ctx.input_uops)
  if r.op is Ops.BINARY: return memoryview(r.arg)
  b = _buffer(u, ctx.input_uops)
  if b.get_storage().host is None:
    raise RuntimeError("plan_dma requires host-visible buffers")
  return b.host.view(fmt='B')

def exec_plan_dma(ctx:ExecContext, call:UOp, ast:UOp) -> list[float|None]:
  nbytes, src_off, dst_off, tag = (_plan_const(ctx, call.src[i]) for i in range(3, 7))
  src_mv, dst_mv = _plan_view(ctx, call.src[1]), _plan_view(ctx, call.src[2])
  if nbytes > src_mv.nbytes - src_off or nbytes > dst_mv.nbytes - dst_off:
    raise RuntimeError(f"plan_dma out of bounds: {nbytes=} {src_off=} {dst_off=}")
  dst_mv[dst_off:dst_off+nbytes] = src_mv[src_off:src_off+nbytes]
  if tag: ctx.plan_tags.add(tag)
  return []

def exec_plan_lock(ctx:ExecContext, call:UOp, ast:UOp) -> list[float|None]:
  kind = ast.arg.code.removeprefix("plan_lock_")
  lock_id, count = _plan_const(ctx, call.src[1]), _plan_const(ctx, call.src[2])
  if kind == "signal": ctx.plan_tags.add(lock_id)
  elif kind == "wait":
    if lock_id not in ctx.plan_tags:
      raise RuntimeError(f"plan_lock_wait on unsignaled tag {lock_id}")
  elif kind in ("acquire", "release", "barrier"):
    pass
  else:
    raise RuntimeError(f"unknown plan lock kind {kind!r}")
  return []

def _pg_view(ctx:ExecContext, u:UOp) -> memoryview:
  """The bytes of a collective argument. The transport runs in this process, so the storage must be mapped here."""
  b = _buffer(u, ctx.input_uops)
  if b.get_storage().host is None: raise RuntimeError(f"a process group collective needs host-visible storage, {u.device} is not")
  mv = b.host.view(fmt='B')
  return mv.mv if hasattr(mv, "mv") else mv  # MMIOInterface wraps the memoryview

def exec_pg(ctx:ExecContext, call:UOp, ast:UOp) -> list[float|None]:
  """Run one cross-process collective on its group's communicator.

  Args are `(comm_id, buf[, buf2][, op_or_root])`: the buffers are host-visible, so the transport moves them in
  place, and the buffers are the call's dependencies, so the scheduler orders it after their producers. Every
  rank runs the same collectives.
  """
  from tinygrad.runtime.support.comm import REDUCE_OPS, comm_by_id
  kind, comm = ast.arg.code.removeprefix("pg_"), comm_by_id(_plan_const(ctx, call.src[1]))
  if kind == "identity": return []  # a graph marker: no transport, its backward carries the collective
  a, fmt = _pg_view(ctx, call.src[2]), call.src[2].dtype.fmt
  if fmt is None: raise RuntimeError(f"pg_{kind} cannot move {call.src[2].dtype}: no struct format")
  if kind == "allreduce": comm.allreduce(a, REDUCE_OPS[_plan_const(ctx, call.src[3])], fmt)
  elif kind == "broadcast": comm.broadcast(a, _plan_const(ctx, call.src[3]), fmt)
  elif kind == "allgather": comm.allgather(a, _pg_view(ctx, call.src[3]), fmt)
  elif kind == "reduce_scatter": comm.reduce_scatter(a, _pg_view(ctx, call.src[3]), REDUCE_OPS[_plan_const(ctx, call.src[4])], fmt)
  elif kind == "alltoall": comm.alltoall(a, _pg_view(ctx, call.src[3]), fmt)
  else: raise RuntimeError(f"unknown process group collective {ast.arg.code!r}")
  return []

pm_exec = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat(Ops.STORE, name="ast"),), name="call", allow_any_len=True), exec_copy),
  (UPat(Ops.CALL, src=(UPat(Ops.PROGRAM, name="ast"),), name="call", allow_any_len=True),
   lambda ctx, call, ast: exec_hcq(ctx, call, ast) if call.arg.hcq is not None else exec_kernel(ctx, call, ast)),
  (UPat(Ops.CALL, src=(UPat.native("validate", name="ast"),), name="call", allow_any_len=True), exec_validate),
  (UPat(Ops.CALL, src=(UPat.native("plan_dma", name="ast"),), name="call", allow_any_len=True), exec_plan_dma),
] + [(UPat(Ops.CALL, src=(UPat.native(f"plan_lock_{kind}", name="ast"),), name="call", allow_any_len=True), exec_plan_lock)
     for kind in ("acquire", "release", "barrier", "wait", "signal")] + \
    [(UPat(Ops.CALL, src=(UPat.native(f"pg_{kind}", name="ast"),), name="call", allow_any_len=True), exec_pg)
     for kind in ("allreduce", "allgather", "reduce_scatter", "broadcast", "alltoall", "identity")])

def devices_of(linear:UOp) -> list[str]:
  return sorted({d for u in linear.toposort() if u.op in {Ops.BUFFER, Ops.PARAM, Ops.ALLOC, Ops.EXTERN} for d in to_tuple(u.device) if d is not None})

# **** link: allocs to buffers, addresses to consts

@dataclass
class LinkCtx: inputs:list[UOp]; refs:list[UOp] = field(default_factory=list) # noqa: E702

def bufferize_buf(ctx:LinkCtx, b:UOp) -> UOp:
  if b.arg.name is None: return UOp.new_buffer(b.device, b.max_numel(), b.dtype, shape=b.max_shard_shape)
  dev, spec = Device[b.device], replace(b.arg.spec or BufferSpec(cpu_access=True), dtype=b.dtype, image=b.arg.image, shape=b.max_shard_shape)
  r = Buffer(dev.device, max(b.max_numel(), 1) * b.dtype.itemsize, options=spec, preallocate=True)
  return UOp.from_buffer(r, b.dtype, HCQ_RUNTIME_DEV.device)

def resolve_extern(ctx:LinkCtx, b:UOp) -> UOp:
  if b.arg.name is None:
    if (i:=b.arg.slot) >= len(ctx.inputs) or (a:=ctx.inputs[i]).as_extern(i) is not b:
      raise RuntimeError(f"extern {i} must match its EXTERN, {b.dtype} {b.shape} on {b.device}, got {ctx.inputs[i:i+1] or 'nothing'}")
    return UOp.const(a.arg.val, b.dtype) if a.is_bound_var else a
  owned = Compiled.link_bufs[b.arg.name if b.arg.name in Compiled.link_bufs else to_name(b.device, b.arg.name)]
  return UOp.from_buffer(owned if isinstance(owned, Buffer) else owned(b), b.dtype, HCQ_RUNTIME_DEV.device)

def resolve_getaddr(ctx:LinkCtx, g:UOp) -> UOp|None:
  if unwrap_lane(buf:=(v:=unwrap_view(g.src[0]))[0])[0].op is not Ops.BUFFER: return None # input address, resolved per run
  ctx.refs.append(buf) # add to refs
  return UOp.const(cast(Buffer, buf.buffer).view(g.src[0].nbytes(), v[1]).get_buf(to_tuple(g.arg)[0]), dtypes.u64)

def _write_host(buf:UOp, writes:list[tuple[int, bytes]]) -> UOp:
  base, off = unwrap_view(buf)
  mv = cast(Buffer, base.buffer).ensure_allocated().host.view(fmt='B')
  for o, data in writes: mv[off + o:off + o + len(data)] = data
  return UOp(Ops.NOOP)

def fold_words(buf:UOp, offs:UOp, ws:UOp) -> UOp:
  return _write_host(buf, [(o.val * w.dtype.itemsize, struct.pack(w.dtype.fmt, truncate[w.dtype](w.val))) for o, w in zip(offs.src, ws.src)])

pm_resolve_link = PatternMatcher([
  # collapse committed const conversions
  (UPat(Ops.CAST, src=(UPat(Ops.CAST, src=(UPat.cvar(),), name="inner"),), name="c"), lambda c, inner: inner.src[0].cast(c.dtype)),
  # an alloc and an extern become buffers
  (UPat(Ops.ALLOC, name="b"), bufferize_buf),
  (UPat(Ops.EXTERN, name="b"), resolve_extern),
  # the address of a buffer is a const
  (UPat(Ops.GETADDR, name="g"), resolve_getaddr),
  # math on consts is a const
  (UPat(GroupOp.ALU, src=UPat.cvar().or_casted(), name="a"), lambda a: UOp.const(exec_alu(a.op, a.dtype, [s.val for s in a.src]), a.dtype)),
  # fold rules
  (UPat(name="buf").store(UPat(Ops.BINARY, name="blob").or_bitcasted()), lambda buf, blob: _write_host(buf, [(0, blob.arg)])),
  (UPat(name="buf").index(UPat(Ops.STACK, src=UPat.cvar(), name="offs")).store(UPat(Ops.STACK, src=UPat.cvar().or_casted(), name="ws")), fold_words),
  (UPat(name="buf").index(UPat.cvar("off")).store(UPat.cvar().or_casted("w")), lambda buf, off, w: fold_words(buf, UOp.stack(off), UOp.stack(w))),
  # a call keeps the deps that are not written yet
  (UPat(Ops.AFTER, src=(UPat(Ops.CALL),), allow_any_len=True, name="a"), lambda a: a.src[0].after(*(s for s in a.src[1:] if s.op is not Ops.NOOP))),
  (UPat(Ops.AFTER, name="a"), lambda a: None if a.without_after.op is Ops.CALL else
   a.src[0] if all(s.op is Ops.NOOP for s in a.src[1:]) else panic(RuntimeError, f"unresolved link words on {a.src[0].op}")),
])

@rewrite_group(lambda _,input_uops=None,ret=None: f"Link {pluralize('Kernel', len(ret.src))}")
def hcq_link(linear:UOp, input_uops:list[UOp]|None=None) -> UOp:
  linked = graph_rewrite(linear, Compiled.pm_link, walk=True, name="link programs") if Compiled.pm_link.patterns else linear
  ctx = LinkCtx(input_uops or [])
  linked = graph_rewrite(linked, pm_resolve_link+Compiled.pm_link, ctx=ctx, walk=True, name="link")
  if ctx.refs: linked = linked.replace(src=(linked.src[0].after(*dedup(ctx.refs)), *linked.src[1:])) # attach refs to linear
  return linked

def link_linear(linear:UOp, input_uops:list[UOp]|None=None) -> UOp:
  # link opens the devices the linear uses, opening a device registers its link buffers and rules
  for d in devices_of(linear): Device[d]
  return hcq_link(linear, input_uops=input_uops)

def run_linear(linear:UOp, var_vals:dict[str, int]|None=None, input_uops:Sequence[UOp]=(), update_stats=True, jit=False, wait=False):
  assert linear.op is Ops.LINEAR, f"run_linear calls on {linear.op}"
  if len(linear.src) == 0: return
  ctx = ExecContext(var_vals or {}, tuple(input_uops), update_stats, jit, wait or DEBUG>=2)
  for call in linear.src: track_stats(ctx, call.without_after, perf_counter_us(), pm_exec.rewrite(call.without_after, ctx))

def time_call(call:UOp, var_vals:dict[str, int]|None=None, timeout:int|None=None, clear_l2:bool=False) -> Iterator[float]:
  ctx = ExecContext(var_vals or {}, update_stats=False, wait=True, timeout=timeout, cache=False)
  linear = link_linear(compile_linear(UOp(Ops.LINEAR, src=(call,)), beam=0, profile=True))
  while True:
    if clear_l2:
      if hasattr(dev:=Device[call.device], 'invalidate_caches'): dev.invalidate_caches()
      else:
        from tinygrad.tensor import Tensor
        with Context(DEBUG=0, BEAM=0, CAPTURING=0, TRACK_MATCH_STATS=0): Tensor.ones(1024, 1024).contiguous().realize(do_update_stats=False)
    yield max(map(unwrap, pm_exec.rewrite(c:=linear.src[0].without_after, ctx)[c.arg.hcq is not None:]))
