from __future__ import annotations
import ctypes
from types import SimpleNamespace
from tinygrad.device import Device, Compiled, HCQ_RUNTIME_DEV, MMIOInterface, BufferStorage
from tinygrad.dtype import dtypes
from tinygrad.helpers import mv_address
from tinygrad.renderer.musa import MUSARenderer
from tinygrad.runtime.ops_cuda import CUDADevice, CUDAAllocator, check
from tinygrad.runtime.support.c import DLL
from tinygrad.codegen.hcq2 import ccall, layout_args, patch, make_program, get_call_kernel_args
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo

# The MUSA driver API mirrors the CUDA driver API, but with the mu* prefix.
# mtrtc is the nvrtc equivalent: mtrtcGetFatBin is nvrtcGetCUBIN, and the fatbin is loaded with muModuleLoadFatBinary.
musa = DLL("musa", ["/usr/lib/x86_64-linux-gnu/libmusa.so", "/usr/lib/x86_64-linux-gnu/libmusa.so.1",
                   "/usr/local/musa/lib/libmusa.so", "libmusa.so"], emsg="try setting MUSA_PATH to libmusa.so")

MUdevice = ctypes.c_int
MUcontext = ctypes.c_void_p
MUstream = ctypes.c_void_p
MUmodule = ctypes.c_void_p
MUfunction = ctypes.c_void_p
MUdeviceptr = ctypes.c_uint64
MUhostFn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

@musa.bind(ctypes.c_int, ctypes.c_uint)
def muInit(flags): ...
@musa.bind(ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int)
def muDeviceGet(device, ordinal): ...
@musa.bind(ctypes.c_int, ctypes.POINTER(ctypes.c_int))
def muDeviceGetCount(count): ...
@musa.bind(ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int)
def muDeviceComputeCapability(major, minor, dev): ...
@musa.bind(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int)
def muCtxCreate(pctx, flags, dev): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p)
def muCtxSetCurrent(ctx): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint)
def muCtxEnablePeerAccess(peerContext, flags): ...
@musa.bind(ctypes.c_int)
def muCtxSynchronize(): ...
@musa.bind(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint)
def muStreamCreate(stream, flags): ...
@musa.bind(ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
def muMemAlloc(ptr, size): ...
@musa.bind(ctypes.c_int, ctypes.c_uint64)
def muMemFree(ptr): ...
@musa.bind(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t)
def muMemAllocHost(ptr, size): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p)
def muMemFreeHost(ptr): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
def muMemHostRegister(ptr, size, flags): ...
@musa.bind(ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint)
def muMemHostGetDevicePointer(ptr, host, flags): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p)
def muMemHostUnregister(ptr): ...
@musa.bind(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
def muMemcpyAsync(dst, src, size, stream): ...
@musa.bind(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
def muMemcpyPeerAsync(dst, dst_ctx, src, src_ctx, size, stream): ...
@musa.bind(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
def muMemcpyHtoDAsync_v2(dst, src, size, stream): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
def muMemcpyDtoHAsync_v2(dst, src, size, stream): ...
@musa.bind(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t)
def muMemcpyHtoD_v2(dst, src, size): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
def muMemcpyDtoH_v2(dst, src, size): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p)
def muStreamSynchronize(stream): ...
@musa.bind(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p)
def muModuleLoadFatBinary(module, fatbin): ...
@musa.bind(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p)
def muModuleGetFunction(func, module, name): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
           ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))
def muLaunchKernel(func, gx, gy, gz, bx, by, bz, shared, stream, params, extra): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint)
def muStreamWaitValue32(stream, addr, value, flags): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint)
def muStreamWriteValue32(stream, addr, value, flags): ...
@musa.bind(ctypes.c_int, ctypes.c_void_p, MUhostFn, ctypes.c_void_p)
def muLaunchHostFunc(stream, fn, user): ...

class MUSAApi(SimpleNamespace):
  CUdevice, CUcontext, CUstream, CUmodule, CUfunction, CUdeviceptr = MUdevice, MUcontext, MUstream, MUmodule, MUfunction, MUdeviceptr
  CUhostFn = MUhostFn
  CU_LAUNCH_PARAM_END = 0
  CU_STREAM_NON_BLOCKING = 1
  CU_STREAM_WAIT_VALUE_GEQ = 0
  CU_STREAM_WRITE_VALUE_DEFAULT = 0
  CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED = 712 # MUSA_ERROR_HOST_MEMORY_ALREADY_REGISTERED

MUSA_API = MUSAApi(
  cuInit=muInit, cuDeviceGet=muDeviceGet, cuDeviceGetCount=muDeviceGetCount,
  cuDeviceComputeCapability=muDeviceComputeCapability, cuCtxCreate_v2=muCtxCreate,
  cuCtxSetCurrent=muCtxSetCurrent, cuCtxSynchronize=muCtxSynchronize, cuStreamCreate=muStreamCreate,
  cuMemAlloc_v2=muMemAlloc, cuMemFree_v2=muMemFree,
  cuMemHostAlloc=lambda pp, size, flags: muMemAllocHost(pp, size), cuMemFreeHost=muMemFreeHost,
  cuMemHostRegister_v2=muMemHostRegister, cuMemHostGetDevicePointer_v2=muMemHostGetDevicePointer,
  cuMemHostUnregister=muMemHostUnregister, cuMemcpyAsync=muMemcpyAsync,
  cuModuleLoadData=muModuleLoadFatBinary, cuModuleGetFunction=muModuleGetFunction, cuLaunchKernel=muLaunchKernel,
  cuStreamWaitValue32_v2=muStreamWaitValue32, cuStreamWriteValue32_v2=muStreamWriteValue32, cuLaunchHostFunc=muLaunchHostFunc,
)

def mu_launch_kernel(ctx:str, call:UOp, prg:UOp) -> tuple:
  # MUSA muLaunchKernel takes kernelParams (an array of pointers to the arg values), not the CUDA
  # extra packed-args encoding. Build both the packed values and the pointer array on the host.
  args = get_call_kernel_args(call, prg, (ctx,))
  args = [UOp.const(a.arg.val, a.dtype) if a.op is Ops.PARAM and a.arg.val is not None else a for a in args]
  rows = layout_args(args, 0)
  buf = UOp.alloc((max([o + w.dtype.itemsize for o, w in rows], default=1),), dtypes.uint8, device=HCQ_RUNTIME_DEV.device, name="kernargs")
  kparams = UOp.alloc((max(len(rows), 1),), dtypes.uint64, device=HCQ_RUNTIME_DEV.device, name="kparams")
  addr = buf.getaddr(HCQ_RUNTIME_DEV.device)
  ptrs = [(i * 8, addr + UOp.const(o, dtypes.uint64)) for i, (o, _) in enumerate(rows)]
  func = (p:=make_program(prg, 8, ctx)).after(p.store(prg)).bitcast(dtypes.uint64).index(0).load()
  global_size, local_size = prg.arg.launch_dims(call)
  # keep the native signature stable across symbolic and concrete launches
  dims = [UOp.const(d, dtypes.uint32) if isinstance(d, int) else d.cast(dtypes.uint32) for d in (*global_size, *local_size)]
  buf_stored = patch(buf, rows)
  kparams_stored = patch(kparams, ptrs).after(buf_stored)
  # pass the array address as a loaded value so the host program keeps the arg stores
  kptr = UOp.alloc((1,), dtypes.uint64, device=HCQ_RUNTIME_DEV.device, name="kparams_ptr")
  kptr_stored = patch(kptr, [(0, kparams.getaddr(HCQ_RUNTIME_DEV.device))]).after(kparams_stored)
  return (muLaunchKernel, func, *dims, UOp.const(0, dtypes.uint32), None, kptr_stored.index(0).load(), UOp.const(0, dtypes.uint64))

def _is_host(dev:str) -> bool: return dev.split(":")[0] in {"CPU", "PYTHON", "NPY"}

def _copy_op(ctx:str, dst:UOp, src:UOp, nbytes:int) -> tuple:
  # the MUSA driver has separate host<->device copies; muMemcpyAsync is device-to-device
  if _is_host(dst.device) and not _is_host(src.device): return (muMemcpyDtoHAsync, dst.getaddr(ctx), src.getaddr(ctx), nbytes, None)
  if _is_host(src.device) and not _is_host(dst.device): return (muMemcpyHtoDAsync, dst.getaddr(ctx), src.getaddr(ctx), nbytes, None)
  if dst.device != src.device:
    # peer copies legitimately reference two device contexts; Tensor.compile enters
    # ALLOW_DEVICE_USAGE=0 while lowering this copy, so opt back in for this lookup.
    from tinygrad.helpers import Context
    with Context(ALLOW_DEVICE_USAGE=1):
      dst_dev, src_dev = Device[dst.device], Device[src.device]
      dst_ctx = UOp.const(dst_dev.context.value if hasattr(dst_dev.context, "value") else dst_dev.context, dtypes.uint64)
      src_ctx = UOp.const(src_dev.context.value if hasattr(src_dev.context, "value") else src_dev.context, dtypes.uint64)
    return (muMemcpyPeerAsync, dst.getaddr(dst.device), dst_ctx, src.getaddr(src.device), src_ctx, nbytes, None)
  return (muMemcpyAsync, dst.getaddr(ctx), src.getaddr(ctx), nbytes, None)

pm_musa = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat(Ops.PROGRAM, name="prg"),), name="call", allow_any_len=True), mu_launch_kernel),
  (UPat(Ops.CALL, src=(UPat(Ops.STORE), UPat(name="dst"), UPat(name="src")), allow_any_len=True),
   lambda ctx, dst, src: _copy_op(ctx, dst, src, src.max_numel() * src.dtype.itemsize)),
  (UPat(Ops.CALL, src=(UPat.native("copy"), UPat(name="dst"), UPat(name="src"), UPat(name="n"))),
   lambda ctx, dst, src, n: _copy_op(ctx, dst, src, n.val)),
  (UPat(Ops.CALL, src=(UPat.native("wait"), UPat(name="sig"), UPat(name="val"))),
   lambda ctx, sig, val: (muStreamWaitValue32, None, sig.getaddr(ctx), val.cast(dtypes.uint32), MUSA_API.CU_STREAM_WAIT_VALUE_GEQ)),
  (UPat(Ops.CALL, src=(UPat.native("store"), UPat(name="sig"), UPat(name="val"))),
   lambda ctx, sig, val: (muStreamWriteValue32, None, sig.getaddr(ctx), val.cast(dtypes.uint32), MUSA_API.CU_STREAM_WRITE_VALUE_DEFAULT)),
  (UPat(Ops.CALL, src=(UPat.native("timestamp"), UPat(name="sig"))),
   lambda ctx, sig: (muLaunchHostFunc, None, UOp.extern((1,), dtypes.uint64, ctx, "stamp").getaddr(HCQ_RUNTIME_DEV.device),
                     sig[1:2].getaddr(ctx))),
])

def musa_submit(s:UOp) -> UOp:
  (call, *deps), q = s.src, s.src[0].src[1]
  rt_vars = UOp.param(0, dtypes.uint64, 3, q.device, name="rt_vars") # [ctx, compute stream, copy stream]
  h = ccall(muCtxSetCurrent, rt_vars.index(0).load())
  for fn, *args in [x for c in call.body.src if (x:=pm_musa.rewrite(c, ctx=q.device)) is not None]:
    stream = rt_vars.after(h).index(2 if q.arg.name.startswith("COPY") else 1).load()
    h = ccall(fn, *[stream if a is None else UOp.const(a, dtypes.uint64) if isinstance(a, int) else a for a in args])
  return h.sink(arg=KernelInfo(call.body.arg.name)).call(UOp.extern((3,), dtypes.uint64, q.device, "handles").after(*deps))

Compiled.pm_encode += PatternMatcher([
  (UPat.sink(arg=KernelInfo("musa_compute_submit")).call(UPat()).after(allow_any_len=True, name="s"), musa_submit),
  (UPat.sink(arg=KernelInfo("musa_copy_submit")).call(UPat()).after(allow_any_len=True, name="s"), musa_submit),
])

class MUSAAllocator(CUDAAllocator):
  def _alloc(self, size:int, options):
    check(muCtxSetCurrent(self.dev.context))
    if options.external_ptr: return BufferStorage(options.external_ptr)
    if options.host or options.cpu_access:
      host = ctypes.c_void_p()
      check(muMemAllocHost(ctypes.byref(host), size))
      dev = ctypes.c_uint64()
      check(muMemHostGetDevicePointer(ctypes.byref(dev), host, 0))
      return BufferStorage(dev.value, None, MMIOInterface(host.value, size))
    return super()._alloc(size, options)

  def _free(self, storage, options):
    if options.host or options.cpu_access:
      self.dev.synchronize()
      check(muMemFreeHost(storage.host.addr if storage.host is not None else storage.buf))
    else: super()._free(storage, options)

  def _staging(self, size:int) -> ctypes.c_void_p:
    staging = getattr(self, "_staging_bufs", None)
    if staging is None: staging = self._staging_bufs = {}
    if size not in staging:
      ptr = ctypes.c_void_p()
      check(muMemAllocHost(ctypes.byref(ptr), size))
      staging[size] = ptr
    return staging[size]

  def _copyin(self, dest:int, src:memoryview):
    check(muCtxSetCurrent(self.dev.context))
    check(muCtxSynchronize())
    # stage through pinned host memory; pageable source is the slow path for DMA
    stage = self._staging(src.nbytes)
    ctypes.memmove(stage, mv_address(src), src.nbytes)
    check(muMemcpyHtoDAsync_v2(dest, stage, src.nbytes, self.dev.streams[1]))
    check(muStreamSynchronize(self.dev.streams[1]))
  def _copyout(self, dest:memoryview, src:int):
    check(muCtxSetCurrent(self.dev.context))
    check(muCtxSynchronize())
    stage = self._staging(dest.nbytes)
    check(muMemcpyDtoHAsync_v2(stage, src, dest.nbytes, self.dev.streams[1]))
    check(muStreamSynchronize(self.dev.streams[1]))
    ctypes.memmove(mv_address(dest), stage, dest.nbytes)

class MUSADevice(CUDADevice):
  api = MUSA_API
  allocator_cls = MUSAAllocator
  stream_flags = MUSA_API.CU_STREAM_NON_BLOCKING
  host_fn_type = MUhostFn
  host_mem_already_registered = MUSA_API.CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED
  launch_end = 0
  renderers = [MUSARenderer]

  def get_arch(self, device_id:int) -> str:
    major, minor = ctypes.c_int(), ctypes.c_int()
    check(self.api.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), self.cu_device))
    return f"mp_{major.value}{minor.value}"
