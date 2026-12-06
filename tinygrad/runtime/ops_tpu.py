from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import functools, os, glob, hashlib
from tinygrad.device import Compiled, Program, Allocator, BufferStorage
from tinygrad.renderer import TinyELF
from tinygrad.renderer.stablehlo import StableHLORenderer
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import getenv, DEBUG, diskcache_get, diskcache_put

# Google TPU backend: tinygrad kernels are lowered to StableHLO (tinygrad/renderer/stablehlo.py)
# and compiled/executed through the PJRT C API. PJRT is the only supported way to run code on
# a TPU; libtpu owns the accelerator and XLA does the layout, tiling and fusion.
#
# The client comes from jaxlib's PJRT binding. jaxlib is a thin binding over PjRtClient and is
# preinstalled on Colab/Kaggle TPU images. No JAX transform ever runs: this is the same thing
# jax's make_tpu_client() does before the first primitive is traced.
#
# TPU_PLATFORM=cpu uses the CPU PJRT plugin, so the complete StableHLO path runs off-TPU.

@dataclass(eq=False)
class _Cell:
  array: Any
  nbytes: int
  dtype: DType
  shape: tuple[int, ...]

@dataclass(frozen=True)
class TpuBuf:
  cell: _Cell
  offset: int = 0

def _np():
  import numpy as np
  return np

def _np_dtype(dt:DType) -> Any:
  from tinygrad.dtype import _to_np_dtype
  if dt is dtypes.weakint: dt = dtypes.int32
  if dt is dtypes.weakfloat: dt = dtypes.float
  if dt is dtypes.bfloat16:
    import ml_dtypes
    return ml_dtypes.bfloat16
  if dt in dtypes.fp8s:
    import ml_dtypes
    return {dtypes.fp8e4m3: ml_dtypes.float8_e4m3fn, dtypes.fp8e5m2: ml_dtypes.float8_e5m2,
            dtypes.fp8e4m3fnuz: ml_dtypes.float8_e4m3fnuz, dtypes.fp8e5m2fnuz: ml_dtypes.float8_e5m2fnuz}[dt]
  np_dt = _to_np_dtype(dt)
  if np_dt is None: raise RuntimeError(f"no numpy dtype for {dt}")
  return np_dt

def _find_libtpu() -> str:
  if (path:=getenv("TPU_LIBTPU", "")): return path
  try:
    import libtpu
    path = os.path.join(os.path.dirname(libtpu.__file__), "libtpu.so")
    if os.path.exists(path): return path
  except Exception: pass
  for pat in ("/usr/local/lib/libtpu.so", "/usr/local/lib/python3*/dist-packages/libtpu/libtpu.so",
              "/usr/local/lib/python3*/site-packages/libtpu/libtpu.so", "/usr/local/lib/python3*/dist-packages/jax_plugins/xla_tpu/*pjrt*.so"):
    if (hits:=glob.glob(pat)): return hits[0]
  return "libtpu.so"

@functools.cache
def make_client() -> Any:
  import jaxlib._jax as _jax
  platform = getenv("TPU_PLATFORM", "tpu")
  if platform == "cpu": return _jax.get_tfrt_cpu_client()
  if not _jax.pjrt_plugin_loaded("tpu"):
    import jaxlib.xla_client as xla_client
    path = _find_libtpu()
    if DEBUG >= 1: print(f"TPU: loading PJRT plugin {path}")
    xla_client.load_pjrt_plugin_dynamically("tpu", path)
  if not _jax.pjrt_plugin_initialized("tpu"): _jax.initialize_pjrt_plugin("tpu")
  return _jax.get_c_api_client("tpu", {})

class TpuAllocator(Allocator):
  def __init__(self, dev:TpuDevice):
    super().__init__(dev)
    self.live: dict[int, _Cell] = {}
    # PJRT buffers are immutable handles. a freed buffer is reused as-is: an output kernel overwrites it,
    # and an input is copied in before use, so there is no need to re-zero or re-upload on every allocate.
    self.pool: dict[tuple[int, DType, tuple[int, ...]], list[_Cell]] = {}

  def _alloc(self, size:int, options) -> BufferStorage:
    dt = options.dtype or dtypes.uint8
    assert size % dt.itemsize == 0, f"{size} bytes is not a whole number of {dt}"
    shape = tuple(options.shape) if options.shape is not None else (size // dt.itemsize,)
    assert _np().prod(shape) * dt.itemsize == size, f"shape {shape} does not hold {size} bytes of {dt}"
    c = self.pool.get((size, dt, shape))
    cell = c.pop() if c else _Cell(self.dev.put(_np().zeros(shape, _np_dtype(dt))), size, dt, shape)
    self.live[id(cell)] = cell
    return BufferStorage(TpuBuf(cell), None, None)

  def _free(self, storage:BufferStorage, options):
    cell = storage.buf.cell
    self.live.pop(id(cell), None)
    if storage.buf.offset == 0 and options.external_ptr is None: self.pool.setdefault((cell.nbytes, cell.dtype, cell.shape), []).append(cell)

  def _copyin(self, dest:TpuBuf, src:memoryview):
    np = _np()
    dt = dest.cell.dtype
    assert dest.offset % dt.itemsize == 0 and len(src) % dt.itemsize == 0, "unaligned TPU copyin"
    buf = np.frombuffer(src, _np_dtype(dt))
    if dest.offset == 0 and buf.size == dest.cell.nbytes // dt.itemsize:
      dest.cell.array = self.dev.put(np.array(buf).reshape(dest.cell.shape))
      return
    cur = np.asarray(dest.cell.array).reshape(-1).copy()
    off = dest.offset // dt.itemsize
    cur[off:off+buf.size] = buf
    dest.cell.array = self.dev.put(cur.reshape(dest.cell.shape))

  def _copyout(self, dest:memoryview, src:TpuBuf):
    np = _np()
    arr = np.asarray(src.cell.array).reshape(-1)
    off = src.offset // src.cell.dtype.itemsize
    dest[:] = arr[off:off+len(dest)//src.cell.dtype.itemsize].view(np.uint8)

  def _offset(self, buf:TpuBuf, size:int, offset:int) -> TpuBuf:
    return TpuBuf(buf.cell, buf.offset + offset)

class TpuProgram(Program['TpuDevice']):
  def __init__(self, dev:TpuDevice, obj:TinyELF, links:dict[str, TpuProgram]):
    self.dev, self.lib, self.signature = dev, obj.lib, obj.signature
    self.slots, self.outs, self.name = obj.slots, obj.outs, obj.name
    self.param_shapes = obj.param_shapes
    self.exe: Any = None
    self.scalars: dict[tuple, Any] = {}

  def _scalar(self, dt:DType, val:Any) -> Any:
    key = (dt, val)
    if (buf:=self.scalars.get(key)) is None:
      self.scalars[key] = buf = self.dev.put(_np().array(val, dtype=_np_dtype(dt)))
    return buf

  def __call__(self, *args, global_size=(1,1,1), local_size=(1,1,1), wait=False, timeout=None) -> float|None:
    if self.exe is None: self.exe = self.dev.compile(self.lib)
    pjrt_args, handles = [], {}
    for i, (slot, (_, addrspace, dt, shape), a) in enumerate(zip(self.slots, self.signature, args)):
      if addrspace is AddrSpace.ALU: pjrt_args.append(self._scalar(dt, a))
      else:
        if not isinstance(a, TpuBuf): raise RuntimeError(f"TPU kernel expects a device buffer, got {type(a).__name__}")
        if a.offset != 0: raise RuntimeError(f"TPU backend does not support buffer views yet (offset {a.offset})")
        if a.cell.dtype != dt:
          raise RuntimeError(f"TPU kernel reads slot {slot} as {dt}, the buffer is {a.cell.dtype}; dtype-reinterpreting kernels are not supported")
        exp = tuple((self.param_shapes[i] if i < len(self.param_shapes) else None) or shape)
        if tuple(a.cell.array.shape) != exp:
          assert _np().prod(a.cell.array.shape) == _np().prod(exp), f"cannot reshape {a.cell.array.shape} to {exp}"
          # a flat input buffer becomes the logical tensor shape on first use. one host round trip,
          # then the cell and the pjrt pool keep the shape.
          a.cell.array = self.dev.put(_np().asarray(a.cell.array).reshape(exp))
          a.cell.shape = exp
        pjrt_args.append(a.cell.array)
        handles[slot] = a
    res = self.exe.execute_sharded(pjrt_args).disassemble_into_single_device_arrays()
    if len(res) != len(self.outs): raise RuntimeError(f"PJRT returned {len(res)} outputs, expected {len(self.outs)}")
    for i, slot in enumerate(self.outs):
      out = res[i][0]
      if wait: out.block_until_ready()
      cell = handles[slot].cell
      if tuple(out.shape) != cell.shape:
        assert _np().prod(out.shape) == _np().prod(cell.shape), f"output {out.shape} does not fit {cell.shape}"
        out = self.dev.put(_np().asarray(out).reshape(cell.shape))
      cell.array = out
    return None

class TpuDevice(Compiled):
  renderers = [StableHLORenderer]
  def __init__(self, device:str):
    import jaxlib._jax as _jax
    self.client = make_client()
    local = self.client.local_devices()
    self.device_id = int(device.split(":")[1]) if ":" in device else 0
    assert 0 <= self.device_id < len(local), f"TPU:{self.device_id} does not exist, {len(local)} local devices"
    self.jax_device = local[self.device_id]
    self.device_list = _jax.DeviceList((self.jax_device,))
    self._exe_cache: dict[bytes, Any] = {}
    kind = str(getattr(self.jax_device, "device_kind", self.client.platform))
    super().__init__(device, TpuAllocator(self), TpuProgram, arch=kind, props={"platform": self.client.platform})

  def put(self, arr:Any) -> Any:
    # host -> device through PJRT. jaxlib dropped Client.buffer_from_pyval; batched_device_put is the path jax itself uses.
    import jax
    from jaxlib import _jax as jl
    return jl.batched_device_put(jax.ShapeDtypeStruct(tuple(arr.shape), arr.dtype), jl.SingleDeviceSharding(self.jax_device),
                                 [arr], [self.jax_device], force_copy=True, enable_x64=True)

  def compile(self, src:bytes) -> Any:
    if (exe:=self._exe_cache.get(src)) is not None: return exe
    # XLA TPU compiles are slow (~0.1-1s each). persist the serialized executable across processes;
    # the key includes the platform version because a portable artifact is not guaranteed across versions.
    key = {"src": hashlib.sha256(src).hexdigest(), "platform": self.client.platform,
           "version": str(getattr(self.client, "platform_version", "")), "arch": self.arch}
    if (blob:=diskcache_get("tpu_executable", key)) is not None:
      try: exe = self.client.deserialize_executable(blob, self.device_list)
      except Exception: exe = None
    if exe is None:
      if DEBUG >= 1: print(f"TPU: compiling StableHLO ({len(src)} bytes)")
      exe = self.client.compile_and_load(src, self.device_list)
      try: diskcache_put("tpu_executable", key, self.client.serialize_executable(exe))
      except Exception: pass
    elif DEBUG >= 1: print(f"TPU: loaded compiled StableHLO from disk cache ({len(src)} bytes)")
    self._exe_cache[src] = exe
    return exe

  def synchronize(self, timeout:float|None=None):
    for cell in list(self.allocator.live.values()):
      arr = cell.array
      if hasattr(arr, "block_until_ready"): arr.block_until_ready()
