"""Run the cube matmul from tinygrad Tensors, before the scheduler knows about it.

The transparent route -- a codegen rewrite that turns a `REDUCE` over k into cube code -- needs the reduce
before linearization, and a scheduler that will give the whole tile to one block. This module is the
intermediate step that can be measured today: take two realized fp16 Tensors, launch the generated cube kernel
on the Ascend device with their buffers, and hand back a normal fp32 Tensor. It is eager on purpose and says
so: `a` and `b` are realized, one kernel is launched, the result is a plain Tensor that the rest of tinygrad
can go on using.

Everything about the launch is the same shape as `extra/ascend/oncard.py cube`:
rtDevBinaryRegister with the CUBE magic (an AIC kernel registered as AARF goes to the vector core),
rtFunctionRegister per symbol, rtKernelLaunch with three pointers, rtStreamSynchronize. The compiled ELF and
its registration are cached per tile shape, because rtFunctionRegister rejects a second registration of the
same symbol with different code (which is why tinygrad's own kernels are named by shape).
"""
from __future__ import annotations
import ctypes, os, time
from typing import cast
from tinygrad import Device, Tensor, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.uop.ops import UOp
from tinygrad.helpers import DEBUG
from tinygrad.renderer.cce import CCECompiler
from tinygrad.renderer.cce_cube import FRACTAL, cube_mm_src
from tinygrad.runtime import ops_ascend as ops
from tinygrad.runtime.ops_ascend import RT_DEV_BINARY_MAGIC_ELF

# symbol -> the ctypes objects that have to outlive the launch (ELF bytes, stub, symbol name)
_REGISTERED: dict[str, tuple] = {}
# A_CUBE_TIMING=1 breaks one call into its phases. 13.5ms for a launch whose device work is 65us means the cost
# is somewhere in this function, and guessing which line is how the last three rounds went.
_TIMING = os.environ.get("A_CUBE_TIMING") == "1"
# device -> a few output tiles, handed out in turn. A fresh device allocation is 250us and a tile is 1KB, so the
# ring pays for itself immediately. The catch is aliasing: a caller may hold at most _RING results at once,
# which is the price of not walking the graph for an allocation.
_OUT_RING = 4
_OUTS: dict[str, list[tuple]] = {}

def _stamp(t0: float, label: str, acc: dict) -> float:
  t = time.perf_counter()
  if _TIMING: acc[label] = acc.get(label, 0.0) + (t - t0) * 1e6
  return t


def _buffer(t: Tensor) -> Buffer:
  """The device buffer behind a realized tensor, the same way Tensor._buffer gets it."""
  return cast(Buffer, t.realize().uop.buffer).ensure_allocated()


def _register(dev, sym: str, src: str) -> tuple:
  """Compile and register once per symbol. Returns the stub to launch with."""
  if (hit := _REGISTERED.get(sym)) is not None: return hit
  lib = CCECompiler(dev.arch, ascendc=True).compile(src)
  if DEBUG >= 2: print(f"ASCEND cube: {sym} {len(lib)} bytes, {dev.arch}")
  hbuf = ctypes.create_string_buffer(lib, len(lib))          # the ELF, kept alive with the entry
  handle, stubbuf = ctypes.c_void_p(), ctypes.create_string_buffer(8)
  name = ctypes.create_string_buffer(sym.encode(), len(sym) + 1)
  bindata = ops.rtDevBinary_t(magic=RT_DEV_BINARY_MAGIC_ELF, version=0,
                              data=ctypes.cast(hbuf, ctypes.c_void_p), length=len(lib))
  ops.rt("rtDevBinaryRegister", ctypes.byref(bindata), ctypes.byref(handle))
  ops.rt("rtFunctionRegister", handle, ctypes.cast(stubbuf, ctypes.c_void_p), sym.encode(),
         ctypes.cast(name, ctypes.c_void_p), ctypes.c_uint32(0))
  _REGISTERED[sym] = entry = (hbuf, handle, stubbuf, name, bindata)
  return entry


def cube_mm(a: Tensor, b: Tensor) -> Tensor:
  """c[16,16] fp32 = a[16,16] fp16 @ b[16,16] fp16, computed on the cube.

  The tile is the one the card confirms (`cce_cube.cube_mm_src` refuses anything else), fp16 in and fp32 out.
  `a` and `b` are cast and realised here, so this is a synchronous step in the graph rather than a kernel the
  scheduler can fuse -- a deliberate intermediate: the point is to have the cube inside tinygrad and measured.
  """
  if a.shape != (FRACTAL, FRACTAL) or b.shape != (FRACTAL, FRACTAL):
    raise NotImplementedError(f"cube_mm takes two {FRACTAL}x{FRACTAL} tiles, got {a.shape} and {b.shape}")
  acc: dict[str, float] = {}
  t = time.perf_counter()
  # casting or copying a tensor that is already fp16 and contiguous still goes through tinygrad's graph, so ask
  # before doing it: the ops are no-ops in theory, and the timing says whether they are in practice
  a16 = a if a.dtype == dtypes.float16 else a.cast(dtypes.float16)
  b16 = b if b.dtype == dtypes.float16 else b.cast(dtypes.float16)
  t = _stamp(t, "cast", acc)
  a_buf, b_buf = _buffer(a16), _buffer(b16)
  t = _stamp(t, "realize in", acc)
  # The output must not go through Tensor.empty(): its realize() walks the whole compile-and-launch stack to
  # produce a buffer nobody reads, and that phase measured 1.3-1.6ms -- six times everything else in this
  # function. Allocate the tile directly and wrap it, so the only device work left is our own launch.
  ring = _OUTS.setdefault(str(a.device), [])
  if len(ring) < _OUT_RING:
    buf = Buffer(str(a.device), FRACTAL * FRACTAL * dtypes.float32.itemsize, options=BufferSpec())
    buf.allocate()
    ring.append((buf, Tensor(UOp.from_buffer(buf, dtypes.float32).reshape(FRACTAL, FRACTAL))))
  c_buf, out = ring[_OUTS.setdefault(f"{a.device}#i", 0) % _OUT_RING]
  _OUTS[f"{a.device}#i"] += 1
  t = _stamp(t, "pick out", acc)
  dev = Device[str(a.device)]  # a.device is the device's name, not the Device object
  sym = f"cce_cube_mm{FRACTAL}"
  _, _, stubbuf, _, _ = _register(dev, sym, cube_mm_src(sym))
  t = _stamp(t, "register", acc)
  # Buffer._buf is the property that hands back the address the allocator got; BufferStorage.buf is the field
  args = b"".join(int(x._buf).to_bytes(8, "little") for x in (a_buf, b_buf, c_buf))
  cbuf = ctypes.create_string_buffer(args, len(args))        # a stack copy is fine: rtKernelLaunch copies it
  ops.rt("rtKernelLaunch", ctypes.c_void_p(ctypes.cast(stubbuf, ctypes.c_void_p).value), ctypes.c_uint32(1),
         ctypes.cast(cbuf, ctypes.c_void_p), ctypes.c_uint32(len(args)), None, ctypes.c_void_p(dev.stream))
  t = _stamp(t, "launch", acc)
  ops.rt("rtStreamSynchronize", ctypes.c_void_p(dev.stream))
  t = _stamp(t, "sync", acc)
  if _TIMING: print("CUBE mm phases (us): " + " ".join(f"{k}={v:.0f}" for k, v in acc.items()))
  return out
