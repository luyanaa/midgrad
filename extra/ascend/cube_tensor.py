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
import ctypes
from typing import cast
from tinygrad import Device, Tensor, dtypes
from tinygrad.device import Buffer
from tinygrad.helpers import DEBUG
from tinygrad.renderer.cce import CCECompiler
from tinygrad.renderer.cce_cube import FRACTAL, cube_mm_src
from tinygrad.runtime import ops_ascend as ops
from tinygrad.runtime.ops_ascend import RT_DEV_BINARY_MAGIC_ELF

# symbol -> the ctypes objects that have to outlive the launch (ELF bytes, stub, symbol name)
_REGISTERED: dict[str, tuple] = {}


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
  a16, b16 = a.cast(dtypes.float16).contiguous(), b.cast(dtypes.float16).contiguous()
  a_buf, b_buf = _buffer(a16), _buffer(b16)
  out = Tensor.empty(FRACTAL, FRACTAL, dtype=dtypes.float32, device=str(a.device))
  c_buf = _buffer(out)
  dev = Device[str(a.device)]  # a.device is the device's name, not the Device object
  sym = f"cce_cube_mm{FRACTAL}"
  _, _, stubbuf, _, _ = _register(dev, sym, cube_mm_src(sym))
  # Buffer._buf is the property that hands back the address the allocator got; BufferStorage.buf is the field
  args = b"".join(int(x._buf).to_bytes(8, "little") for x in (a_buf, b_buf, c_buf))
  cbuf = ctypes.create_string_buffer(args, len(args))        # a stack copy is fine: rtKernelLaunch copies it
  ops.rt("rtKernelLaunch", ctypes.c_void_p(ctypes.cast(stubbuf, ctypes.c_void_p).value), ctypes.c_uint32(1),
         ctypes.cast(cbuf, ctypes.c_void_p), ctypes.c_uint32(len(args)), None, ctypes.c_void_p(dev.stream))
  ops.rt("rtStreamSynchronize", ctypes.c_void_p(dev.stream))
  return out
