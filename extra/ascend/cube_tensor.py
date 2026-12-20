"""Run the cube matmul from tinygrad Tensors, before the scheduler knows about it.

The transparent route -- a codegen rewrite that turns a `REDUCE` over k into cube code -- needs the reduce
before linearization, and a scheduler that will give the whole tile to one block. This module is the
intermediate step that can be measured today: take two realized fp16 Tensors, launch the generated cube kernel
on the Ascend device with their buffers, and hand back a normal fp32 Tensor. It is eager on purpose and says
so: `a` and `b` are realized, one kernel is launched, the result is a plain Tensor that the rest of tinygrad
can go on using.

The tile is no longer one 16x16 fractal: the generator emits a whole matmul (`m`, `n` any multiple of 16, `k` up
to 1024 in one mad), which puts two conditions on the host side. The operands have to arrive fractal-major --
A as [m fragment][k slice], B as [n fragment][k slice] -- and the result comes back fractal-major
[m fragment][n fragment], because the fixpipe loses bursts when a fractal is placed into a wider row. Both
rearrangements are ordinary tinygrad ops here (`permute` + `reshape`), so they are measured, not hidden.

Everything about the launch is the same shape as `extra/ascend/oncard.py cube`:
rtDevBinaryRegister with the CUBE magic (an AIC kernel registered as AARF goes to the vector core),
rtFunctionRegister per symbol, rtKernelLaunch with three pointers, rtStreamSynchronize. The compiled ELF and
its registration are cached per tile shape, because rtFunctionRegister rejects a second registration of the
same symbol with different code (which is why tinygrad's own kernels are named by shape).
"""
from __future__ import annotations
import ctypes, os, re, time
from typing import cast
from tinygrad import Device, Tensor, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.uop.ops import UOp
from tinygrad.helpers import DEBUG
from tinygrad.renderer.cce import CCECompiler
from tinygrad.renderer.cce_cube import FRACTAL, K0_OF, cube_mm_bytes, cube_mm_src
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
# keyed by (device, m, n): a ring per output shape, because the buffer size follows the shape
_OUTS: dict[tuple[str, int, int], list[tuple]] = {}
_OUT_IDX: dict[tuple[str, int, int], int] = {}

def _stamp(t0: float, label: str, acc: dict) -> float:
  t = time.perf_counter()
  if _TIMING: acc[label] = acc.get(label, 0.0) + (t - t0) * 1e6
  return t


def _buffer(t: Tensor) -> Buffer:
  """The device buffer behind a realized tensor, the same way Tensor._buffer gets it."""
  return cast(Buffer, t.realize().uop.buffer).ensure_allocated()


def _gm_params(src: str) -> int:
  """How many GM pointers the generated kernel takes.

  The launch has to hand the kernel exactly those, and a missing one is not a wrong answer: the card raised an
  aicore exception (507015) for a whole round because `cube_mm` stopped appending the scratch pointer while the
  symbol still declared one. Counted from the source, so the check cannot drift from the kernel.
  """
  sig = re.search(r"extern \"C\" __global__ \[aicore\] void \w+\((.*?)\) \{", src, re.S)
  if sig is None: raise RuntimeError(f"ASCEND cube: no kernel signature in\n{src[:400]}")
  return len([p for p in (x.strip() for x in sig.group(1).split(",")) if p])


def _register(dev, sym: str, src: str) -> tuple:
  """Compile and register once per symbol. Returns the stub to launch with, plus the kernel's GM parameter count."""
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
  _REGISTERED[sym] = entry = (hbuf, handle, stubbuf, name, bindata, _gm_params(src))
  return entry


def _pack_a(a: Tensor, mi: int, kf: int) -> Tensor:
  """[m][k] row-major -> [m fragment][k slice][16][16].

  cube_mm no longer needs this: the kernel packs its own operands with 2D DMAs (`layout="rowmajor"`). It stays
  because the pack rungs use it, and because a wrong strided copy and a wrong matmul look identical from
  outside -- that is exactly how the split-grid bug hid.
  """
  # contiguous() is not decoration: the ASCEND backend refuses a non-contiguous view, and a permute alone is
  # exactly that. It is a copy, so it is measurable -- and it is the cost a renderer-level version would not pay.
  return a.reshape(mi, FRACTAL, kf, FRACTAL).permute(0, 2, 1, 3).contiguous().reshape(mi * kf * FRACTAL * FRACTAL)


def _pack_b(b: Tensor, ni: int, kf: int) -> Tensor:
  """[k][n] row-major -> [n fragment][k slice][16][16]; kept for the pack rungs, see _pack_a."""
  return b.reshape(kf, FRACTAL, ni, FRACTAL).permute(2, 0, 1, 3).contiguous().reshape(ni * kf * FRACTAL * FRACTAL)


def _unpack_c(c: Tensor, mi: int, ni: int, m: int, n: int) -> Tensor:
  """[m fragment][n fragment][16][16] -> [m][n] row-major."""
  return c.reshape(mi, ni, FRACTAL, FRACTAL).permute(0, 2, 1, 3).contiguous().reshape(m, n)


# tensor dtypes the cube can multiply. bf16 travels as uint16 bits: numpy has no bfloat16, so the rung builds
# the bit patterns itself and hands the buffer over as-is
IN_OF = {dtypes.float16: "float16", dtypes.bfloat16: "bfloat16", dtypes.int8: "int8"}
# what the fixpipe can land in GM for each accumulator; the generator's QUANT table is the authority, this is
# the name mapping so a caller can ask for bf16 out without quoting a C type
OUT_NAME = {dtypes.float32: "float32", dtypes.bfloat16: "bfloat16", dtypes.int32: "int32"}
BITS_OF = {dtypes.uint16: "bfloat16"}     # a uint16 buffer read as bf16, for the rung that has no bf16 numpy


def cube_mm(a: Tensor, b: Tensor, dtype_in: str | None = None, dtype_out: "dtypes.DType|None" = None) -> Tensor:
  """c[m,n] fp32 = a[m,k] fp16 @ b[k,n] fp16, computed on the cube in one launch.

  m, n and k must be multiples of 16 and k at most 1024 (one mad over the whole k). Everything stays row-major
  on this side: the kernel packs its own operands, and with `out_layout="rowmajor"` it also lands the result in
  place (through a 1KB scratch block per fractal), so nothing is rearranged after the launch. `a` and `b` are
  cast and realised here, so this is a synchronous step in the graph rather than a kernel the scheduler can
  fuse: a deliberate intermediate.
  """
  if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0]:
    raise NotImplementedError(f"cube_mm takes a[m,k] and b[k,n], got {a.shape} and {b.shape}")
  dtype_in = dtype_in or IN_OF.get(a.dtype)
  if dtype_in not in ("float16", "bfloat16", "int8"):
    raise NotImplementedError(f"cube_mm multiplies fp16, bf16 or int8, not {a.dtype}")
  m, k = a.shape
  n = b.shape[1]
  # int8 packs 32 k per 32B fractal row (GetHwK0), the other operands 16
  k0 = K0_OF[dtype_in]
  if m % FRACTAL or n % FRACTAL or k % k0 or k > 1024:
    raise NotImplementedError(f"cube_mm needs m, n multiples of {FRACTAL} and k a multiple of {k0} for "
                              f"{dtype_in} (k <= 1024), got m={m} n={n} k={k}")
  mi, ni, kf = m // FRACTAL, n // FRACTAL, k // k0
  # int8 accumulates in int32 and the cube reads B n-major there, so the transpose is a real device op -- one
  # extra kernel, kept visible rather than folded into the cube kernel (the transpose *load* is not an option:
  # it spreads its non-k axis by two, measured)
  out_dt = dtype_out or (dtypes.int32 if dtype_in == "int8" else dtypes.float32)
  if dtype_in == "int8": b = b.permute(1, 0).contiguous()
  acc: dict[str, float] = {}
  t = time.perf_counter()
  # casting or copying a tensor that is already fp16 and contiguous still goes through tinygrad's graph, so ask
  # before doing it: the ops are no-ops in theory, and the timing says whether they are in practice
  # no cast when the operands are already the type the kernel multiplies; a bf16 buffer arrives as uint16 bits
  # and casting it would change the numbers, so it is passed through untouched
  same_in = a.dtype in IN_OF or (dtype_in == "bfloat16" and a.dtype in BITS_OF)
  a16 = a if same_in else a.cast(dtypes.float16)
  b16 = b if same_in else b.cast(dtypes.float16)
  t = _stamp(t, "cast", acc)
  a_buf, b_buf = _buffer(a16), _buffer(b16)
  t = _stamp(t, "realize in", acc)
  # The output must not go through Tensor.empty(): its realize() walks the whole compile-and-launch stack to
  # produce a buffer nobody reads, and that phase measured 1.3-1.6ms -- six times everything else in this
  # function. Allocate the tile directly and wrap it, so the only device work left is our own launch.
  key = (str(a.device), m, n, str(out_dt))
  ring = _OUTS.setdefault(key, [])
  if len(ring) < _OUT_RING:
    buf = Buffer(str(a.device), m * n * out_dt.itemsize, options=BufferSpec())
    buf.allocate()
    ring.append((buf, Tensor(UOp.from_buffer(buf, out_dt).reshape(m, n))))
  c_buf, out = ring[_OUT_IDX.setdefault(key, 0) % _OUT_RING]
  _OUT_IDX[key] += 1
  t = _stamp(t, "pick out", acc)
  dev = Device[str(a.device)]  # a.device is the device's name, not the Device object
  # the `__s<bytes>` suffix is how a kernel asks the runtime for its scratch pointer; see AscendProgram
  sym = f"cce_cube_mm{m}_{n}_{k}" + ("" if dtype_in == "float16" else "_i8" if dtype_in == "int8" else "_bf16") + \
        f"__s{m * n * out_dt.itemsize}"
  _, _, stubbuf, _, _, nparam = _register(dev, sym, cube_mm_src(sym, m=m, n=n, k=k, dtype_in=dtype_in,
                                                                dtype_out=OUT_NAME[out_dt],
                                                                layout="rowmajor",
                                                                out_layout="rowmajor"))
  t = _stamp(t, "register", acc)
  # Buffer._buf is the property that hands back the address the allocator got; BufferStorage.buf is the field
  args = b"".join(int(x._buf).to_bytes(8, "little") for x in (a_buf, b_buf, c_buf))
  # the symbol said `__s<bytes>`, so the kernel's fourth parameter is a scratch pointer; this path registers and
  # launches by hand rather than through AscendProgram, so it appends that pointer here. Forgetting it is not a
  # wrong answer, it is an aicore exception: the kernel dereferences whatever followed the three buffers.
  args += dev.scratch(m * n * out_dt.itemsize).to_bytes(8, "little")
  if len(args) // 8 != nparam:
    raise RuntimeError(f"ASCEND cube: {sym} takes {nparam} pointers, the launch passes {len(args) // 8}")
  cbuf = ctypes.create_string_buffer(args, len(args))        # a stack copy is fine: rtKernelLaunch copies it
  ops.rt("rtKernelLaunch", ctypes.c_void_p(ctypes.cast(stubbuf, ctypes.c_void_p).value), ctypes.c_uint32(1),
         ctypes.cast(cbuf, ctypes.c_void_p), ctypes.c_uint32(len(args)), None, ctypes.c_void_p(dev.stream))
  t = _stamp(t, "launch", acc)
  ops.rt("rtStreamSynchronize", ctypes.c_void_p(dev.stream))
  t = _stamp(t, "sync", acc)
  if _TIMING: print("CUBE mm phases (us): " + " ".join(f"{k}={v:.0f}" for k, v in acc.items()))
  return out


def _cube_ok(a: Tensor, b: Tensor) -> bool:
  """Is this matmul inside what the cube has been measured to do, on this device, with these dtypes?"""
  from tinygrad.helpers import getenv
  if not getenv("A_CUBE_MM", 0): return False
  try:
    if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0]: return False
    if a.dtype is not dtypes.float16 or b.dtype is not dtypes.float16: return False
    if str(a.device) != str(b.device) or not str(a.device).startswith("ASCEND"): return False
    m, k = a.shape
    cube_mm_bytes(m, b.shape[1], k)      # raises when the tile does not fit in L0A/L0B/L0C
    return True
  except Exception:
    return False


def install_matmul_hook() -> None:
  """Route `a @ b` to the cube for the shapes it can serve; everything else falls through untouched.

  A renderer-level swap is the cleaner place and it is the goal, but the kernel needs a fourth pointer for the
  1KB scratch the fixpipe lands in, and tinygrad packs launch arguments from the buffers it knows about. Until
  the runtime hands out that scratch (the symbol-name side channel `__b<blocks>` shows how), the honest place is
  one wrapper on the Python side: same rule for every caller, and a shape/dtype/device check that says no
  instead of guessing.

  Off by default (`A_CUBE_MM=1` turns it on): the results are more accurate than the vector path (fp16 in, fp32
  accumulate) but they are different code, and nobody should discover that by surprise.
  """
  from tinygrad.mixin.op import OpMixin
  from tinygrad.tensor import Tensor
  if getattr(Tensor.matmul, "_cce_cube", False): return
  orig = Tensor.matmul

  def matmul(self, x, reverse=False, dtype=None):
    a, b = (x, self) if reverse else (self, x)
    if _cube_ok(a, b):
      # A_CUBE_GRAPH picks the scheduler path (one kernel in the graph) over the eager launch; both are
      # measured on the card, and cube_graph explains why the former is the one that can fuse
      from extra.ascend.cube_graph import cube_ok as graph_ok, cube_matmul
      return cube_matmul(a, b) if graph_ok(a, b) else cube_mm(a, b)
    return orig(self, x, reverse=reverse, dtype=dtype)

  # patching the mixin is not enough: tinygrad's mixins are assembled into Tensor at class creation, so
  # Tensor.matmul is its own function object and `a @ b` never looks at OpMixin again
  matmul._cce_cube = True       # type: ignore[attr-defined]
  Tensor.matmul = matmul        # type: ignore[method-assign]
  if hasattr(OpMixin, "matmul"): OpMixin.matmul = matmul   # type: ignore[method-assign]
  if DEBUG >= 1: print("ASCEND cube: matmul hook installed, fp16 tiles go to the cube")
