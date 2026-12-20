"""The cube matmul as a node in the graph, not an eager launch.

The reason this exists: `cube_mm` (cube_tensor.py) realizes its operands and launches by hand, so every
matmul is its own sync point and nothing downstream can fuse into it. tinygrad already has the mechanism
for a kernel that is written by hand -- `UOp.custom_kernel`, the same one `nn.embedding`'s backward pass
uses -- and it keeps the kernel inside the schedule: one realize covers the matmul and whatever follows.

How the renderer knows: the kernel is named `cce_cube_mm<m>_<n>_<k>__s<bytes>`, and `CCERenderer.render_kernel`
reads the tile off that name before rendering anything (`cce.cube_tile`). The name is the only part of a
kernel the renderer receives intact: by then the body is address arithmetic over flat buffers and every
UOp's shape is `()` (see ARCHS.md), so the body below is written only to make the buffers the program's
parameters, in a known order, and is then thrown away.

`__s<bytes>` in the same name is the runtime side channel (`AscendProgram`): the fixpipe lands one fractal
in GM scratch before a 2D DMA moves it to its row-major home, and tinygrad only packs arguments for buffers
it knows about.
"""
from __future__ import annotations
import os
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp
from tinygrad.renderer.cce_cube import cube_mm_bytes

def _sym(m: int, n: int, k: int, dtype_in: str = "float16") -> str:
  """The kernel's symbol: the tile (and the operand type, when it is not fp16) plus `__s<bytes>`.

  The renderer reads the tile off this name -- it is the only part of a kernel that survives lowering
  intact (see ARCHS.md) -- and `__s` is the runtime's scratch side channel (see AscendProgram).
  """
  return f"cce_cube_mm{m}_{n}_{k}" + ("" if dtype_in == "float16" else "_bf16") + \
         f"__s{m * n * dtypes.float32.itemsize}"


def cube_ok(a: Tensor, b: Tensor) -> bool:
  """Is this matmul inside the tile the cube has been measured to do, on this device, with these dtypes?"""
  # os.environ, not helpers.getenv: getenv is functools.cache'd, so a rung that turns this on after some other
  # rung already asked would read a cached 0 for the life of the process (the same trap as A_CUBE_MM)
  if os.environ.get("A_CUBE_GRAPH", "0") not in ("1", "fuse"): return False
  if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0]: return False
  if a.dtype not in (dtypes.float16, dtypes.bfloat16) or b.dtype is not a.dtype: return False
  if str(a.device) != str(b.device) or not str(a.device).startswith("ASCEND"): return False
  m, k = a.shape
  try: cube_mm_bytes(m, b.shape[1], k)      # raises when the tile does not fit in L0A/L0B/L0C
  except Exception: return False
  return True


def cube_matmul(a: Tensor, b: Tensor) -> Tensor:
  """c[m,n] fp32 = a[m,k] fp16 @ b[k,n] fp16, as one kernel in the graph."""
  if not cube_ok(a, b):
    raise NotImplementedError(f"cube_matmul: {a.shape} x {b.shape} {a.dtype}/{b.dtype} on {a.device} is outside the tile")
  m, k = a.shape
  n = b.shape[1]
  out = Tensor(UOp.alloc((m, n), dtypes.float32, device=str(a.device)))

  def fxn(pa: UOp, pb: UOp, pc: UOp) -> UOp:
    # This body is never rendered -- `render_kernel` sees the name and emits the cube kernel -- so it is kept
    # to the least that makes the three buffers the program's parameters, in the order (a, b, c), and that
    # passes dtype verification. A full dot expression also works, but a reduce makes three loop ranges whose
    # nesting `add_control_flow` then has to order, and that is a fight with the linearizer over a body
    # nobody reads: measured, the same graph passed at 16x16x32 and tripped `assert r not in deps[x]` at
    # 16x16x16.
    part = (pa.index(0, 0).load() + pb.index(0, 0).load()).cast(dtypes.float32)
    dt_in = "bfloat16" if a.dtype is dtypes.bfloat16 else "float16"
    return pc.index(0, 0).store(part).sink(arg=KernelInfo(name=_sym(m, n, k, dt_in)))

  # custom_kernel hands back every source with the call as a dependency; the output is the one it wrote
  return a.custom_kernel(b, out, fxn=fxn)[2]
