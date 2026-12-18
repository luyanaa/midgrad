"""The cube (matrix engine) body for the CCE backend, generated rather than hand-written.

Everything here comes from `extra/ascend/oncard.py cube`, which is the only place these parameters have been
run on silicon (Ascend 310B1, dav-m300). The five facts that fix the shape of this file, each with a rung
behind it:

  * an AIC kernel body runs and receives its pointer arguments normally          (store)
  * TPipe::Init() is valid on the AIC branch, unlike AIV                        (tpipe)
  * the M, MTE1 and MTE2 queues are independent, so the three flag pairs are
    required -- the same flagless code came back exact once and garbage once     (mm_blk / mm_bt_race)
  * the fixpipe writes only with nz2ndEn off and dstStride counted in 32B
    blocks; the nz2nd form is a silent no-op                                    (mm_nz2nd)
  * B is k-major in memory and has to enter L0B transposed, A and the output do
    not                                                                         (mm_rand fit / mm_bt)

The envelope is what has been measured: one 16x16x16 fp16 tile, fp32 accumulator, block-stride output. That
is deliberately narrower than the hardware, which can chain several fractals per launch -- the K>16 loop and
the M/N tiling need their own rungs before they belong in a generator. Ask for anything outside the envelope
and this raises instead of guessing.
"""
from __future__ import annotations
from tinygrad.helpers import prod

# the cube's native tile on this class of part, from the platform ini (cube_m_size/n_size/k_size = 16)
FRACTAL = 16
# one fractal of fp16 is 16*16*2 bytes
FRACTAL_BYTES = FRACTAL * FRACTAL * 2

HEAD = """#include "kernel_operator.h"
using namespace AscendC;
"""


def _require(cond: bool, msg: str) -> None:
  if not cond: raise NotImplementedError(f"CCE cube: {msg}")


def out_params(n: int, m: int) -> str:
  """The fixpipe's output descriptor. dstStride is in 32B blocks and the row is n fp32 wide, so n*4/32 blocks;
  nz2nd has to stay off -- with it on, this part writes nothing at all and reports no error."""
  _require(n * 4 % 32 == 0, f"an output row of {n} fp32 does not fill whole 32B blocks")
  return f"DataCopyCO12DstParams({n}, {m}, {n * 4 // 32}, 0, QuantMode_t::NoQuant, 0, false, false)"


def cube_mm_src(sym: str, m: int = FRACTAL, n: int = FRACTAL, k: int = FRACTAL) -> str:
  """A self-contained kernel computing c[m,n] = a[m,k] @ b[k,n], all fp16 in and fp32 out, one launch.

  The argument order is (a, b, c) with a, b half* and c float*, so the host side packs three pointers. Nothing
  is tiled: one launch is one fractal, which is the case the card confirms to the last bit.
  """
  _require(m == FRACTAL and n == FRACTAL and k == FRACTAL,
           f"only the measured {FRACTAL}^3 tile is generated, not m={m} n={n} k={k}; K>16 needs a "
           "repeatTimes/srcStride loop and M/N>16 needs a fractal walk, and neither has a rung yet")
  body = f"""extern "C" __global__ [aicore] void {sym}(__gm__ half* a, __gm__ half* b, __gm__ float* c) {{
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, {FRACTAL_BYTES});
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, {FRACTAL_BYTES});
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, {FRACTAL_BYTES});
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, {FRACTAL_BYTES});
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, {FRACTAL * FRACTAL * 4});
  LocalTensor<half> l1a = bufA1.Get<half>(), l1b = bufB1.Get<half>();
  LocalTensor<half> l0a = bufA2.Get<half>(), l0b = bufB2.Get<half>();
  LocalTensor<float> l0c = bufC1.Get<float>();
  GlobalTensor<half> ga, gb; GlobalTensor<float> gc;
  ga.SetGlobalBuffer((__gm__ half*)a); gb.SetGlobalBuffer((__gm__ half*)b); gc.SetGlobalBuffer((__gm__ float*)c);
  DataCopy(l1a, ga, {m * k});
  DataCopy(l1b, gb, {k * n});
  // L1 is filled by MTE2 and read by MTE1: without this pair the load can run first and read a stale buffer
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  LoadData2DParams ld;
  ld.startIndex = 0; ld.repeatTimes = 1; ld.srcStride = 0; ld.sid = 0; ld.dstGap = 0; ld.ifTranspose = false;
  LoadData(l0a, l1a, ld);
  // B is k-major and the cube wants n-major in L0B; the layout fit on patterned inputs leaves A and the
  // output alone, so this one flag is the whole difference
  ld.ifTranspose = true;
  LoadData(l0b, l1b, ld);
  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
  MmadParams mp({m}, {n}, {k}, 0, false, true);
  Mmad(l0c, l0a, l0b, mp);
  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
  DataCopy(gc, l0c, {out_params(n, m)});
}}
"""
  return HEAD + body


def cube_mm_bytes(m: int = FRACTAL, n: int = FRACTAL, k: int = FRACTAL) -> int:
  """How much of L1 and of L0 this kernel needs, for a renderer that has to fit it in a larger kernel."""
  _require(m == n == k == FRACTAL, "only the measured tile has a size")
  return 4 * FRACTAL_BYTES + FRACTAL * FRACTAL * 4


if __name__ == "__main__":
  # `python -m tinygrad.renderer.cce_cube` prints the source for the one tile the card confirms
  print(cube_mm_src("cube_mm16"))
  print(f"// {cube_mm_bytes()} bytes of on-chip buffers, {prod((FRACTAL, FRACTAL, FRACTAL))} multiply-adds")
