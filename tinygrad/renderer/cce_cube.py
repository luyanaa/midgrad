"""The cube (matrix engine) body for the CCE backend, generated rather than hand-written.

Everything here comes from `extra/ascend/oncard.py cube`, which is the only place these parameters have been
run on silicon (Ascend 310B1, dav-m300). The facts that fix the shape of this file, each with a rung behind
it:

  * an AIC kernel body runs and receives its pointer arguments normally          (store)
  * TPipe::Init() is valid on the AIC branch, unlike AIV                        (tpipe)
  * the M, MTE1 and MTE2 queues are independent, so the three flag pairs are
    required -- the same flagless code came back exact once and garbage once     (mm_blk / mm_bt_race)
  * the fixpipe writes only with nz2ndEn off and dstStride counted in 32B
    blocks; the nz2nd form is a silent no-op                                    (mm_nz2nd)
  * B is k-major in memory and has to enter L0B transposed, A and the output do
    not                                                                         (mm_rand fit / mm_bt)

Precision is chosen in three independent places, and this module takes each one separately:

  dtype_in    what L0A/L0B hold: fp16 (half) or int8 -- the two the cube multiplies
  dtype_acc   what L0C accumulates in: fp32 for fp16 inputs, int32 for int8. Not a free choice, it follows
              from dtype_in; the fixpipe's SupportType table in kernel_operator_data_copy_impl.h only allows
              (float -> float/half/bf16/int8) and (int32 -> int32/int16/half/int8)
  dtype_out   what lands in GM: the accumulator as-is (NoQuant), or a quantised copy (F322F16, F322BF16).
              fp32, fp16 and int32 outputs have rungs on the card; bf16 is in the table because the fixpipe
              documents it, and numpy has no bfloat16 to compare against, so it is generated but unmeasured.

The envelope is what has been measured: one 16x16x16 tile and a block-stride output. That is deliberately
narrower than the hardware, which can chain several fractals per launch -- the K>16 loop and the M/N tiling
need their own rungs before they belong in a generator. Ask for anything outside the envelope and this raises
instead of guessing.
"""
from __future__ import annotations

# the cube's native tile on this class of part, from the platform ini (cube_m_size/n_size/k_size = 16)
FRACTAL = 16
# one fractal of fp16 is 16*16*2 bytes
FRACTAL_BYTES = FRACTAL * FRACTAL * 2

HEAD = """#include "kernel_operator.h"
using namespace AscendC;
"""

# the operand types the cube multiplies, and the accumulator each forces. int8 is deliberately absent: the
# card ran it and got 252/256 elements wrong with no nd/nz reading fitting, which is what a different fractal
# shape looks like -- a 32B row is 32 int8 and only 16 fp16. The headers special-case int4b_t in LoadData and
# nothing else, so the int8 fragment has to be measured before it can be generated (see ARCHS.md).
ACC_OF = {"float16": ("float", 4, "float")}
IN_ITEMSIZE = {"float16": 2}
INT8_REASON = "int8 is unmapped: a 32B fractal row holds 32 int8, not 16, and the card measured 252/256 wrong"
# the fixpipe's own conversion table: (accumulator, output) -> QuantMode_t. Everything not in here would be a
# silent no-op or a compile error, so it is a table and not a judgement call.
# Only the pairs whose quantiser needs no scale tensor. int32->half and fp32->int8 exist in the header but want
# deqScale / REQ8 arguments we have not measured, and generating them with NoQuant would quietly produce a
# different number than the name says -- exactly the class of mistake the nz2nd rung was.
QUANT = {("float", "float"): "NoQuant", ("float", "half"): "F322F16", ("float", "bfloat16_t"): "F322BF16",
         ("int32_t", "int32_t"): "NoQuant"}
OUT_OF = {"float32": "float", "float16": "half", "bfloat16": "bfloat16_t", "int32": "int32_t", "int8": "int8_t"}
OUT_ITEMSIZE = {"float": 4, "half": 2, "bfloat16_t": 2, "int32_t": 4, "int8_t": 1}


def _require(cond: bool, msg: str) -> None:
  if not cond: raise NotImplementedError(f"CCE cube: {msg}")


def _tile(m: int, n: int, k: int) -> None:
  """What has a rung behind it: M and N still one fractal, K as many whole fractals as the card confirms.

  K>16 goes into a single mad (k32e/k32f are exact), so it needs no accumulation -- which is just as well,
  because accumulating into L0C is not reachable through this API at all (see the flag matrix in ARCHS.md:
  initVal=true clears C, initVal=false reads a C that is not what the previous mad wrote). The operand contract
  for K>16 is that the caller passes the k slices as k/16 contiguous 16x16 tiles.
  """
  _require(m == FRACTAL and n == FRACTAL,
           f"M and N are still one fractal each, not m={m} n={n}; wider needs a fractal walk and has no rung")
  _require(k % FRACTAL == 0 and FRACTAL <= k <= 32,
           f"k must be 16 or 32 for now, not {k}; 32 is measured, larger is being probed and needs its rung")


def out_params(n: int, m: int, ctype_out: str) -> str:
  """The fixpipe's output descriptor. dstStride counts 32B blocks and an output row is n elements wide, so
  n*itemsize/32 blocks; nz2nd has to stay off -- with it on, this part writes nothing and reports no error."""
  nbytes = n * OUT_ITEMSIZE[ctype_out]
  _require(nbytes % 32 == 0, f"an output row of {n} x {ctype_out} does not fill whole 32B blocks")
  return (f"DataCopyCO12DstParams({n}, {m}, {nbytes // 32}, 0, QuantMode_t::NoQuant, 0, false, false)")


def out_params_quant(n: int, m: int, acc: str, ctype_out: str) -> str:
  quant = QUANT[(acc, ctype_out)]
  nbytes = n * OUT_ITEMSIZE[ctype_out]
  _require(nbytes % 32 == 0, f"an output row of {n} x {ctype_out} does not fill whole 32B blocks")
  return f"DataCopyCO12DstParams({n}, {m}, {nbytes // 32}, 0, QuantMode_t::{quant}, 0, false, false)"


def cube_mm_src(sym: str, m: int = FRACTAL, n: int = FRACTAL, k: int = FRACTAL,
                dtype_in: str = "float16", dtype_out: str = "float32") -> str:
  """A self-contained kernel computing c[m,n] = a[m,k] @ b[k,n] with the precisions asked for.

  The argument order is (a, b, c) and the pointer types follow dtype_in and dtype_out, so the host side packs
  three pointers of the matching widths. Nothing is tiled: one launch is one fractal.
  """
  _tile(m, n, k)
  _require(dtype_in in ACC_OF, INT8_REASON if dtype_in == "int8" else f"the cube multiplies fp16, not {dtype_in}")
  _require(dtype_out in OUT_OF, f"unknown output dtype {dtype_out}")
  acc, acc_size, acc_c = ACC_OF[dtype_in]
  ctype_out = OUT_OF[dtype_out]
  _require((acc, ctype_out) in QUANT,
           f"the fixpipe cannot take a {acc} accumulator out as {ctype_out}; see its SupportType table")
  in_c = "half" if dtype_in == "float16" else "int8_t"
  fragments = k // FRACTAL
  in_bytes = IN_ITEMSIZE[dtype_in] * FRACTAL * k            # every k slice lives in L1 at once
  tail = (f"  DataCopy(gc, l0c, {out_params_quant(n, m, acc, ctype_out)});\n")
  body = f"""extern "C" __global__ [aicore] void {sym}(__gm__ {in_c}* a, __gm__ {in_c}* b, __gm__ {ctype_out}* c) {{
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, {in_bytes});
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, {in_bytes});
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, {in_bytes});
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, {in_bytes});   // one L0 fragment per k slice
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, {FRACTAL * FRACTAL * acc_size});
  LocalTensor<{in_c}> l1a = bufA1.Get<{in_c}>(), l1b = bufB1.Get<{in_c}>();
  LocalTensor<{in_c}> l0a = bufA2.Get<{in_c}>(), l0b = bufB2.Get<{in_c}>();
  LocalTensor<{acc_c}> l0c = bufC1.Get<{acc_c}>();
  GlobalTensor<{in_c}> ga, gb; GlobalTensor<{ctype_out}> gc;
  ga.SetGlobalBuffer((__gm__ {in_c}*)a); gb.SetGlobalBuffer((__gm__ {in_c}*)b);
  gc.SetGlobalBuffer((__gm__ {ctype_out}*)c);
  DataCopy(l1a, ga, {FRACTAL * k});      // every k fragment for A
  DataCopy(l1b, gb, {FRACTAL * k});      // and for B
  // L1 is filled by MTE2 and read by MTE1: without this pair the load can run first and read a stale buffer
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  LoadData2DParams ld;
  // srcStride counts fragments: 1 is the next 512B, and 0 would read the first one k/16 times (measured)
  ld.startIndex = 0; ld.repeatTimes = {fragments}; ld.srcStride = {1 if fragments > 1 else 0};
  ld.sid = 0; ld.dstGap = 0; ld.ifTranspose = false;
  LoadData(l0a, l1a, ld);
  // B is k-major and the cube wants n-major in L0B; the layout fit on patterned inputs leaves A and the
  // output alone, so this one flag is the whole difference
  ld.ifTranspose = true;
  LoadData(l0b, l1b, ld);
  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
  MmadParams mp({m}, {n}, {k}, 0, false, true);   // one mad over the whole k
  Mmad(l0c, l0a, l0b, mp);
  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
{tail}}}
"""
  return HEAD + body


def cube_mm_bytes(m: int = FRACTAL, n: int = FRACTAL, k: int = FRACTAL, dtype_in: str = "float16") -> int:
  """How much of L1 and of L0 this kernel needs, for a renderer that has to fit it into a larger kernel."""
  _tile(m, n, k)
  acc_size = ACC_OF[dtype_in][1]
  return 4 * IN_ITEMSIZE[dtype_in] * FRACTAL * k + FRACTAL * FRACTAL * acc_size


def dtype_pairs() -> list[tuple[str, str]]:
  """Every (dtype_in, dtype_out) this generator will accept, for a test that walks them all."""
  return [(di, do) for di in ACC_OF for do, ctype in OUT_OF.items() if (ACC_OF[di][0], ctype) in QUANT]


if __name__ == "__main__":
  # `python -m tinygrad.renderer.cce_cube` prints the source for the one tile the card confirms
  print(cube_mm_src("cube_mm16"))
  print(f"// {cube_mm_bytes()} bytes of on-chip buffers, {FRACTAL}^3 multiply-adds")
  print(f"// dtype pairs this accepts: {', '.join(f'{i}->{o}' for i, o in dtype_pairs())}")
