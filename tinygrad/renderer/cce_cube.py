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

The envelope is what has been measured, and it is now a whole matmul rather than one fractal: M and N are any
multiple of 16 (each output fractal gets its own mad, measured exact in `m32`, `tile_m2`, `tile_2x2f`), K is
any multiple of 16 up to 1024 (one mad over the whole K, `emit_k32` .. `emit_k1024`). Two things are outside it
and both are hardware behaviour rather than taste:

  * one mad with n > 16 loses output bursts (`n32`: 288 of 512 words written), so N is always sliced
  * an output placed by dstStride pitch loses bursts too (`tile_n2`), so the result comes out fractal-major:
    [m fragment][n fragment][16][16], one block per fractal

The operand contract follows: the host packs A as [m fragment][k slice] and B as [n fragment][k slice] of
contiguous 16x16 tiles, because LoadData's srcStride counts 512B fragments and a row of a wide K or N is not
one. Ask for anything outside the envelope and this raises instead of guessing.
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
# bf16 is in here next to fp16 because the header types allow it and the mmad reads its operand type from the
# LocalTensor, not from a parameter -- but it is only "generated" until `oncard.py cube mm_bf16` passes on the
# card, which is the same rule int8 is held to. Same itemsize, same L0 footprint, different exponent range.
ACC_OF = {"float16": ("float", 4, "float"), "bfloat16": ("float", 4, "float")}
IN_ITEMSIZE = {"float16": 2, "bfloat16": 2}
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


def _tile(m: int, n: int, k: int, dtype_in: str = "float16") -> None:
  """What has a rung behind it: M and N any whole number of fractals, K up to 1024 in one mad.

  K>16 into a single mad means no L0C accumulation is needed -- which is just as well, because accumulating is
  not reachable through this API at all (see the flag matrix in ARCHS.md: initVal=true clears C, initVal=false
  reads a C that the previous mad did not leave there). The limits below are on-chip space, not taste: L0A and
  L0B are 64KB each, L0C is 128KB.
  """
  _require(m % FRACTAL == 0 and m >= FRACTAL and n % FRACTAL == 0 and n >= FRACTAL,
           f"m and n must be multiples of {FRACTAL}, not m={m} n={n}")
  _require(k % FRACTAL == 0 and FRACTAL <= k <= 1024, f"k must be a multiple of {FRACTAL} up to 1024, not {k}")
  item = IN_ITEMSIZE.get(dtype_in, 1)
  _require(m * k * item <= 64 * 1024, f"L0A needs {m * k * item} bytes for m={m} k={k}, over 64KB")
  _require(k * n * item <= 64 * 1024, f"L0B needs {k * n * item} bytes for k={k} n={n}, over 64KB")
  _require((m // FRACTAL) * (n // FRACTAL) * FRACTAL * FRACTAL * 4 <= 128 * 1024,
           f"L0C needs {(m // FRACTAL) * (n // FRACTAL)}KB of fractals for m={m} n={n}, over 128KB")


def out_params(n: int, m: int, ctype_out: str) -> str:
  """The fixpipe's output descriptor. dstStride counts 32B blocks and an output row is n elements wide, so
  n*itemsize/32 blocks; nz2nd has to stay off -- with it on, this part writes nothing and reports no error."""
  nbytes = n * OUT_ITEMSIZE[ctype_out]
  _require(nbytes % 32 == 0, f"an output row of {n} x {ctype_out} does not fill whole 32B blocks")
  return (f"DataCopyCO12DstParams({n}, {m}, {nbytes // 32}, 0, QuantMode_t::NoQuant, 0, false, false)")


def fractal_out_params(acc: str, ctype_out: str) -> str:
  """The fixpipe descriptor for one 16x16 output fractal.

  A fractal row is 16 elements, so dstStride is 16*itemsize/32 32B blocks (2 for fp32, 1 for fp16) and the next
  fractal starts exactly 1KB (fp32) or 512B (fp16) later. Placing a fractal into a *wider* row with dstStride as
  the row pitch loses most of its bursts -- `tile_n2`/`tile_2x2` write 272..288 of 512 words and `tile_n2f`
  writes all 512 -- so the output contract is fractal-major and there is no pitch parameter here.
  """
  quant = QUANT[(acc, ctype_out)]
  nbytes = FRACTAL * OUT_ITEMSIZE[ctype_out]
  _require(nbytes % 32 == 0, f"a fractal row of {FRACTAL} x {ctype_out} does not fill whole 32B blocks")
  return f"DataCopyCO12DstParams({FRACTAL}, {FRACTAL}, {nbytes // 32}, 0, QuantMode_t::{quant}, 0, false, false)"


def out_params_quant(n: int, m: int, acc: str, ctype_out: str) -> str:
  quant = QUANT[(acc, ctype_out)]
  nbytes = n * OUT_ITEMSIZE[ctype_out]
  _require(nbytes % 32 == 0, f"an output row of {n} x {ctype_out} does not fill whole 32B blocks")
  return f"DataCopyCO12DstParams({n}, {m}, {nbytes // 32}, 0, QuantMode_t::{quant}, 0, false, false)"


def cube_mm_src(sym: str, m: int = FRACTAL, n: int = FRACTAL, k: int = FRACTAL,
                dtype_in: str = "float16", dtype_out: str = "float32", layout: str = "fractal",
                out_layout: str = "fractal") -> str:
  """A self-contained kernel computing c[m,n] = a[m,k] @ b[k,n] with the precisions asked for.

  `layout` says who packed the operands:

    "fractal"   A and B already arrive as [m fragment][k slice] and [n fragment][k slice] of contiguous
                16x16 tiles (the `emit_*` rungs, and what the host side of cube_mm does)
    "rowmajor"  plain row-major A[m,k] and B[k,n], and this kernel packs them with one 2D DMA per fractal:
                a fractal is 16 rows of 16 elements with the matrix row pitch in between, which is exactly
                what DataCopyParams describes. This is the form a drop-in matmul kernel needs.

  `out_layout` says how the result leaves:

    "fractal"    fractal-major, [m fragment][n fragment][16][16], one contiguous block per fractal. No extra
                 argument.
    "rowmajor"   plain row-major c[m,n], which the fixpipe cannot write directly: dstStride is not a row pitch
                 on this part (4, 8, 16 and 32 blocks store identical bytes, see ARCHS.md), so each fractal goes
                 to a 1KB scratch block in GM first and a 2D DMA picks it up with the destination pitch. That
                 needs a fourth pointer, `s`, sized m*n elements.
  """
  _tile(m, n, k, dtype_in)
  _require(dtype_in in ACC_OF, INT8_REASON if dtype_in == "int8" else f"the cube multiplies fp16/bf16, not {dtype_in}")
  _require(dtype_out in OUT_OF, f"unknown output dtype {dtype_out}")
  _require(layout in ("fractal", "rowmajor"), f"layout is 'fractal' or 'rowmajor', not {layout}")
  _require(out_layout in ("fractal", "rowmajor"), f"out_layout is 'fractal' or 'rowmajor', not {out_layout}")
  acc, acc_size, acc_c = ACC_OF[dtype_in]
  ctype_out = OUT_OF[dtype_out]
  _require((acc, ctype_out) in QUANT,
           f"the fixpipe cannot take a {acc} accumulator out as {ctype_out}; see its SupportType table")
  in_c = {"float16": "half", "bfloat16": "bfloat16_t"}.get(dtype_in, "int8_t")
  mi, ni, kf = m // FRACTAL, n // FRACTAL, k // FRACTAL
  a_bytes, b_bytes = IN_ITEMSIZE[dtype_in] * m * k, IN_ITEMSIZE[dtype_in] * k * n
  cop = fractal_out_params(acc, ctype_out)
  row_bytes = FRACTAL * OUT_ITEMSIZE[ctype_out]                    # one fractal row, 32B or 64B
  _require(row_bytes % 32 == 0, f"a fractal row of {FRACTAL} x {ctype_out} does not fill whole 32B blocks")
  dst = "gs" if out_layout == "rowmajor" else "gc"                 # where the fixpipe lands
  out_lines = [f"  DataCopy({dst}[{FRACTAL * FRACTAL * (i * ni + j)}], l0c[{FRACTAL * FRACTAL * (i * ni + j)}], "
               f"{cop});" for i in range(mi) for j in range(ni)]
  second = ""
  if out_layout == "rowmajor":
    # a 16x16 fractal out of the scratch and into row-major c: 16 bursts of one fractal row, gap = the rest of
    # the output row. Both hops are the burst form, which is symmetric here.
    gap = (n * OUT_ITEMSIZE[ctype_out] - row_bytes) // 32
    second = "\n".join(
      [f"  SetFlag<HardEvent::FIX_MTE2>(EVENT_ID0); WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);"] +
      [f"  DataCopy(ubc[{frag * FRACTAL * FRACTAL}], gs[{frag * FRACTAL * FRACTAL}], "
       f"DataCopyParams({FRACTAL}, {row_bytes // 32}, 0, 0));" for frag in range(mi * ni)] +
      [f"  SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);"] +
      [f"  DataCopy(gc[{FRACTAL * n * (frag // ni) + FRACTAL * (frag % ni)}], "
       f"ubc[{frag * FRACTAL * FRACTAL}], DataCopyParams({FRACTAL}, {row_bytes // 32}, 0, {gap}));"
       for frag in range(mi * ni)] +
      [f"  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);"])
  mad_lines = [f"  MmadParams m{i}_{j}({FRACTAL}, {FRACTAL}, {k}, 0, false, true);\n"
               f"  Mmad(l0c[{FRACTAL * FRACTAL * (i * ni + j)}], l0a[{FRACTAL * k * i}], "
               f"l0b[{FRACTAL * k * j}], m{i}_{j});" for i in range(mi) for j in range(ni)]

  if layout == "fractal":
    dma = [f"  DataCopy(l1a, ga, {m * k});      // every m and k fragment for A",
           f"  DataCopy(l1b, gb, {k * n});      // every n and k fragment for B"]
    ld = ["  LoadData2DParams ld;", "  ld.startIndex = 0; ld.sid = 0; ld.dstGap = 0;",
          f"  ld.repeatTimes = {mi * kf}; ld.srcStride = {1 if mi * kf > 1 else 0}; ld.ifTranspose = false;",
          "  LoadData(l0a, l1a, ld);", "  // B is k-major in memory and the cube wants n-major in L0B",
          f"  ld.repeatTimes = {ni * kf}; ld.srcStride = {1 if ni * kf > 1 else 0}; ld.ifTranspose = true;",
          "  LoadData(l0b, l1b, ld);"]
  else:
    dma = [f"  DataCopy(l1a[{frag * FRACTAL * FRACTAL}], ga[{off}], "
           f"DataCopyParams({FRACTAL}, {FRACTAL * 2 // 32}, {(pitch - FRACTAL) * 2 // 32}, 0));"
           for frag, off, pitch in _fractal_gm_offsets(m, k, mi, kf, "a")] + \
          [f"  DataCopy(l1b[{frag * FRACTAL * FRACTAL}], gb[{off}], "
           f"DataCopyParams({FRACTAL}, {FRACTAL * 2 // 32}, {(pitch - FRACTAL) * 2 // 32}, 0));"
           for frag, off, pitch in _fractal_gm_offsets(n, k, ni, kf, "b")]
    ld = ["  LoadData2DParams ld;", "  ld.startIndex = 0; ld.sid = 0; ld.dstGap = 0;",
          "  ld.repeatTimes = 1; ld.srcStride = 0; ld.ifTranspose = false;"]
    ld += [f"  LoadData(l0a[{FRACTAL * k * i + FRACTAL * FRACTAL * t}], "
           f"l1a[{FRACTAL * FRACTAL * (i * kf + t)}], ld);" for i in range(mi) for t in range(kf)]
    ld += ["  ld.ifTranspose = true;"]
    ld += [f"  LoadData(l0b[{FRACTAL * k * j + FRACTAL * FRACTAL * t}], "
           f"l1b[{FRACTAL * FRACTAL * (j * kf + t)}], ld);" for j in range(ni) for t in range(kf)]

  extra = f", __gm__ {ctype_out}* s" if out_layout == "rowmajor" else ""
  ub_out = (f"  TBuf<TPosition::VECCALC> bufU; pipe.InitBuffer(bufU, {mi * ni * FRACTAL * FRACTAL * OUT_ITEMSIZE[ctype_out]});\n"
            f"  LocalTensor<{ctype_out}> ubc = bufU.Get<{ctype_out}>();\n") if out_layout == "rowmajor" else ""
  scratch_ptr = (f"  GlobalTensor<{ctype_out}> gs; gs.SetGlobalBuffer((__gm__ {ctype_out}*)s);\n"
                 if out_layout == "rowmajor" else "")
  body = f"""extern "C" __global__ [aicore] void {sym}(__gm__ {in_c}* a, __gm__ {in_c}* b, __gm__ {ctype_out}* c{extra}) {{
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, {a_bytes});   // [m fragment][k slice]
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, {b_bytes});   // [n fragment][k slice]
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, {a_bytes});
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, {b_bytes});
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, {mi * ni * FRACTAL * FRACTAL * acc_size});
{ub_out}
  LocalTensor<{in_c}> l1a = bufA1.Get<{in_c}>(), l1b = bufB1.Get<{in_c}>();
  LocalTensor<{in_c}> l0a = bufA2.Get<{in_c}>(), l0b = bufB2.Get<{in_c}>();
  LocalTensor<{acc_c}> l0c = bufC1.Get<{acc_c}>();
  GlobalTensor<{in_c}> ga, gb; GlobalTensor<{ctype_out}> gc;
  ga.SetGlobalBuffer((__gm__ {in_c}*)a); gb.SetGlobalBuffer((__gm__ {in_c}*)b);
  gc.SetGlobalBuffer((__gm__ {ctype_out}*)c);
{scratch_ptr}
{chr(10).join(dma)}
  // L1 is filled by MTE2 and read by MTE1: without this pair the load can run first and read a stale buffer
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
{chr(10).join(ld)}
  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
{chr(10).join(mad_lines)}
  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
{chr(10).join(out_lines)}
{second}}}
"""
  return HEAD + body


def _fractal_gm_offsets(width: int, k: int, frags: int, kf: int, which: str) -> list[tuple[int, int, int]]:
  """(ub fragment index, GM element offset, row pitch) for each 16x16 fractal of a row-major operand."""
  pitch = k if which == "a" else width
  out = []
  for i in range(frags):
    for t in range(kf):
      row = i * FRACTAL if which == "a" else t * FRACTAL        # A steps down m, B steps down k
      col = t * FRACTAL if which == "a" else i * FRACTAL        # A steps across k, B steps across n
      out.append((i * kf + t, row * pitch + col, pitch))
  return out


def cube_mm_bytes(m: int = FRACTAL, n: int = FRACTAL, k: int = FRACTAL, dtype_in: str = "float16") -> int:
  """How much of L1 and of L0 this kernel needs, for a renderer that has to fit it into a larger kernel."""
  _tile(m, n, k, dtype_in)
  acc_size = ACC_OF[dtype_in][1]
  item = IN_ITEMSIZE[dtype_in]
  return 2 * item * (m * k + k * n) + (m // FRACTAL) * (n // FRACTAL) * FRACTAL * FRACTAL * acc_size


def dtype_pairs() -> list[tuple[str, str]]:
  """Every (dtype_in, dtype_out) this generator will accept, for a test that walks them all."""
  return [(di, do) for di in ACC_OF for do, ctype in OUT_OF.items() if (ACC_OF[di][0], ctype) in QUANT]


if __name__ == "__main__":
  # `python -m tinygrad.renderer.cce_cube` prints the source for the one tile the card confirms
  print(cube_mm_src("cube_mm16"))
  print(f"// {cube_mm_bytes()} bytes of on-chip buffers, {FRACTAL}^3 multiply-adds")
  print(f"// dtype pairs this accepts: {', '.join(f'{i}->{o}' for i, o in dtype_pairs())}")
