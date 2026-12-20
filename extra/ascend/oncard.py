#!/usr/bin/env python3
"""On-card checks for the Ascend backend: is the number right, and how long did it take.

Nothing here is a probe of the toolchain (extra/ascend/probes.py does that, and runs without a card).
This is the part that only a real NPU can answer, so every case compares tinygrad's output against a
numpy reference and times it.

  python extra/ascend/oncard.py                       # every case, one child process each
  python extra/ascend/oncard.py --arch dav-c220-vec   # pick the arch (A_ARCH does the same)
  python extra/ascend/oncard.py --only mul,tile_pp    # a subset
  python extra/ascend/oncard.py --mock                # compile only, no card (checks the harness)
  python extra/ascend/oncard.py case mul              # the child, used by the parent
  python extra/ascend/oncard.py whoami                # which SoC is here, and which dav arch it maps to
  python extra/ascend/oncard.py sweep                 # N vs blocks vs ms vs GB/s

Each case runs in its own process with its own timeout: a bad pipe sync hangs the core, and a hang
must not eat the rest of the run. The parent prints one line per case, so the whole table is pasteable.

What this is *for*: exploring. A shape or an instruction gets a rung here first, and once it is known good it is
promoted into the suite -- `test/device/ascend/test_cube_src.py` for what the generator emits (no card needed)
and `test/device/ascend/test_cube.py` for the numbers on the card. Both skip cleanly without an NPU, so the
guard against a regression is those tests, not this table; a rung that a test already covers is history, kept
because the negative results are worth reading.
"""
from __future__ import annotations
import os, subprocess, sys, time


# tinygrad itself needs 3.11+ (typing.ParamSpec, int|None in every signature); CANN ships 3.7/3.9, which is
# why the first import fails with an ImportError rather than anything about the card. Say so plainly.
if sys.version_info < (3, 11):
  sys.exit(f"{os.path.basename(__file__)} needs python >= 3.11 (tinygrad's floor); this is "
           f"{sys.version.split()[0]} at {sys.executable}\n"
           f"  conda create -y -n tg python=3.12 numpy && conda activate tg\n"
           f"then rerun it with that interpreter (CANN's own python is not involved).")


HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

# name -> (numpy dtype, what it is for)
CASES: dict[str, str] = {
  # the vector path, one intrinsic each
  "fill":       "a constant fill (a bit pattern, because dav-m100 has no scalar fp)",
  "mul":        "x * 3.0 -> vmuls, the immediate form",
  "add":        "x + y -> vadd, two loads and one store",
  "fma":        "x + y*2.0 -> two statements, one temporary",
  "two_ops":    "(x + y) * (x - y) -> four statements",
  "neg":        "x * -1.0 -> vmuls -1",
  "half":       "fp16 element-wise: a different element width, so a different mask",
  # the parts that are easy to get wrong
  "multi_block": "8192 elements = 64 blocks: each aicore must move only its own slice",
  "tile":       "A_UB_SIZE=512 forces chunks inside a block: chunk 0..K-1 must cover it exactly",
  "tile_pp":    "the same, with the two-bank ping-pong (prefetch + event per bank)",
  "tile_nosync": "the same, with A_SYNC=0: our flags off, the compiler's own sync only",
  "int32":      "int element-wise: on m100 the raw scalar forms are gated, so this is the per-lane body",
  "permute":    "a transpose+contiguous: a copy kernel, not the vector path",
}

def child(name: str) -> int:
  import numpy as np
  from tinygrad import Tensor, Device, dtypes
  from tinygrad.helpers import Context

  dev = None
  with Context(DEV="ASCEND"):
    dev = Device["ASCEND"]
    if name.startswith("tile") and dev.arch_info.tier == "micro":
      # the micro tier emits one call per statement over the whole chunk, so there is no chunk loop to
      # force with A_UB_SIZE -- the knob would only make the UB assert fire. Say so instead of failing.
      print(f"CASE {name} SKIP the micro tier does not tile yet (one call per statement, no chunk loop)")
      return 0
    if getattr(dev, "mock", False):
      # --mock still builds and compiles every case: it checks the harness, not the hardware
      try: run_case(name, np, Tensor, dtypes)[0].realize()
      except Exception as e: print(f"CASE {name} FAIL {type(e).__name__}: {str(e).splitlines()[0][:200]}"); return 1
      print(f"CASE {name} SKIP mock: {len(dev.launches)} kernels compiled, nothing executed")
      return 0
    try:
      out, want = run_case(name, np, Tensor, dtypes)
    except Exception as e:
      print(f"CASE {name} FAIL {type(e).__name__}: {str(e).splitlines()[0][:200]}")
      return 1
    # copy-out happens before the timer stops: reading the result is part of being right
    got = out.numpy()
    dev.synchronize()
    err = float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64)))) if got.size else 0.0
    ok = got.shape == want.shape and np.allclose(got, want, rtol=1e-3, atol=1e-3)
    # a second pass, timed: warm, then 20 launches
    t0 = time.perf_counter()
    for _ in range(20): run_case(name, np, Tensor, dtypes)[0].numpy()
    dev.synchronize()
    ms = (time.perf_counter() - t0) / 20 * 1e3
    if ok:
      print(f"CASE {name} OK n={got.size} max_abs_err={err:.3g} ms={ms:.3f}")
      return 0
    bad = np.flatnonzero(~np.isclose(got.ravel(), want.ravel(), rtol=1e-3, atol=1e-3))[:8]
    print(f"CASE {name} FAIL max_abs_err={err:.3g} first_bad={bad.tolist()} got={got.ravel()[bad].tolist()[:8]} "
          f"want={want.ravel()[bad].tolist()[:8]}")
    return 1

def run_case(name: str, np, Tensor, dtypes):
  """(result tensor, expected numpy). The expected side is always plain numpy, never tinygrad."""
  def inp(n: int, dt=np.float32, shift: float = 0.0):
    # cast last: adding after the cast promotes back to f64, and ccec has no f64 vector ops
    return Tensor((np.linspace(-1.0, 1.0, n) + np.float64(shift)).astype(dt))

  if name == "fill":
    return Tensor.ones(1024, dtype=dtypes.float32), np.ones(1024, np.float32)
  if name in ("mul", "add", "fma", "two_ops", "neg", "half", "multi_block"):
    n = {"half": 1024, "multi_block": 8192}.get(name, 1024)
    dt, ndt = (np.float16, dtypes.float16) if name == "half" else (np.float32, dtypes.float32)
    x, y = inp(n, dt), inp(n, dt, 0.5)
    nx, ny = np.linspace(-1, 1, n).astype(dt), (np.linspace(-1, 1, n) + np.float64(0.5)).astype(dt)
    if name == "mul":   return x * 3.0, nx * np.float32(3.0)
    if name == "add":   return x + y, nx + ny
    if name == "fma":   return x + y * 2.0, nx + ny * np.float32(2.0)
    if name == "two_ops": return (x + y) * (x - y), (nx + ny) * (nx - ny)
    if name == "neg":   return -x, -nx
    if name == "half":  return x * y, nx * ny
    return x + y, nx + ny                       # multi_block
  if name in ("tile", "tile_pp", "tile_nosync"):
    return inp(8192) * 3.0, np.linspace(-1, 1, 8192).astype(np.float32) * np.float32(3.0)
  if name == "int32":
    x = Tensor((np.arange(256) % 64).astype(np.int32))
    return x + 2, (np.arange(256) % 64).astype(np.int32) + 2
  if name == "permute":
    base = np.linspace(-1, 1, 1024).astype(np.float32).reshape(32, 32)
    return Tensor(base).transpose().contiguous(), np.ascontiguousarray(base.T)
  raise SystemExit(f"unknown case {name}")

# ---------------------------------------------------------------- bare kernels
#
# When a kernel that tinygrad generated faults the core, the question is which layer is at fault: the
# launch, the DMA, the AscendC wrapper, or the vector instruction. These are hand-written, one idea each,
# and they go through the same register/launch path as everything else -- so the first one that fails is
# the floor. `bare` needs no tinygrad codegen: only ccec and the card.

BARE_GM = 'extern "C" __global__ [aicore] void {fn}(__gm__ float* p0, __gm__ float* p1) {{\n{body}\n}}\n'
BARE_MICRO = ('#include "kernel_operator.h"\n\n'
              'extern "C" __global__ [aicore] void {fn}(__gm__ float* p0, __gm__ float* p1) {{\n  {body}\n}}\n')
BARE_AS = ('#include "kernel_operator.h"\nusing namespace AscendC;\n\n'
           'extern "C" __global__ [aicore] void {fn}(GM_ADDR p0, GM_ADDR p1) {{\n{body}\n}}\n')
def bare_slices(guard:bool) -> str:
  """Two tinygrad blocks per block, straight-line: the emitter's multi-slice body, hand-written.

  Same declarations as the exact `unroll_mul_sync`, plus the per-block addresses the emitter computes.
  `guard=True` wraps the second slice in the runtime `if` the emitter used to emit, which on this grid is
  always taken -- so if the two cases disagree, the branch is the whole difference.
  """
  out = ["using namespace AscendC;",
         "__ubuf__ float* src = (__ubuf__ float*)0;",
         "__ubuf__ float* dst = (__ubuf__ float*)512;",
         "uint64_t mask[2] = {0xffffffffffffffffULL, 0xffffffffffffffffULL};",
         "UnaryRepeatParams rp; rp.srcRepStride = 4; rp.dstRepStride = 4;",
         "int blk = (int)get_block_idx()*256;",         # one get_block_idx(): the guard is the only variable
         "set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
         "set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);"]
  for j in (0, 1):
    lines = ["wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
             f"copy_gm_to_ubuf(src, p0 + blk + {j * 128}, 0, 1, 16, 0, 0);",
             "set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
             "wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
             "wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
             "MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
             "set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
             "set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
             "wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
             f"copy_ubuf_to_gm(p1 + blk + {j * 128}, dst, 0, 1, 16, 0, 0);",
             "set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);"]
    out += [f"if (blk + 128 < 1024) {{", *("  " + x for x in lines), "}"] if (guard and j == 1) else lines
  return "\n  ".join([*out,
                      "wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
                      "wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);"])

BARE:dict[str, tuple[str, int, str, int|None]] = {
  # name: (source, params, what it proves when it passes, blockDim or None for A_BLOCKS)
  "nop": (BARE_GM.format(fn="bare_nop", body="  (void)p0; (void)p1;"), 2,
          "dispatch: register, launch, sync -- no instruction executed", None),
  "dma": (BARE_GM.format(fn="bare_dma", body="\n".join([
            "  __ubuf__ float* u = (__ubuf__ float*)0;",
            "  copy_gm_to_ubuf(u, p0 + (int)get_block_idx()*128, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "  copy_ubuf_to_gm(p1 + (int)get_block_idx()*128, u, 0, 1, 16, 0, 0);"])), 2,
          "MTE2/MTE3 and UB addressing: 512B in, 512B out, no compute", None),
  "asc_nop": (BARE_AS.format(fn="bare_asc_nop", body="  (void)p0; (void)p1;"), 2,
          "the AscendC translation unit itself: same empty body, only the include and the prologue differ", None),
  "asc_nop_dma": (BARE_AS.format(fn="bare_asc_nop_dma", body="\n".join([
            "  __ubuf__ float* u = (__ubuf__ float*)0;",
            "  copy_gm_to_ubuf(u, (__gm__ float*)p0 + (int)get_block_idx()*128, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "  copy_ubuf_to_gm((__gm__ float*)p1 + (int)get_block_idx()*128, u, 0, 1, 16, 0, 0);"])), 2,
          "the dma body, compiled as AscendC instead of raw", None),
  "asc_pipe_ub0": (BARE_AS.format(fn="bare_asc_pipe_ub0", body="\n".join([
            "  TPipe pipe; TBuf<TPosition::VECCALC> b0;",
            "  pipe.InitBuffer(b0, 512); LocalTensor<float> u = b0.Get<float>();",
            "  (void)u;",
            "  copy_gm_to_ubuf((__ubuf__ float*)0, (__gm__ float*)p0 + (int)get_block_idx()*128, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "  copy_ubuf_to_gm((__gm__ float*)p1 + (int)get_block_idx()*128, (__ubuf__ float*)0, 0, 1, 16, 0, 0);"])), 2,
          "TPipe + InitBuffer, but the DMA still at UB 0: separates TPipe itself from the address it hands out", None),
  "asc_tbuf": (BARE_AS.format(fn="bare_asc_tbuf", body="\n".join([
            "  TPipe pipe; TBuf<TPosition::VECCALC> b0;",
            "  pipe.InitBuffer(b0, 512); LocalTensor<float> u = b0.Get<float>();",
            "  __ubuf__ float* r = (__ubuf__ float*)u.GetPhyAddr();",
            "  copy_gm_to_ubuf(r, (__gm__ float*)p0 + (int)get_block_idx()*128, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "  copy_ubuf_to_gm((__gm__ float*)p1 + (int)get_block_idx()*128, r, 0, 1, 16, 0, 0);"])), 2,
          "TPipe/TBuf alone: the AscendC allocator, but the copy done with raw intrinsics", None),
  "asc_copy": (BARE_AS.format(fn="bare_asc_copy", body="\n".join([
            "  TPipe pipe; TBuf<TPosition::VECCALC> b0;",
            "  pipe.InitBuffer(b0, 512); LocalTensor<float> u = b0.Get<float>();",
            "  GlobalTensor<float> g0, g1;",
            "  g0.SetGlobalBuffer((__gm__ float*)p0); g1.SetGlobalBuffer((__gm__ float*)p1);",
            "  DataCopy(u, g0[(int)GetBlockIdx()*128], 128);",
            "  SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);",
            "  SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);",
            "  DataCopy(g1[(int)GetBlockIdx()*128], u, 128);"])), 2,
          "the AscendC wrapper: TPipe/TBuf/GlobalTensor/DataCopy, still no vector op", None),
  "asc_dc_io": (BARE_AS.format(fn="bare_asc_dc_io", body="\n".join([
            "  TPipe pipe; TBuf<TPosition::VECIN> bi; TBuf<TPosition::VECOUT> bo;",
            "  pipe.InitBuffer(bi, 512); pipe.InitBuffer(bo, 512);",
            "  LocalTensor<float> u = bi.Get<float>();",
            "  GlobalTensor<float> g0, g1;",
            "  g0.SetGlobalBuffer((__gm__ float*)p0); g1.SetGlobalBuffer((__gm__ float*)p1);",
            "  DataCopy(u, g0[(int)GetBlockIdx()*128], 128);",
            "  SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);",
            "  SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);",
            "  DataCopy(g1[(int)GetBlockIdx()*128], u, 128);"])), 2,
          "the same DataCopy on VECIN/VECOUT instead of VECCALC", None),
  "asc_dup": (BARE_AS.format(fn="bare_asc_dup", body="\n".join([
            "  TPipe pipe; TBuf<TPosition::VECCALC> b0;",
            "  pipe.InitBuffer(b0, 512); LocalTensor<float> u = b0.Get<float>();",
            "  GlobalTensor<float> g1; g1.SetGlobalBuffer((__gm__ float*)p1);",
            "  Duplicate(u, (float)(1.0), 128);",
            "  SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);",
            "  DataCopy(g1[(int)GetBlockIdx()*128], u, 128);"])), 2,
          "one vector op (Duplicate over 128 floats) -- the body of tinygrad's fill kernel", None),
  "impl_mul": (BARE_MICRO.format(fn="bare_impl_mul", body="\n  ".join([
            "using namespace AscendC;",
            "__ubuf__ float* src = (__ubuf__ float*)0;",
            "__ubuf__ float* dst = (__ubuf__ float*)512;",
            "copy_gm_to_ubuf(src, p0 + (int)get_block_idx()*128, 0, 1, 16, 0, 0);",
            "set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "uint64_t mask[2] = {0xffffffffffffffffULL, 0xffffffffffffffffULL};",
            "UnaryRepeatParams rp;   // one repeat covers 32 fp32 (128B): 4 blocks of 32B",
            "rp.srcRepStride = 4; rp.dstRepStride = 4;",
            "MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "copy_ubuf_to_gm(p1 + (int)get_block_idx()*128, dst, 0, 1, 16, 0, 0);"])), 2,
          "the vendor's own pointer loop (MulsImpl) instead of hand-written vsldb/vmuls/vsstb", 1),
  # no loop at all: eight slices written out. A loop around the raw DMA and vector intrinsics does not
  # iterate on this core (see loop_addr), so this is the candidate that replaces it
  "unroll_mul": (BARE_MICRO.format(fn="bare_unroll_mul", body="\n  ".join([
            "using namespace AscendC;",
            "__ubuf__ float* src = (__ubuf__ float*)0;",
            "__ubuf__ float* dst = (__ubuf__ float*)512;",
            "uint64_t mask[2] = {0xffffffffffffffffULL, 0xffffffffffffffffULL};",
            "UnaryRepeatParams rp; rp.srcRepStride = 4; rp.dstRepStride = 4;",
            *["  copy_gm_to_ubuf(src, p0 + 0, 0, 1, 16, 0, 0);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  copy_ubuf_to_gm(p1 + 0, dst, 0, 1, 16, 0, 0);",
            "  copy_gm_to_ubuf(src, p0 + 128, 0, 1, 16, 0, 0);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  copy_ubuf_to_gm(p1 + 128, dst, 0, 1, 16, 0, 0);",
            "  copy_gm_to_ubuf(src, p0 + 256, 0, 1, 16, 0, 0);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  copy_ubuf_to_gm(p1 + 256, dst, 0, 1, 16, 0, 0);",
            "  copy_gm_to_ubuf(src, p0 + 384, 0, 1, 16, 0, 0);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  copy_ubuf_to_gm(p1 + 384, dst, 0, 1, 16, 0, 0);",
            "  copy_gm_to_ubuf(src, p0 + 512, 0, 1, 16, 0, 0);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  copy_ubuf_to_gm(p1 + 512, dst, 0, 1, 16, 0, 0);",
            "  copy_gm_to_ubuf(src, p0 + 640, 0, 1, 16, 0, 0);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  copy_ubuf_to_gm(p1 + 640, dst, 0, 1, 16, 0, 0);",
            "  copy_gm_to_ubuf(src, p0 + 768, 0, 1, 16, 0, 0);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  copy_ubuf_to_gm(p1 + 768, dst, 0, 1, 16, 0, 0);",
            "  copy_gm_to_ubuf(src, p0 + 896, 0, 1, 16, 0, 0);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  copy_ubuf_to_gm(p1 + 896, dst, 0, 1, 16, 0, 0);"]])), 2,
          "eight slices written out, no loop, ccec's own sync", 1),
  "unroll_mul_sync": (BARE_MICRO.format(fn="bare_unroll_mul_sync", body="\n  ".join([
            "using namespace AscendC;",
            "__ubuf__ float* src = (__ubuf__ float*)0;",
            "__ubuf__ float* dst = (__ubuf__ float*)512;",
            "uint64_t mask[2] = {0xffffffffffffffffULL, 0xffffffffffffffffULL};",
            "UnaryRepeatParams rp; rp.srcRepStride = 4; rp.dstRepStride = 4;",
            *["  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  copy_gm_to_ubuf(src, p0 + 0, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  copy_ubuf_to_gm(p1 + 0, dst, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  copy_gm_to_ubuf(src, p0 + 128, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  copy_ubuf_to_gm(p1 + 128, dst, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  copy_gm_to_ubuf(src, p0 + 256, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  copy_ubuf_to_gm(p1 + 256, dst, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  copy_gm_to_ubuf(src, p0 + 384, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  copy_ubuf_to_gm(p1 + 384, dst, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  copy_gm_to_ubuf(src, p0 + 512, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  copy_ubuf_to_gm(p1 + 512, dst, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  copy_gm_to_ubuf(src, p0 + 640, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  copy_ubuf_to_gm(p1 + 640, dst, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  copy_gm_to_ubuf(src, p0 + 768, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  copy_ubuf_to_gm(p1 + 768, dst, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  copy_gm_to_ubuf(src, p0 + 896, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  copy_ubuf_to_gm(p1 + 896, dst, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);"]])), 2,
          "the same eight slices, each bracketed by the four flag pairs", 1),
  # what the two special registers actually are on this core: `get_block_num()` is the stride of the
  # grid-stride loop, so if it is not blockDim the loop either does nothing or never ends
  "sysvars": (BARE_GM.format(fn="bare_sysvars", body="\n  ".join([
            "__ubuf__ float* u = (__ubuf__ float*)0;",
            "u[0] = (float)get_block_idx();",
            "u[1] = (float)get_block_num();",
            "u[2] = 0.0f; u[3] = 0.0f;",
            "set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);",
            "wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);",
            "copy_ubuf_to_gm(p1, u, 0, 1, 1, 0, 0);"])), 2,
          "get_block_idx() and get_block_num(), written out as floats", 3),
  # the same loop but with a plain counter and a plain address: separates "a DMA inside a loop" from
  # "the block registers"
  "loop_addr": (BARE_MICRO.format(fn="bare_loop_addr", body="\n  ".join([
            "using namespace AscendC;",
            "__ubuf__ float* src = (__ubuf__ float*)0;",
            "__ubuf__ float* dst = (__ubuf__ float*)512;",
            "uint64_t mask[2] = {0xffffffffffffffffULL, 0xffffffffffffffffULL};",
            "UnaryRepeatParams rp; rp.srcRepStride = 4; rp.dstRepStride = 4;",
            "for (int i = 0; i < 8; ++i) {",
            "  copy_gm_to_ubuf(src, p0 + i*128, 0, 1, 16, 0, 0);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  copy_ubuf_to_gm(p1 + i*128, dst, 0, 1, 16, 0, 0);",
            "}"])), 2,
          "a loop over eight 512B slices with a plain counter, one launch", 1),
  # tinygrad's kernel shape, hand-written: 8 tinygrad blocks walked by one launch, no flags of ours
  "grid_mul": (BARE_MICRO.format(fn="bare_grid_mul", body="\n  ".join([
            "using namespace AscendC;",
            "__ubuf__ float* src = (__ubuf__ float*)0;",
            "__ubuf__ float* dst = (__ubuf__ float*)512;",
            "uint64_t mask[2] = {0xffffffffffffffffULL, 0xffffffffffffffffULL};",
            "UnaryRepeatParams rp; rp.srcRepStride = 4; rp.dstRepStride = 4;",
            "for (int vb = (int)get_block_idx(); vb < 8; vb += (int)get_block_num()) {",
            "  copy_gm_to_ubuf(src, p0 + vb*128, 0, 1, 16, 0, 0);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  copy_ubuf_to_gm(p1 + vb*128, dst, 0, 1, 16, 0, 0);",
            "}"])), 2,
          "the grid-stride shape alone, ordered by ccec's own sync", 1),
  # the same body, plus the four flag pairs the emitter now writes: this separates "the loop is wrong"
  # from "our flags are wrong"
  "grid_mul_sync": (BARE_MICRO.format(fn="bare_grid_mul_sync", body="\n  ".join([
            "using namespace AscendC;",
            "__ubuf__ float* src = (__ubuf__ float*)0;",
            "__ubuf__ float* dst = (__ubuf__ float*)512;",
            "uint64_t mask[2] = {0xffffffffffffffffULL, 0xffffffffffffffffULL};",
            "UnaryRepeatParams rp; rp.srcRepStride = 4; rp.dstRepStride = 4;",
            "for (int vb = (int)get_block_idx(); vb < 8; vb += (int)get_block_num()) {",
            "  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  copy_gm_to_ubuf(src, p0 + vb*128, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);",
            "  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "  MulsImpl<float>(dst, src, (float)3.0, mask, (uint8_t)4, rp);",
            "  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);",
            "  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);",
            "  copy_ubuf_to_gm(p1 + vb*128, dst, 0, 1, 16, 0, 0);",
            "  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);",
            "}"])), 2,
          "the same, with the four flag pairs the emitter writes", 1),
  # the emitted two-slice body, hand-written. `unroll_mul_blocks` and `unroll_mul_guard` differ by exactly
  # one thing -- the `if` the emitter used to wrap the tail slice -- so one run reads as a single bit: is
  # it the second slice per block that breaks, or the scalar branch around it?
  "unroll_mul_blocks": (BARE_MICRO.format(fn="bare_unroll_mul_blocks", body=bare_slices(guard=False)), 2,
          "two slices per block, straight-line, per-block addresses, all four flag pairs -- the emitted shape", 4),
  "unroll_mul_guard": (BARE_MICRO.format(fn="bare_unroll_mul_guard", body=bare_slices(guard=True)), 2,
          "the same body with the runtime guard the emitter wrapped the tail slice in: the only difference", 4),
  "micro_mul": (BARE_MICRO.format(fn="bare_micro_mul", body="\n  ".join([
            "__ubuf__ float* src = (__ubuf__ float*)0;",
            "__ubuf__ float* dst = (__ubuf__ float*)512;",
            "copy_gm_to_ubuf(src, p0 + (int)get_block_idx()*128, 0, 1, 16, 0, 0);",
            "set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);",
            "__VEC_SCOPE__ {",
            "  vector_f32 v0, v1;",
            "  vector_bool preg;",
            "  preg = movp_b32();",
            "  uint32_t stride = (1u << 16);",
            "  for (uint16_t i = 0; i < 4; ++i) {",  # a __VEC_SCOPE__ loop counter must be uint16_t
            "    vsldb(v0, src + i*32, stride, preg);",
            "    vmuls(v1, v0, (float)3.0, preg, MODE_ZEROING);",
            "    vsstb(v1, dst + i*32, stride, preg);",
            "  }",
            "}",
            "set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);",
            "copy_ubuf_to_gm(p1 + (int)get_block_idx()*128, dst, 0, 1, 16, 0, 0);"])), 2,
          "the raw micro ISA (__VEC_SCOPE__, vsldb/vmuls/vsstb) with no TPipe and no LocalTensor", 1),
}

# cases whose output can be checked here: the kernel reads p0 and writes p1. The factors are per
# 32-element chunk, which is what one vector operation covers on this die -- so a missing chunk shows up
# as zeros in exactly that chunk instead of a single average error.
BARE_CHECK:dict[str, list[float]] = {"dma": [1.0]*4, "micro_mul": [3.0]*4, "impl_mul": [3.0]*4,
                                     "grid_mul": [3.0]*4, "grid_mul_sync": [3.0]*4, "loop_addr": [3.0]*4,
                                     "unroll_mul": [3.0]*4, "unroll_mul_sync": [3.0]*4,
                                     "unroll_mul_blocks": [3.0]*4, "unroll_mul_guard": [3.0]*4}
# elements a case touches (the harness sizes the buffers and the comparison): one tinygrad block is 128
BARE_N:dict[str, int] = {"sysvars": 8, "grid_mul": 1024, "grid_mul_sync": 1024, "loop_addr": 1024,
                         "unroll_mul": 1024, "unroll_mul_sync": 1024, "unroll_mul_blocks": 1024,
                         "unroll_mul_guard": 1024}
BARE_PRINT = {"sysvars"}          # no expected values: the numbers themselves are the answer

def emitted_sources() -> list[tuple[str, str]]:
  """The emitter's own kernel for `x * 3.0`, and the same text with the block index pinned to 0.

  The card says the unrolled body is wrong while the hand-written eight-slice kernel is exact, so the
  difference is inside the emitted text. These two variants split it in half: if only the pinned one is
  right, the runtime GM address is the problem; if both are wrong, the body is.
  """
  import numpy as np
  import tinygrad.renderer.cce as cce
  from tinygrad import Tensor
  from tinygrad.helpers import Context
  srcs: list[str] = []
  orig = cce.CCECompiler.compile
  cce.CCECompiler.compile = lambda self, src: (srcs.append(src), orig(self, src))[1]  # type: ignore[method-assign]
  try:
    with Context(DEV="ASCEND"):
      x = Tensor(np.linspace(-1, 1, 1024).astype(np.float32))
      (x * 3.0).realize()
  finally:
    cce.CCECompiler.compile = orig  # type: ignore[method-assign]
  mul = [x for x in srcs if "MulsImpl" in x]
  if not mul: return []
  src = mul[0]
  span = 1024
  return [("emitted", src), ("emitted_const", src.replace(f"(int)get_block_idx()*{span}", "0"))]

def bare(only:list[str]|None=None) -> int:
  """Hand-written kernels, smallest first, through the same launch path. The first failure is the floor."""
  import ctypes
  import numpy as np
  from tinygrad import Device
  from tinygrad.device import BufferSpec
  from tinygrad.renderer.cce import CCECompiler
  from tinygrad.runtime import ops_ascend as ops
  from tinygrad.runtime.ops_ascend import binary_magic
  dev = Device["ASCEND"]
  blocks_env = int(os.environ.get("A_BLOCKS", "8"))
  print(f"BARE on {dev.arch}: magic 0x{binary_magic(dev.arch_info):08x} ({os.environ.get('A_MAGIC', 'aivec')}), "
        f"blockDim {blocks_env} unless the case pins one, extra ccec flags {os.environ.get('A_CCE_FLAGS', '-')}")
  names = [n for n in BARE if only is None or n in only]
  if only and "emitted" in only: names = [*names, "emitted"]
  bad = 0
  for name in names:
    if name == "emitted":
      # the emitted kernel itself, and the same with the runtime address pinned: see emitted_sources()
      import re as _re
      for label, esrc in emitted_sources():
        try: elib = CCECompiler(dev.arch, ascendc="kernel_operator" in esrc).compile(esrc)
        except Exception as e:
          print(f"  {label:14s} COMPILE-FAIL {str(e).splitlines()[0][:150]}"); bad += 1; continue
        m = _re.search(r"__b(\d+)\(", esrc)
        eblocks = int(m.group(1)) if m else 8
        # the emitted signature is (g0 = out, g1 = in) -- the reverse of the hand-written cases here
        est = [dev.allocator._alloc(512 * 8, BufferSpec()) for _ in range(2)]
        ex = np.linspace(-1, 1, 1024).astype(np.float32)
        dev.allocator._copyin(int(est[1].buf), memoryview(ex))
        efn = _re.search(r"void (\w+)\(", esrc)
        try:
          stub = dev.register_kernel(efn.group(1), elib)
          args = b"".join(int(x.buf).to_bytes(8, "little") for x in est)
          cbuf = ctypes.create_string_buffer(args, len(args))
          ops.rt("rtKernelLaunch", ctypes.c_void_p(stub), ctypes.c_uint32(eblocks), ctypes.cast(cbuf, ctypes.c_void_p),
                 ctypes.c_uint32(len(args)), None, ctypes.c_void_p(dev.stream))
          ops.rt("rtStreamSynchronize", ctypes.c_void_p(dev.stream))
          out = np.empty(1024, np.float32)
          dev.allocator._copyout(memoryview(out), int(est[0].buf))
          want = ex * np.float32(3.0)
          off = np.flatnonzero(~np.isclose(out, want, rtol=1e-3, atol=1e-3))
          if off.size == 0: print(f"  {label:14s} OK         blockDim={eblocks}, max_abs_err=0")
          else:
            print(f"  {label:14s} WRONG      blockDim={eblocks}, {off.size}/1024 off, first {off[:6].tolist()}")
            print(f"                 got  {out[off[:6]].tolist()}"); print(f"                 want {want[off[:6]].tolist()}")
            bad += 1
        except Exception as e:
          print(f"  {label:14s} FAIL       {e}"); bad += 1
        finally:
          for x in est:
            try: ops.rt("rtFree", ctypes.c_void_p(x.buf))
            except Exception: pass
      continue
    src, nparams, why, own_blocks = BARE[name]
    blocks = own_blocks or blocks_env
    try: lib = CCECompiler(dev.arch, ascendc="kernel_operator" in src).compile(src)
    except Exception as e:
      err = [l for l in str(e).splitlines() if "error" in l.lower()][:3] or [str(e).splitlines()[0]]
      print(f"  {name:9s} COMPILE-FAIL {err[0][:150]}")
      for l in err[1:]: print(f"              {l[:150]}")
      bad += 1; continue
    # every block writes its own 512B slice, so the buffer has to hold blocks*512B or the last blocks
    # write past the end of it (which is a vector core exception, not a wrong number)
    nelem = BARE_N.get(name, 128)
    stores = [dev.allocator._alloc(max(512 * max(blocks, 1), 4 * nelem), BufferSpec()) for _ in range(nparams)]
    x = np.linspace(-1, 1, nelem).astype(np.float32) if name in BARE_CHECK else None
    if x is not None: dev.allocator._copyin(int(stores[0].buf), memoryview(x))  # writable: mv_address memmoves into it
    try:
      # rtFunctionRegister looks the symbol up inside the ELF, so the name has to be the C one
      stub = dev.register_kernel(f"bare_{name}", lib)
      args = b"".join(int(st.buf).to_bytes(8, "little") for st in stores[:nparams])
      cbuf = ctypes.create_string_buffer(args, len(args))
      ops.rt("rtKernelLaunch", ctypes.c_void_p(stub), ctypes.c_uint32(blocks), ctypes.cast(cbuf, ctypes.c_void_p),
             ctypes.c_uint32(len(args)), None, ctypes.c_void_p(dev.stream))
      ops.rt("rtStreamSynchronize", ctypes.c_void_p(dev.stream))
      note = ""
      if name in BARE_PRINT:  # the numbers are the answer, there is nothing to compare against
        out = np.empty(nelem, np.float32)
        dev.allocator._copyout(memoryview(out), int(stores[1].buf))
        vals = ", ".join(f"{v:.0f}" for v in out[:4])
        ok = int(out[1]) == blocks if name == "sysvars" else True
        print(f"  {name:9s} {'OK        ' if ok else 'WRONG     '} {why}\n              [{vals}] (block_idx, block_num)")
        bad += 0 if ok else 1
        continue
      if x is not None:  # read it back and compare: "did not crash" is not the same as "is right"
        out = np.empty(nelem, np.float32)
        dev.allocator._copyout(memoryview(out), int(stores[1].buf))
        fac = BARE_CHECK[name]
        want = np.concatenate([x[i*32:(i+1)*32] * np.float32(fac[i % len(fac)]) for i in range(nelem // 32)])
        err = float(np.max(np.abs(out - want)))
        if not np.allclose(out, want, rtol=1e-3, atol=1e-3):
          b = np.flatnonzero(~np.isclose(out, want, rtol=1e-3, atol=1e-3))
          print(f"  {name:9s} WRONG      max_abs_err={err:.3g}, {b.size}/{out.size} elements off, "
                f"first {b[:6].tolist()} last {b[-3:].tolist()}")
          print(f"              got  {out[b[:6]].tolist()}")
          print(f"              want {want[b[:6]].tolist()}")
          bad += 1; continue
        note = f", max_abs_err={err:.3g}"
      print(f"  {name:9s} OK         {why}{note}")
    except Exception as e:
      print(f"  {name:9s} FAIL       {why}\n              {e}"); bad += 1
    finally:
      for st in stores:
        try: ops.rt("rtFree", ctypes.c_void_p(st.buf))
        except Exception: pass
  print(f"\n{len(names)} bare kernels, {len(names)-bad} ok, {bad} failed"
        + ("\n(the first failure is the layer to look at; everything above it is known good)" if bad else ""))
  return 1 if bad else 0

def sweep() -> int:
  """N against wall time: the only way to answer what per-block size a real core wants.

  A block is 128 elements no matter what (see ARCHS.md "where the grid comes from"), so this also shows
  the grid going from far too few blocks to far too many -- which is what a tiling change would fix.
  """
  import numpy as np
  from tinygrad import Tensor, Device
  from tinygrad.helpers import Context
  with Context(DEV="ASCEND"):
    dev = Device["ASCEND"]
    if getattr(dev, "mock", False):
      print("sweep needs a card: A_MOCK is set")
      return 1
    from tinygrad.runtime.support import cce_arch
    cores = dev.arch_info.max_blocks or 1
    print(f"{dev.arch_info.name}: {cores} vector core(s), UB {dev.arch_info.ub_size}B, {dev.arch_info.coupling}")
    print(f"{'N':>10} {'tb':>6} {'blocks':>7} {'host':>9} {'lch':>9} {'copy':>9} {'GB/s':>8} {'lchs':>5}  (x*3.0, fp32)")
    print(f"{'':>10} {'tb':>6} {'blocks':>7} {'ms':>9} {'us':>9} {'ms':>9} {'':>8} {'':>5}  tb = tinygrad's grid (one block per 128 elements),")
    print(f"{'':>10} {'':>6} {'':>7} {'realize':>9} {'launch':>9} {'D2H':>9} {'kernel':>8} {'':>5}  blocks = blocks per launch, lchs = launches per realize.")
    print(f"{'':>10} {'':>6} {'':>7} {'':>9} {'':>9} {'':>9} {'':>8} {'':>5}  device time = lch * lchs; host - that = tinygrad's dispatch.")
    # one child per size: a wrong pipe sync hangs the core, and a hang must cost one line, not the table
    for n in (256, 1024, 4096, 8192, 65536, 262144, 1 << 20, 1 << 22):
      try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "sweep1", str(n)], env=os.environ,
                           capture_output=True, text=True, timeout=int(os.environ.get("A_TIMEOUT", 90)))
        line = next((l[6:] for l in r.stdout.splitlines() if l.startswith("SWEEP ")), None)
        if line is None:
          tail = (r.stderr or r.stdout).strip().splitlines()
          line = f"{n:>10} FAIL {tail[-1][:110] if tail else '<no output>'}"
      except subprocess.TimeoutExpired:
        line = f"{n:>10} HUNG  no result in {os.environ.get('A_TIMEOUT', '90')}s: the core is stuck in a wait_flag"
        print(line); print("  (stopping here: the next size would hang the same way)"); return 1
      print(line)
  return 0

# The cube ladder, smallest question first. Each rung is its own kernel and its own process, because a bad
# wait_flag hangs the core and one hang must not eat the rest of the table.
#
#   store      an AIC body that only stores a constant: does the body run, is the arg pack right
#   tpipe      the same store behind TPipe + InitBuffer: is TPipe::Init() valid on the AIC branch
#   regs       the addresses TPipe hands out for A1/B1/A2/B2/CO1, written back as integers
#   l0c_store  a scalar store into L0C, then the L0C->GM copy: is the fixpipe alive without Mmad
#   mm_blk     the 16x16x16 fp16 matmul, no flags between the pipes, block-count output stride
#   mm_ok      the same with the three flag pairs -- the pair that works today
#   mm_pat     the same on patterned inputs (A = 0..255, B = identity), so a wrong fractal layout shows
#   mm_nz2nd   the same with nz2ndEn=true and an element stride: a silent no-op on this part
#
# What the card taught us, in order: an AIC body runs and TPipe::Init() is fine on the AIC branch (unlike
# AIV); the AscendC TBuf path inserts no cross-pipe sync at all, so the flags are ours to place; DataCopy
# with a plain count is the UB->GM overload and reads an L0C tensor as a UB address; and of the two output
# stride conventions the fixpipe accepts, only the block-count one writes anything -- nz2ndEn=true with an
# element stride produces no output and no error. That last one is what made every earlier run read zeros.
CUBE_HEAD = '''#include "kernel_operator.h"
using namespace AscendC;
// nSize, mSize, dstStride, srcStride, quant, relu, channelSplit, nz2nd. dstStride counts 32B blocks when
// nz2nd is off: 16 fp32 is 64B, so two blocks per row, and that is the only form the fixpipe acts on here.
__aicore__ inline DataCopyCO12DstParams CO12DstBlk() {
  return DataCopyCO12DstParams(16, 16, 2, 0, QuantMode_t::NoQuant, 0, false, false);
}
// n elements per row, pitch in 32B blocks, so one 16x16 fractal can be dropped into a wider output matrix
__aicore__ inline DataCopyCO12DstParams CO12Dst(int n, int pitch_elems) {
  return DataCopyCO12DstParams(n, 16, pitch_elems * 4 / 32, 0, QuantMode_t::NoQuant, 0, false, false);
}
// any dstStride, in 32B blocks: the unit itself is what these rungs are trying to pin down
__aicore__ inline DataCopyCO12DstParams CO12DstRaw(int stride_blocks) {
  return DataCopyCO12DstParams(16, 16, stride_blocks, 0, QuantMode_t::NoQuant, 0, false, false);
}
__aicore__ inline DataCopyCO12DstParams CO12DstNz() {
  return DataCopyCO12DstParams(16, 16, 16, 0, QuantMode_t::NoQuant, 0, false, true);
}
'''
CUBE_STORE = CUBE_HEAD + '''extern "C" __global__ [aicore] void cube_store(__gm__ half* a, __gm__ half* b, __gm__ float* c) {
  GlobalTensor<float> gc; gc.SetGlobalBuffer((__gm__ float*)c);
  gc.SetValue(0, (float)123.0);        // no TPipe, no tensor API: does an AIC kernel body run at all?
  (void)a; (void)b;
}
'''
CUBE_TPIPE = CUBE_HEAD + '''extern "C" __global__ [aicore] void cube_tpipe(__gm__ half* a, __gm__ half* b, __gm__ float* c) {
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, 512);
  GlobalTensor<float> gc; gc.SetGlobalBuffer((__gm__ float*)c);
  gc.SetValue(0, (float)123.0);        // TPipe::Init() on the AIC branch, nothing else
  (void)a; (void)b; (void)bufA1;
}
'''
CUBE_REGS = CUBE_HEAD + '''extern "C" __global__ [aicore] void cube_regs(__gm__ half* a, __gm__ half* b, __gm__ float* c) {
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, 512);
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, 512);
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, 512);
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, 512);
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, 1024);
  // what TPipe thinks each position starts at, as integers: a CO1 address equal to an A1 address would
  // mean the buffer handed to the fixpipe is not in L0C at all
  GlobalTensor<int32_t> gi; gi.SetGlobalBuffer((__gm__ int32_t*)c);
  gi.SetValue(0, (int32_t)bufA1.Get<half>().GetPhyAddr());
  gi.SetValue(1, (int32_t)bufB1.Get<half>().GetPhyAddr());
  gi.SetValue(2, (int32_t)bufA2.Get<half>().GetPhyAddr());
  gi.SetValue(3, (int32_t)bufB2.Get<half>().GetPhyAddr());
  gi.SetValue(4, (int32_t)bufC1.Get<float>().GetPhyAddr());
  gi.SetValue(5, (int32_t)bufC1.Get<float>().GetSize());
  gi.SetValue(6, bufC1.Get<float>().GetPosition());
  (void)a; (void)b;
}
'''
CUBE_L0C_STORE = CUBE_HEAD + '''extern "C" __global__ [aicore] void cube_l0c_store(__gm__ half* a, __gm__ half* b, __gm__ float* c) {
  TPipe pipe;
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, 1024);
  LocalTensor<float> l0c = bufC1.Get<float>();
  GlobalTensor<float> gc; gc.SetGlobalBuffer((__gm__ float*)c);
  for (int i = 0; i < 256; i++) l0c.SetValue(i, 7.0f);   // L0C by the scalar pipe, no Mmad involved
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  DataCopy(gc, l0c, CO12DstBlk());     // the copy that works, on an L0C nobody else filled
  (void)a; (void)b;
}
'''
CUBE_MM_BODY = '''  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, 512);
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, 512);
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, 512);
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, 512);
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, 1024);
  LocalTensor<half> l1a = bufA1.Get<half>(), l1b = bufB1.Get<half>();
  LocalTensor<half> l0a = bufA2.Get<half>(), l0b = bufB2.Get<half>();
  LocalTensor<float> l0c = bufC1.Get<float>();
  GlobalTensor<half> ga, gb; GlobalTensor<float> gc;
  ga.SetGlobalBuffer((__gm__ half*)a); gb.SetGlobalBuffer((__gm__ half*)b); gc.SetGlobalBuffer((__gm__ float*)c);
  DataCopy(l1a, ga, 256);
  DataCopy(l1b, gb, 256);
  {flags_l1}  LoadData2DParams ld;
  ld.startIndex = 0; ld.repeatTimes = 1; ld.srcStride = 0; ld.sid = 0; ld.dstGap = 0; ld.ifTranspose = false;
  LoadData(l0a, l1a, ld);
  {load_b}  {flags_l0}  MmadParams mp(16, 16, 16, 0, false, true);
  Mmad(l0c, l0a, l0b, mp);
  {flags_c}  DataCopy(gc, l0c, {dst});
'''
# The three points where the pipes must meet, and they are not optional: M, MTE1 and MTE2 are separate
# queues, so with no flags their instructions execute in any order. A rung without them either loses the
# race or happens to win it, and winning once proves nothing -- we have seen both on the same code.
SYNC_L1 = "  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);\n"
SYNC_L0 = "  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);\n"
SYNC_C  = "  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);\n"
NO_FLAGS = ("", "", "")
# B is k-major coming out of the flat GM copy and the cube wants it n-major in L0B: the layout fit on
# patterned inputs reads "A:nd B:nz out:nd", so this one flag is the whole difference.
LOAD_B_ND = "LoadData(l0b, l1b, ld);\n"
LOAD_B_NZ = "ld.ifTranspose = true;\n  LoadData(l0b, l1b, ld);\n"

def _mm(sym:str, flags:tuple[str, str, str], dst:str, load_b:str = LOAD_B_ND) -> str:
  """Fill CUBE_MM_BODY by name. Positional formatting put the L0B load after the Mmad once, and the run
  looked like a layout bug instead of the race it was."""
  head = f'extern "C" __global__ [aicore] void {sym}(__gm__ half* a, __gm__ half* b, __gm__ float* c) {{\n'
  body = (CUBE_MM_BODY.replace("{flags_l1}", flags[0]).replace("{load_b}", load_b)
          .replace("{flags_l0}", flags[1]).replace("{flags_c}", flags[2]).replace("{dst}", dst))
  return CUBE_HEAD + head + body + "}\n"
# K=32 as two accumulating fractals: the same 16x16x16 kernel twice over, second time into the same L0C with
# cmatrixInitVal=false. A is 16x32 row-major, so each k slice is 16 half-rows of 32B with a 32B gap between
# them -- a strided copy. B is 32x16 row-major, so each k slice is rows 0-15 or 16-31, already contiguous.
CUBE_K32 = CUBE_HEAD + '''extern "C" __global__ [aicore] void cube_k32(__gm__ half* a, __gm__ half* b, __gm__ float* c) {
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, 512);
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, 512);
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, 512);
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, 512);
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, 1024);
  LocalTensor<half> l1a = bufA1.Get<half>(), l1b = bufB1.Get<half>();
  LocalTensor<half> l0a = bufA2.Get<half>(), l0b = bufB2.Get<half>();
  LocalTensor<float> l0c = bufC1.Get<float>();
  GlobalTensor<half> ga, gb; GlobalTensor<float> gc;
  ga.SetGlobalBuffer((__gm__ half*)a); gb.SetGlobalBuffer((__gm__ half*)b); gc.SetGlobalBuffer((__gm__ float*)c);
  // 16 rows, one 32B block each (= 16 halves), 1 block of gap between rows on the A side
  DataCopyParams cpA(16, 1, 1, 0);
  for (int kt = 0; kt < 2; ++kt) {
    DataCopy(l1a, ga[kt * 16], cpA);
    DataCopy(l1b, gb[kt * 256], 256);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    LoadData2DParams ld;
    ld.startIndex = 0; ld.repeatTimes = 1; ld.srcStride = 0; ld.sid = 0; ld.dstGap = 0; ld.ifTranspose = false;
    LoadData(l0a, l1a, ld);
    ld.ifTranspose = true;
    LoadData(l0b, l1b, ld);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    // first slice initialises C, the second adds into it
    MmadParams mp(16, 16, 16, 0, false, kt == 0);
    Mmad(l0c, l0a, l0b, mp);
    SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0); WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);  // L0A/L0B free again
  }
  DataCopy(gc, l0c, CO12DstBlk());
}
'''
# K=32 again, but with the k slices laid out contiguously by the host: a is (2, 16, 16) and b is (2, 16, 16), so
# each iteration is the plain 256-half copy the 16^3 kernel already uses. This isolates the two suspects in
# `k32`: the strided fetch of A's columns, and whether cmatrixInitVal=false really accumulates.
CUBE_K32B = CUBE_HEAD + '''extern "C" __global__ [aicore] void cube_k32b(__gm__ half* a, __gm__ half* b, __gm__ float* c) {
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, 512);
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, 512);
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, 512);
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, 512);
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, 1024);
  LocalTensor<half> l1a = bufA1.Get<half>(), l1b = bufB1.Get<half>();
  LocalTensor<half> l0a = bufA2.Get<half>(), l0b = bufB2.Get<half>();
  LocalTensor<float> l0c = bufC1.Get<float>();
  GlobalTensor<half> ga, gb; GlobalTensor<float> gc;
  ga.SetGlobalBuffer((__gm__ half*)a); gb.SetGlobalBuffer((__gm__ half*)b); gc.SetGlobalBuffer((__gm__ float*)c);
  for (int kt = 0; kt < 2; ++kt) {
    DataCopy(l1a, ga[kt * 256], 256);
    DataCopy(l1b, gb[kt * 256], 256);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    LoadData2DParams ld;
    ld.startIndex = 0; ld.repeatTimes = 1; ld.srcStride = 0; ld.sid = 0; ld.dstGap = 0; ld.ifTranspose = false;
    LoadData(l0a, l1a, ld);
    ld.ifTranspose = true;
    LoadData(l0b, l1b, ld);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    MmadParams mp(16, 16, 16, 0, false, kt == 0);
    Mmad(l0c, l0a, l0b, mp);
    SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0); WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
  }
  DataCopy(gc, l0c, CO12DstBlk());
}
'''
# Does cmatrixInitVal=false accumulate? The same operands go through Mmad twice into one L0C: true then false.
# Two answers, both unmistakable: 2*(A@B) means it adds, A@B means the second call overwrote the first. This
# asks nothing about tiling, so a clean answer here is what the K loop was missing.
# MmadParams is (m, n, k, unitFlag, cmatrixSource, cmatrixInitVal). The three-flag form of the question: the
# first mad is the verified one (source false, init true), and the second one accumulates -- which is exactly the
# flag we do not know. (false, false) came back at ~9x the product, which no reading of "add the product once"
# produces, so cmatrixSource is probably "take C from L0C" and has to be true when accumulating.
def _twice(sym: str, src: bool, init: bool) -> str:
  return _mm(sym, (SYNC_L1, SYNC_L0, SYNC_C), "CO12DstBlk()", LOAD_B_NZ).replace(
    """  MmadParams mp(16, 16, 16, 0, false, true);
  Mmad(l0c, l0a, l0b, mp);
""",
    f"""  MmadParams mp(16, 16, 16, 0, false, true);
  Mmad(l0c, l0a, l0b, mp);
  // the same operands again: 2*A@B means it accumulated, A@B means it overwrote
  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
  MmadParams mp2(16, 16, 16, 0, {'true' if src else 'false'}, {'true' if init else 'false'});
  Mmad(l0c, l0a, l0b, mp2);
""")
CUBE_MM_TWICE = _twice("cube_mm_twice", False, False)      # source=0 initVal=0: the one that read ~9x
CUBE_MM_TWICE_TF = _twice("cube_mm_twice_tf", True, False)  # source=1 initVal=0: the likely accumulate form
CUBE_MM_TWICE_TT = _twice("cube_mm_twice_tt", True, True)   # source=1 initVal=1
# cmatrixInitVal=true does not look like it clears C on this part: two Mmads of the same operands came back as
# ~3x the product, and one element exceeded twice it, which no accumulation of two identical products can do.
# L0C is on-chip SRAM and survives a process, so a kernel that assumes a clean C is only right by luck.
#
# The way out is to clear it with a multiply that cannot contribute: a Mmad with k=0 computes C = 0 + 0*0 = 0
# whatever C held. These two rungs test the clear on its own, then use it for the K loop.
# The k=0 clear was tried and is invalid: k=0 is not "no k", it multiplies an uninitialised L0A/L0B and leaves
# arbitrary values behind (784 and 885 where 91 and 204 belong). A zeroed operand cannot clear C either, because
# a mad with zero operands adds zero and leaves C as it was. Clearing C needs the init path to work, and whether
# it does is exactly what `twice` asks -- once `twice` is asked correctly. It was not: it used the k-major B
# load, so the 2.95 accumulations it reported were the already-known layout bug, not an accumulation count.
CUBE_K32C = CUBE_HEAD + '''extern "C" __global__ [aicore] void cube_k32c(__gm__ half* a, __gm__ half* b, __gm__ float* c) {
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, 512);
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, 512);
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, 512);
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, 512);
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, 1024);
  LocalTensor<half> l1a = bufA1.Get<half>(), l1b = bufB1.Get<half>();
  LocalTensor<half> l0a = bufA2.Get<half>(), l0b = bufB2.Get<half>();
  LocalTensor<float> l0c = bufC1.Get<float>();
  GlobalTensor<half> ga, gb; GlobalTensor<float> gc;
  ga.SetGlobalBuffer((__gm__ half*)a); gb.SetGlobalBuffer((__gm__ half*)b); gc.SetGlobalBuffer((__gm__ float*)c);
  MmadParams clear(16, 16, 0, 0, false, true);   // zero C explicitly, k=0 cannot contribute anything
  Mmad(l0c, l0a, l0b, clear);
  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
  for (int kt = 0; kt < 2; ++kt) {
    DataCopy(l1a, ga[kt * 256], 256);
    DataCopy(l1b, gb[kt * 256], 256);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    LoadData2DParams ld;
    ld.startIndex = 0; ld.repeatTimes = 1; ld.srcStride = 0; ld.sid = 0; ld.dstGap = 0; ld.ifTranspose = false;
    LoadData(l0a, l1a, ld);
    ld.ifTranspose = true;
    LoadData(l0b, l1b, ld);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    MmadParams mp(16, 16, 16, 0, false, false);  // always accumulate, never initialise
    Mmad(l0c, l0a, l0b, mp);
    SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0); WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
  }
  DataCopy(gc, l0c, CO12DstBlk());
}
'''
# K=32 in ONE mad instead of two accumulating ones. Accumulation through this API is not reachable: initVal=true
# clears C (so it cannot add), and initVal=false reads a C that is not what the previous mad wrote -- 1.00, -1.4e38
# and 3.07 accumulations from the three flag combinations say the same thing. So the k dimension has to fit in a
# single mad, which means two fractals in L0A/L0B and k=32 in the params.
#
# repeatTimes=2 with srcStride=0 and dstGap=0 is "two adjacent 512B fragments in L1, concatenated in L0", which is
# exactly the layout the host-stacked k32b inputs already have.
CUBE_K32D = CUBE_HEAD + '''extern "C" __global__ [aicore] void cube_k32d(__gm__ half* a, __gm__ half* b, __gm__ float* c) {
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, 1024);
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, 1024);
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, 1024);
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, 1024);
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, 1024);
  LocalTensor<half> l1a = bufA1.Get<half>(), l1b = bufB1.Get<half>();
  LocalTensor<half> l0a = bufA2.Get<half>(), l0b = bufB2.Get<half>();
  LocalTensor<float> l0c = bufC1.Get<float>();
  GlobalTensor<half> ga, gb; GlobalTensor<float> gc;
  ga.SetGlobalBuffer((__gm__ half*)a); gb.SetGlobalBuffer((__gm__ half*)b); gc.SetGlobalBuffer((__gm__ float*)c);
  DataCopy(l1a, ga, 512);              // both k fragments for A
  DataCopy(l1b, gb, 512);              // and for B
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  LoadData2DParams ld;
  ld.startIndex = 0; ld.repeatTimes = 2; ld.srcStride = 0; ld.sid = 0; ld.dstGap = 0; ld.ifTranspose = false;
  LoadData(l0a, l1a, ld);
  ld.ifTranspose = true;
  LoadData(l0b, l1b, ld);
  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
  MmadParams mp(16, 16, 32, 0, false, true);   // one mad over the whole k
  Mmad(l0c, l0a, l0b, mp);
  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
  DataCopy(gc, l0c, CO12DstBlk());
}
'''
# srcStride=0 makes both repeats read the same 512B fragment: the card matched 2*(A0@B0) exactly, 244/256 off,
# same signature as the answer to a different question. So the second fragment needs to come from somewhere
# explicit. Two candidates, one rung each: srcStride counted in fragments (1 = the next 512B), or two separate
# LoadData calls into different offsets of L0A/L0B, which does not depend on the units at all.
def _k32_ld(sym: str, load: str) -> str:
  return CUBE_HEAD + f'''extern "C" __global__ [aicore] void {sym}(__gm__ half* a, __gm__ half* b, __gm__ float* c) {{
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, 1024);
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, 1024);
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, 1024);
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, 1024);
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, 1024);
  LocalTensor<half> l1a = bufA1.Get<half>(), l1b = bufB1.Get<half>();
  LocalTensor<half> l0a = bufA2.Get<half>(), l0b = bufB2.Get<half>();
  LocalTensor<float> l0c = bufC1.Get<float>();
  GlobalTensor<half> ga, gb; GlobalTensor<float> gc;
  ga.SetGlobalBuffer((__gm__ half*)a); gb.SetGlobalBuffer((__gm__ half*)b); gc.SetGlobalBuffer((__gm__ float*)c);
  DataCopy(l1a, ga, 512);
  DataCopy(l1b, gb, 512);
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
{load}  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
  MmadParams mp(16, 16, 32, 0, false, true);
  Mmad(l0c, l0a, l0b, mp);
  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
  DataCopy(gc, l0c, CO12DstBlk());
}}
'''
LD_STRIDE = '''  LoadData2DParams ld;
  ld.startIndex = 0; ld.repeatTimes = 2; ld.srcStride = 1; ld.sid = 0; ld.dstGap = 0; ld.ifTranspose = false;
  LoadData(l0a, l1a, ld);
  ld.ifTranspose = true;
  LoadData(l0b, l1b, ld);
'''
LD_TWICE = '''  LoadData2DParams ld;
  ld.startIndex = 0; ld.repeatTimes = 1; ld.srcStride = 0; ld.sid = 0; ld.dstGap = 0; ld.ifTranspose = false;
  LoadData(l0a, l1a, ld);          // fragment 0 at L0A offset 0
  LoadData(l0a[256], l1a[256], ld);  // fragment 1 at L0A offset 256 halves = 512B, no unit guesswork
  ld.ifTranspose = true;
  LoadData(l0b, l1b, ld);
  LoadData(l0b[256], l1b[256], ld);
'''
CUBE_K32E = _k32_ld("cube_k32e", LD_STRIDE)
# how far one mad can go: four fragments of k, everything else identical to the verified k=32
LD_STRIDE4 = LD_STRIDE.replace("repeatTimes = 2", "repeatTimes = 4")
def _k64(sym: str) -> str:
  return (_k32_ld(sym, LD_STRIDE4)
          .replace("InitBuffer(bufA1, 1024)", "InitBuffer(bufA1, 2048)")
          .replace("InitBuffer(bufB1, 1024)", "InitBuffer(bufB1, 2048)")
          .replace("InitBuffer(bufA2, 1024)", "InitBuffer(bufA2, 2048)")
          .replace("InitBuffer(bufB2, 1024)", "InitBuffer(bufB2, 2048)")
          .replace("DataCopy(l1a, ga, 512)", "DataCopy(l1a, ga, 1024)")
          .replace("DataCopy(l1b, gb, 512)", "DataCopy(l1b, gb, 1024)")
          .replace("mp(16, 16, 32", "mp(16, 16, 64"))
CUBE_K64 = _k64("cube_k64")
CUBE_K32F = _k32_ld("cube_k32f", LD_TWICE)

# M/N > 16: every k=16 case here has no interleaving to fight (a 16-wide row IS a fractal row), so the only
# question is whether the operands and the output keep fractal order, and whether one mad accepts m or n > 16
# at all. Each rung differs from the verified 16^3 in exactly one axis.
def _mn(sym: str, m: int, n: int, k: int, b_stacked: bool = False, a_stacked: bool = False) -> str:
  ab, bb, cb = m * k * 2, k * n * 2, m * n * 4
  fa, fb = (m // 16) * (k // 16), (n // 16) * (k // 16)
  ld_a = f"  ld.repeatTimes = {fa}; ld.srcStride = {1 if fa > 1 else 0}; ld.ifTranspose = false;\n  LoadData(l0a, l1a, ld);\n"
  ld_b = f"  ld.repeatTimes = {fb}; ld.srcStride = {1 if fb > 1 else 0}; ld.ifTranspose = true;\n  LoadData(l0b, l1b, ld);\n"
  return CUBE_HEAD + f'''extern "C" __global__ [aicore] void {sym}(__gm__ half* a, __gm__ half* b, __gm__ float* c) {{
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, {ab});
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, {bb});
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, {ab});
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, {bb});
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, {cb});
  LocalTensor<half> l1a = bufA1.Get<half>(), l1b = bufB1.Get<half>();
  LocalTensor<half> l0a = bufA2.Get<half>(), l0b = bufB2.Get<half>();
  LocalTensor<float> l0c = bufC1.Get<float>();
  GlobalTensor<half> ga, gb; GlobalTensor<float> gc;
  ga.SetGlobalBuffer((__gm__ half*)a); gb.SetGlobalBuffer((__gm__ half*)b); gc.SetGlobalBuffer((__gm__ float*)c);
  DataCopy(l1a, ga, {m * k});
  DataCopy(l1b, gb, {k * n});
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  LoadData2DParams ld; ld.startIndex = 0; ld.sid = 0; ld.dstGap = 0;
{ld_a}{ld_b}  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
  MmadParams mp({m}, {n}, {k}, 0, false, true);
  Mmad(l0c, l0a, l0b, mp);
  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
  DataCopy(gc, l0c, DataCopyCO12DstParams({n}, {m}, {n * 4 // 32}, 0, QuantMode_t::NoQuant, 0, false, false));
}}
'''
# One mad per output fractal: m=n=16 is the shape the card actually agrees with (m32/n32/mn32, where one mad
# was asked for m or n > 16, came back as per-row constants -- not a layout error, the operand never arrived).
# So M/N tiling is a loop of verified 16x16xK mads inside one kernel, each writing its own L0C fractal, and one
# fixpipe copy per fractal with dstStride as the GM row pitch in 32B blocks.
def _tiled(sym: str, mi: int, ni: int, k: int, frac: bool = False, pitch: int | None = None) -> str:
  """mi x ni output fractals of 16x16, k in one mad each; A is mi*16 x k and B k x ni*16, both plain nd."""
  ab, bb = mi * 16 * k * 2, k * ni * 16 * 2
  fa, fb = mi * k // 16, ni * k // 16      # fractals per operand: one per (16 rows x 16 k)
  mads = "".join(f"  MmadParams mp{i}_{j}(16, 16, {k}, 0, false, true);\n"
                 f"  Mmad(l0c[{256 * (i * ni + j)}], l0a[{16 * k * i}], l0b[{16 * k * j}], mp{i}_{j});\n"
                 for i in range(mi) for j in range(ni))
  # frac=False drops each fractal at row i*16, column j*16 of a ni*16-wide output (pitch in dstStride);
  # frac=True just concatenates the fractals, 1KB each -- the layout the fixpipe is proven to write.
  desc = f"CO12DstRaw({pitch})" if pitch is not None else f"CO12Dst(16, {ni * 16})"
  outs = ("".join(f"  DataCopy(gc[{256 * (i * ni + j)}], l0c[{256 * (i * ni + j)}], CO12DstBlk());\n"
                  for i in range(mi) for j in range(ni)) if frac else
          "".join(f"  DataCopy(gc[{i * 16 * ni * 16 + j * 16}], l0c[{256 * (i * ni + j)}], {desc});\n"
                  for i in range(mi) for j in range(ni)))
  return CUBE_HEAD + f'''extern "C" __global__ [aicore] void {sym}(__gm__ half* a, __gm__ half* b, __gm__ float* c) {{
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, {ab});
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, {bb});
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, {ab});
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, {bb});
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, {mi * ni * 1024});
  LocalTensor<half> l1a = bufA1.Get<half>(), l1b = bufB1.Get<half>();
  LocalTensor<half> l0a = bufA2.Get<half>(), l0b = bufB2.Get<half>();
  LocalTensor<float> l0c = bufC1.Get<float>();
  GlobalTensor<half> ga, gb; GlobalTensor<float> gc;
  ga.SetGlobalBuffer((__gm__ half*)a); gb.SetGlobalBuffer((__gm__ half*)b); gc.SetGlobalBuffer((__gm__ float*)c);
  DataCopy(l1a, ga, {mi * 16 * k});
  DataCopy(l1b, gb, {k * ni * 16});
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  LoadData2DParams ld; ld.startIndex = 0; ld.sid = 0; ld.dstGap = 0;
  ld.repeatTimes = {fa}; ld.srcStride = {1 if fa > 1 else 0}; ld.ifTranspose = false;
  LoadData(l0a, l1a, ld);
  ld.repeatTimes = {fb}; ld.srcStride = {1 if fb > 1 else 0}; ld.ifTranspose = true;
  LoadData(l0b, l1b, ld);
  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
{mads}  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
{outs}}}
'''
# Bisect the tiled path: the same skeleton, one variable at a time. A stale-L0C readback (16.0, the mm_ok
# answer, showing up in a rung that never computes ones) means the fixpipe copied something our mad did not
# write, so the question is which of {subscripting, two mads, two copies} breaks it.
def _variant(sym: str, mi: int, ni: int, k: int, mads: str, outs: str) -> str:
  ab, bb, fa, fb = mi * 16 * k * 2, k * ni * 16 * 2, mi * k // 16, ni * k // 16
  return CUBE_HEAD + f'''extern "C" __global__ [aicore] void {sym}(__gm__ half* a, __gm__ half* b, __gm__ float* c) {{
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, {ab});
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, {bb});
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, {ab});
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, {bb});
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, {1024 * max(mi * ni, 4)});
  LocalTensor<half> l1a = bufA1.Get<half>(), l1b = bufB1.Get<half>();
  LocalTensor<half> l0a = bufA2.Get<half>(), l0b = bufB2.Get<half>();
  LocalTensor<float> l0c = bufC1.Get<float>();
  GlobalTensor<half> ga, gb; GlobalTensor<float> gc;
  ga.SetGlobalBuffer((__gm__ half*)a); gb.SetGlobalBuffer((__gm__ half*)b); gc.SetGlobalBuffer((__gm__ float*)c);
  DataCopy(l1a, ga, {mi * 16 * k});
  DataCopy(l1b, gb, {k * ni * 16});
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  LoadData2DParams ld; ld.startIndex = 0; ld.sid = 0; ld.dstGap = 0;
  ld.repeatTimes = {fa}; ld.srcStride = {1 if fa > 1 else 0}; ld.ifTranspose = false;
  LoadData(l0a, l1a, ld);
  ld.repeatTimes = {fb}; ld.srcStride = {1 if fb > 1 else 0}; ld.ifTranspose = true;
  LoadData(l0b, l1b, ld);
  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
{mads}  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
{outs}}}
'''
def _mn_fit(want: "np.ndarray", out: "np.ndarray", m: int, n: int) -> str:
  """Which reading of the output buffer, if any, is the product.

  M/N > 16 means the answer has more than one output fractal, and the fixpipe's row pitch says how they are
  interleaved. Rather than insist on one order, score the plausible ones and name the one that fits.
  """
  import numpy as np
  want, O = want.astype(np.float32), out.astype(np.float32)
  cands = {"nd row-major": O.reshape(m, n),
           "fractal [m][n]": O.reshape(m // 16, 16, n // 16, 16).transpose(0, 2, 1, 3).reshape(m, n)}
  hits = [name for name, c in cands.items() if c.shape == want.shape and np.allclose(c, want, atol=1e-2)]
  return ", ".join(hits) if hits else "no fractal order of the output fits"
CUBE_MM_BLK = _mm("cube_mm_blk", NO_FLAGS, "CO12DstBlk()")
CUBE_MM_OK = _mm("cube_mm_ok", (SYNC_L1, SYNC_L0, SYNC_C), "CO12DstBlk()")
CUBE_MM_PAT = _mm("cube_mm_pat", (SYNC_L1, SYNC_L0, SYNC_C), "CO12DstBlk()")
CUBE_MM_BT = _mm("cube_mm_bt", (SYNC_L1, SYNC_L0, SYNC_C), "CO12DstBlk()", LOAD_B_NZ)
CUBE_MM_BT_RACE = _mm("cube_mm_bt_race", NO_FLAGS, "CO12DstBlk()", LOAD_B_NZ)
CUBE_MM_NZ2ND = _mm("cube_mm_nz2nd", (SYNC_L1, SYNC_L0, SYNC_C), "CO12DstNz()")
CUBE_MM_BT = _mm("cube_mm_bt", (SYNC_L1, SYNC_L0, SYNC_C), "CO12DstBlk()", LOAD_B_NZ)
CUBE_MM_BT_BLK = _mm("cube_mm_bt_blk", NO_FLAGS, "CO12DstBlk()", LOAD_B_NZ)

# name -> (source or None to generate, spec). The spec says how to feed the kernel and how to judge it:
#   gen       arguments for cce_cube.cube_mm_src when the source is generated rather than a literal
#   mat       "eye" (A @ I = A, layout-blind) or "rand" (two small integer patterns, fp16/int8 exact)
#   want      a constant expected matrix; first  only element 0 is written; written  the copy moved bytes;
#   info      print the addresses; race  no flag pairs, so a pass means nothing; xfail  a documented dead end
#   tol       the tolerance for the value comparison
CUBE_RUNGS = {
  "store":     (CUBE_STORE,     dict(first=123.0)),
  "tpipe":     (CUBE_TPIPE,     dict(first=123.0)),
  "regs":      (CUBE_REGS,      dict(info=True)),
  # the scalar store into L0C does not land, so this rung can only answer "the fixpipe moves bytes with no
  # Mmad involved": it does, and it copies whatever L0C held
  "l0c_store": (CUBE_L0C_STORE, dict(written=True)),
  "mm_blk":    (CUBE_MM_BLK,    dict(want=16.0, race=True)),
  "mm_ok":     (CUBE_MM_OK,     dict(want=16.0)),
  # A @ I = A cancels any permutation applied to both the load and the store, so it proves the layout is
  # self-consistent, not that it is right. mm_rand needs a B that is not a permutation of the identity.
  "mm_pat":    (CUBE_MM_PAT,    dict(mat="eye")),
  "mm_rand":   (CUBE_MM_OK,     dict(mat="rand", xfail="k-major B is read as nz, see the layout fit")),
  "mm_bt":     (CUBE_MM_BT,     dict(mat="rand")),
  "mm_bt_race": (CUBE_MM_BT_RACE, dict(mat="rand", race=True)),
  "mm_nz2nd":  (CUBE_MM_NZ2ND,  dict(want=16.0, xfail="the nz2nd output stride is a silent no-op here")),
  # K=32: two accumulating fractals. Not generated yet -- it has to be right on the card first.
  # accumulation on its own: the same tile twice, so 2*A@B means it adds and A@B means it overwrote
  # L0C accumulation is the one thing that stayed shut: initVal=1 clears C, initVal=0 reads a C that the
  # previous mad did not write, and the pair does not add up under any of the four flag combinations. K up to
  # 1024 in one mad is why this no longer blocks anything, so it stays as a documented dead end.
  "twice":     (CUBE_MM_TWICE,    dict(mat="rand", times=2, xfail="initVal=0 reads a C that is not ours")),
  "twice_tf":  (CUBE_MM_TWICE_TF, dict(mat="rand", times=2, xfail="source=1 initVal=0 reads -1.36e38")),
  "twice_tt":  (CUBE_MM_TWICE_TT, dict(mat="rand", times=2, xfail="initVal=1 clears C instead of adding")),
  "k32":       (CUBE_K32,       dict(mat="k32", xfail="pre-srcStride form, superseded by k32e")),
  "k32b":      (CUBE_K32B,      dict(mat="k32b", xfail="two accumulating mads, and accumulation is shut")),
  "k32d":      (CUBE_K32D,      dict(mat="k32b", xfail="srcStride=0 reads fragment 0 twice, measured 2*A0B0")),
  "k32e":      (CUBE_K32E,      dict(mat="k32b")),   # srcStride=1: the next 512B as the second fragment
  "k32f":      (CUBE_K32F,      dict(mat="k32b")),   # two explicit LoadData calls, no unit guesswork
  "k64":       (CUBE_K64,       dict(mat="k64")),    # the same form at four fragments: where does one mad stop
  # generated, not written out: the emitter that will feed the renderer, measured where it matters
  "emit":      (None,           dict(mat="rand")),
  "emit_f16":  (None,           dict(mat="rand", gen=dict(dtype_out="float16"), tol=0.5)),
  # int8 through the generated emit path: k=32 because k0 is 32 for int8, and the reference is exact (integers)
  # `layout="rowmajor"`: the generic rung hands over row-major operands, and the generator's default is the
  # host-packed fractal figure. One 16x16 fractal means the output order is the same either way
  "emit_int8": (None,           dict(mn=(16, 16, 32), gen=dict(dtype_in="int8", dtype_out="int32", k=32,
                                                                layout="rowmajor"), tol=0.0)),
  # the generator's k=32 form against numpy: k32e/k32f pinned the recipe by hand, this is the same one emitted
  "emit_k32":  (None,           dict(mat="k32b", gen=dict(k=32))),
  # k64 is exact in one mad, so the ceiling is not where the hand-written form stopped: keep walking out
  "emit_k64":  (None,           dict(nk=4,   gen=dict(k=64))),
  "emit_k128": (None,           dict(nk=8,   gen=dict(k=128))),
  "emit_k256": (None,           dict(nk=16,  gen=dict(k=256))),
  # kept walking: 256 is exact too, so find where the mad itself stops rather than where we guessed
  "emit_k512": (None,           dict(nk=32,  gen=dict(k=512))),
  "emit_k1024": (None,          dict(nk=64,  gen=dict(k=1024))),
  # the generator's tiled form: a whole matmul in one launch, input and output in fractal order
  "emit_tile": (None,          dict(mn=(32, 32, 32),  kstack=True, fracout=True, gen=dict(m=32, n=32, k=32))),
  "emit_wide": (None,          dict(mn=(16, 48, 64),  kstack=True, fracout=True, gen=dict(m=16, n=48, k=64))),
  "emit_big":  (None,          dict(mn=(32, 32, 256), kstack=True, fracout=True, gen=dict(m=32, n=32, k=256))),
  # row-major operands: the kernel packs them itself with one 2D DMA per fractal, which is the form a
  # drop-in matmul kernel needs (no host rearrangement at all)
  "emit_row":  (None,          dict(mn=(32, 32, 32),  fracout=True, gen=dict(m=32, n=32, k=32, layout="rowmajor"))),
  # row-major in and row-major out: the drop-in shape, with the fixpipe landing in a 1KB scratch block that a
  # 2D DMA picks up. Row-major output means the reference is the plain product, no fractal reordering.
  "emit_rm":   (None,          dict(mn=(32, 32, 32),  scratch=True,
                                    gen=dict(m=32, n=32, k=32, layout="rowmajor", out_layout="rowmajor"))),
  "emit_rm64": (None,          dict(mn=(64, 48, 64),  scratch=True,
                                    gen=dict(m=64, n=48, k=64, layout="rowmajor", out_layout="rowmajor"))),
  "emit_row64": (None,         dict(mn=(64, 48, 64),  fracout=True, gen=dict(m=64, n=48, k=64, layout="rowmajor"))),
  # M/N > 16, one axis at a time, k held at 16 where a 16-wide row is exactly a fractal row
  "m32":       (_mn("cube_m32", 32, 16, 16), dict(mn=(32, 16, 16))),
  # one mad with n>16, and the same shape placed by pitch: both lose bursts on the way out, see tile_n2f
  "n32":       (_mn("cube_n32", 16, 32, 16), dict(mn=(16, 32, 16), bstack=True,
                                                  xfail="n>16 in one mad: the fixpipe writes 288 of 512 words")),
  "mn32":      (_mn("cube_mn32", 32, 32, 16), dict(mn=(32, 32, 16), bstack=True,
                                                   xfail="n>16 in one mad, same burst loss as n32")),
  # the same shapes done the way the card agrees with: a loop of 16x16 mads, one L0C fractal each
  "tile_m2":   (_tiled("cube_mm2", 2, 1, 16),  dict(mn=(32, 16, 16))),
  "tile_n2":   (_tiled("cube_mm2n", 1, 2, 16), dict(mn=(16, 32, 16), bstack=True,
                                                    xfail="dstStride as GM pitch drops bursts; tile_n2f is the way")),
  # What unit is dstStride in? Answered: none of them. 4, 8, 16 and 32 blocks all came back byte-identical
  # (544/1024 written, same first bad element), so the fixpipe ignores the stride over this range and writes a
  # 16x16 fractal as one contiguous 1KB block. The 2 in the verified 16x16 case is not a pitch either -- it is
  # consistent with "one block, 64B rows, nothing to stride". A row-major n-wide output therefore needs a second
  # step (L0C -> 1KB GM scratch -> 2D DMA out), not a parameter.
  "rowst_blk": (_tiled("cube_rs4", 2, 2, 16, pitch=4),  dict(mn=(32, 32, 16), bstack=True,
                 xfail="dstStride is not a row pitch: 4/8/16/32 blocks write the same bytes")),
  "rowst_8":   (_tiled("cube_rs8", 2, 2, 16, pitch=8),  dict(mn=(32, 32, 16), bstack=True,
                 xfail="dstStride is not a row pitch: 4/8/16/32 blocks write the same bytes")),
  "rowst_16":  (_tiled("cube_rs16", 2, 2, 16, pitch=16), dict(mn=(32, 32, 16), bstack=True,
                 xfail="dstStride is not a row pitch: 4/8/16/32 blocks write the same bytes")),
  "rowst_elem": (_tiled("cube_rs32", 2, 2, 16, pitch=32), dict(mn=(32, 32, 16), bstack=True,
                 xfail="dstStride is not a row pitch: 4/8/16/32 blocks write the same bytes")),
  "tile_2x2":  (_tiled("cube_mm4", 2, 2, 16),  dict(mn=(32, 32, 16), bstack=True,
                                                    xfail="dstStride as GM pitch drops bursts; tile_2x2f is the way")),
  # the same tiling with the output left in fractal order: no pitch, one proven 16x16 copy per fractal
  "tile_n2f":  (_tiled("cube_mm2nf", 1, 2, 16, frac=True), dict(mn=(16, 32, 16), bstack=True, fracout=True)),
  "tile_2x2f": (_tiled("cube_mm4f", 2, 2, 16, frac=True), dict(mn=(32, 32, 16), bstack=True, fracout=True)),
  "tile_2x2k32f": (_tiled("cube_mm4kf", 2, 2, 32, frac=True),
                   dict(mn=(32, 32, 32), bstack=True, fracout=True, kstack=True)),
  # the bisect: subscripts alone, then two mads, then two copies, each one variable away from a pass
  "bis_sub":   (_variant("cube_bis_sub", 1, 1, 16,
                         "  MmadParams mp(16, 16, 16, 0, false, true);\n  Mmad(l0c[0], l0a[0], l0b[0], mp);\n",
                         "  DataCopy(gc[0], l0c[0], CO12Dst(16, 16));\n"), dict(mn=(16, 16, 16))),
  "bis_2mad":  (_variant("cube_bis_2mad", 1, 1, 16,
                         "  MmadParams mp(16, 16, 16, 0, false, true);\n  Mmad(l0c[0], l0a[0], l0b[0], mp);\n"
                         "  MmadParams mq(16, 16, 16, 0, false, true);\n  Mmad(l0c[256], l0a[0], l0b[0], mq);\n",
                         "  DataCopy(gc[0], l0c[0], CO12Dst(16, 16));\n"), dict(mn=(16, 16, 16))),
  # bis_sub differs from the verified mm in two places, so try each one alone
  "bis_nosub": (_variant("cube_bis_nosub", 1, 1, 16,
                         "  MmadParams mp(16, 16, 16, 0, false, true);\n  Mmad(l0c, l0a, l0b, mp);\n",
                         "  DataCopy(gc, l0c, CO12Dst(16, 16));\n"), dict(mn=(16, 16, 16))),
  "bis_submad": (_variant("cube_bis_submad", 1, 1, 16,
                          "  MmadParams mp(16, 16, 16, 0, false, true);\n  Mmad(l0c[0], l0a[0], l0b[0], mp);\n",
                          "  DataCopy(gc, l0c, CO12DstBlk());\n"), dict(mn=(16, 16, 16))),
  "bis_subcpy": (_variant("cube_bis_subcpy", 1, 1, 16,
                          "  MmadParams mp(16, 16, 16, 0, false, true);\n  Mmad(l0c, l0a, l0b, mp);\n",
                          "  DataCopy(gc[0], l0c[0], CO12DstBlk());\n"), dict(mn=(16, 16, 16))),
  # one mad, but into the *second* L0C fractal and read back from there: is L0C offset 1KB addressable?
  "bis_off":   (_variant("cube_bis_off", 1, 1, 16,
                         "  MmadParams mp(16, 16, 16, 0, false, true);\n  Mmad(l0c[256], l0a[0], l0b[0], mp);\n",
                         "  DataCopy(gc[0], l0c[256], CO12Dst(16, 16));\n"), dict(mn=(16, 16, 16))),
  # the same kernel, but reached from two fp16 Tensors instead of three raw buffers
  "tensor":    (None,           dict(tensor=True)),
  # the same path at a size where the tiling matters: 4x4 output fractals, one launch
  "tensor_64": (None,           dict(tensor=(64, 64, 64))),
  # and the rearrangement on its own, since a wrong pack and a wrong kernel look identical from outside
  "mm_hook":   (None,           dict(hook=True)),     # `a @ b` through the matmul hook, including a refusal
  # bf16 operands: same bytes per element as fp16, but the ease-out range a training run wants
  "mm_bf16":   (None,           dict(bf16=True)),
  # and bf16 as the *output* of the fixpipe, which was generated but never measured
  "bf16_out":  (None,           dict(bf16out=True)),
  # int8 operands: the fractal is 16x32 here, not 16x16, so this one starts from a hand-written mad.
  # xfail because the card says no: four layouts of the 32B row (transpose A, B, both, k=16) all miss, and the
  # diag probe shows the lanes coming back rotated (p[i] = 2i mod 16) with no relabelling making the product
  # exact -- so `Mmad` on this part is not the fp16 instruction with wider rows.
  # int8 with the loads copied from the installed AscendC header instead of guessed: (transpose A, transpose B)
  "i8_nd":     (None,           dict(i8v=(False, False))),
  # the two negatives that matter: the int8 transpose load spreads its non-k axis by two, so these stay wrong
  # on purpose -- they are the evidence for "use plain loads", not open work
  "i8_wt":     (None,           dict(i8v=(False, True),
                                     xfail="int8 B through LoadDataWithTranspose: its non-k axis is spread by "
                                           "two (diag ones at [i,2i]); plain nd/nd is the answer, see i8_nd")),
  "i8_awt":    (None,           dict(i8v=(True, False),
                                     xfail="int8 A through LoadDataWithTranspose: rows come back as 2i; see i8_nd")),
  # the raw L0C, 16 rows of 32 int32, to see where the diag ones really sit
  "i8_dump":   (None,           dict(i8d=(False, True))),
  "i8_dump_a": (None,           dict(i8d=(True, False))),
  "i8_out":    (None,           dict(i8o=True,
                                     xfail="dstStride 1..4 does not move the slots: the placement was the load, "
                                           "not the copy")),
  "i8_fix":    (None,           dict(i8f=True,
                                     xfail="the 16-bit-view reassembly was never a real defect, see i8_nd")),
  # the generated kernel, not a hand-written one: int8 is in ACC_OF now
  "mm_i8_gen": (None,           dict(i8g=(16, 16, 32))),
  "mm_i8_k64": (None,           dict(i8g=(32, 32, 64))),
  "mm_i8":     (None,           dict(i8=True,
                                     xfail="the four blind readings of a 32B fractal row; the answer is "
                                           "A nd + B nd with plain LoadData, see i8_nd and mm_i8_gen")),
  # the same matmul, but as a kernel in the graph (UOp.custom_kernel) instead of an eager launch
  "graph_mm":  (None,           dict(graph=True)),
  # and what that buys: matmul -> +1 -> relu in *one* realize, which the eager launch cannot do
  "graph_fuse": (None,          dict(graph="fuse")),
  "pack_32":   (None,           dict(pack=(32, 32))),
  # 64x64 is the size that caught the split-grid bug in the per-lane path: 32x32 is one grid axis, 64x64 is
  # 2x4, and substituting one loop counter for both axes walked only the diagonal
  "pack_64":   (None,           dict(pack=(64, 64))),
  # this shape used to need a device permute for its 3x2 fractals, which this emitter cannot render (three local
  # axes). The kernel packs its own operands now, so the shape works end to end -- the emitter limit is still
  # there for a standalone permute of this size, it just is not on the matmul's path any more.
  "tensor_wd": (None,           dict(tensor=(16, 48, 32))),
}
CUBE_SENTINEL = 5.0  # the output buffer is prefilled with this, so an untouched rung reads it back
NUMPY_OF = {"float16": "float16", "int8": "int8", "float32": "float32", "int32": "int32"}

def _layout_fit(a: "np.ndarray", b: "np.ndarray", out: "np.ndarray") -> str:
  """Which nd/nz reading of A, of B and of the output would explain what came back.

  The cube reads its operands out of L1 as 16x16 fractals, and the fractal form of a 16x16 matrix in the
  row-major order we DMA in from GM is a transpose. Rather than guess which of the three places is
  transposed, score all eight combinations against the observed output: the one that fits names the bug.
  """
  import numpy as np
  A, B, O = a.astype(np.float32), b.astype(np.float32), out.astype(np.float32).reshape(16, 16)
  if A.shape != B.shape or A.shape[0] != A.shape[1]:    # the transpose views only make sense for one tile
    return "not a square tile, so no nd/nz fit applies"
  views = {"nd": lambda x: x, "nz": lambda x: x.T}
  hits = [f"A:{an} B:{bn} out:{on}" for an, fa in views.items() for bn, fb in views.items()
          for on, fo in views.items() if np.allclose(fo(fa(A) @ fb(B)), O, atol=1e-2)]
  return ", ".join(hits) if hits else "no nd/nz reading of A, B and out fits"

def _tensor_rung(name: str, m: int = 16, n: int = 16, k: int = 16, xfail: str | None = None) -> int:
  """The cube reached from tinygrad Tensors: does the whole path work, not just the kernel."""
  import numpy as np
  from tinygrad import Device, Tensor
  from extra.ascend.cube_tensor import cube_mm
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    from tinygrad.renderer.cce import CCECompiler
    from tinygrad.renderer.cce_cube import cube_mm_src
    CCECompiler(dev.arch, ascendc=True).compile(cube_mm_src(f"cce_cube_mm{m}_{n}_{k}", m=m, n=n, k=k))
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0
  i, j = np.indices((m, k)); kk, ll = np.indices((k, n))
  a = ((i * 3 + j) % 5).astype(np.float16)
  b = ((kk + ll * 2) % 7).astype(np.float16)
  want = a.astype(np.float32) @ b.astype(np.float32)
  try:
    got = cube_mm(Tensor(a, device="ASCEND"), Tensor(b, device="ASCEND")).numpy()
  except RuntimeError as e:
    if xfail is None: raise
    print(f"CUBE {name}|XFAIL|{xfail}; still dead, as documented ({str(e).splitlines()[0][:80]})")
    return 0
  mx = float(np.abs(got - want).max())
  ok = mx <= 1e-2
  if xfail is not None:
    print(f"CUBE {name}|{'XPASS' if ok else 'XFAIL'}|{xfail}; max_abs_err={mx:g}, "
          f"{'so this is fixed and the note is stale' if ok else 'still dead, as documented'}")
    return 0 if not ok else 1
  print(f"CUBE {name}|{'OK' if ok else 'WRONG'}|max_abs_err={mx:g}, {m}x{n}x{k} through two Tensors, "
        f"fp16 in fp32 out")
  return 0 if ok else 1

def _k_fit(a: "np.ndarray", b: "np.ndarray", out: "np.ndarray") -> str:
  """Which way a K-tiled matmul went wrong, as candidates rather than a difference.

  K=32 is two accumulating fractals, so a wrong answer is one of a few very specific things: only the first
  slice landed, only the second did, the second overwrote instead of accumulating, or the slices were fetched
  from the wrong stride. Naming the one that matches is worth more than the number that does not.
  """
  import numpy as np
  A, B, O = a.astype(np.float32), b.astype(np.float32), out.astype(np.float32).reshape(16, 16)
  if A.ndim == 3:   # (2, 16, 16) tiles from k32b: rebuild the 16x32 and 32x16 the maths is about
    A, B = np.concatenate([A[0], A[1]], axis=1), np.concatenate([B[0], B[1]], axis=0)
  k = A.shape[1] // 2
  # "second slice only" covers both a missed first Mmad and a second one that overwrote instead of adding
  cands = {"both slices, accumulated": A @ B, "first slice only": A[:, :k] @ B[:k],
           "second slice only": A[:, k:] @ B[k:], "only the k even halves": A[:, 0::2] @ B[0::2],
           "only the k odd halves": A[:, 1::2] @ B[1::2]}
  return ", ".join(n for n, c in cands.items() if np.allclose(c, O, atol=1e-2)) or \
         "none of the obvious k-tiling mistakes fits"

def _hook_rung(name: str) -> int:
  """`a @ b` with the hook on: does a plain matmul reach the cube, and is it right?

  Two shapes the cube takes, plus one it must refuse (24 is not a multiple of 16) so the fallthrough is checked
  too -- a hook that swallows every matmul would look identical on the sizes that pass.
  """
  import os
  # before anything imports helpers' env cache: tinygrad's getenv is functools.cache'd, so the first read of a
  # key wins for the life of the process. Opening the device reads A_CUBE_MM, so setting it after that (which is
  # what this rung used to do) leaves the gate reading a cached 0 and the hook silently never fires.
  os.environ["A_CUBE_MM"] = "1"
  import numpy as np
  from tinygrad import Device, Tensor, dtypes
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0
  from extra.ascend.cube_tensor import install_matmul_hook
  install_matmul_hook()
  # the refusal case is fp32, not a shape: an fp16 matmul that the hook refuses falls through to the vector
  # path, which emits `half` scalar math that ccec rejects on this part -- so it would test nothing but that
  # older limitation. fp32 falls through to a path that works, which is what "untouched" has to mean.
  out, bad = [], 0
  for (m, n, k, dt, want_cube) in ((32, 32, 32, np.float16, True), (64, 64, 64, np.float16, True),
                                   (32, 32, 32, np.float32, False)):
    i, j = np.indices((m, k)); kk, ll = np.indices((k, n))
    a = ((i * 3 + j) % 5).astype(dt)
    b = ((kk + ll * 2) % 7).astype(dt)
    want = a.astype(np.float32) @ b.astype(np.float32)
    from extra.ascend.cube_tensor import _cube_ok
    ta, tb = Tensor(a, device="ASCEND"), Tensor(b, device="ASCEND")
    print(f"# {m}x{n}x{k} {np.dtype(dt).name}: gate={_cube_ok(ta, tb)} hook={Tensor.matmul.__qualname__}")
    got = (ta @ tb).numpy()
    mx = float(np.abs(got - want).max())
    ok = mx <= 1e-2
    bad += 0 if ok else 1
    out.append(f"{m}x{n}x{k} {np.dtype(dt).name}{'' if want_cube else ' (fallback)'} "
               f"{'ok' if ok else f'WRONG {mx:g}'}")
  print(f"CUBE {name}|{'OK' if not bad else 'WRONG'}|" + ", ".join(out))
  return 0 if not bad else 1


def _raw_launch(dev, src: str, ins: "list[np.ndarray]", out_dtype, out_elems: int, scratch: int = 0,
                block_dim: "np.ndarray|None" = None):
  """Compile one AIC kernel, register it with the CUBE magic, launch one block, hand back the output.

  The rungs that are not on the generated path (the int8 ladder, the bf16 output) all need the same six steps,
  and getting the magic wrong sends AIC code to the vector core, which answers with a fault and an untouched
  buffer -- so it is written once here.
  """
  import ctypes, re
  import numpy as np
  from tinygrad.device import BufferSpec
  from tinygrad.renderer.cce import CCECompiler
  from tinygrad.runtime import ops_ascend as ops
  from tinygrad.runtime.ops_ascend import RT_DEV_BINARY_MAGIC_ELF
  lib = CCECompiler(dev.arch, ascendc=True).compile(src)
  out_dt = np.dtype(out_dtype)
  bufs = [dev.allocator._alloc(x.nbytes, BufferSpec()) for x in ins] + \
         [dev.allocator._alloc(out_elems * out_dt.itemsize, BufferSpec())]
  if scratch: bufs.append(dev.allocator._alloc(scratch, BufferSpec()))
  for buf, x in zip(bufs, ins): dev.allocator._copyin(int(buf.buf), memoryview(np.ascontiguousarray(x)))
  sentinel = np.full(out_elems, CUBE_SENTINEL, out_dt)
  dev.allocator._copyin(int(bufs[len(ins)].buf), memoryview(sentinel))
  hbuf = ctypes.create_string_buffer(lib, len(lib))
  handle, stubbuf = ctypes.c_void_p(), ctypes.create_string_buffer(8)
  sym = re.search(r"void (\w+)\(", src).group(1).encode()
  info = ctypes.create_string_buffer(sym, len(sym) + 1)
  bindata = ops.rtDevBinary_t(magic=RT_DEV_BINARY_MAGIC_ELF, version=0,
                              data=ctypes.cast(hbuf, ctypes.c_void_p), length=len(lib))
  ops.rt("rtDevBinaryRegister", ctypes.byref(bindata), ctypes.byref(handle))
  ops.rt("rtFunctionRegister", handle, ctypes.cast(stubbuf, ctypes.c_void_p), sym,
         ctypes.cast(info, ctypes.c_void_p), ctypes.c_uint32(0))
  args = b"".join(int(x.buf).to_bytes(8, "little") for x in bufs)
  cbuf = ctypes.create_string_buffer(args, len(args))
  ops.rt("rtKernelLaunch", ctypes.c_void_p(ctypes.cast(stubbuf, ctypes.c_void_p).value), ctypes.c_uint32(1),
         ctypes.cast(cbuf, ctypes.c_void_p), ctypes.c_uint32(len(args)), None, ctypes.c_void_p(dev.stream))
  ops.rt("rtStreamSynchronize", ctypes.c_void_p(dev.stream))
  out = np.full(out_elems, CUBE_SENTINEL, out_dt)
  dev.allocator._copyout(memoryview(out), int(bufs[len(ins)].buf))
  for x in bufs: ops.rt("rtFree", ctypes.c_void_p(x.buf))
  return out


# The first int8 attempt, written by hand because the fractal is a different shape: a 32B row holds 32 int8,
# not 16, so a fractal is 16x32 (512B) and K is 32 per mad instead of 16. A and B are handed over already in
# that shape -- a row-major 16x32 tile *is* one int8 fractal -- so the DMA is a straight 512B copy and the only
# question left is whether the mad agrees.
def cube_i8_src(sym: str, trans_a: bool, trans_b: bool, k: int) -> str:
  """One int8 mad, with the two things that can be flipped: which side is transposed into L0, and k.

  Written four ways because there are only four cheap readings of "a 32B fractal row": transpose A, transpose
  B, both, neither -- and k=16 if the hardware wants half of the tile. The diag probe says which one is right
  in one card round trip, instead of guessing from a random product.
  """
  return CUBE_HEAD + f'''extern "C" __global__ [aicore] void {sym}(__gm__ int8_t* a, __gm__ int8_t* b, __gm__ int32_t* c) {{
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, 512);
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, 512);
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, 512);
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, 512);
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, 256 * 4);
  LocalTensor<int8_t> l1a = bufA1.Get<int8_t>(), l1b = bufB1.Get<int8_t>();
  LocalTensor<int8_t> l0a = bufA2.Get<int8_t>(), l0b = bufB2.Get<int8_t>();
  LocalTensor<int32_t> l0c = bufC1.Get<int32_t>();
  GlobalTensor<int8_t> ga, gb; GlobalTensor<int32_t> gc;
  ga.SetGlobalBuffer((__gm__ int8_t*)a); gb.SetGlobalBuffer((__gm__ int8_t*)b);
  gc.SetGlobalBuffer((__gm__ int32_t*)c);
  DataCopy(l1a, ga, 512);
  DataCopy(l1b, gb, 512);
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  LoadData2DParams ld; ld.startIndex = 0; ld.sid = 0; ld.dstGap = 0; ld.repeatTimes = 1; ld.srcStride = 0;
  ld.ifTranspose = {"true" if trans_a else "false"};
  LoadData(l0a, l1a, ld);
  ld.ifTranspose = {"true" if trans_b else "false"};
  LoadData(l0b, l1b, ld);
  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
  MmadParams mp(16, 16, {k}, 0, false, true);
  Mmad(l0c, l0a, l0b, mp);
  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
  DataCopy(gc, l0c, CO12DstBlk());
}}
'''

CUBE_I8 = CUBE_HEAD + '''extern "C" __global__ [aicore] void cube_i8(__gm__ int8_t* a, __gm__ int8_t* b, __gm__ int32_t* c) {
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, 512);
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, 512);
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, 512);
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, 512);
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, 256 * 4);
  LocalTensor<int8_t> l1a = bufA1.Get<int8_t>(), l1b = bufB1.Get<int8_t>();
  LocalTensor<int8_t> l0a = bufA2.Get<int8_t>(), l0b = bufB2.Get<int8_t>();
  LocalTensor<int32_t> l0c = bufC1.Get<int32_t>();
  GlobalTensor<int8_t> ga, gb; GlobalTensor<int32_t> gc;
  ga.SetGlobalBuffer((__gm__ int8_t*)a); gb.SetGlobalBuffer((__gm__ int8_t*)b);
  gc.SetGlobalBuffer((__gm__ int32_t*)c);
  DataCopy(l1a, ga, 512);
  DataCopy(l1b, gb, 512);
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  LoadData2DParams ld; ld.startIndex = 0; ld.sid = 0; ld.dstGap = 0; ld.repeatTimes = 1; ld.srcStride = 0;
  ld.ifTranspose = false;
  LoadData(l0a, l1a, ld);
  ld.ifTranspose = true;
  LoadData(l0b, l1b, ld);
  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
  MmadParams mp(16, 16, 32, 0, false, true);
  Mmad(l0c, l0a, l0b, mp);
  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
  DataCopy(gc, l0c, CO12DstBlk());
}
'''


def cube_i8_v2_src(sym: str, a_wt: bool, b_wt: bool, dump: bool = False, stride: int = 0) -> str:
  """One int8 mad of K=32, with the L1->L0 loads written the way the installed AscendC headers write them.

  Everything here comes out of `highlevel_api/impl/matmul/matmul_macro_v220_impl.h`:

    * `GetHwK0()` returns 32 for int8, 16 for fp16, 8 for fp32 -- so an int8 L0 fractal is 16x32 (512B), twice
      the k of the fp16 one, and one mad covers K=32.
    * `GetMode()` returns S82S32 for int8, and `MmadImpl` routes it through the same `MmadCal` as fp16: the mode
      is picked by the *destination* type (int32_t), so the instruction is not a different instruction.
    * the int8 branches do not use plain `LoadData(ifTranspose=1)`: they use `LoadDataWithTranspose` with
      `repeatTimes = CeilDiv(n, GetHwK0())`, `srcStride = CeilDiv(k, GetHwK0())`, `dstGap = 1`,
      `dstFracGap = 0`. That is the shape the four blind guesses never produced.

  So the operands are handed over in whichever of the two figures the header's branch expects: `nd` is a 16x32
  tile that *is* the fractal (straight 512B DMA, plain `LoadData`), `wt` is the [k][side] figure the transpose
  load reads (`a.T` / `b` as the host writes them).
  """
  # dump mode asks the fixpipe for the whole apparent row instead of the 16 lanes a 16x16 fp32 result would
  # have: 32 int32 is 128B, so four 32B blocks of dstStride, and whatever lands at odd slots is what the
  # 2i stretch in the diag probe was hiding
  # the fixpipe's dstStride is what the result's slot pitch comes out as (2 -> every other int32, 4 -> every
  # fourth), which is the fp32 form's assumption showing: it counts 2 bytes per lane, not the 4 an int32
  # accumulator lane occupies
  dst = {True: "  DataCopy(gc, l0c, DataCopyCO12DstParams(32, 16, 4, 0, QuantMode_t::NoQuant, 0, false, false));\n",
         False: "  DataCopy(gc, l0c, CO12DstBlk());\n"}[dump]
  if stride: dst = (f"  DataCopy(gc, l0c, DataCopyCO12DstParams(16, 16, {stride}, 0, QuantMode_t::NoQuant, 0, false,"
                    f" false));\n")
  # one declaration per side: sharing `ld` between A and B is a plain C redefinition, which is what the first
  # run of `i8_nd` reported -- so "plain LoadData is rejected for int8" was never measured
  ld_nd = '''  LoadData2dParams ld{t}; ld{t}.startIndex = 0; ld{t}.sid = 0; ld{t}.dstGap = 0; ld{t}.repeatTimes = 1;
  ld{t}.srcStride = 0; ld{t}.ifTranspose = false;
  LoadData(l0{t}, l1{t}, ld{t});'''

  def load(side: str, wt: bool) -> str:
    if not wt: return ld_nd.replace("{t}", side)
    # dstGap differs per side exactly as the header has it: A packs fractals back to back (0), B leaves the
    # one-fractal hole the n axis implies (1).
    return (f'  LoadData2dTransposeParams tp{side}; tp{side}.startIndex = 0; tp{side}.repeatTimes = 1;\n'
            f'  tp{side}.srcStride = 1; tp{side}.dstGap = {0 if side == "a" else 1}; tp{side}.dstFracGap = 0;\n'
            f'  tp{side}.addrMode = inc;\n'
            f'  LoadDataWithTranspose(l0{side}, l1{side}, tp{side});')
  return CUBE_HEAD + f'''extern "C" __global__ [aicore] void {sym}(__gm__ int8_t* a, __gm__ int8_t* b, __gm__ int32_t* c) {{
  TPipe pipe;
  TBuf<TPosition::A1> bufA1; pipe.InitBuffer(bufA1, 512);
  TBuf<TPosition::B1> bufB1; pipe.InitBuffer(bufB1, 512);
  TBuf<TPosition::A2> bufA2; pipe.InitBuffer(bufA2, 512);
  TBuf<TPosition::B2> bufB2; pipe.InitBuffer(bufB2, 512);
  TBuf<TPosition::CO1> bufC1; pipe.InitBuffer(bufC1, 256 * 4);
  LocalTensor<int8_t> l1a = bufA1.Get<int8_t>(), l1b = bufB1.Get<int8_t>();
  LocalTensor<int8_t> l0a = bufA2.Get<int8_t>(), l0b = bufB2.Get<int8_t>();
  LocalTensor<int32_t> l0c = bufC1.Get<int32_t>();
  GlobalTensor<int8_t> ga, gb; GlobalTensor<int32_t> gc;
  ga.SetGlobalBuffer((__gm__ int8_t*)a); gb.SetGlobalBuffer((__gm__ int8_t*)b);
  gc.SetGlobalBuffer((__gm__ int32_t*)c);
  DataCopy(l1a, ga, 512);
  DataCopy(l1b, gb, 512);
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
{load("a", a_wt)}
{load("b", b_wt)}
  SetFlag<HardEvent::MTE1_M>(EVENT_ID0); WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
  MmadParams mp(16, 16, 32, 0, false, true);
  Mmad(l0c, l0a, l0b, mp);
  SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
{dst}
}}
'''


def _i8_v2_rung(name: str, a_wt: bool, b_wt: bool, xfail: "str|None" = None) -> int:
  """The three int8 rungs this round adds: the two loads the header specifies, and the all-straight one.

    nd/nd    both operands already in fractal order: isolates the mad from the transpose load
    nd/wt    A straight, B through `LoadDataWithTranspose` -- the header's own B path for int8
    wt/nd    A transposed, B straight: the same question on the other side

  Two probes each: `diag` (A@B must be the identity, and where the ones land names the moved index) and
  `rand` (bit-exact against an int32 numpy product, so a layout that only passes permutations fails here).
  """
  import numpy as np
  from tinygrad import Device
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0
  i, j = np.indices((16, 32))
  kk, ll = np.indices((32, 16))
  probes = {
    "diag": (np.where(i == j, 1, 0).astype(np.int8), np.where(kk == ll, 1, 0).astype(np.int8)),
    "rand": (((i * 3 + j) % 5 - 2).astype(np.int8), ((kk + ll * 2) % 7 - 3).astype(np.int8)),
  }
  src = cube_i8_v2_src(f"cube_i8v2_{int(a_wt)}{int(b_wt)}", a_wt, b_wt)
  tag = f"A:{'wt' if a_wt else 'nd'} B:{'wt' if b_wt else 'nd'}"
  out, bad = [], 0
  for label, (a, b) in probes.items():
    want = a.astype(np.int32) @ b.astype(np.int32)
    # a transpose load reads [k][side] out of L1, which is exactly `a.T` / `b` as the reference has them
    ins = [np.ascontiguousarray(a.T if a_wt else a), np.ascontiguousarray(b if b_wt else b.T)]
    try: got = _raw_launch(dev, src, ins, np.int32, 256).reshape(16, 16)
    except Exception as e:
      out.append(f"{label} FAIL {type(e).__name__}: {str(e).splitlines()[0][:70]}"); bad += 1; continue
    if np.array_equal(got, want): out.append(f"{label} ok")
    else:
      bad += 1
      ones = np.argwhere(got != 0)[:4].tolist() if label == "diag" else []
      out.append(f"{label} wrong got[0,:3]={got[0, :3].tolist()}"
                 + (f", ones at {ones}" if ones else f", want[0,:3]={want[0, :3].tolist()}"))
  if not bad:
    print(f"CUBE {name}|OK|int8 A@B bit-exact, {tag}, K0=32, S82S32 via the int32 destination; " + ", ".join(out))
    return 1
  if xfail: print(f"CUBE {name}|XFAIL|{xfail}; " + "; ".join(out)); return 0
  print(f"CUBE {name}|WRONG|{tag}, K0=32: " + "; ".join(out))
  return 0


def _i8_gen_rung(name: str, dims: "tuple[int,int,int]" = (16, 16, 32)) -> int:
  """The *generated* int8 kernel, against an int32 numpy product.

  `i8_nd` proved the shape by hand: A side-major, B n-major, plain `LoadData` into both L0 buffers, one mad of
  k=32, int32 accumulator. This rung asks the generator for the same thing -- twice, at 16x16x32 and at
  32x32x64, because the second one has two k fractals per L0 tile and that is where a k0 mistake would show.
  """
  import numpy as np
  from tinygrad import Device
  from tinygrad.renderer.cce_cube import cube_mm_src
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0
  m, n, k = dims
  i, j = np.indices((m, k))
  kk, ll = np.indices((k, n))
  a = ((i * 3 + j) % 7 - 3).astype(np.int8)
  b = ((kk * 2 + ll) % 5 - 2).astype(np.int8)
  want = a.astype(np.int32) @ b.astype(np.int32)
  mi, ni, k0 = m // 16, n // 16, 32
  kf = k // k0
  try:
    src = cube_mm_src(f"cube_i8gen{m}_{n}_{k}", m=m, n=n, k=k, dtype_in="int8", dtype_out="int32",
                      layout="rowmajor")
    # GM figures the kernel reads: A is [m][k] as written, B is [n][k] -- n-major, which is b.T
    got = _raw_launch(dev, src, [a.reshape(-1), np.ascontiguousarray(b.T).reshape(-1)], np.int32,
                      mi * ni * 16 * 16).reshape(mi, ni, 16, 16).transpose(0, 2, 1, 3).reshape(m, n)
  except Exception as e:
    print(f"CUBE {name}|FAIL|{type(e).__name__}: {str(e).splitlines()[0][:90]}")
    return 0
  ok = np.array_equal(got.astype(np.int32), want)
  print(f"CUBE {name}|{'OK' if ok else 'WRONG'}|generated int8 {m}x{n}x{k} (k0={k0}, kf={kf}), "
        + ("bit-exact against the int32 product" if ok else
           f"{int(np.count_nonzero(got != want))}/{m * n} off, got[0,:4]={got[0, :4].tolist()} "
           f"want[0,:4]={want[0, :4].tolist()}"))
  return 1 if ok else 0


def _i8_fix_rung(name: str, xfail: "str|None" = None) -> int:
  """Turn the fixpipe's 16-bit view of an int32 accumulator back into the matrix, exactly.

  With the wide copy (32 columns, dstStride 4) the diag ones sit in even slots, so the copy is reading L0C as
  16-bit lanes: slot 2k carries the low half of result k and slot 2k+1 its high half. That is lossless, so the
  fix does not have to be a fixpipe parameter -- it can be a reassembly. `rand` decides, because a
  low-half-only reading would pass the diag and fail every negative number.
  """
  import numpy as np
  from tinygrad import Device
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0
  i, j = np.indices((16, 32))
  kk, ll = np.indices((32, 16))
  probes = {
    "diag": (np.where(i == j, 1, 0).astype(np.int8), np.where(kk == ll, 1, 0).astype(np.int8)),
    "rand": (((i * 3 + j) % 11 - 5).astype(np.int8), ((kk * 2 + ll) % 9 - 4).astype(np.int8)),
  }
  src = cube_i8_v2_src("cube_i8fix", False, True, dump=True)
  got = {}
  for label, (a, b) in probes.items():
    ins = [np.ascontiguousarray(a), np.ascontiguousarray(b.T)]
    try: got[label] = (_raw_launch(dev, src, ins, np.int32, 512).reshape(16, 32).astype(np.int64),
                       a.astype(np.int64) @ b.astype(np.int64))
    except Exception as e:
      print(f"CUBE {name}|FAIL|{type(e).__name__}: {str(e).splitlines()[0][:90]}")
      return 0
  def halves(raw):      # slot 2k = low 16 bits, slot 2k+1 = high 16 bits
    lo, hi = raw[:, 0::2][:, :16], raw[:, 1::2][:, :16]
    return ((hi & 0xFFFF) << 16) | (lo & 0xFFFF)
  cands = {
    "low half only": lambda r: r[:, 0::2][:, :16],
    "halves recombined": halves,
    "second block": lambda r: r[:, 16:][:, 0::2][:, :16],
    "as copied": lambda r: r[:, :16],
  }
  wins = [cn for cn, f in cands.items() for label, (raw, want) in got.items()
          if np.array_equal(f(raw).astype(np.int32), want.astype(np.int32))
          and all(np.array_equal(f(g[0]).astype(np.int32), g[1].astype(np.int32)) for g in got.values())]
  detail = "; ".join(f"{label}: low-half match {int(np.count_nonzero(cands['low half only'](raw) == want))}/256, "
                     f"recombined match {int(np.count_nonzero(halves(raw) == want))}/256"
                     for label, (raw, want) in got.items())
  if wins:
    print(f"CUBE {name}|OK|int8 16x16 A@B recovered bit-exactly by '{wins[0]}' ({detail})")
    return 1
  status = "XFAIL" if xfail else "WRONG"
  print(f"CUBE {name}|{status}|" + (f"{xfail}; " if xfail else "") + f"no reassembly of the 16-bit view "
        f"gives the product ({detail})")
  return 0


def _i8_out_rung(name: str, xfail: "str|None" = None) -> int:
  """Sweep the fixpipe's dstStride for an int32 accumulator, on the diag probe that should be the identity.

  `CO12DstBlk()` is the form that works for an fp32 accumulator (16 lanes = 64B = two 32B blocks) and it is
  what every rung above fp16 uses. With int32 the result came back at every *other* slot, and at every fourth
  when dstStride was 4 -- the slot pitch tracks dstStride, so the fix is in this field, not in the mad.
  """
  import numpy as np
  from tinygrad import Device
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0
  i, j = np.indices((16, 32))
  kk, ll = np.indices((32, 16))
  a = np.where(i == j, 1, 0).astype(np.int8)
  b = np.where(kk == ll, 1, 0).astype(np.int8)
  ins = [np.ascontiguousarray(a), np.ascontiguousarray(b)]      # A nd, B wt
  ident = np.eye(16, dtype=np.int64)
  seen, ok = [], False
  for stride in (1, 2, 3, 4):
    src = cube_i8_v2_src(f"cube_i8out_{stride}", False, True, stride=stride)
    try: got = _raw_launch(dev, src, ins, np.int32, 256).reshape(16, 16).astype(np.int64)
    except Exception as e:
      seen.append(f"s{stride} FAIL {type(e).__name__}"); continue
    hit = np.array_equal(got, ident)
    ok = ok or hit
    if hit: seen.append(f"s{stride} identity")
    else: seen.append(f"s{stride} ones at {np.argwhere(got != 0)[:4].tolist()}")
  status = "OK" if ok else ("XFAIL" if xfail else "WRONG")
  print(f"CUBE {name}|{status}|" + (f"{xfail}; " if xfail and not ok else "int8 fixpipe stride sweep, A:nd B:wt K0=32: ")
        + "; ".join(seen))
  return 1 if ok else 0


def _i8_dump_rung(name: str, a_wt: bool, b_wt: bool) -> int:
  """What is actually in L0C after the int8 mad: 16 rows of 32 int32, copied whole.

  The diag probe on `i8_wt`/`i8_awt` came back with the identity stretched by two -- ones at [i, 2i] and
  [2i, i] -- which is not a wrong product, it is the right product read at every other slot. This rung copies
  the full apparent row so the layout can be read instead of inferred: if the ones sit at even slots only, the
  fixpipe parameters are the bug; if they are contiguous, the mad is.
  """
  import numpy as np
  from tinygrad import Device
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0
  i, j = np.indices((16, 32))
  kk, ll = np.indices((32, 16))
  a = np.where(i == j, 1, 0).astype(np.int8)
  b = np.where(kk == ll, 1, 0).astype(np.int8)
  src = cube_i8_v2_src(f"cube_i8dump_{int(a_wt)}{int(b_wt)}", a_wt, b_wt, dump=True)
  ins = [np.ascontiguousarray(a.T if a_wt else a), np.ascontiguousarray(b if b_wt else b.T)]
  try: raw = _raw_launch(dev, src, ins, np.int32, 512)
  except Exception as e:
    print(f"CUBE {name}|FAIL|{type(e).__name__}: {str(e).splitlines()[0][:90]}")
    return 0
  got = raw.reshape(16, 32)
  # the buffer was pre-filled with a sentinel, so "written" is "not the sentinel" -- the ones are what the
  # probe put there, and their positions are the layout
  ones = np.argwhere(got == 1)
  rows = sorted({int(r) for r, _ in ones})
  cols = sorted({int(c) for _, c in ones})
  written = np.argwhere(got != CUBE_SENTINEL)
  print(f"CUBE {name}|INFO|A:{'wt' if a_wt else 'nd'} B:{'wt' if b_wt else 'nd'}, 16x32 dump, "
        f"{len(written)} slots written, {len(ones)} ones in rows {rows} cols {cols}, "
        f"row0[0:12]={got[0][:12].tolist()}")
  return 0


def _i8_rung(name: str) -> int:
  """int8 operands, one mad of K=32: does the cube's 16x32 int8 fractal behave as the header implies?

  A 32B row is 32 int8, so an int8 fractal is 16x32 -- twice the k of an fp16 fractal -- and a row-major 16x32
  tile *is* that fractal, so the DMA is a straight 512B copy and the only open question is what the mad does
  with it. Three probes, in the order that costs least to read:

    diag   A[i,k] = (k == i), B[k,j] = (k == j)  ->  the answer is the identity if both operands are read the
           way they were written, and *where* it lands says which index moved
    upper  A[i,k] = (k == 16 + i)                ->  a zero answer means the upper 16 of k really are k, an
           identity means the second half aliases the first
    rand   small signed integers, compared bit-exactly against an int32 numpy product

  Reported as three lines, because "int8 is wrong" is not a useful thing to write down.
  """
  import numpy as np
  from tinygrad import Device
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0
  i, j = np.indices((16, 32))
  kk, ll = np.indices((32, 16))
  cases = {
    "diag": (np.where(i == j, 1, 0).astype(np.int8), np.where(kk == ll, 1, 0).astype(np.int8)),
    "upper": (np.where(i == j - 16, 1, 0).astype(np.int8), np.where(kk == ll, 1, 0).astype(np.int8)),
    "rand": (((i * 3 + j) % 5 - 2).astype(np.int8), ((kk + ll * 2) % 7 - 3).astype(np.int8)),
  }
  # which of the four cheap readings reproduces the identity?
  i0, j0 = np.indices((16, 32))
  kk0, ll0 = np.indices((32, 16))
  diag_a, diag_b = np.where(i0 == j0, 1, 0).astype(np.int8), np.where(kk0 == ll0, 1, 0).astype(np.int8)
  seen = []
  for tag, ta, tb, kk in (("tB k32", False, True, 32), ("tA tB k32", True, True, 32),
                          ("nd k32", False, False, 32), ("tB k16", False, True, 16)):
    want_d = diag_a[:, :kk].astype(np.int32) @ diag_b[:kk, :].astype(np.int32)
    try:
      got_d = _raw_launch(dev, cube_i8_src(f"cube_i8_{tag.replace(' ', '_')}", ta, tb, kk),
                          [diag_a, diag_b], np.int32, 256).reshape(16, 16)
      seen.append(f"{tag} {'ok' if np.array_equal(got_d, want_d) else 'wrong'}")
    except Exception as e:
      seen.append(f"{tag} FAIL {type(e).__name__}")

  got_of = {}
  out, bad = [], 0
  for label, (a, b) in cases.items():
    want = a.astype(np.int32) @ b.astype(np.int32)
    try: got = _raw_launch(dev, CUBE_I8, [a, b], np.int32, 256).reshape(16, 16)
    except Exception as e:
      out.append(f"{label} FAIL {type(e).__name__}: {str(e).splitlines()[0][:60]}"); bad += 1; continue
    got_of[label] = (got, want)
    if np.array_equal(got, want):
      out.append(f"{label} ok")
      continue
    bad += 1
    # name what the hardware did, not just that it differed: the identity landing off the diagonal says which
    # index moved, and the trace says whether it is a permutation or a sum
    ident = np.eye(16, dtype=np.int32)
    if label == "diag" and np.array_equal(got, ident): out.append("diag landed on the identity")
    elif label == "diag":
      nz = np.argwhere(got != 0)[:4].tolist()
      out.append(f"diag nonzero at {nz}, trace {int(np.trace(got))}, sum {int(got.sum())}")
    elif label == "upper": out.append(f"upper gave {int(np.count_nonzero(got))} nonzeros (want 0)")
    else:
      swings = {}
      for aname, av in {"A": a, "A swap16": a.reshape(16, 2, 16)[:, ::-1, :].reshape(16, 32),
                        "A halves": a.reshape(16, 2, 16).transpose(0, 2, 1).reshape(16, 32)}.items():
        for bname, bv in {"B": b, "B swap16": b.reshape(2, 16, 16)[::-1].reshape(32, 16),
                          "B halves": b.reshape(2, 16, 16).transpose(1, 0, 2).reshape(32, 16)}.items():
          swings[f"{aname} x {bname}"] = av.astype(np.int32) @ bv.astype(np.int32)
      swings["first 16 of k"] = a[:, :16].astype(np.int32) @ b[:16, :].astype(np.int32)
      fits = [cn for cn, cv in swings.items() if np.array_equal(got, cv)]
      fits += [f"{cn} (out.T)" for cn, cv in swings.items() if np.array_equal(got.T, cv)]
      out.append(f"rand got[0,:3]={got[0, :3]}, want[0,:3]={want[0, :3]}"
                 + (f", fit: {', '.join(fits)}" if fits else ", no reading of a 32B fractal fits"))
  # the diag probe is a permutation in disguise: row i came back with its 1 in column p[i]. Read p off, then
  # ask whether relabelling by p (columns, then rows) turns the random case exact -- that separates "the
  # fixpipe writes the 16 lanes in a different order" from "the mad itself is wrong".
  if "diag" in got_of:
    g = got_of["diag"][0]
    p = [int(np.argmax(np.abs(g[i]))) for i in range(16)]
    perm = sorted(p) == list(range(16))
    fixed = []
    if perm and "rand" in got_of:
      rg, rw = got_of["rand"]
      inv = [0] * 16
      for i, v in enumerate(p): inv[v] = i
      # both directions, and both axes: the sign of a relabelling is exactly the thing to get wrong once
      for name_, cand in (("cols by p", rg[:, p]), ("cols by inv p", rg[:, inv]),
                          ("rows by p", rg[p, :]), ("rows by inv p", rg[inv, :]),
                          ("rows+cols by p", rg[p][:, p])):
        if np.array_equal(cand, rw): fixed.append(name_)
    out.append(f"lanes p={p} ({'a permutation' if perm else 'not a permutation'})"
               + (f"; rand exact once {', '.join(fixed)}" if fixed else ""))
  # a documented dead end keeps its own status: XFAIL while it fails, XPASS (and a failing rung) if it ever
  # passes, because that would mean the reason on record is wrong
  if not bad:
    print(f"CUBE {name}|XPASS|int8 now multiplies correctly -- the xfail reason is stale: "
          + ", ".join(seen) + "; " + "; ".join(out))
    return 1
  print(f"CUBE {name}|XFAIL|the four blind readings; the working shape is A nd + B nd, see i8_nd; diag probe "
        + ", ".join(seen) + "; " + "; ".join(out))
  return 0


def _bf16_out_rung(name: str) -> int:
  """bf16 out of the fixpipe (F322BF16): generated until now, measured here.

  Same operands as the fp16 rung, but the output lands as bf16 in GM, so the check is "decode what the fixpipe
  wrote and compare to the fp32 product rounded to bf16". The kernel is the generated one -- this rung only
  supplies the buffers and the reference.
  """
  import numpy as np
  from tinygrad import Device
  from tinygrad.renderer.cce_cube import cube_mm_src
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0

  def to_bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

  def from_bf16(bits): return (bits.astype(np.uint32) << 16).view(np.float32)

  out, bad = [], 0
  for (m, n, k) in ((16, 16, 16), (16, 32, 32)):
    rng = np.random.default_rng(0)
    a = rng.random((m, k)).astype(np.float16)
    b = rng.random((k, n)).astype(np.float16)
    sym = f"cce_cube_bf16out{m}_{n}_{k}"
    src = cube_mm_src(sym, m, n, k, dtype_in="float16", dtype_out="bfloat16",
                      layout="rowmajor", out_layout="rowmajor")
    try:
      got_bits = _raw_launch(dev, src, [a, b], np.uint16, m * n, scratch=m * n * 2)
    except Exception as e:
      out.append(f"{m}x{n}x{k} FAIL {type(e).__name__}: {str(e).splitlines()[0][:70]}"); bad += 1; continue
    want_bits = to_bf16(a.astype(np.float32) @ b.astype(np.float32)).reshape(m, n)
    same = int(np.count_nonzero(got_bits.reshape(m, n) == want_bits))
    ok = same == m * n
    bad += 0 if ok else 1
    out.append(f"{m}x{n}x{k} {'ok' if ok else f'WRONG {same}/{m * n} equal'}")
  print(f"CUBE {name}|{'OK' if not bad else 'WRONG'}|" + ", ".join(out))
  return 0 if not bad else 1


def _bf16_rung(name: str) -> int:
  """bf16 operands on the cube: same 2 bytes per element as fp16, 8 exponent bits instead of 5.

  numpy has no bfloat16, so both ends are done by hand here: the inputs are rounded from fp32 the way the
  hardware would (round to nearest even on the top 16 bits, which is a bias of 0x7FFF plus the low bit of the
  result) and handed to the device as uint16 *bits*; the reference decodes the same bits back to fp32 by
  shifting left 16. Nothing is cast on the device, so what the kernel multiplies is exactly what numpy used.

  The cube reads its operand type off the LocalTensor, not off a parameter, so nothing in the instruction
  encodes bf16 -- either the part multiplies bf16 or it does not, and this rung is the only way to know.
  """
  import numpy as np
  from tinygrad import Device, Tensor, dtypes
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0
  os.environ["A_CUBE_GRAPH"] = "1"      # the in-graph path is checked too, and its gate reads os.environ
  from extra.ascend.cube_tensor import cube_mm
  from extra.ascend.cube_graph import cube_matmul

  def to_bf16(x: "np.ndarray") -> "np.ndarray":
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

  def from_bf16(bits: "np.ndarray") -> "np.ndarray":
    return (bits.astype(np.uint32) << 16).view(np.float32)

  out, bad = [], 0
  for (m, n, k) in ((16, 16, 16), (32, 32, 64), (64, 48, 32)):
    rng = np.random.default_rng(0)
    a_bits, b_bits = to_bf16(rng.random((m, k))), to_bf16(rng.random((k, n)))
    ta = Tensor(a_bits, device="ASCEND"); tb = Tensor(b_bits, device="ASCEND")
    want = from_bf16(a_bits) @ from_bf16(b_bits)
    # a uint16 buffer is not bf16 as far as the tensor layer knows, so the graph path needs the view; both
    # paths get the same bits either way
    tb_a, tb_b = ta.bitcast(dtypes.bfloat16), tb.bitcast(dtypes.bfloat16)
    for how, fn in (("eager", lambda: cube_mm(ta, tb, dtype_in="bfloat16")),
                    ("graph", lambda: cube_matmul(tb_a, tb_b))):
      try:
        got = fn().numpy()
      except Exception as e:
        out.append(f"{m}x{n}x{k} {how} FAIL {type(e).__name__}: {str(e).splitlines()[0][:60]}"); bad += 1; continue
      mx = float(np.abs(got - want).max())
      ok = mx <= 1e-2 + 1e-3 * float(np.abs(want).max())
      bad += 0 if ok else 1
      out.append(f"{m}x{n}x{k} {how} {'ok' if ok else f'WRONG {mx:g}'}")
  print(f"CUBE {name}|{'OK' if not bad else 'WRONG'}|" + ", ".join(out)
        + ("" if not bad else "; bf16 on this cube is generated but not measured"))
  return 0 if not bad else 1


def _graph_rung(name: str, fuse: bool = False) -> int:
  """The cube matmul as a kernel in the graph (`UOp.custom_kernel`), not an eager launch.

  Two questions, and the second is the one that made this worth building: (1) are the numbers the same as the
  eager path's, at tiles that need tiling; (2) does a matmul followed by arithmetic cost *one* realize with
  two kernels instead of a sync per step -- the hook used to be a sync point by construction.
  """
  import os
  os.environ["A_CUBE_GRAPH"] = "1"      # read when the hook runs, but set before the device anyway
  import numpy as np
  from tinygrad import Device, Tensor, dtypes
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0
  from extra.ascend.cube_graph import cube_matmul
  shapes = ((16, 16, 16), (32, 32, 32), (16, 48, 32), (64, 64, 64)) if not fuse else ((32, 32, 32), (64, 64, 64))
  out, bad = [], 0
  for (m, n, k) in shapes:
    i, j = np.indices((m, k)); kk, ll = np.indices((k, n))
    a = (((i * 3 + j) % 5).astype(np.float16)); b = (((kk + ll * 2) % 7).astype(np.float16))
    ta, tb = Tensor(a, device="ASCEND"), Tensor(b, device="ASCEND")
    want = a.astype(np.float32) @ b.astype(np.float32)
    if not fuse:
      got = cube_matmul(ta, tb).numpy()
    else:
      # one realize: the cube kernel stores the tile, then the same realize reads it for +1 and relu
      t = cube_matmul(ta, tb)
      before = len(dev.launches)
      got = (t + 1.0).relu().numpy()
      nlaunch = len(dev.launches) - before
      want = np.maximum(want + 1.0, 0.0)
      out.append(f"{m}x{n}x{k} fused {nlaunch} launches")
    mx = float(np.abs(got - want).max())
    ok = mx <= 1e-2
    bad += 0 if ok else 1
    out.append(f"{m}x{n}x{k} {'ok' if ok else f'WRONG {mx:g}'}")
  print(f"CUBE {name}|{'OK' if not bad else 'WRONG'}|" + ", ".join(out))
  return 0 if not bad else 1


def _pack_rung(name: str, m: int = 64, k: int = 64, xfail: str | None = None) -> int:
  """Just the rearrangement, no cube: is the fractal packing on the device the same as numpy's?

  cube_mm packs A with reshape+permute+contiguous and unpacks the result the same way. If the device copy does
  something else, the cube looks wrong while every kernel-level rung stays exact -- so test the copy alone.
  """
  import numpy as np
  from tinygrad import Tensor
  from extra.ascend.cube_tensor import _pack_a, _unpack_c
  i, j = np.indices((m, k))
  pat = ((i * 3 + j) % 5).astype(np.float16)
  want = np.stack([pat[16 * a:16 * a + 16, 16 * t:16 * t + 16] for a in range(m // 16)
                   for t in range(k // 16)]).reshape(-1)
  got = _pack_a(Tensor(pat, device="ASCEND"), m // 16, k // 16).numpy()
  back = _unpack_c(Tensor(got, device="ASCEND").reshape(m // 16, k // 16, 16, 16), m // 16, k // 16, m, k).numpy()
  pack_ok, back_ok = bool(np.array_equal(got, want)), bool(np.array_equal(back, pat))
  ok = pack_ok and back_ok
  detail = f"pack {'matches' if pack_ok else 'differs'}, round trip {'matches' if back_ok else 'differs'} ({m}x{k})"
  if xfail is not None:
    print(f"CUBE {name}|{'XPASS' if ok else 'XFAIL'}|{xfail}; "
          f"{detail}, {'so this is fixed and the note is stale' if ok else 'still broken, as documented'}")
    return 0 if not ok else 1
  print(f"CUBE {name}|{'OK' if ok else 'WRONG'}|{detail}")
  return 0 if ok else 1

def cube_rung(name:str) -> int:
  """One rung, in its own process. Prints a single CUBE line the parent parses."""
  import ctypes
  import numpy as np
  from tinygrad import Device
  from tinygrad.device import BufferSpec
  from tinygrad.renderer.cce import CCECompiler
  from tinygrad.runtime import ops_ascend as ops
  from tinygrad.runtime.ops_ascend import RT_DEV_BINARY_MAGIC_ELF
  import re  # the symbol name comes out of the source; the module level `re` is aliased as _re elsewhere
  src, spec = CUBE_RUNGS[name]
  if spec.get("hook"): return _hook_rung(name)
  if spec.get("graph"): return _graph_rung(name, fuse=spec["graph"] == "fuse")
  if spec.get("bf16"): return _bf16_rung(name)
  if spec.get("bf16out"): return _bf16_out_rung(name)
  if (i8v := spec.get("i8v")) is not None: return _i8_v2_rung(name, *i8v, xfail=spec.get("xfail"))
  if (i8d := spec.get("i8d")) is not None: return _i8_dump_rung(name, *i8d)
  if spec.get("i8o"): return _i8_out_rung(name, spec.get("xfail"))
  if spec.get("i8f"): return _i8_fix_rung(name, spec.get("xfail"))
  if (i8g := spec.get("i8g")) is not None: return _i8_gen_rung(name, i8g)
  if spec.get("i8"): return _i8_rung(name)
  if (pk := spec.get("pack")) is not None: return _pack_rung(name, *pk, spec.get("xfail"))
  if (ten := spec.get("tensor")) is not None:
    return _tensor_rung(name, *(ten if isinstance(ten, tuple) else ()), xfail=spec.get("xfail"))
  gen = spec.get("gen") or {}
  if src is None:
    from tinygrad.renderer.cce_cube import cube_mm_src
    try: src = cube_mm_src(f"cube_{name.replace('_', '')}", **gen)
    except NotImplementedError as e:
      # the generator refuses what has not been measured; keep that visible in the table instead of hiding it
      print(f"CUBE {name}|SKIP|{e}")
      return 0
  din = np.dtype(NUMPY_OF[gen.get("dtype_in", "float16")])
  dout = np.dtype(NUMPY_OF[gen.get("dtype_out", "float32")])
  M, N = spec["mn"][:2] if spec.get("mn") else (16, 16)   # a rung that walks M/N says its own shape
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    CCECompiler(dev.arch, ascendc=True).compile(src)
    print(f"CUBE {name}|COMPILED|mock, nothing executed")
    return 0
  expect = None
  # `nk` alone is enough to describe a stacked-K rung; `mat` names the pattern the reference is built from
  if (mn := spec.get("mn")) is not None:
    # one axis past 16 at a time, small integers again, and the same nd row-major packing the k=16 case uses
    m_, n_, k_ = mn
    i, j = np.indices((m_, k_)); kk, ll = np.indices((k_, n_))
    a, b = (i * 3 + j) % 5, (kk + ll * 2) % 7
    expect = (a.astype(np.float32) @ b.astype(np.float32)).astype(dout)
    if spec.get("fracout"):
      # fractal-major reference: [m fragment][n fragment][16][16], same values in a different order
      expect = np.concatenate([expect[16 * i:16 * i + 16, 16 * j:16 * j + 16].reshape(-1)
                               for i in range(m_ // 16) for j in range(n_ // 16)]).reshape(M, N)
    a, b = a.astype(din), b.astype(din)
    if gen.get("dtype_in") == "int8":
      # the generated int8 kernel reads B n-major with a plain load (the transpose load spreads its non-k axis
      # by two, measured), so the reference is unchanged and the buffer handed over is b.T
      b = np.ascontiguousarray(b.T)
    if spec.get("kstack"):
      # the fragment order LoadData walks with srcStride=1: for A one fragment per (m fragment, k slice),
      # m slowest; for B one per (n fragment, k slice), n slowest. Same bytes, fractal order.
      a = np.stack([a[16 * i:16 * i + 16, 16 * t:16 * t + 16] for i in range(m_ // 16)
                    for t in range(k_ // 16)]).reshape(-1)
      b = np.stack([b[16 * t:16 * t + 16, 16 * j:16 * j + 16] for j in range(n_ // 16)
                    for t in range(k_ // 16)]).reshape(-1)
    elif spec.get("bstack"):
      # a row of B is n halfs wide, so the next n fragment of one k row starts 32B later: not a 512B
      # fragment stride, and LoadData's srcStride only counts those. Hand over n-contiguous tiles instead:
      # same bytes, tile j of k rows first. The reference above already used the matrix form.
      b = np.concatenate([b[:, 16 * j:16 * j + 16] for j in range(n_ // 16)], axis=0)
  # `nk` alone is enough to describe a stacked-K rung; `mat` names the pattern the reference is built from.
  # This has to be `elif`: as a second `if` its `else` overwrote a and b with ones for every `mn` rung, so the
  # kernel was handed a 16x16 buffer of ones and the reference was the product of the real patterns -- which
  # read as "every M/N rung fails with 16.0" and cost a whole bisect to see.
  elif (mode := spec.get("mat")) is not None or spec.get("nk"):
    # small integers everywhere, so fp16 is exact and a tiling mistake cannot hide in rounding
    if (nk := spec.get("nk") or (4 if mode == "k64" else 2 if mode in ("k32", "k32b") else 0)):
      i, j = np.indices((16, 16 * nk)); kk, ll = np.indices((16 * nk, 16))
      A, B = (i * 3 + j) % 5, (kk + ll * 2) % 7        # the 16 x 16*nk @ 16*nk x 16 the maths is about
      expect = (A.astype(np.float32) @ B.astype(np.float32)).astype(dout)
      if mode == "k32":   # the kernel fetches the k slices itself, so it gets the wide operand
        a, b = A, B
      else:               # stacked k fragments, one contiguous 16x16 tile each
        a = np.stack([A[:, 16 * t:16 * t + 16] for t in range(nk)])
        b = np.stack([B[16 * t:16 * t + 16] for t in range(nk)])
    elif mode == "eye":   # A @ I = A: cancels any permutation applied to both the load and the store
      a, b = np.arange(256).reshape(16, 16), np.eye(16)
      expect = (a.astype(np.float32) @ b.astype(np.float32)).astype(dout)
    else:
      i, j = np.indices((16, 16))
      a, b = (i * 3 + j) % 5, (i + j * 2) % 7
      expect = (a.astype(np.float32) @ b.astype(np.float32)).astype(dout) if dout.kind == "f" \
               else (a.astype(np.int64) @ b.astype(np.int64)).astype(dout)
    if (times := spec.get("times")) is not None: expect = expect * times
    a, b = a.astype(din), b.astype(din)
  else:
    a = np.ones((16, 16), din); b = np.ones((16, 16), din)
    if (want := spec.get("want")) is not None: expect = np.full((16, 16), want, np.float32)
  bufs = []
  try:
    lib = CCECompiler(dev.arch, ascendc=True).compile(src)
  except Exception as e:
    print(f"CUBE {name}|COMPILE-FAIL|{str(e).splitlines()[0][:120]}")
    return 1
  try:
    bufs = [dev.allocator._alloc(a.nbytes, BufferSpec()), dev.allocator._alloc(b.nbytes, BufferSpec()),
            dev.allocator._alloc(M * N * dout.itemsize, BufferSpec())]
    if spec.get("scratch"): bufs.append(dev.allocator._alloc(M * N * dout.itemsize, BufferSpec()))
    # a writable buffer, not `a.tobytes()`: mv_address() goes through c_char.from_buffer
    dev.allocator._copyin(int(bufs[0].buf), memoryview(np.ascontiguousarray(a)))
    dev.allocator._copyin(int(bufs[1].buf), memoryview(np.ascontiguousarray(b)))
    dev.allocator._copyin(int(bufs[2].buf), memoryview(np.full(M * N, CUBE_SENTINEL, dout)))
    # hand-rolled registration: these are AIC kernels, so the magic is CUBE, not AARF
    hbuf = ctypes.create_string_buffer(lib, len(lib))
    handle, stubbuf = ctypes.c_void_p(), ctypes.create_string_buffer(8)
    sym = re.search(r"void (\w+)\(", src).group(1).encode()
    info = ctypes.create_string_buffer(sym, len(sym) + 1)
    bindata = ops.rtDevBinary_t(magic=RT_DEV_BINARY_MAGIC_ELF, version=0,
                                data=ctypes.cast(hbuf, ctypes.c_void_p), length=len(lib))
    ops.rt("rtDevBinaryRegister", ctypes.byref(bindata), ctypes.byref(handle))
    ops.rt("rtFunctionRegister", handle, ctypes.cast(stubbuf, ctypes.c_void_p), sym,
           ctypes.cast(info, ctypes.c_void_p), ctypes.c_uint32(0))
    args = b"".join(int(x.buf).to_bytes(8, "little") for x in bufs)
    cbuf = ctypes.create_string_buffer(args, len(args))
    ops.rt("rtKernelLaunch", ctypes.c_void_p(ctypes.cast(stubbuf, ctypes.c_void_p).value), ctypes.c_uint32(1),
           ctypes.cast(cbuf, ctypes.c_void_p), ctypes.c_uint32(len(args)), None, ctypes.c_void_p(dev.stream))
    ops.rt("rtStreamSynchronize", ctypes.c_void_p(dev.stream))
    out = np.full(M * N, CUBE_SENTINEL, dout)
    dev.allocator._copyout(memoryview(out), int(bufs[2].buf))
    # the count is informational only: an output that happens to equal the sentinel would be miscounted,
    # and the value comparison against `expect` already covers every element
    touched = int(np.count_nonzero(out != CUBE_SENTINEL))
    if spec.get("info"):
      ri = out.view(np.int32)
      print(f"CUBE {name}|INFO|addr A1={ri[0]} B1={ri[1]} A2={ri[2]} B2={ri[3]} CO1={ri[4]}, "
            f"CO1 size={ri[5]} pos={ri[6]}")
      return 0
    if (first := spec.get("first")) is not None:
      ok = touched >= 1 and abs(float(out[0]) - first) < 1e-3
      print(f"CUBE {name}|{'OK' if ok else 'WRONG'}|got[0]={out[0]:g} want {first:g}, "
            f"{touched}/{M * N} written")
      return 0 if ok else 1
    if spec.get("written"):
      ok = touched == M * N
      print(f"CUBE {name}|{'OK' if ok else 'WRONG'}|{touched}/{M * N} written, first value {out[0]:g}")
      return 0 if ok else 1
    tol = spec.get("tol", 1e-2)
    err = np.abs(out.astype(np.float32).reshape(M, N) - expect.astype(np.float32))
    mx, off = float(err.max()), int(np.count_nonzero(err > tol))
    ok = mx <= tol
    if (xf := spec.get("xfail")) is not None:
      # a documented dead end: it has to keep failing. A pass means the hardware or our params changed, which
      # is news either way, so report it as the failure it is.
      print(f"CUBE {name}|{'XPASS' if ok else 'XFAIL'}|{xf}; "
            f"{'it passed, so the reason on record is wrong' if ok else 'still dead, as documented'}")
      return 0 if not ok else 1
    if spec.get("race"):
      # no flag pairs: the pipes are separate queues, so a pass here only says who won this time
      print(f"CUBE {name}|RACE|{'pass' if ok else 'fail'} this run, max_abs_err={mx:g}; "
            f"without flag pairs that is a coin toss, not a result")
      return 0
    fit = ""
    if not ok and (times := spec.get("times")) is not None:
      # how many accumulations the hardware actually did: 2 is what was asked for, 1 means it overwrote
      base = (expect / times).astype(np.float32).reshape(-1)
      seen = out.astype(np.float32).reshape(-1)
      sel = np.abs(base) > 0.5
      fit = f"; accumulations seen: {float(np.median(seen[sel] / base[sel])):.2f} per element (asked {times})"
    elif not ok and spec.get("mn") is not None:
      fit = f"; output fit: {_mn_fit(expect, out, M, N)}"
      # the guesswork above is cheap, the answer is not: keep both matrices so the mapping can be read off
      np.save(f"/tmp/ascend_mn_{name}_got.npy", out.astype(np.float32).reshape(M, N))
      np.save(f"/tmp/ascend_mn_{name}_want.npy", expect.astype(np.float32).reshape(M, N))
    elif not ok and (m := spec.get("mat")) is not None:
      fit = f"; k fit: {_k_fit(a, b, out)}" if m.startswith("k32") else f"; layout fit: {_layout_fit(a, b, out)}"
    if ok:
      print(f"CUBE {name}|OK|max_abs_err={mx:g}, {touched}/{M * N} written, dtype {din}->{dout}{fit}")
    else:
      flat, want_flat = out.reshape(-1), expect.reshape(-1)
      i = int(np.argmax(err.reshape(-1)))
      print(f"CUBE {name}|WRONG|max_abs_err={mx:g}, {touched}/{M * N} written, {off}/{M * N} off; "
            f"first bad [{i}] got {flat[i]:g} want {want_flat[i]:g}, dtype {din}->{dout}{fit}")
    return 0 if ok else 1
  except Exception as e:
    print(f"CUBE {name}|FAIL|{type(e).__name__}: {str(e).splitlines()[0][:120]}")
    return 1
  finally:
    for x in bufs:
      try: ops.rt("rtFree", ctypes.c_void_p(x.buf))
      except Exception: pass

def cube(names:list[str]|None = None) -> int:
  """Run the cube rungs, one child process each: a bad wait_flag hangs the core, and a hang has to cost one
  rung, not the whole table. The child prints one CUBE line; the parent only formats it.

  The card so far: store and tpipe pass (an AIC body runs, TPipe::Init() is fine on the AIC branch), the L0C
  tensor TPipe hands out sits at CO1 offset 0 with 256 float elements, and the 16x16x16 fp16 matmul comes out
  exactly right -- but only with nz2ndEn off and dstStride counted in 32B blocks. The nz2nd form writes
  nothing at all, which is what every earlier all-zero run was.
  """
  rungs = names or list(CUBE_RUNGS)
  unknown = [n for n in rungs if n not in CUBE_RUNGS]
  if unknown: raise SystemExit(f"cube: unknown rung(s) {', '.join(unknown)}; pick from {', '.join(CUBE_RUNGS)}")
  if len(rungs) == 1 and os.environ.get("A_CUBE_CHILD") == "1": return cube_rung(rungs[0])
  env = dict(os.environ, CCACHE="0", CACHELEVEL="0")
  results, bad = {}, 0
  for n in rungs:
    try:
      r = subprocess.run([sys.executable, os.path.abspath(__file__), "cube", n], env=dict(env, A_CUBE_CHILD="1"),
                         capture_output=True, text=True, timeout=int(os.environ.get("A_TIMEOUT", 90)))
      line = next((l for l in (r.stdout + r.stderr).splitlines() if l.startswith(f"CUBE {n}|")), None)
      log = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"ascend_cube_{n}.log")
      with open(log, "w") as f: f.write(r.stdout + r.stderr)
      if line is None:
        tail = (r.stderr or r.stdout).strip().splitlines()
        results[n] = ("FAIL", f"no output, last line: {tail[-1] if tail else '<empty>'} [{log}]")
      else:
        status, detail = line.split("|", 2)[1:]
        results[n] = (status, detail if status in ("OK", "INFO", "COMPILED", "RACE", "XFAIL", "SKIP")
                      else f"{detail} [{log}]")
    except subprocess.TimeoutExpired:
      results[n] = ("TIMEOUT", f"the launch never returned (a wait_flag with no set_flag does that) "
                               f"[{os.path.join(os.environ.get('TMPDIR', '/tmp'), f'ascend_cube_{n}.log')}]")
    if results[n][0] not in ("OK", "INFO", "COMPILED", "RACE", "XFAIL", "SKIP"): bad += 1
  for n in rungs:
    status, detail = results[n]
    print(f"  {n:9s} {status:6s} {detail}")
  print(f"\n{len(rungs)} cube rungs, {len(rungs)-bad} ok, {bad} failed")
  return 1 if bad else 0

def record_calls(fn) -> list[tuple]:
  """The (program, args, grid) calls tinygrad issues for one `fn()`, in order.

  Replaying them through `AscendProgram.__call__` keeps `pack_params` and `rtKernelLaunch` in the loop --
  the host work a launch really needs -- while dropping the scheduler, the allocator and the graph walk.
  Without that split, tinygrad's dispatch and the launches are the same number, and on an ARM board the
  dispatch is milliseconds: it hid a 32x drop in launches behind an unchanged wall time.
  """
  from tinygrad.runtime import ops_ascend as ops
  calls:list[tuple] = []
  orig = ops.AscendProgram.__call__
  def rec(self, *args, **kw):
    calls.append((self, args, kw.get("global_size", (1, 1, 1))))
    return orig(self, *args, **kw)
  ops.AscendProgram.__call__ = rec  # type: ignore[method-assign]
  try: fn()
  finally: ops.AscendProgram.__call__ = orig  # type: ignore[method-assign]
  return calls

def sweep1(n:int) -> int:
  """One size, in its own process, one line out: `SWEEP n tb blocks host lch copy GB/s`.

  The three times are the point, and `dev` is gone: tinygrad synchronizes inside `realize()`, so timing
  the drain afterwards measured nothing (5us at every size). What is measured instead is one realize's
  own launch list, replayed -- that is the per-launch cost with the scheduler taken out -- plus the
  device-to-host copy of the result, which is what a `.numpy()` actually costs on this board.
  """
  import numpy as np
  from tinygrad import Tensor, Device
  from tinygrad.helpers import Context
  with Context(DEV="ASCEND"):
    dev = Device["ASCEND"]
    if getattr(dev, "mock", False): print("sweep needs a card: A_MOCK is set"); return 1
    x = Tensor((np.linspace(-1, 1, n)).astype(np.float32))
    out = (x * 3.0).realize(); dev.synchronize()            # warm; keep one realized output to copy back
    calls = record_calls(lambda: (x * 3.0).realize())       # what one realize really issues
    dev.synchronize()
    dev.launches.clear()
    t0 = time.perf_counter()
    for _ in range(10): out = (x * 3.0).realize()           # a full realize: dispatch + launches
    host = (time.perf_counter() - t0) / 10 * 1e3
    blocks = dev.launches[-1][1] if dev.launches else 0
    t0 = time.perf_counter(); out.numpy(); copy = (time.perf_counter() - t0) * 1e3
    # the same launches with no tinygrad in front of them. Burst-wise: a stream has a bounded queue depth,
    # so the pile has to drain, and each burst is synced before the next.
    keep, bursts = calls[:128], 8
    lch = 0.0
    if keep:
      t0 = time.perf_counter()
      for _ in range(bursts):
        for prog, args, gs in keep: prog(*args, global_size=gs)
        dev.synchronize()
      lch = (time.perf_counter() - t0) / (bursts * len(keep)) * 1e6
  dev_ms = lch * len(calls) / 1e3                            # what the launches of one realize cost
  gbs = (n * 4 * 2) / (dev_ms * 1e6) if dev_ms else 0.0      # one read + one write per element
  # `lchs` is not decoration: with coalescing a realize is often a *single* launch carrying the whole
  # grid, so `lch` is the price of that one launch and the device time is `lch * lchs`. Reading `lch` as
  # "one of 1024 launches" turned 2.4ms of device time into a 0.03 GB/s mystery.
  print(f"SWEEP {n:>10} {-(-n // 128):>6} {blocks:>7} {host:>9.3f} {lch:>9.2f} {copy:>9.3f} {gbs:>8.2f} {len(calls):>5}")
  return 0

def model16() -> int:
  """A 16x16 two-layer MLP whose two matmuls both run on the cube, against a numpy fp32 reference.

  The tile envelope is the measured one, so the layers are 16x16 and the batch is exactly a tile: this is not a
  benchmark of a real model, it is the first place the cube does work that a tinygrad user asked for.

  The vector path is compared in fp32, not fp16, because it has to be: ccec rejects half-precision arithmetic
  inside an aicore function ("half precision operation is not allowed in aicore function"), so this backend's
  element-wise path cannot compile fp16 at all. On this part fp16 is reachable through the cube and nowhere
  else, which is worth knowing before anyone writes an fp16 model against it.

  Timing is reported in three pieces so the number can be attributed: one cube launch on its own, the whole
  cube step (which adds the element-wise bias/relu/cast, one realize each), and the fp32 vector step. The device
  work of a cube launch is around 60-70us; anything above that is host dispatch, which is what the earlier
  sweep measured at ~2.4ms per realize.
  """
  import time
  import numpy as np
  from tinygrad import Tensor, Device, dtypes
  from extra.ascend.cube_tensor import cube_mm
  dev = Device["ASCEND"]
  rng = np.random.default_rng(0)
  def rnd(scale: float) -> "np.ndarray": return (rng.standard_normal((16, 16)) * scale).astype(np.float16)
  x, w1, b1, w2, b2 = rnd(0.5), rnd(0.3), rnd(0.1), rnd(0.3), rnd(0.1)
  # the reference is the same arithmetic carried out in fp32 from the fp16 inputs, so any error is the cube's
  h_ref = (x.astype(np.float32) @ w1.astype(np.float32) + b1).clip(min=0)
  o_ref = h_ref @ w2.astype(np.float32) + b2
  print("MODEL16 dav-m300: 16x16 -> relu -> 16x16, fp16 in, fp32 accumulate, cube matmuls")
  if getattr(dev, "mock", False):
    print("  mock, nothing executed")
    return 0
  t16 = {n: Tensor(v, device="ASCEND") for n, v in (("x", x), ("w1", w1), ("w2", w2))}
  t16["b1"], t16["b2"] = Tensor(b1.astype(np.float32), device="ASCEND"), Tensor(b2.astype(np.float32), device="ASCEND")
  t32 = {n: t16[n].cast(dtypes.float32) for n in ("x", "w1", "w2")}
  t32["b1"], t32["b2"] = t16["b1"], t16["b2"]
  def step_cube() -> Tensor:
    h = (cube_mm(t16["x"], t16["w1"]) + t16["b1"]).relu().cast(dtypes.float16)
    return cube_mm(h, t16["w2"]) + t16["b2"]
  def step_vec() -> Tensor:
    # fp32 because fp16 element-wise does not compile here; same shapes, same accumulate width
    h = ((t32["x"] @ t32["w1"]) + t32["b1"]).relu()
    return (h @ t32["w2"]) + t32["b2"]
  got = step_cube().numpy()
  err = np.abs(got - o_ref)
  tol = 2e-2 * max(1.0, float(np.abs(o_ref).max()))
  ok = float(err.max()) <= tol
  print(f"  output   {'OK   ' if ok else 'WRONG'} max_abs_err={float(err.max()):.3g} (tol {tol:.3g}), "
        f"want {o_ref[0][0]:+.4f} got {got[0][0]:+.4f}")
  def bench(label: str, fn, n: int = 10) -> None:
    try:
      fn()
      t = time.perf_counter()
      for _ in range(n): fn()
      print(f"  {label:22s} {(time.perf_counter() - t) / n * 1e3:8.3f} ms")
    except Exception as e:
      print(f"  {label:22s} FAIL {type(e).__name__}: {str(e).splitlines()[0][:90]}")
  # realise, not numpy(): a copyout is a measurement cost of this harness, not part of a step, and both paths
  # would pay it. The copyout is reported on its own line so nothing hides.
  bench("cube launch alone", lambda: cube_mm(t16["x"], t16["w1"]).realize(), 20)
  bench("cube step (2 matmuls)", lambda: step_cube().realize(), 5)
  bench("vector step (fp32)", lambda: step_vec().realize(), 5)
  bench("copyout (1 tile D2H)", lambda: cube_mm(t16["x"], t16["w1"]).numpy(), 10)
  return 0 if ok else 1

def model() -> int:
  """A two-layer MLP forward and backward, smallest step first, each checked against numpy.

  The case list proves one elementwise op at a time; it never touched a reduce, and the first network-shaped
  thing that did came back NaN. So this walks a ladder -- reduce, matmul, broadcast, relu, mse, forward --
  and then the whole forward+backward, printing the first step that is wrong. That is the same discipline as
  `bare`: a failure lands on one layer instead of on "the model".

  `backward()` has to run *before* the loss is realized -- realize collapses the graph in this fork, and a
  `.grad` read afterwards is None (true on CPU too, so it is not the card).
  """
  import time
  import numpy as np
  from tinygrad import Tensor, Device
  from tinygrad.helpers import Context
  rng = np.random.default_rng(0)
  def r(*shape:int, k:float=0.2): return (rng.standard_normal(shape).astype(np.float32) * k)
  a1, a2, bv = r(8,16), r(16,32), r(16)
  yv = r(8,32)
  bad = 0
  def chk(name:str, got, want) -> None:
    nonlocal bad
    g, w = np.asarray(got, np.float32), np.asarray(want, np.float32)
    err = float(np.max(np.abs(g - w))) if g.shape == w.shape else float("inf")
    # the tolerance scales with this tensor: a fixed atol let an all-zero gradient pass once (the MLP's w1
    # "OK" with max_abs_err=0.0184 was a zero buffer under a 2e-2 atol)
    atol = max(1e-6, 2e-2 * float(np.abs(w).max()))
    ok = g.shape == w.shape and np.allclose(g, w, rtol=2e-2, atol=atol)
    bad += 0 if ok else 1
    print(f"  {name:11s} {'OK   ' if ok else 'WRONG'} max_abs_err={err:.3g}"
          f"   want {np.ravel(w)[0]:+.4f}, got {np.ravel(g)[0]:+.4f}" + ("" if g.shape == w.shape else f"  shape {g.shape} != {w.shape}"))
  with Context(DEV="ASCEND"):
    dev = Device["ASCEND"]
    mock = getattr(dev, "mock", False)
    print(f"MODEL {dev.arch}: reduce -> matmul -> bias -> relu -> mse -> forward -> backward, fp32")
    ladder = [
      ("sum_all",   lambda: (Tensor(a1) * Tensor(a1)).sum(),                     float((a1 * a1).sum())),
      ("mean_all",  lambda: (Tensor(a1) * Tensor(a1)).mean(),                    float((a1 * a1).mean())),
      ("matmul",    lambda: Tensor(a1) @ Tensor(a2),                             a1 @ a2),
      ("bias",      lambda: Tensor(a1) + Tensor(bv),                             a1 + bv),
      ("relu",      lambda: Tensor(a1).maximum(0.0),                             np.maximum(a1, 0.0)),
      ("mse",       lambda: (lambda d: (d * d).mean())(Tensor(a1) @ Tensor(a2) - Tensor(yv)),
                     float((((a1 @ a2) - yv) ** 2).mean())),
    ]
    for name, fn, want in ladder:
      try:
        got = fn()
        got.realize()
        if mock: print(f"  {name:11s} built  (A_MOCK: compiled only)"); continue
        chk(name, got.numpy(), want)
      except Exception as e:
        bad += 1
        print(f"  {name:11s} FAIL  {type(e).__name__}: {str(e).splitlines()[0][:110]}")
    # the whole thing, forward and backward. Three steps of the same shapes, because the first one pays the
    # lowering (tinygrad's rewrite plus a worker pool that runs ccec) and every step after it is what a
    # training loop actually sees. Reporting only the first one says "1 second per MLP", which is wrong by
    # 50x and sent the last two optimization decisions the wrong way.
    x, w1, b1, w2, b2, y = r(8,16), r(16,32), r(32), r(32,8), r(8), r(8,8)
    h = x @ w1 + b1
    hr = np.maximum(h, 0.0)
    o = hr @ w2 + b2
    d = o - y
    g_o = 2.0 * d / d.size
    g_h = (g_o @ w2.T) * (h > 0)
    ref = {"loss": np.array((d * d).mean(), np.float32), "w1": x.T @ g_h, "b1": g_h.sum(0),
           "w2": hr.T @ g_o, "b2": g_o.sum(0)}
    def step():
      """One forward+backward on fresh tensors of the same shapes, realized."""
      tx, ty = Tensor(x), Tensor(y)
      tw1, tb1, tw2, tb2 = Tensor(w1), Tensor(b1), Tensor(w2), Tensor(b2)
      hh = tx @ tw1 + tb1
      oo = hh.maximum(0.0) @ tw2 + tb2
      dd = oo - ty
      loss = (dd * dd).mean()
      loss.backward()                    # before realize: realize() collapses the graph, then no grads
      grads = [tw1.grad, tb1.grad, tw2.grad, tb2.grad]
      Tensor.realize(loss, *grads)
      return loss, grads
    steps, calls = [], []
    try:
      for i in range(3):
        t0 = time.perf_counter()
        if i == 0: calls = record_calls(step)
        else: step()
        steps.append((time.perf_counter() - t0) * 1e3)
    except Exception as e:
      print(f"  mlp         FAIL  {type(e).__name__}: {str(e).splitlines()[0][:110]}")
      return 1
    if mock:
      print(f"  mlp         built  {len(dev.launches)} kernels, nothing executed (A_MOCK)")
      return 0
    # one more step, keeping its tensors, so the numbers below are that step's
    loss, grads = step()
    print(f"  mlp         cold {steps[0]:.0f} ms (lowering), warm {sorted(steps[1:])[len(steps[1:])//2]:.0f} ms per step")
    for name, t in {"loss": loss, "w1": grads[0], "b1": grads[1], "w2": grads[2], "b2": grads[3]}.items():
      chk(name, t.numpy(), ref[name])
    # and the same step captured: TinyJit records the launches once and replays them, which is how a real loop
    # should call this. Measured on x86 it takes a step from 20ms to 1ms, so the host cost that dominates the
    # warm number is mostly the scheduler walking the graph again, not anything the card does.
    from tinygrad import TinyJit
    def fwd_bwd(tx, ty, tw1, tb1, tw2, tb2):
      hh = tx @ tw1 + tb1
      oo = hh.maximum(0.0) @ tw2 + tb2
      dd = oo - ty
      loss = (dd * dd).mean()
      # `loss.gradient(...)`, not `backward()`: backward accumulates into `t.grad` with an assign *kernel*,
      # and a captured replay re-runs that kernel every step while `t.grad = None` is Python and happens
      # once. Measured on a 310B1: the replayed gradients came back four times too large, and `w1`'s first
      # element was exactly 4x its true value. Functional gradients have no such carry-over.
      return (loss, *loss.gradient(tw1, tb1, tw2, tb2))
    try:
      jf = TinyJit(fwd_bwd)
      jargs = (Tensor(x), Tensor(y), Tensor(w1), Tensor(b1), Tensor(w2), Tensor(b2))
      jt, jout = [], None
      for _ in range(4):
        t0 = time.perf_counter(); jout = jf(*jargs); jt.append((time.perf_counter() - t0) * 1e3)
      print(f"  mlp jit     capture {jt[0]:.0f} ms, replay {sorted(jt[2:])[1]:.0f} ms per step")
      for name, t in {"jit loss": jout[0], "jit w1": jout[1], "jit b1": jout[2],
                      "jit w2": jout[3], "jit b2": jout[4]}.items():
        chk(name, t.numpy(), ref[name.replace("jit ", "")])
    except Exception as e:
      print(f"  mlp jit     FAIL  {type(e).__name__}: {str(e).splitlines()[0][:110]}")
    # where the time goes: replay each recorded launch on its own, twice round, so a slow kernel names itself
    if calls:
      rows = []
      for prog, args, gs in calls:
        t0 = time.perf_counter()
        for _ in range(2): prog(*args, global_size=gs)
        dev.synchronize()
        rows.append(((time.perf_counter() - t0) / 2 * 1e3, prog.name, gs))
      total = sum(t for t, _, _ in rows)
      print(f"  device, {len(rows)} kernels replayed: {total:.1f} ms")
      for t, name, gs in sorted(rows, reverse=True)[:6]:
        print(f"    {t:8.2f} ms  {name:14s} grid {gs}")
    print(f"\n{bad} wrong (fp32, rtol/atol 2e-2)")
    return 1 if bad else 0

def prof(n:int=1<<16, top:int=18) -> int:
  """Who spends a realize: cProfile over a warm loop, sorted by own time.

  `sweep` says a realize costs ~2.4ms while one launch is 66us, so ~97% of it is host side and a guess
  would be worthless. This prints the functions that actually burned it. Runs under A_MOCK too: the
  scheduling path is the same, only the `rt*` calls drop out.
  """
  import cProfile, pstats, io
  import numpy as np
  from tinygrad import Tensor, Device
  from tinygrad.helpers import Context
  with Context(DEV="ASCEND"):
    dev = Device["ASCEND"]
    x = Tensor((np.linspace(-1, 1, n)).astype(np.float32))
    (x * 3.0).realize()                                   # warm: compile, allocate, register once
    dev.synchronize()
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(20): (x * 3.0).realize()
    pr.disable()
    dev.synchronize()
    out = io.StringIO()
    pstats.Stats(pr, stream=out).sort_stats("tottime").print_stats(top)
  lines = [l for l in out.getvalue().splitlines() if l.strip()]
  print(f"PROF on {dev.arch}, N={n}, 20 realizes, mock={getattr(dev, 'mock', False)}")
  for l in lines[3:]: print(l)
  return 0

def whoami() -> int:
  """Which SoC is actually in this machine, and which dav arch this toolkit maps it to.

  Chip marketing names do not follow the compiler's arch names (310B1 is dav-m300 here, while dav-m200 is
  the 310P die), so ask the runtime instead of guessing from npu-smi or from a datasheet.
  """
  import ctypes, glob
  from tinygrad.runtime.support import cce_arch

  soc, how = None, ""
  # 1) the runtime's own answer (needs the driver, so it is the one that matters)
  for lib, name in (("libascendcl.so", "aclrtGetSocName"), ("libruntime.so", "rtGetSocVersion")):
    for base in (os.environ.get("ASCEND_HOME_PATH", ""), "/usr/local/Ascend/ascend-toolkit/latest"):
      hits = glob.glob(f"{base}/**/{lib}", recursive=True) if base else []
      for hit in hits[:1]:
        try:
          lib_h = ctypes.CDLL(hit)
          if name == "aclrtGetSocName":
            lib_h.aclrtGetSocName.restype = ctypes.c_char_p
            got = lib_h.aclrtGetSocName()
          else:
            buf = ctypes.create_string_buffer(64)
            got = buf.value if lib_h.rtGetSocVersion(buf, ctypes.c_uint32(64)) == 0 else None
          if got:
            soc, how = (got.decode() if isinstance(got, bytes) else got), f"{lib}:{name}"
            break
        except Exception: pass
      if soc: break
  if not soc:
    # 2) npu-smi prints it too, just less precisely
    try:
      out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=20).stdout
      for tok in out.split():
        if tok.startswith(("Ascend", "310", "910")): soc, how = tok, "npu-smi"; break
    except Exception: pass
  print(f"soc = {soc or 'unknown'}  ({how or 'no driver and no npu-smi: nothing to ask'})")
  if not soc: return 1

  # the mapping comes from THIS toolkit's platform_config, not from a table I typed
  cands = [soc] + [s for s in cce_arch.soc_table() if soc.startswith(s) or s.startswith(soc)]
  for c in dict.fromkeys(cands):
    try:
      p = cce_arch.arch(c)
    except Exception:
      continue
    print(f"  {c} -> {p.name}  tier={p.tier}  gen={p.generation}  coupling={p.coupling}")
    print(f"       cores={p.cores} vector_cores={p.vector_cores} (one block per vector core)  ub={p.ub_size}B  "
          f"l1={p.l1_size}B  l0c={p.l0c_size}B  scalar_fp={p.scalar_fp}")
    print(f"       emitter={'AscendC' if p.tier == 'ascendc' else 'raw ccec intrinsics' if p.tier == 'classic' else 'none'}")
    print(f"       set A_ARCH={c}  (or A_ARCH={p.name})")
    cur = os.environ.get("A_ARCH")
    if cur and cur != c and cur != p.name:
      print(f"  ! A_ARCH is {cur}, which is a different part -- fix it before reading any number")
    if p.max_blocks == 1:
      print("  ! single vector core: every launch runs its blocks one after another, so the grid matters "
            "more than anything else here")
    return 0
  print(f"  {soc} is not in this toolkit's platform_config: pass `--arch dav-...` explicitly and check "
        f"with `python -c \"from tinygrad.runtime.support import cce_arch as A; print(A.summary())\"`")
  return 1

# what the parent sets per case, on top of the caller's environment
# 512B of UB: with a 128-element block (512B of fp32 per buffer) that is exactly the point where a chunk
# stops fitting, so the split is real. A bigger A_UB_SIZE would leave per_block=128 whole and test nothing.
ENV_PER_CASE = {"tile": {"A_UB_SIZE": "512", "A_PINGPONG": "0"},
                "tile_pp": {"A_UB_SIZE": "512", "A_PINGPONG": "1"},
                "tile_nosync": {"A_UB_SIZE": "512", "A_PINGPONG": "0", "A_SYNC": "0"}}

SUBCMDS = ("case", "sweep1", "sweep", "prof", "model", "model16", "mmbench", "vecmm", "cube", "whoami", "bare")

def subcommand(argv:list[str]) -> tuple[str, list[str]]:
  """Find the subcommand anywhere in argv, plus its own positional arguments.

  `--arch dav-m300 bare` is how it gets typed, and it used to fall through to the case sweep because the
  check was `argv[0] == "bare"` -- ten minutes of card time to run a sweep that was already known to fail.
  """
  for cmd in SUBCMDS:
    if cmd in argv: return cmd, [a for a in argv[argv.index(cmd)+1:] if not a.startswith("-")]
  return "", []

def vecmm() -> int:
  """The plain vector path's own matmul, at sizes nobody was checking, in two variants.

  This started as mmbench's control column and turned into a bug report. On dav-m300 the fp32 `a @ b` that
  tinygrad emits today is wrong at some sizes with no exception at all, and *when* it is wrong points at the
  cause: with the inputs already realized the first call is exact, and with the upload still in the same
  realize as the matmul the first call comes back off by 2e-01..1.0 (k=384/448/512 at 32x32, and 96x96x96 once
  as all zeros). The second call is always exact, because by then the buffer really does hold the data.

  So the shape of it is an ordering bug -- a chunked kernel that reads a buffer the copy has not filled yet --
  and this command records both variants per shape so the next round has a reproducer that fails every time
  instead of one in three. A_REPS turns the repetitions up.
  """
  import numpy as np
  from tinygrad import Device, Tensor
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print("VECMM dav-m300|COMPILED|mock, nothing executed")
    return 0
  reps = int(os.environ.get("A_REPS", 3))
  rows, bad = [], 0
  for (m, n, k) in ((32, 32, 32), (64, 64, 64), (80, 80, 80), (96, 96, 96), (64, 128, 64),
                    (32, 32, 256), (32, 32, 384), (32, 32, 448), (32, 32, 512)):
    errs = {}
    for variant in ("upload in the same realize", "inputs realized first"):
      rng = np.random.default_rng(1)
      a, b = rng.random((m, k), np.float32), rng.random((k, n), np.float32)
      ta, tb = Tensor(a, device="ASCEND"), Tensor(b, device="ASCEND")
      if variant.startswith("inputs"): ta, tb = ta.realize(), tb.realize()
      want, err, nz, before = a @ b, [], 0, len(dev.launches)
      try:
        for _ in range(reps):
          ref = (ta @ tb).numpy()
          err.append(float(np.abs(ref - want).max() / np.abs(want).max()))
          nz = max(nz, int((ref != 0).sum()))
      except Exception as e:
        errs[variant] = f"FAIL {type(e).__name__}: {str(e).splitlines()[0][:50]}"; bad += 1; continue
      kern = dev.launches[before:before + 1]
      errs[variant] = (f"{'ok  ' if max(err) <= 1e-4 else 'WRONG'} {' '.join(f'{e:.1e}' for e in err)}"
                       f"{'' if len(set(f'{e:.1e}' for e in err)) == 1 else ' (not reproducible)'}, "
                       f"{nz}/{m*n} written, {kern[0][0] if kern else '?'} blocks={kern[0][1] if kern else '?'}")
      if max(err) > 1e-4: bad += 1
    rows.append(f"{m}x{n}x{k}\n    same-realize: {errs['upload in the same realize']}"
                f"\n    realized:     {errs['inputs realized first']}")
  print("VECMM dav-m300: the fp32 `a @ b` tinygrad emits for this part")
  for r in rows: print("  " + r)
  print(f"VECMM dav-m300|{'OK' if not bad else 'WRONG'}|{bad} of {2*len(rows)} variants wrong")
  return 0 if not bad else 1


def mmbench() -> int:
  """What the cube is worth at the sizes where the work is bigger than the dispatch.

  16^3 was never a fair test (4096 multiply-adds against ~2.8ms of realize), so this walks up to the
  corner of the tile envelope: L0A/L0B hold 64KB each and L0C 128KB, which puts 128x128x128 at 32KB/32KB and
  64KB of accumulator -- the largest square that fits.

  Three implementations of the same matmul, timed the same way (build the graph, realize, synchronize):

    vector     fp32 `a @ b`, what the device does today. fp16 is not an option on this path: ccec rejects the
               `half` scalar math the vector emitter writes, which is a separate (documented) limitation
    cube eager `cube_mm`, one launch and one sync per matmul
    cube graph `cube_matmul`, a kernel in the schedule -- and with a `+1, relu` after it, one realize

  The fp16/fp32 difference is real and is not corrected for: the vector baseline moves twice the bytes. The
  numbers are what a model would actually see on this part, not a FLOPs comparison.
  """
  import time as _t
  import numpy as np
  from tinygrad import Device, Tensor, dtypes
  dev = Device["ASCEND"]
  if getattr(dev, "mock", False):
    print("MMBENCH dav-m300|COMPILED|mock, nothing executed")
    return 0
  # cube_matmul's own gate is off by default and reads os.environ directly (not the cached getenv), so it is
  # enough to set it here: this function calls the two paths itself rather than going through the hook
  os.environ["A_CUBE_GRAPH"] = "1"
  from extra.ascend.cube_tensor import cube_mm
  from extra.ascend.cube_graph import cube_matmul

  def timeit(fn, n: int = 20, warm: int = 3):
    for _ in range(warm): fn()
    dev.synchronize()
    before = len(dev.launches)
    t0 = _t.perf_counter()
    for _ in range(n): fn()
    dev.synchronize()
    ms = (_t.perf_counter() - t0) / n * 1e3
    return ms, (len(dev.launches) - before) / n

  print(f"MMBENCH dav-m300: fp32 vector vs fp16 cube, ms per matmul (20 steps after 3 warm)")
  print(f"{'tile':>14s} {'GFLOP':>7s} {'vector':>9s} {'cube eager':>11s} {'cube graph':>11s} {'+relu':>8s} {'jit':>7s} {'launches':>9s}")
  for (m, n, k) in ((64, 64, 64), (96, 96, 96), (128, 128, 128)):
    rng = np.random.default_rng(0)
    a16 = rng.random((m, k), np.float32).astype(np.float16)
    b16 = rng.random((k, n), np.float32).astype(np.float16)
    ta16, tb16 = Tensor(a16, device="ASCEND"), Tensor(b16, device="ASCEND")
    # the fp32 baseline is fed the *same values* the cube sees, widened back to fp32. Handing it the original
    # fp32 matrices instead would make the error below mostly the rounding of the inputs (measured 2.4e-2 at
    # 128^3), which says nothing about the two accumulation paths
    a32, b32 = a16.astype(np.float32), b16.astype(np.float32)
    ta32, tb32 = Tensor(a32, device="ASCEND"), Tensor(b32, device="ASCEND")
    gflop = 2 * m * n * k / 1e9
    tv, _ = timeit(lambda: (ta32 @ tb32).realize())
    te, _ = timeit(lambda: cube_mm(ta16, tb16).realize())
    tg, nl = timeit(lambda: cube_matmul(ta16, tb16).realize())
    tf, nlf = timeit(lambda: (cube_matmul(ta16, tb16) + 1.0).relu().realize())
    # and the same step captured: the ~3.5ms that the graph column spends is host work the scheduler redoes
    # every call, and TinyJit is the thing that stops redoing it
    from tinygrad import TinyJit
    jf = TinyJit(lambda x, y: (cube_matmul(x, y) + 1.0).relu())
    jts = []
    for _ in range(4):
      t0 = _t.perf_counter(); jout = jf(ta16, tb16); dev.synchronize(); jts.append((_t.perf_counter() - t0) * 1e3)
    tjit = sorted(jts[1:])[0]
    print(f"{m}x{n}x{k:>4d} {1e3 * gflop / tg:>7.1f} {tv:>9.2f} {te:>11.2f} {tg:>11.2f} {tf:>8.2f} {tjit:>7.2f} "
          f"{nl:>4.1f}/{nlf:.1f}")
    # the numbers have to agree before the timings mean anything: fp16 in, fp32 accumulate, both sides
    want = a16.astype(np.float32) @ b16.astype(np.float32)
    got, ref = cube_matmul(ta16, tb16).numpy(), (ta32 @ tb32).numpy()
    err = float(np.abs(got - want).max() / (np.abs(want).max() + 1e-9))
    errv = float(np.abs(ref - want).max() / (np.abs(want).max() + 1e-9))
    errj = float(np.abs(jout.numpy() - np.maximum(want + 1.0, 0.0)).max() / (np.abs(want).max() + 1e-9))
    print(f"{'':>14s} rel err: cube {err:.2e}, vector(same inputs) {errv:.2e}, jit {errj:.2e}")
  print("MMBENCH dav-m300|OK|launches column is per step: cube graph / cube graph + relu")
  return 0


def main() -> int:
  argv = sys.argv[1:]
  # --arch and --mock take effect for the whole process, subcommands included: `bare` used to compile for
  # the default dav-m100 while the card is a dav-m300, and the ELF then failed to register
  arch = next((a.split("=", 1)[1] for a in argv if a.startswith("--arch=")), None)
  only = next((a.split("=", 1)[1].split(",") for a in argv if a.startswith("--only=")), None)
  if "--arch" in argv: arch = argv[argv.index("--arch") + 1]
  if "--only" in argv: only = argv[argv.index("--only") + 1].split(",")
  mock = "--mock" in argv or os.environ.get("A_MOCK") == "1"
  if arch: os.environ["A_ARCH"] = arch
  if mock: os.environ["A_MOCK"] = "1"

  cmd, rest = subcommand(argv)
  if cmd == "case": return child(rest[0])
  if cmd == "sweep1": return sweep1(int(rest[0]))
  if cmd == "sweep": return sweep()
  if cmd == "prof": return prof(int(rest[0]) if rest else (1 << 16))
  if cmd == "model": return model()
  if cmd == "model16": return model16()
  if cmd == "mmbench": return mmbench()
  if cmd == "vecmm": return vecmm()
  if cmd == "cube": return cube(rest or None)
  if cmd == "whoami": return whoami()
  if cmd == "bare": return bare(rest or None)

  names = [n for n in CASES if only is None or n in only]
  env = dict(os.environ, CCACHE="0", CACHELEVEL="0")

  print(f"arch={arch or env.get('A_ARCH', 'dav-m100 (default)')} mock={mock} cases={len(names)}")
  results = {}
  for n in names:
    e = dict(env, **ENV_PER_CASE.get(n, {}))
    try:
      r = subprocess.run([sys.executable, os.path.abspath(__file__), "case", n], env=e, capture_output=True,
                         text=True, timeout=int(os.environ.get("A_TIMEOUT", 90)))
      line = next((l for l in (r.stdout + r.stderr).splitlines() if l.startswith("CASE ")), None)
      # the table gets one line per case, but a failure needs the whole traceback: keep it on disk
      log = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"ascend_{n}.log")
      with open(log, "w") as f: f.write(r.stdout + r.stderr)
      if line is None:
        tail = (r.stderr or r.stdout).strip().splitlines()
        line = f"CASE {n} FAIL no output, last line: {tail[-1] if tail else '<empty>'} [{log}]"
      elif " OK " not in line and " SKIP " not in line: line = f"{line} [{log}]"
      results[n] = line
    except subprocess.TimeoutExpired:
      results[n] = f"CASE {n} FAIL timeout: the launch never returned (a wait_flag with no set_flag does that)"
    print(" ", results[n], flush=True)

  bad = [n for n, l in results.items() if " OK " not in l and " SKIP " not in l]
  skipped = [n for n, l in results.items() if " SKIP " in l]
  print(f"\n{len(results)} cases, {len(results)-len(bad)-len(skipped)} ok, {len(skipped)} skipped, {len(bad)} failed")
  for n in bad: print(f"  FAIL {n}: {CASES[n]}")
  if mock: print("\n(--mock: compilation only. Drop A_MOCK to actually run on a card.)")
  return 1 if bad else 0

if __name__ == "__main__":
  sys.exit(main())
