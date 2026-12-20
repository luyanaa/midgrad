#!/usr/bin/env python3
"""Classify every dav arch ccec knows, for the CCE backend.

Two questions, both answered by compiling and reading the diagnostic:

  tier  does `--cce-aicore-arch=X` accept a plain MTE2 + vector kernel? ccec says either
        "does not support the given target feature" (the op is gated off on that core) or it builds.
  ops   for the archs that pass `tier`, which vector intrinsic exists for which dtype.

Writes a JSON map keyed by arch name so the backend (and CI) can read it without re-probing.

  python extra/ascend/probe_archs.py                 # probe and print a table
  python extra/ascend/probe_archs.py --json arch.json
"""
from __future__ import annotations
import argparse, collections, concurrent.futures, json, os, pathlib, shutil, subprocess, sys, tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
os.environ.setdefault("CCACHE", "0")

# candidate arch names: what `strings ccec` advertises, plus the -cube/-vec suffixes the platform ini uses
ARCHS = ("dav-c100 dav-l100 dav-l200 dav-m100 dav-m200 dav-m200-vec dav-m201 dav-s200 dav-t100 dav-t200 "
         "dav-c220-vec dav-c220-cube dav-m300 dav-m310 dav-c310 dav-c310-vec dav-t300 dav-n350 dav-l210 dav-l300").split()

DTYPES = {"half": "half", "float": "float", "int": "int", "short": "short"}

# one signature per op, valid on dav-c220-vec (checked by `tier` before `ops` runs)
OPS: dict[str, str] = {
  "dma_in":     "copy_gm_to_ubuf(ua, a, 0, n, 8, 0, 0);",
  "dma_out":    "copy_ubuf_to_gm(c, ua, 0, n, 8, 0, 0);",
  "vadd":       "vadd(uc, ua, ub, n, 1, 1, 1, 8, 8, 8);",
  "vsub":       "vsub(uc, ua, ub, n, 1, 1, 1, 8, 8, 8);",
  "vmul":       "vmul(uc, ua, ub, n, 1, 1, 1, 8, 8, 8);",
  "vmax":       "vmax(uc, ua, ub, n, 1, 1, 1, 8, 8, 8);",
  "vmin":       "vmin(uc, ua, ub, n, 1, 1, 1, 8, 8, 8);",
  "vadds":      "vadds(uc, ua, s, n, 1, 1, 8, 8);",
  "vmuls":      "vmuls(uc, ua, s, n, 1, 1, 8, 8);",
  "vabs":       "vabs(uc, ua, n, 1, 1, 8, 8);",
  "vexp":       "vexp(uc, ua, n, 1, 1, 8, 8);",
  "vln":        "vln(uc, ua, n, 1, 1, 8, 8);",
  "vrec":       "vrec(uc, ua, n, 1, 1, 8, 8);",
  "vsqrt":      "vsqrt(uc, ua, n, 1, 1, 8, 8);",
  "vrelu":      "vrelu(uc, ua, n, 1, 1, 8, 8);",
  "vector_dup": "vector_dup(uc, s, n, 1, 8);",
  # the rest of the elementwise family, added when the op audit showed the vector tier was off on m300:
  # without these rows the ISA table says "no" and every kernel falls back to the per-lane body
  "vdiv":       "vdiv(uc, ua, ub, n, 1, 1, 1, 8, 8, 8);",
  "vdivs":      "vdivs(uc, ua, s, n, 1, 1, 8, 8);",
  "vsubs":      "vsubs(uc, ua, s, n, 1, 1, 8, 8);",
  "vmaxs":      "vmaxs(uc, ua, s, n, 1, 1, 8, 8);",
  "vmins":      "vmins(uc, ua, s, n, 1, 1, 8, 8);",
  "vrsqrt":     "vrsqrt(uc, ua, n, 1, 1, 8, 8);",
  "vsel":       "vsel(uc, ua, ub, ms, n, 1, 1, 1, 8, 8, 8);",
  "vtrunc":     "vtrunc(uc, ua, n, 1, 1, 8, 8);",
  "vfloor":     "vfloor(uc, ua, n, 1, 1, 8, 8);",
}

# a canonical AscendC kernel: if this compiles, the AscendC emitter has a backend on that core
ASCENDC_SRC = '''#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ [aicore] void k(GM_ADDR p0, GM_ADDR p1, uint32_t n) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> b0, b1;
  pipe.InitBuffer(b0, 4096);
  pipe.InitBuffer(b1, 4096);
  LocalTensor<float> d0 = b0.Get<float>();
  LocalTensor<float> d1 = b1.Get<float>();
  GlobalTensor<float> g0, g1;
  g0.SetGlobalBuffer((__gm__ float*)p0);
  g1.SetGlobalBuffer((__gm__ float*)p1);
  DataCopy(d1, g1, n);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  for (int i = 0; i < 64; i++) d0(i) = d1(i) + 1.0f;
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  DataCopy(g0, d0, n);
}
'''

SRC = '''extern "C" __global__ [aicore] void k(__gm__ {t}* a, __gm__ {t}* b, __gm__ {t}* c, int n) {{
  __ubuf__ {t}* ua = (__ubuf__ {t}*)0;
  __ubuf__ {t}* ub = (__ubuf__ {t}*)1024;
  __ubuf__ {t}* uc = (__ubuf__ {t}*)2048;
  {t} s = ({t})2;
  uint64_t ms[2] = {{0xffffffffffffffffULL, 0xffffffffffffffffULL}};
  set_vector_mask((uint64_t)-1, (uint64_t)-1);
  {body}
}}
'''

def ccec() -> str:
  from tinygrad.renderer.cce import find_ccec
  return find_ccec()

# ccec's diagnostics are the whole point: they separate "this core can not do it" from "you got the signature wrong"
def classify(stderr: str, ok: bool) -> str:
  if ok: return "yes"
  if "Unsupported CCE architecture" in stderr: return "unknown-arch"
  if "does not support the given target feature" in stderr: return "not-on-core"
  if "no matching function" in stderr: return "not-on-core"
  if "parameters too few" in stderr or "parameters too many" in stderr or "maybe need a type" in stderr: return "bad-signature"
  return "error"

def compile_probe(arch: str, dtype: str, body: str, cc: str) -> str:
  with tempfile.TemporaryDirectory() as d:
    src = pathlib.Path(d) / "p.cce"
    src.write_text(SRC.format(t=dtype, body=body))
    r = subprocess.run([cc, f"--cce-aicore-arch={arch}", "-x", "cce", "-std=c++17", "-O0", "-c", str(src), "-o", str(pathlib.Path(d)/"p.o")],
                       capture_output=True, text=True)
    return classify(r.stderr, r.returncode == 0)

def ascendc_probe(arch: str, cc: str) -> str:
  from tinygrad.renderer.cce import ascendc_includes
  with tempfile.TemporaryDirectory() as d:
    src = pathlib.Path(d) / "a.cce"
    src.write_text(ASCENDC_SRC)
    r = subprocess.run([cc, f"--cce-aicore-arch={arch}", "-x", "cce", "-std=c++17", "-O1", *ascendc_includes(),
                        "-c", str(src), "-o", str(pathlib.Path(d)/"a.o")], capture_output=True, text=True)
    return classify(r.stderr, r.returncode == 0)

def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--json", type=pathlib.Path, help="write the matrix here")
  ap.add_argument("--archs", nargs="*", default=ARCHS)
  ap.add_argument("--jobs", type=int, default=12)
  ap.add_argument("--no-ops", action="store_true", help="tier + ascendc only, skip the op x dtype matrix")
  args = ap.parse_args()
  cc = ccec()

  def run(jobs, fn):
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex: return list(ex.map(fn, jobs))

  # 1. tier: can this core run the classic MTE2 + vector kernel at all?
  tier_jobs = [(a, "half", OPS["dma_in"]) for a in args.archs]
  tiers = {a: r for (a, _, _), r in zip(tier_jobs, run(tier_jobs, lambda j: compile_probe(j[0], j[1], j[2], cc)))}
  classic = [] if args.no_ops else [a for a, r in tiers.items() if r == "yes"]

  # 1b. ascendc: does the C++ API have a backend on this core?
  ascendc = {a: r for a, r in zip(args.archs, run(args.archs, lambda a: ascendc_probe(a, cc)))}

  # 2. ops: the intrinsic x dtype matrix, only where it can succeed
  op_jobs = [(a, op, dt, OPS[op]) for a in classic for op in OPS for dt in ("half", "float", "int")]
  outs = run(op_jobs, lambda j: compile_probe(j[0], j[2], j[3], cc))
  matrix: dict[str, dict[str, dict[str, str]]] = collections.defaultdict(dict)
  for (a, op, dt, _), r in zip(op_jobs, outs): matrix[a].setdefault(op, {})[dt] = r

  print(f"tier (half, MTE2 + vadd): {len(classic)}/{len(tiers)} archs accept the classic CCE kernel\n")
  for a in args.archs: print(f"  {a:14s} raw={tiers[a]:12s} ascendc={ascendc[a]}")
  print("\nops (half/float/int)  Y=yes  .=not on this core  s=bad signature\n")
  print("arch            " + "".join(f"{o[:11]:>13s}" for o in OPS))
  for a in classic:
    cells = []
    for op in OPS:
      row = matrix[a].get(op, {})
      cells.append("".join({"yes": "Y", "not-on-core": ".", "bad-signature": "s"}.get(row.get(dt, "?"), "?") for dt in ("half", "float", "int")))
    print(f"{a:16s}" + "".join(f"{c:>13s}" for c in cells))

  if args.json:
    args.json.write_text(json.dumps({"tier": tiers, "ascendc": ascendc, "ops": matrix}, indent=2, sort_keys=True))
    print(f"\nwrote {args.json}")
  return 0

if __name__ == "__main__":
  sys.exit(main())
