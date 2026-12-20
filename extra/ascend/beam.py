#!/usr/bin/env python3
"""Does BEAM pay on this backend? One line per size, kernel time vs end to end.

  BEAM=0 python extra/ascend/beam.py 1024,65536        # the heuristic tile
  BEAM=2 python extra/ascend/beam.py 1024,65536        # whatever BEAM picks

Three numbers, because they answer three different questions:

* `kernel` -- the drain time each launch reports back to tinygrad (see AscendProgram.__call__), summed over
  one realize's launch list. This is the number BEAM itself optimizes, so it is the only one that can show
  BEAM's choice. A plain `realize()` launches with `wait=False` and reports nothing, so the calls are
  recorded (`oncard.record_calls`) and replayed with `wait=True` -- the same yardstick BEAM uses.
* `e2e` -- a warm `realize()` of the same op, wall clock. On this board tinygrad's dispatch is ~2.4ms and the
  D2H copy is ~1.7ms, so at small sizes the kernel is invisible here. That is the point of printing both.
* `GB/s` -- one read plus one write per element, from the kernel time. This part peaks around 14.

The search cost is not printed because it is not in this process: run once with `BEAM=2 BEAM_DEBUG=1` and read
the `BEAM_SEARCH: final tm=` line. The choice is cached on disk per AST, so the second run is free.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tinygrad import Device, Tensor
from oncard import record_calls

def bench(n:int, iters:int=10) -> None:
  a = (np.random.default_rng(0).random(n, dtype=np.float32) - 0.5)
  dev = Device["ASCEND"]
  x = Tensor(a).realize()
  out = (x * 3.0).realize(); dev.synchronize()             # warm: lower, compile, register
  calls = record_calls(lambda: (x * 3.0).realize())
  kt = sum(c[0](*c[1], global_size=c[2], wait=True) or 0.0 for c in calls) * 1e6   # us, device side only
  t = time.perf_counter()
  for _ in range(iters): out = (x * 3.0).realize()
  dev.synchronize()
  e2e = (time.perf_counter() - t) / iters * 1e3
  blocks = dev.launches[-1][1] if dev.launches else 0
  gbs = (n * 4 * 2) / (kt * 1e3) if kt else 0.0            # kt is us: bytes / (us * 1e3 ns) -> GB/s
  ok = bool(np.allclose(out.numpy(), a * 3, atol=0))
  print(f"n={n:>8} kernel={kt:8.1f}us e2e={e2e:6.3f}ms blocks={blocks:5d} {gbs:6.2f}GB/s ok={ok}", flush=True)

def main() -> int:
  sizes = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1024, 65536]
  for n in sizes: bench(n)
  return 0

if __name__ == "__main__":
  raise SystemExit(main())
