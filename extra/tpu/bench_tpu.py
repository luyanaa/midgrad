#!/usr/bin/env python3
"""Benchmark tinygrad on a TPU through the StableHLO/PJRT backend.

Run on a TPU VM:   DEV=TPU python extra/tpu/bench_tpu.py
Run off-TPU:      TPU_PLATFORM=cpu DEV=TPU python extra/tpu/bench_tpu.py
"""
import os, sys, time, argparse
# run from a checkout without installing it
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("TPU_PLATFORM", "tpu")
os.environ.setdefault("DEV", "TPU")
os.environ.setdefault("PARALLEL", "0")
import numpy as np
from tinygrad import Tensor
from tinygrad.device import Device
from tinygrad.engine.realize import run_linear

def best(fn, n):
  ts = []
  for _ in range(n):
    st = time.perf_counter(); fn(); Device["TPU"].synchronize(); ts.append(time.perf_counter()-st)
  return min(ts)

def jax_ref(An, Bn):
  try:
    import jax, jax.numpy as jnp
  except ImportError:
    return None, None
  f = jax.jit(lambda a, b: a @ b)
  a, b = jnp.asarray(An), jnp.asarray(Bn)
  r = f(a, b); r.block_until_ready()
  t = best(lambda: f(a, b).block_until_ready(), 5)
  return t, np.asarray(r)

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
  ap.add_argument("--iters", type=int, default=5)
  args = ap.parse_args()
  print(f"device={Device['TPU'].device} arch={Device['TPU'].arch} props={Device['TPU'].props}")
  print(f"{'N':>6} {'replay ms':>10} {'TFLOPS':>8} {'realize ms':>11} {'JAX TFLOPS':>11} {'maxerr':>9}")
  for N in args.sizes:
    An = np.random.rand(N, N).astype(np.float32)
    Bn = np.random.rand(N, N).astype(np.float32)
    A, B = Tensor(An), Tensor(Bn)
    A.realize(); B.realize(); Device["TPU"].synchronize()
    out = (A @ B).realize()
    err = float(np.max(np.abs(out.numpy() - An @ Bn)))
    realize = best(lambda: (A @ B).realize(), args.iters)
    fn, ext = Tensor.export(A @ B)
    lin = Tensor.compile(fn)
    linked = Tensor.link(lin, ext)
    run_linear(linked, {}, ext, update_stats=False); Device["TPU"].synchronize()
    replay = best(lambda: run_linear(linked, {}, ext, update_stats=False), args.iters)
    jt, _ = jax_ref(An, Bn)
    jax_tf = f"{2*N**3/jt/1e12:11.2f}" if jt else f"{'-':>11}"
    print(f"{N:6d} {replay*1e3:10.3f} {2*N**3/replay/1e12:8.2f} {realize*1e3:11.3f} {jax_tf} {err:9.4f}")

if __name__ == "__main__": main()
