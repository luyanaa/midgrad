#!/usr/bin/env python3
"""Does an upstream `examples/` model actually run on this backend?

The rung table asks "is this instruction right"; this asks the blunter question the examples pose: take a model
written against tinygrad, build it from the example's own code, run one forward + backward + the loss the example
trains on, and see if the backend can emit it at all. No model file is touched.

  python extra/ascend/compat.py                        # every case, on the default device
  python extra/ascend/compat.py --only transformer     # one case
  python extra/ascend/compat.py --batch 8              # one batch size (default: what the example uses)
  python extra/ascend/compat.py --batches 64,32,16,8   # find the size where it stops fitting
  python extra/ascend/compat.py --save /tmp/ref.npz    # keep loss/output/gradient
  python extra/ascend/compat.py --ref /tmp/ref.npz     # ... and compare against them

`--ref` is how "compatible with the tinygrad it came from" gets a number instead of an opinion: save on one
device, compare on the other. The parameters are seeded from numpy, so both devices build the *same* weights
without depending on the backend's RNG; what is compared is the loss, the output and one gradient.

A failure prints what the backend said, because "the example does not run" is only useful with the sentence
after it -- a kernel that overflows UB and a missing op are different problems with different fixes.
"""
from __future__ import annotations
import argparse, importlib
import numpy as np
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters

# what each example feeds its model, and the batch it uses by default
BATCH = {"transformer": 64, "mnist_cnn": 128, "cifar_convnet": 512}

def _transformer(bs: int):
  """examples/transformer.py: the adder task, a 2-layer Transformer over six digit tokens."""
  from extra.models.transformer import Transformer
  model = Transformer(10, 6, 2, 128, 4, 32)
  x = Tensor((((np.arange(bs * 6) * 7) % 10).reshape(bs, 6)).astype(np.float32))
  y = Tensor((((np.arange(bs * 6) * 3) % 10).reshape(bs, 6)).astype(np.int32))
  return model, model.forward, x, y

def _mnist_cnn(bs: int):
  """examples/beautiful_mnist.py: the conv net it trains, on a digit-shaped batch."""
  Model = importlib.import_module("examples.beautiful_mnist").Model
  model = Model()
  x = Tensor(np.random.default_rng(0).random((bs, 1, 28, 28), dtype=np.float32))
  y = Tensor(((np.arange(bs) * 3) % 10).astype(np.int32))
  return model, model.__call__, x, y

def _cifar_convnet(bs: int):
  """examples/beautiful_cifar.py: SpeedyConvNet, which adds batch norm, quick_gelu and pooling to the mix."""
  mod = importlib.import_module("examples.beautiful_cifar")
  model = mod.SpeedyConvNet()
  x = Tensor(np.random.default_rng(0).random((bs, 3, 32, 32), dtype=np.float32))
  y = Tensor(((np.arange(bs) * 3) % 10).astype(np.int32))
  return model, model.__call__, x, y

CASES = {"transformer": _transformer, "mnist_cnn": _mnist_cnn, "cifar_convnet": _cifar_convnet}

# The limits the examples ran into, each one a minimal repro. These are *backend* findings, not model problems:
# every example above fails on one of them, and none of them is about the model's own code.
PROBES = {
  "unary 4096":      lambda: Tensor.rand(4096).relu(),
  "unary 16384":     lambda: Tensor.rand(16384).relu(),
  "unary 24576":     lambda: Tensor.rand(24576).relu(),
  "unary 49152":     lambda: Tensor.rand(49152).relu(),
  "binary 49152":    lambda: Tensor.rand(49152) + Tensor.rand(49152),
  "exp 4096":        lambda: Tensor.rand(4096).exp(),
  "exp 49152":       lambda: Tensor.rand(49152).exp(),
  "reduce 49152":    lambda: Tensor.rand(49152).sum(),
  "matmul 384x128x32": lambda: Tensor.rand(384, 128) @ Tensor.rand(128, 32),
  "permute (4,3,3)": lambda: Tensor.rand(4, 3, 3).permute(0, 2, 1).contiguous(),
}

def probe_limits() -> int:
  """Where the vector tier stops, one shape at a time."""
  bad = 0
  for tag, fn in PROBES.items():
    try:
      got = fn().numpy()
      print(f"{tag:20s}|OK|shape={got.shape}")
    except Exception as e:
      bad += 1
      print(f"{tag:20s}|FAIL|{_kind(e)}")
  print(f"\n{len(PROBES)} probes, {len(PROBES)-bad} ok, {bad} failed")
  return 0

def seed_params(model, seed: int = 0) -> None:
  """Same weights on any backend: the model's own init calls the *device* RNG, which differs per backend."""
  rng = np.random.default_rng(seed)
  for p in get_parameters(model):
    v = ((rng.random(p.shape, dtype=np.float32) - 0.5) * 0.2).astype(np.float32)
    # a 0-d parameter has to go in as a python float: numpy hands back a bare np.float32, which is not a Tensor
    p.replace(Tensor(float(v) if p.shape == () else v.reshape(p.shape), device=p.device, dtype=p.dtype))

def _kind(e: Exception) -> str:
  """Which layer said no: the emitter, the compiler, or the runtime."""
  msg = str(e)
  if "bytes of UB" in msg: return "UB-overflow"
  if "ccec failed" in msg or type(e).__name__ == "CompileError":
    first = next((l for l in msg.splitlines() if "error:" in l), "")
    return f"compile ({first.strip()[:110] or 'no message'})"
  if isinstance(e, NotImplementedError): return "unsupported"
  return type(e).__name__

def run_case(name: str, bs: int) -> "tuple[str, dict]":
  model, forward, x, y = CASES[name](bs)
  seed_params(model)
  out = forward(x)
  logits = out.reshape(-1, out.shape[-1])
  loss = logits.sparse_categorical_crossentropy(y.reshape(-1))
  loss.backward()
  repo = {"loss": np.float64(loss.numpy()), "out": out.numpy().astype(np.float32)}
  for attr in ("final", "linear", "conv_group_3", "l_out"):
    t = getattr(model, attr, None)
    if isinstance(t, Tensor) and t.grad is not None:
      repo["grad"] = t.grad.numpy().astype(np.float32)
      break
  else:
    for p in get_parameters(model):
      if p.grad is not None: repo["grad"] = p.grad.numpy().astype(np.float32); break
  return f"loss={float(repo['loss']):.6f} out{tuple(repo['out'].shape)}", repo

def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--only", default=None, help="comma separated case names")
  ap.add_argument("--batch", type=int, default=None)
  ap.add_argument("--batches", default=None, help="comma separated batch sizes")
  ap.add_argument("--save", default=None)
  ap.add_argument("--ref", default=None)
  ap.add_argument("--limits", action="store_true", help="the minimal repros the examples ran into")
  args = ap.parse_args()
  if args.limits: return probe_limits()
  names = args.only.split(",") if args.only else list(CASES)
  out, bad, n = [], 0, 0
  for name in names:
    batches = [int(b) for b in args.batches.split(",")] if args.batches else [args.batch or BATCH[name]]
    for bs in batches:
      n += 1
      try:
        detail, repo = run_case(name, bs)
      except Exception as e:
        bad += 1
        out.append(f"{name}@{bs}|FAIL|{_kind(e)}: {str(e).splitlines()[0][:130]}")
        continue
      line = f"{name}@{bs}|OK|{detail}"
      if args.save: np.savez(args.save, **repo)
      if args.ref:
        ref = np.load(args.ref)
        d_loss = abs(float(ref["loss"]) - float(repo["loss"]))
        d_out = float(np.max(np.abs(ref["out"] - repo["out"])))
        line += f" | vs ref: loss d={d_loss:.3e}, out max|d|={d_out:.3e}"
        if "grad" in ref.files and "grad" in repo:
          d = float(np.max(np.abs(ref["grad"] - repo["grad"])))
          scale = float(np.max(np.abs(ref["grad"]))) + 1e-30
          line += f", grad max|d|={d:.3e} ({d / scale:.1e} rel)"
          if d / scale > 1e-4: bad += 1
      out.append(line)
  for line in out: print(line)
  print(f"\n{n} cases, {n-bad} ok, {bad} failed")
  return 1 if bad else 0

if __name__ == "__main__":
  raise SystemExit(main())
