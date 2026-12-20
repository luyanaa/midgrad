#!/usr/bin/env python3
"""Every tensor op tinygrad has, run once on the backend, against a numpy reference.

This is the audit behind "which Ops can the vector tier express". Each case is small on purpose (a few thousand
elements) so that the UB budget is never the reason something fails -- the op is the variable here, and the
limits probe (`compat.py --limits`) is where the size question lives.

  python extra/ascend/ops_audit.py                # every case
  python extra/ascend/ops_audit.py --only exp,div # a subset
  python extra/ascend/ops_audit.py --verbose      # the backend's first line for each failure

A failure is classified the same way `compat.py` does it, because the fix differs: `unsupported` and `UB-overflow`
mean the emitter has no form for it, `compile` means ccec refused the form we emitted, and `WRONG` means it ran
and produced a different number -- which is the only one of the four that is a bug rather than a gap.
"""
from __future__ import annotations
import argparse
import numpy as np
from tinygrad import Tensor

def _f32(n=64, seed=0): return (np.random.default_rng(seed).random(n, dtype=np.float32) - 0.5) * 2
def _pos(n=64, seed=1): return np.random.default_rng(seed).random(n, dtype=np.float32) + 0.5

# name -> (callable returning a Tensor, callable returning the numpy reference)
def cases() -> dict[str, tuple]:
  a, b = _f32(), _f32()
  p, q = _pos(), _pos(64, 2)
  i = np.random.default_rng(3).integers(-50, 50, 64).astype(np.int32)
  mask = (a > 0)
  A, B = _f32(256), _f32(256)
  return {
    # elementwise, binary
    "add":      (lambda: Tensor(a) + Tensor(b), lambda: a + b),
    "sub":      (lambda: Tensor(a) - Tensor(b), lambda: a - b),
    "mul":      (lambda: Tensor(a) * Tensor(b), lambda: a * b),
    "div":      (lambda: Tensor(p) / Tensor(q), lambda: p / q),
    "max":      (lambda: Tensor(a).maximum(Tensor(b)), lambda: np.maximum(a, b)),
    "min":      (lambda: Tensor(a).minimum(Tensor(b)), lambda: np.minimum(a, b)),
    "pow":      (lambda: Tensor(p).pow(2.0), lambda: p ** 2),
    # scalar forms
    "add_s":    (lambda: Tensor(a) + 3.0, lambda: a + 3.0),
    "mul_s":    (lambda: Tensor(a) * 3.0, lambda: a * 3.0),
    "div_s":    (lambda: Tensor(a) / 3.0, lambda: a / 3.0),
    "max_s":    (lambda: Tensor(a).maximum(0.0), lambda: np.maximum(a, 0.0)),
    "min_s":    (lambda: Tensor(a).minimum(0.0), lambda: np.minimum(a, 0.0)),
    "neg":      (lambda: -Tensor(a), lambda: -a),
    "abs":      (lambda: Tensor(a).abs(), lambda: np.abs(a)),
    # elementwise, unary
    "relu":     (lambda: Tensor(a).relu(), lambda: np.maximum(a, 0)),
    "exp":      (lambda: Tensor(a).exp(), lambda: np.exp(a)),
    "log":      (lambda: Tensor(p).log(), lambda: np.log(p)),
    "sqrt":     (lambda: Tensor(p).sqrt(), lambda: np.sqrt(p)),
    "rsqrt":    (lambda: Tensor(p).rsqrt(), lambda: 1 / np.sqrt(p)),
    "recip":    (lambda: Tensor(p).reciprocal(), lambda: 1 / p),
    "sin":      (lambda: Tensor(a).sin(), lambda: np.sin(a)),
    "cos":      (lambda: Tensor(a).cos(), lambda: np.cos(a)),
    "tanh":     (lambda: Tensor(a).tanh(), lambda: np.tanh(a)),
    "sigmoid":  (lambda: Tensor(a).sigmoid(), lambda: 1 / (1 + np.exp(-a))),
    "erf":      (lambda: Tensor(a).erf(), lambda: np.vectorize(__import__("math").erf)(a)),
    "floor":    (lambda: Tensor(a * 10).floor(), lambda: np.floor(a * 10)),
    "ceil":     (lambda: Tensor(a * 10).ceil(), lambda: np.ceil(a * 10)),
    "trunc":    (lambda: Tensor(a * 10).trunc(), lambda: np.trunc(a * 10)),
    "round":    (lambda: Tensor(a * 10).round(), lambda: np.round(a * 10)),
    # casts
    "cast_f16": (lambda: Tensor(a).cast("float16"), lambda: a.astype(np.float16)),
    "cast_i32": (lambda: Tensor(a * 10).cast("int32"), lambda: (a * 10).astype(np.int32)),
    "cast_back": (lambda: Tensor(a).cast("float16").cast("float32"), lambda: a.astype(np.float16).astype(np.float32)),
    "cast_bool": (lambda: Tensor(a).cast("bool").cast("float32"), lambda: (a != 0).astype(np.float32)),
    # comparisons, where
    "cmplt":    (lambda: (Tensor(a) < Tensor(b)).cast("float32"), lambda: (a < b).astype(np.float32)),
    "where":    (lambda: Tensor(mask).where(Tensor(b), Tensor(a)), lambda: np.where(mask, b, a)),
    "where_c":  (lambda: (Tensor(a) > 0).where(Tensor(a), Tensor(0.0)), lambda: np.where(a > 0, a, 0)),
    # integer
    "idiv":     (lambda: Tensor(i) // 7, lambda: np.floor_divide(i, 7)),
    "mod":      (lambda: Tensor(i) % 7, lambda: np.mod(i, 7)),
    # reductions and shapes
    "sum":      (lambda: Tensor(a).sum(), lambda: a.sum()),
    "sum_ax":   (lambda: Tensor(A.reshape(16, 16)).sum(axis=1), lambda: A.reshape(16, 16).sum(axis=1)),
    "max_r":    (lambda: Tensor(a).max(), lambda: a.max()),
    "mean":     (lambda: Tensor(a).mean(), lambda: a.mean()),
    "argmax":   (lambda: Tensor(A.reshape(16, 16)).argmax(axis=1), lambda: A.reshape(16, 16).argmax(axis=1)),
    "reshape":  (lambda: Tensor(A).reshape(16, 16).reshape(256), lambda: A),
    "permute":  (lambda: Tensor(A.reshape(16, 16)).T.contiguous(), lambda: A.reshape(16, 16).T),
    "permute3": (lambda: Tensor(A.reshape(4, 8, 8)).permute(2, 0, 1).contiguous(), lambda: A.reshape(4, 8, 8).transpose(2, 0, 1)),
    "cat":      (lambda: Tensor(a).cat(Tensor(b)), lambda: np.concatenate([a, b])),
    "pad":      (lambda: Tensor(a).pad((2, 2)), lambda: np.pad(a, (2, 2))),
    "shrink":   (lambda: Tensor(a).shrink(((4, 60),)), lambda: a[4:60]),
    # fused / higher level
    "softmax":  (lambda: Tensor(A.reshape(8, 32)).softmax(-1), lambda: np.exp(A.reshape(8, 32) - A.reshape(8, 32).max(-1, keepdims=True)) / np.exp(A.reshape(8, 32) - A.reshape(8, 32).max(-1, keepdims=True)).sum(-1, keepdims=True)),
    "logsoftmax": (lambda: Tensor(A.reshape(8, 32)).log_softmax(-1), lambda: A.reshape(8, 32) - A.reshape(8, 32).max(-1, keepdims=True) - np.log(np.exp(A.reshape(8, 32) - A.reshape(8, 32).max(-1, keepdims=True)).sum(-1, keepdims=True))),
    "layernorm": (lambda: Tensor(A.reshape(8, 32)).layernorm(-1), lambda: (A.reshape(8, 32) - A.reshape(8, 32).mean(-1, keepdims=True)) / np.sqrt(A.reshape(8, 32).var(-1, keepdims=True) + 1e-5)),
    "matmul":   (lambda: Tensor(A.reshape(8, 32)) @ Tensor(_f32(256, 5).reshape(32, 8)),
                 lambda: A.reshape(8, 32) @ _f32(256, 5).reshape(32, 8)),
    "one_hot":  (lambda: Tensor(i % 7).one_hot(7).cast("float32"), lambda: np.eye(7, dtype=np.float32)[i % 7]),
    # torch.gather semantics: out[i][j] = src[index[i][j]][j], which plain fancy indexing is not
    "gather":   (lambda: Tensor(A).reshape(16, 16).gather(0, Tensor(np.array([[0, 1], [2, 3]]))),
                 lambda: A.reshape(16, 16)[np.array([[0, 1], [2, 3]]), np.arange(2)[None, :]]),
  }

def kind(e: Exception) -> str:
  msg = str(e)
  if "bytes of UB" in msg: return "UB-overflow"
  if "cannot limit dim" in msg: return "dim-limit"
  if "ccec failed" in msg or type(e).__name__ == "CompileError":
    first = next((l for l in msg.splitlines() if "error:" in l), "no message")
    return f"compile ({first.strip()[:80]})"
  if isinstance(e, NotImplementedError): return f"unsupported ({str(e)[:60]})"
  return type(e).__name__

def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--only", default=None)
  ap.add_argument("--verbose", action="store_true")
  args = ap.parse_args()
  table = cases()
  names = args.only.split(",") if args.only else list(table)
  bad, seen = 0, []
  for name in names:
    fn, ref = table[name]
    try:
      got = fn().numpy().astype(np.float32)
    except Exception as e:
      bad += 1
      seen.append(f"{name:11s}|FAIL|{kind(e)}")
      continue
    if ref is None:
      seen.append(f"{name:11s}|OK|ran")
      continue
    want = np.asarray(ref(), np.float32)
    if got.shape != want.shape:
      bad += 1; seen.append(f"{name:11s}|SHAPE|{got.shape} vs {want.shape}"); continue
    err = np.abs(got - want) / (np.abs(want) + 1e-6)
    mx = float(np.nanmax(err)) if err.size else 0.0
    if mx > 2e-2:
      bad += 1; seen.append(f"{name:11s}|WRONG|rel err {mx:.2e}")
    else:
      seen.append(f"{name:11s}|OK|rel err {mx:.1e}")
  for line in seen: print(line)
  print(f"\n{len(seen)} ops, {len(seen)-bad} ok, {bad} not ok")
  return 1 if bad else 0

if __name__ == "__main__":
  raise SystemExit(main())
