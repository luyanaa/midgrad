#!/usr/bin/env python3
"""Op/dtype coverage for the TPU backend.

Every case runs on TPU and on CPU and compares the results. It is intentionally a matrix
runner, not a copy of the unit tests: one failure names the exact op/dtype instead of
stopping inside a large suite.

    TPU_PLATFORM=cpu DEV=TPU python extra/tpu/coverage_tpu.py
    DEV=TPU python extra/tpu/coverage_tpu.py           # on a TPU VM
    ... --json out.json --verbose
"""
import os, sys, json, argparse, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("TPU_PLATFORM", "tpu")
os.environ.setdefault("DEV", "TPU")
os.environ.setdefault("PARALLEL", "0")
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.helpers import getenv

CASES = []
def case(name, dt="f32", tol=None, exact=False):
  def deco(fn):
    CASES.append((name, dt, tol, exact, fn))
    return fn
  return deco

def T(x, dev, dtype=None):
  return Tensor(np.asarray(x, dtype=dtype), device=dev)

def A(dev, dtype="float32"):
  # deterministic, no RNG: values that stress signs, zeros and rounding
  return np.linspace(-2.5, 2.5, 48, dtype=dtype).reshape(4, 3, 4)

# ***** unary *****
@case("neg") 
def _(d): return -T(A(d), d)
@case("abs")
def _(d): return T(A(d), d).abs()
@case("exp2")
def _(d): return T(A(d), d).exp2()
@case("log2")
def _(d): return T(A(d)+3, d).log2()
@case("sin")
def _(d): return T(A(d), d).sin()
@case("cos")
def _(d): return T(A(d), d).cos()
@case("tanh")
def _(d): return T(A(d), d).tanh()
@case("sigmoid")
def _(d): return T(A(d), d).sigmoid()
@case("sqrt")
def _(d): return T(A(d)+3, d).sqrt()
@case("reciprocal")
def _(d): return T(A(d)+3, d).reciprocal()
@case("trunc")
def _(d): return T(A(d), d).trunc()
@case("relu")
def _(d): return T(A(d), d).relu()
@case("erf")
def _(d): return T(A(d), d).erf()

# ***** binary / ternary *****
@case("add")
def _(d): return T(A(d), d)+T(A(d)[::-1].copy(), d)
@case("sub")
def _(d): return T(A(d), d)-T(A(d)[::-1].copy(), d)
@case("mul")
def _(d): return T(A(d), d)*T(A(d)[::-1].copy(), d)
@case("div")
def _(d): return T(A(d), d)/T(A(d)[::-1].copy()+3, d)
@case("pow")
def _(d): return T(A(d)+3, d)**T(A(d)[::-1]+1, d)
@case("maximum")
def _(d): return T(A(d), d).maximum(T(A(d)[::-1].copy(), d))
@case("minimum")
def _(d): return T(A(d), d).minimum(T(A(d)[::-1].copy(), d))
@case("where")
def _(d): return (T(A(d), d)>0).where(T(A(d), d), T(A(d)[::-1].copy(), d))
@case("clip")
def _(d): return T(A(d), d).clip(-1, 1)

# ***** comparisons and bitwise (int) *****
@case("cmplt", "i32", exact=True)
def _(d): return T(np.arange(12, dtype=np.int32).reshape(3,4), d) < T(np.arange(12, dtype=np.int32).reshape(3,4)[::-1].copy(), d)
@case("cmpeq", "i32", exact=True)
def _(d): return T(np.arange(12, dtype=np.int32).reshape(3,4), d) == T(np.arange(12, dtype=np.int32).reshape(3,4)[::-1].copy(), d)
@case("xor", "i32", exact=True)
def _(d): return T(np.arange(12, dtype=np.int32), d) ^ T(np.arange(12, dtype=np.int32)[::-1].copy(), d)
@case("and", "i32", exact=True)
def _(d): return T(np.arange(12, dtype=np.int32), d) & T(np.arange(12, dtype=np.int32)[::-1].copy(), d)
@case("or", "i32", exact=True)
def _(d): return T(np.arange(12, dtype=np.int32), d) | T(np.arange(12, dtype=np.int32)[::-1].copy(), d)
@case("shl", "i32", exact=True)
def _(d): return T(np.arange(12, dtype=np.int32), d) << 2
@case("shr", "i32", exact=True)
def _(d): return T(np.arange(12, dtype=np.int32), d) >> 1
@case("intdiv", "i32", exact=True)
def _(d): return T(np.array([-9,-7,-3,0,3,7,9], np.int32), d) // 2
@case("intmod", "i32", exact=True)
def _(d): return T(np.array([-9,-7,-3,0,3,7,9], np.int32), d) % 3

# ***** movement *****
@case("reshape")
def _(d): return T(A(d), d).reshape(6, 8).contiguous()
@case("permute")
def _(d): return T(A(d), d).permute(2, 0, 1).contiguous()
@case("expand")
def _(d): return T(A(d)[:, :1], d).expand(4, 3, 4).contiguous()
@case("pad")
def _(d): return T(A(d), d).pad(((1,1),(2,2),(1,1)), value=1.0).contiguous()
@case("shrink")
def _(d): return T(A(d), d)[1:3, ::2, 1:].contiguous()
@case("flip")
def _(d): return T(A(d), d).flip(1).contiguous()
@case("cat")
def _(d): return T(A(d), d).cat(T(A(d), d), dim=1).contiguous()
@case("stack")
def _(d): return Tensor.stack(T(A(d), d), T(A(d), d)*2, dim=0).contiguous()
@case("roll")
def _(d): return T(A(d), d).roll(1, 0).contiguous()

# ***** reductions *****
@case("sum")
def _(d): return T(A(d), d).sum()
@case("sum0")
def _(d): return T(A(d), d).sum(0)
@case("sum1")
def _(d): return T(A(d), d).sum(1)
@case("max1")
def _(d): return T(A(d), d).max(1)
@case("mean")
def _(d): return T(A(d), d).mean()
@case("mean2")
def _(d): return T(A(d), d).mean(2)
@case("var")
def _(d): return T(A(d), d).var(1)
@case("prod")
def _(d): return T(A(d)+3, d).prod(1)

# ***** matmul / linear algebra *****
def M(d, n=8): return np.linspace(-1, 1, n*n, dtype=np.float32).reshape(n, n)
@case("matmul", tol=1e-2)
def _(d): return T(M(d), d) @ T(M(d)[::-1].copy(), d)
@case("matmul_t", tol=1e-2)
def _(d): return T(M(d), d).T @ T(M(d)[::-1].copy(), d)
@case("matmul_tt", tol=1e-2)
def _(d): return T(M(d), d).T @ T(M(d)[::-1].copy(), d).T
@case("bmm", tol=1e-2)
def _(d): return Tensor(np.stack([M(d), M(d)[::-1]]).astype(np.float32), device=d) @ Tensor(np.stack([M(d)[::-1], M(d)]).astype(np.float32), device=d)
@case("mv")
def _(d): return T(M(d), d) @ T(np.arange(8, dtype=np.float32), d)
@case("vm")
def _(d): return T(np.arange(8, dtype=np.float32), d) @ T(M(d), d)

# ***** fused / nn *****
@case("softmax")
def _(d): return T(A(d), d).softmax()
@case("log_softmax")
def _(d): return T(A(d), d).log_softmax()
@case("layernorm")
def _(d):
  x = T(A(d), d); mu = x.mean(-1, keepdim=True); return ((x-mu) / (x.var(-1, keepdim=True)+1e-5).sqrt())
@case("linear_bias_relu", tol=1e-2)
def _(d): return (T(M(d), d) @ T(M(d)[::-1].copy(), d) + T(np.arange(8, dtype=np.float32), d)).relu()
@case("conv2d")
def _(d): return T(np.arange(16, dtype=np.float32).reshape(1,1,4,4), d).conv2d(T(np.ones((1,1,3,3), np.float32), d))
@case("conv2d_stride_pad")
def _(d): return T(np.arange(50, dtype=np.float32).reshape(1,1,5,10), d).conv2d(T(np.ones((1,1,3,3), np.float32), d), stride=2, padding=1)
@case("conv2d_depthwise")
def _(d): return T(np.arange(1*3*5*5, dtype=np.float32).reshape(1,3,5,5), d).conv2d(T(np.ones((3,1,3,3), np.float32), d), groups=3)

# ***** indexing / assignment *****
@case("getitem_adv")
def _(d): return T(np.arange(16, dtype=np.float32).reshape(4,4), d)[Tensor([0,2,3], device=d), Tensor([1,0,2], device=d)]
@case("setitem_full")
def _(d): return (lambda x: (x.assign(x+1), x)[1])(T(np.arange(8, dtype=np.float32), d))
@case("masked_fill")
def _(d): return T(A(d), d).masked_fill(T(A(d), d) < 0, 7.0)
@case("one_hot")
def _(d): return T(np.array([0,2,1,2], np.int32), d).one_hot(3).float()

# ***** dtypes *****
@case("f16_matmul", "f16", tol=1e-2)
def _(d):
  n=8; m=np.linspace(-1,1,n*n,dtype=np.float16).reshape(n,n)
  return T(m, d) @ T(m[::-1].copy(), d)
@case("bf16_matmul", "bf16", tol=2e-2)
def _(d):
  n=8; m=np.linspace(-1,1,n*n,dtype=np.float32).reshape(n,n)
  return T(m, d).cast(dtypes.bfloat16) @ T(m[::-1].copy(), d).cast(dtypes.bfloat16)
@case("f16_add", "f16")
def _(d): return T(A(d, "float16"), d)+T(A(d, "float16")[::-1].copy(), d)
@case("bf16_add", "bf16", tol=1e-2)
def _(d): return T(A(d).astype(np.float32), d).cast(dtypes.bfloat16)+T(A(d)[::-1].copy().astype(np.float32), d).cast(dtypes.bfloat16)
@case("i8_add", "i8", exact=True)
def _(d): return T(np.arange(12, dtype=np.int8), d)+T(np.arange(12, dtype=np.int8)[::-1].copy(), d)
@case("u8_mul", "u8", exact=True)
def _(d): return T(np.arange(12, dtype=np.uint8), d)*T(np.arange(1,13, dtype=np.uint8), d)
@case("i64_add", "i64", exact=True)
def _(d): return T(np.arange(12, dtype=np.int64), d)+T(np.arange(12, dtype=np.int64)[::-1].copy(), d)
@case("bool_not", "bool", exact=True)
def _(d): return ~(T(A(d), d) > 0)
@case("cast_f32_i32", "i32", exact=True)
def _(d): return T(A(d), d).cast(dtypes.int32)
@case("bitcast_u32_f32", "f32")
def _(d): return T(A(d), d).cast(dtypes.uint32).bitcast(dtypes.float32)

# ***** RNG / training-ish *****
@case("rand")
def _(d):
  Tensor.manual_seed(11); return Tensor.rand(3, 4, device=d)
@case("backward_mul")
def _(d):
  x = T(np.arange(1, 9, dtype=np.float32), d).is_param_(True)
  (x*x).sum().backward(); return x.grad

def run_one(dev, fn):
  t = fn(dev).realize()
  return t.numpy()

def compare(name, dt, tol, exact, tpu, cpu):
  if exact or dt in ("i8", "u8", "i32", "i64", "bool"):
    np.testing.assert_array_equal(tpu, cpu)
  else:
    np.testing.assert_allclose(tpu, cpu, rtol=tol or 1e-3, atol=tol or 1e-4, equal_nan=True)

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--json", default=None)
  ap.add_argument("--verbose", action="store_true")
  ap.add_argument("--filter", default="")
  ap.add_argument("--ref", default="CPU", help="reference device: CPU (native) or PYTHON (no clang needed)")
  args = ap.parse_args()
  rows, npass, nfail, nskip = [], 0, 0, 0
  for name, dt, tol, exact, fn in CASES:
    if args.filter and args.filter not in name: continue
    try:
      if args.ref == "PYTHON" and name == "bitcast_u32_f32":
        rows.append({"name": name, "dtype": dt, "status": "skip_ref"})
        continue
      try: ref = run_one(args.ref, fn)
      except Exception as e:
        rows.append({"name": name, "dtype": dt, "status": "ref_fail", "error": [f"{type(e).__name__}: {e}"[:200]]})
        print(f"REF  {name:22s} {dt:5s} {type(e).__name__}: {str(e)[:120]}")
        continue
      tpu = run_one("TPU", fn)
      compare(name, dt, tol, exact, tpu, ref)
      rows.append({"name": name, "dtype": dt, "status": "pass", "shape": list(tpu.shape)})
      npass += 1
      if args.verbose: print(f"PASS {name:22s} {dt:5s} {tpu.shape}")
    except Exception as e:
      msg = f"{type(e).__name__}: {e}".splitlines()
      status = "skip" if any(s in msg[0] for s in ("not supported", "no numpy dtype", "Unknown attribute")) else "fail"
      rows.append({"name": name, "dtype": dt, "status": status, "error": msg[:3]})
      if status == "skip": nskip += 1
      else:
        nfail += 1
        print(f"FAIL {name:22s} {dt:5s} {msg[0][:180]}")
        if args.verbose: traceback.print_exc()
  print(f"\n{len(rows)} cases: {npass} pass, {nfail} fail, {nskip} skip")
  if nfail: print("failed:", ", ".join(r["name"] for r in rows if r["status"]=="fail"))
  if args.json:
    json.dump(rows, open(args.json, "w"), indent=2)
  return 1 if nfail else 0

if __name__ == "__main__": sys.exit(main())
