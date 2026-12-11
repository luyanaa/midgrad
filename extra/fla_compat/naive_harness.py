"""Differential coverage and performance baseline for FLA naive reference ops.

The FLA project (https://github.com/fla-org/flash-linear-attention) ships a pure
PyTorch naive_* reference for every kernel family. Those references are the
correctness oracle for migrating FLA onto the tiny device: this harness runs
each case on CPU and on tiny with identical inputs, compares outputs and input
gradients, and records tinygrad kernel counts and latency.

Usage:
  python3 extra/fla_compat/naive_harness.py --fla-path /path/to/flash-linear-attention
  FLA_PATH=/path/to/fla DEV=CPU python3 extra/fla_compat/naive_harness.py --out baseline.json

The harness does NOT need Triton at runtime (only FLA's import chain does). It
is a reporting tool: failures are coverage data, not test failures, unless
--fail-on-error is passed.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch


@dataclass(frozen=True)
class Case:
  """One naive reference op plus a deterministic input factory.

  build returns (args, kwargs) on CPU. Every floating tensor argument is cloned
  and marked requires_grad before each run, so the CPU and tiny runs see
  identical values and both exercise backward.
  """
  name: str
  module: str
  fn: str
  build: Callable[[], tuple[list[Any], dict[str, Any]]]
  atol: float = 1e-4
  rtol: float = 1e-3


def _neg(shape:tuple[int, ...], scale:float=2.0) -> torch.Tensor:
  return -torch.rand(shape) * scale


B, T, H, K, V = 2, 16, 2, 16, 16


def _gla():
  return [torch.randn(B, T, H, K), torch.randn(B, T, H, K), torch.randn(B, T, H, V), _neg((B, T, H, K))], \
         {"output_final_state": True}


def _simple_gla():
  return [torch.randn(B, T, H, K), torch.randn(B, T, H, K), torch.randn(B, T, H, V), _neg((B, T, H))], \
         {"output_final_state": True}


def _gated_delta_rule():
  return [torch.randn(B, T, H, K), torch.randn(B, T, H, K), torch.randn(B, T, H, V),
          torch.rand(B, T, H), _neg((B, T, H))], {"output_final_state": True}


def _delta_rule():
  # delta_rule_recurrence is head-first: [B, H, T, D]
  return [torch.randn(B, H, T, K), torch.randn(B, H, T, K), torch.randn(B, H, T, V),
          torch.rand(B, H, T)], {"output_final_state": True}


def _retention():
  # naive_retention is head-first: [B, H, T, D]
  return [torch.randn(B, H, T, K), torch.randn(B, H, T, K), torch.randn(B, H, T, V)], {}


def _hgrn():
  return [torch.randn(B, T, 2 * K), _neg((B, T, 2 * K))], {"output_final_state": True}


def _linear_attn(normalize:bool=False):
  return [torch.randn(B, T, H, K), torch.randn(B, T, H, K), torch.randn(B, T, H, V)], \
         {"normalize": normalize, "output_final_state": True}


def _kda():
  return [torch.randn(B, T, H, K), torch.randn(B, T, H, K), torch.randn(B, T, H, V),
          _neg((B, T, H, K)), torch.rand(B, T, H)], {"output_final_state": True}


def _parallel_attn():
  return [torch.randn(B, T, H, K), torch.randn(B, T, H, K), torch.randn(B, T, H, V)], {"causal": True}


def _parallel_based():
  return [torch.randn(B, T, H, K), torch.randn(B, T, H, K), torch.randn(B, T, H, V)], {"use_norm": True}


CASES: tuple[Case, ...] = (
  Case("gla.recurrent", "fla.ops.gla.naive", "naive_recurrent_gla", _gla),
  Case("simple_gla.recurrent", "fla.ops.simple_gla.naive", "naive_recurrent_simple_gla", _simple_gla),
  Case("gated_delta_rule.recurrent", "fla.ops.gated_delta_rule.naive", "naive_recurrent_gated_delta_rule", _gated_delta_rule),
  # long recurrence with large intermediate magnitudes: float32 noise reaches a few 1e-3 relative
  Case("delta_rule.recurrence", "fla.ops.delta_rule.naive", "delta_rule_recurrence", _delta_rule, atol=1e-2, rtol=5e-3),
  Case("retention", "fla.ops.retention.naive", "naive_retention", _retention),
  Case("hgrn.recurrent", "fla.ops.hgrn.naive", "naive_recurrent_hgrn", _hgrn),
  Case("linear_attn.recurrent", "fla.ops.linear_attn.naive", "naive_recurrent_linear_attn", lambda: _linear_attn(False)),
  Case("linear_attn.recurrent.norm", "fla.ops.linear_attn.naive", "naive_recurrent_linear_attn", lambda: _linear_attn(True)),
  Case("kda.recurrent", "fla.ops.kda.naive", "naive_recurrent_kda", _kda),
  Case("attn.parallel", "fla.ops.attn.naive", "naive_parallel_attn", _parallel_attn),
  Case("based.parallel", "fla.ops.based.naive", "naive_parallel_based", _parallel_based),
)


def _leaf(x:torch.Tensor, device:torch.device|str) -> torch.Tensor:
  out = x.detach().to(device)
  return out.requires_grad_(True) if x.is_floating_point() else out


def _move(value:Any, device:torch.device|str) -> Any:
  if isinstance(value, torch.Tensor): return _leaf(value, device)
  if isinstance(value, (tuple, list)): return type(value)(_move(v, device) for v in value)
  if isinstance(value, dict): return {k: _move(v, device) for k, v in value.items()}
  return value


def _flatten_tensors(value:Any):
  if isinstance(value, torch.Tensor): yield value
  elif isinstance(value, (tuple, list)):
    for v in value: yield from _flatten_tensors(v)


def _weighted_loss(outputs:Any, seed:int) -> torch.Tensor|None:
  gen = torch.Generator().manual_seed(seed)
  loss = None
  for t in _flatten_tensors(outputs):
    if not t.is_floating_point(): continue
    weight = torch.randn(t.shape, generator=gen, dtype=torch.float32).to(t.device)
    term = (t.float() * weight).sum()
    loss = term if loss is None else loss + term
  return loss


def _max_diff(a:torch.Tensor, b:torch.Tensor) -> float:
  return (a.detach().float().cpu() - b.detach().float().cpu()).abs().max().item()


def _compare(ref:Any, tiny:Any, atol:float, rtol:float) -> tuple[bool, float]:
  ref_list, tiny_list = list(_flatten_tensors(ref)), list(_flatten_tensors(tiny))
  if len(ref_list) != len(tiny_list): return False, float("inf")
  diff, close = 0.0, True
  for r, t in zip(ref_list, tiny_list):
    if r.shape != t.shape: return False, float("inf")
    diff = max(diff, _max_diff(r, t))
    if not torch.allclose(r.detach().float().cpu(), t.detach().float().cpu(), atol=atol, rtol=rtol): close = False
  return close, diff


def _run(case:Case, device:torch.device|str, seed:int) -> dict[str, Any]:
  fn = getattr(importlib.import_module(case.module), case.fn)
  torch.manual_seed(seed)
  args, kwargs = case.build()
  result: dict[str, Any] = {"name": case.name, "status": "error", "forward_ok": False, "backward_ok": False}
  try:
    ref_args, ref_kwargs = _move(args, "cpu"), _move(kwargs, "cpu")
    tiny_args, tiny_kwargs = _move(args, device), _move(kwargs, device)

    with warnings.catch_warnings():
      warnings.simplefilter("ignore")
      ref_out = fn(*ref_args, **ref_kwargs)
      tiny_out = fn(*tiny_args, **tiny_kwargs)

    result["forward_ok"], result["max_diff"] = _compare(ref_out, tiny_out, case.atol, case.rtol)

    ref_loss = _weighted_loss(ref_out, seed)
    tiny_loss = _weighted_loss(tiny_out, seed)
    if ref_loss is not None and tiny_loss is not None:
      ref_loss.backward()
      tiny_loss.backward()
      grad_diff, grads_ok = 0.0, True
      for r, t in zip(ref_args, tiny_args):
        if not isinstance(r, torch.Tensor) or not r.is_floating_point(): continue
        if (r.grad is None) != (t.grad is None):
          grads_ok = False
          continue
        if r.grad is not None:
          grad_diff = max(grad_diff, _max_diff(r.grad, t.grad))
          if not torch.allclose(r.grad.detach().float().cpu(), t.grad.detach().float().cpu(), atol=case.atol, rtol=case.rtol):
            grads_ok = False
      result["backward_ok"] = grads_ok
      result["max_diff"] = max(result.get("max_diff", 0.0), grad_diff)
    else:
      result["backward_ok"] = True  # op has no differentiable outputs

    result["status"] = "pass" if result["forward_ok"] and result["backward_ok"] else "mismatch"
  except Exception as e:
    result["error"] = f"{type(e).__name__}: {e}"
    result["traceback"] = traceback.format_exc()
  return result


def _timed(case:Case, device:torch.device|str, seed:int) -> dict[str, Any]:
  from tinygrad.helpers import GlobalCounters
  fn = getattr(importlib.import_module(case.module), case.fn)
  torch.manual_seed(seed)
  args, kwargs = case.build()
  run_args, run_kwargs = _move(args, device), _move(kwargs, device)
  GlobalCounters.reset()
  start = time.perf_counter()
  out = fn(*run_args, **run_kwargs)
  loss = _weighted_loss(out, seed)
  if loss is not None: loss.backward()
  # materialize forward outputs and input gradients so the kernel count covers the whole step
  for a in run_args:
    if isinstance(a, torch.Tensor) and a.grad is not None: a.grad.float().cpu()
  for t in _flatten_tensors(out):
    if t.is_floating_point(): t.float().cpu()
  elapsed = (time.perf_counter() - start) * 1000.0
  return {"tiny_ms": round(elapsed, 3), "tiny_kernels": GlobalCounters.kernel_count}


def _reference_ms(case:Case, seed:int) -> float:
  fn = getattr(importlib.import_module(case.module), case.fn)
  torch.manual_seed(seed)
  args, kwargs = case.build()
  ref_args, ref_kwargs = _move(args, "cpu"), _move(kwargs, "cpu")
  start = time.perf_counter()
  out = fn(*ref_args, **ref_kwargs)
  loss = _weighted_loss(out, seed)
  if loss is not None: loss.backward()
  return round((time.perf_counter() - start) * 1000.0, 3)


def main(argv:list[str]|None=None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--fla-path", default=os.environ.get("FLA_PATH"),
                      help="checkout of flash-linear-attention (default: $FLA_PATH or importable fla)")
  parser.add_argument("--device", default="tiny", help="tinygrad torch device to test (default: tiny)")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", default=None, help="write the full JSON report here")
  parser.add_argument("--only", default=None, help="substring filter over case names")
  parser.add_argument("--no-timing", action="store_true", help="skip the latency/kernel-count baseline")
  parser.add_argument("--fail-on-error", action="store_true", help="exit 1 when any case fails")
  opts = parser.parse_args(argv)

  if opts.fla_path:
    sys.path.insert(0, str(Path(opts.fla_path).resolve()))

  try:
    import fla  # noqa: F401
  except ImportError as e:
    print(f"error: cannot import fla ({e}); pass --fla-path or pip install flash-linear-attention", file=sys.stderr)
    return 2

  if opts.device == "tiny":
    from tinygrad.nn.torch import enable_torch_backend
    enable_torch_backend(set_default=False)
  from tinygrad.helpers import GlobalCounters  # noqa: F401

  cases = [c for c in CASES if opts.only is None or opts.only in c.name]
  if not cases:
    print(f"error: no cases match {opts.only!r}", file=sys.stderr)
    return 2

  print(f"torch {torch.__version__}, device {opts.device}, {len(cases)} cases")
  results = []
  for case in cases:
    seed = opts.seed + sum(ord(c) for c in case.name) % 1000
    row = _run(case, opts.device, seed)
    if not opts.no_timing and row.get("forward_ok"):
      try:
        row.update(_timed(case, opts.device, seed))
        row["ref_ms"] = _reference_ms(case, seed)
      except Exception as e:
        row["timing_error"] = f"{type(e).__name__}: {e}"
    results.append(row)
    diff = row.get("max_diff")
    diff_s = "" if diff is None else f"{diff:.2e}"
    print(f"{row['status']:<9} {case.name:<32} fwd={row['forward_ok']!s:<5} bwd={row['backward_ok']!s:<5} "
          f"diff={diff_s:<9} tiny={row.get('tiny_ms', '-')}ms/{row.get('tiny_kernels', '-')}k "
          f"ref={row.get('ref_ms', '-')}ms"
          + (f"  [{row.get('error', '')[:90]}]" if row.get("error") else ""))

  passed = sum(r["status"] == "pass" for r in results)
  summary = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "torch": torch.__version__,
    "device": opts.device,
    "fla_version": getattr(fla, "__version__", None),
    "cases": len(results),
    "passed": passed,
    "failed": len(results) - passed,
    "results": results,
  }
  if opts.out:
    Path(opts.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {opts.out}")
  print(f"coverage: {passed}/{len(results)} cases pass (forward+backward)")
  if opts.fail_on_error and passed != len(results): return 1
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
