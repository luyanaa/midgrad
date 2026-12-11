# FLA naive baseline (2026-12-11)

Environment: torch 2.9.1+cpu, FLA 0.6.1 (commit fd2b6e4), DEV=CPU,
tiny device. Command:

    FLA_PATH=/path/to/flash-linear-attention DEV=CPU python3 extra/fla_compat/naive_harness.py --out baseline.json

Shapes: B=2, T=16, H=2, K=V=16. Inputs are seeded per case, so reruns are
deterministic. Tolerances: atol=1e-4, rtol=1e-3, except delta_rule.recurrence
(atol=1e-2, rtol=5e-3) whose float32 recurrence reaches ~2e4 magnitudes.
timing is forward+backward on the tiny device; kernel count covers the same
step. ref is eager PyTorch on CPU and is not a GPU comparison.

| case | fwd | bwd | max diff | tiny ms | kernels | ref ms |
|---|---|---|---|---|---|---|
| gla.recurrent | ok | ok | 1.9e-06 | 8492 | 528k | 8.8 |
| simple_gla.recurrent | ok | ok | 9.5e-06 | 7919 | 498k | 7.5 |
| gated_delta_rule.recurrent | ok | ok | 2.7e-05 | 10253 | 757k | 14.0 |
| delta_rule.recurrence | ok | ok | 7.2e-01 | 9246 | 627k | 10.7 |
| retention | ok | ok | 1.9e-06 | 363 | 32k | 1.3 |
| hgrn.recurrent | ok | ok | 2.4e-07 | 7371 | 278k | 3.4 |
| linear_attn.recurrent | ok | ok | 3.8e-06 | 7743 | 394k | 8.7 |
| linear_attn.recurrent.norm | ok | ok | 1.5e-03 | 8819 | 409k | 9.0 |
| kda.recurrent | ok | ok | 3.7e-04 | 9491 | 655k | 13.5 |
| attn.parallel | ok | ok | 2.4e-07 | 257 | 41k | 1.8 |
| based.parallel | ok | ok | 7.2e-07 | 186 | 34k | 1.2 |

Summary: 11/11 forward+backward.

## Interpretation

- The matrix covers the common linear-attention families end to end:
  recurrence loops, einsum, masks, softmax, nested tuple outputs and in-place
  output writes all match the CPU reference.
- The in-place autograd blocker is fixed by reporting real view strides and
  storage offsets (shrinks/slices, reshape, permute, expand) instead of
  contiguous strides for everything. PyTorch's gradient accumulation replays
  those strides through as_strided; the previous metadata made it accumulate
  the wrong elements. See README.md for the regression shape.
- Kernel counts still show the fusion gap this baseline exists to track: the
  Python recurrences unroll into hundreds of thousands of tinygrad kernels,
  while FLA's Triton implementation fuses the same step into a small number of
  kernels. The count is the metric to drive down when the first fused
  tinygrad kernels land.

## Next

1. Add more FLA families (RWKV6/7, GSA, Comba, GDN2) to the matrix.
2. Port one family (GLA or GDN) to a fused tinygrad kernel and re-run this
   harness: same forward/backward values, far fewer kernels.
