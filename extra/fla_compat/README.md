# FLA compatibility baseline

This directory holds the differential baseline for migrating
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
(FLA) onto tinygrad's PyTorch compatibility mode.

FLA ships a pure-PyTorch naive_* reference for every Triton kernel family.
Those references are the functional oracle: run them on the tiny device and
compare outputs and input gradients against CPU. The result is a coverage
matrix plus a first latency/kernel-count baseline, taken before any kernel is
ported.

## Requirements

- a tinygrad source checkout (pip install -e .)
- torch (the version pinned in pyproject.toml)
- a FLA checkout; einops and triton must be importable because FLA's import
  chain needs them (the harness itself never launches Triton kernels)
- FLA_PATH=/path/to/flash-linear-attention

## Usage

    FLA_PATH=/path/to/flash-linear-attention DEV=CPU python3 extra/fla_compat/naive_harness.py

Useful options:

- --only gla runs a subset (substring match on case names)
- --out baseline.json writes the full report (status, max diff, latency,
  tinygrad kernel count per case)
- --no-timing skips the latency baseline
- --fail-on-error makes the process exit non-zero on a failing case

Each row reports forward/backward status, the maximum absolute difference over
outputs and input gradients, and tiny_ms / tiny_kernels. tiny_kernels is the
number of kernels tinygrad scheduled for the forward and backward pass, a proxy
for fusion quality; ref_ms is the eager CPU reference time and is not a GPU
performance comparison.

## In-place writes and autograd

FLA's naive recurrences fill a preallocated output in a loop (o[:, i] = h).
The tiny device used to report contiguous strides for every view, so PyTorch's
autograd replayed a slice with the wrong as_strided geometry during gradient
accumulation and earlier writes lost their contribution. The backend now
tracks base-relative strides and storage offsets (shrink/slice, reshape,
permute, expand), which fixes the accumulation. Regression shape:

    def loop_assign(x):
        o = torch.zeros(4, 4, device=x.device)
        h = torch.zeros(4, device=x.device)
        for i in range(4):
            h = h * 0.5 + x
            o[:, i] = h
        return o

x.grad is now 6.125 everywhere, matching CPU. PAD/FLIP chains still use the
old contiguous approximation, and genuine expanded views keep stride 0.

## Extending the matrix

Add a Case to CASES in naive_harness.py: point it at a naive_* symbol, return
fresh CPU tensors from build(), and use the shapes documented by that reference.
Keep case shapes small (B=2, T=16, H=2, D=16); these are correctness baselines,
not benchmarks.

The intended progression is:

1. grow CASES until the common FLA families (GLA, DeltaNet/GDN, KDA, RWKV,
   retention, attention) are covered;
2. use the failing rows to prioritize the first fused tinygrad kernels;
3. re-run the same harness after each port to confirm forward/backward parity
   and to track the kernel-count reduction.
