<div align="center">

<picture>
  <source media="(prefers-color-scheme: light)" srcset="/docs/logo_tiny_light.svg">
  <img alt="tiny corp logo" src="/docs/logo_tiny_dark.svg" width="50%" height="50%">
</picture>

tinygrad: For something between [PyTorch](https://github.com/pytorch/pytorch) and [karpathy/micrograd](https://github.com/karpathy/micrograd). Maintained by [tiny corp](https://tinygrad.org).

<h3>

[Homepage](https://github.com/tinygrad/tinygrad) | [Documentation](https://docs.tinygrad.org/) | [Discord](https://discord.gg/ZjZadyC7PK)

</h3>

[![GitHub Repo stars](https://img.shields.io/github/stars/tinygrad/tinygrad)](https://github.com/tinygrad/tinygrad/stargazers)
[![Unit Tests](https://github.com/tinygrad/tinygrad/actions/workflows/test.yml/badge.svg)](https://github.com/tinygrad/tinygrad/actions/workflows/test.yml)
[![Discord](https://img.shields.io/discord/1068976834382925865)](https://discord.gg/ZjZadyC7PK)

</div>

---

tinygrad is an end-to-end deep learning stack:

- **Tensor library** with autograd
- **IR and compiler** that fuse and lower kernels
- **JIT + graph execution**
- **nn / optim / datasets** for real training

It’s inspired by PyTorch (ergonomics), JAX (functional transforms and IR-based AD), and TVM (scheduling and codegen), but stays intentionally tiny and hackable.

---

## Research references

The distributed-training work in this tree is informed by:

- **StellaTrain**: Hwijoon Lim, Juncheol Ye, Sangeetha Abdu Jyothi, and Dongsu Han.
  “Accelerating Model Training in Multi-cluster Environments with Consumer-grade GPUs.”
  ACM SIGCOMM 2024. [DOI 10.1145/3651890.3672228](https://doi.org/10.1145/3651890.3672228)
  · [paper PDF](https://cs.stanford.edu/~keithw/sigcomm2024/sigcomm24-final168-acmpaginated.pdf)
  · [public implementation](https://github.com/luyanaa/stellatrain)
- **TCCL (Triton collectives)**: Eric Zhang, Sage Moore, and Clive Chan. “tccl: extensible
  collectives library in Triton.” CUDA MODE IRL, September 2024.
  [code](https://github.com/luyanaa/tccl) · [presentation](https://github.com/luyanaa/tccl/blob/main/presentation.pdf)
  · builds on [symm-mem-recipes](https://github.com/yifuwang/symm-mem-recipes).
- **ThunderCCL (NCCL-fork TCCL)**: Heehoon Kim, Junyeol Ryu, and Jaejin Lee.
  “TCCL: Discovering Better Communication Paths for PCIe GPU Clusters.”
  ASPLOS 2024, pp. 999–1015. [DOI 10.1145/3620666.3651362](https://doi.org/10.1145/3620666.3651362)

The two projects share the TCCL name but are unrelated: the Triton TCCL is a device-kernel
collective prototype, while ThunderCCL is an NCCL fork with an offline pathfinder for
PCIe-dependent clusters. The Triton TCCL has no formal paper; it is included because its
symmetric-memory collectives and blockwise barrier directly inform the device-side design.
ThunderCCL informs the topology/path-planning side.

---

## How tinygrad compares

**PyTorch**

- ✅ Similar: eager `Tensor` API, autograd, `optim`, basic datasets and layers.
- ✅ You can write familiar training loops.
- 🔁 Unlike PyTorch, the entire compiler and IR are visible and hackable.
- ✅ PyTorch compatibility mode: run PyTorch code with tinygrad as the `tiny` device via `tinygrad.nn.torch.enable_torch_backend()` (see [docs/torch_backend.md](docs/torch_backend.md)).

**JAX**

- ✅ IR-based autodiff over primitives (like JAXPR + XLA).
- ✅ Function-level JIT (`TinyJit`) that captures and replays kernels.
- 🔁 Fewer functional transforms (no full `vmap`/`pmap` yet), but far easier to read.

**TVM**

- ✅ Multiple lowering passes, scheduling, and BEAM search over kernels.
- ✅ Device “graphs” for batched execution.
- 🔁 tinygrad also ships the **front-end framework** (tensors, nn, optim), not just the compiler.

---

### Laziness

Try a matmul. See how, despite the style, it is fused into one kernel with the power of laziness.

```sh
DEBUG=3 python3 -c "from tinygrad import Tensor;
N = 1024; a, b = Tensor.empty(N, N), Tensor.empty(N, N);
(a.reshape(N, 1, N) * b.T.reshape(1, N, N)).sum(axis=2).realize()"
```

And we can change `DEBUG` to `4` to see the generated code.

### Neural networks

As it turns out, 90% of what you need for neural networks are a decent autograd/tensor library.
Throw in an optimizer, a data loader, and some compute, and you have all you need.

```python
from tinygrad import Tensor, nn, Context

class LinearNet:
  def __init__(self):
    self.l1 = Tensor.kaiming_uniform(784, 128)
    self.l2 = Tensor.kaiming_uniform(128, 10)
  def __call__(self, x:Tensor) -> Tensor:
    return x.flatten(1).dot(self.l1).relu().dot(self.l2)

model = LinearNet()
optim = nn.optim.Adam([model.l1, model.l2], lr=0.001)

x, y = Tensor.rand(4, 1, 28, 28), Tensor([2,4,3,7])  # replace with real mnist dataloader

with Context(TRAINING=1):
  for i in range(10):
    optim.zero_grad()
    loss = model(x).sparse_categorical_crossentropy(y).backward()
    optim.step()
    print(i, loss.item())
```

See [examples/beautiful_mnist.py](examples/beautiful_mnist.py) for the full version that gets 98% in ~5 seconds

## Accelerators

tinygrad already supports numerous accelerators, including:

- [x] [OpenCL](tinygrad/runtime/ops_cl.py)
- [x] [CPU](tinygrad/runtime/ops_cpu.py)
- [x] [METAL](tinygrad/runtime/ops_metal.py)
- [x] [CUDA](tinygrad/runtime/ops_cuda.py)
- [x] [AMD](tinygrad/runtime/ops_amd.py)
- [x] [MUSA](tinygrad/runtime/ops_musa.py)
- [x] [VULKAN](tinygrad/runtime/ops_vulkan.py)
- [x] [GL](tinygrad/runtime/ops_gl.py)
- [x] [QCOM](tinygrad/runtime/ops_qcom.py)
- [x] [WEBGPU](tinygrad/runtime/ops_webgpu.py)
- [x] [TPU](tinygrad/runtime/ops_tpu.py) (StableHLO + PJRT)

And it is easy to add more! Your accelerator of choice only needs to support a total of ~25 low level ops.

To check default accelerator run: `python3 -c "from tinygrad import Device; print(Device.DEFAULT)"`

TPU kernels are lowered to StableHLO and compiled/executed through the PJRT C API. See
[extra/tpu/README.md](extra/tpu/README.md) for the Colab/Kaggle TPU runbook and limitations.
`TPU_PLATFORM=cpu DEV=TPU` runs the same StableHLO path on the CPU PJRT plugin, so it can be
developed and tested without a TPU.

MUSA support is functional, including two-device peer copy/pinned-staging probes and a 2-rank
sparse training smoke test on MTT S4000. The Mp22 tensor-core path is currently disabled because
the installed `mtrtc`/LLVM toolchain cannot select the required `ffmma` intrinsic; see
`tinygrad/renderer/musa.py` for the guard.

## Multi-device and distributed training

Multi-device sharding is available through `Tensor.shard`, with `UNSHARD`/`ALLREDUCE` lowering in
`tinygrad/codegen/`. The experimental distributed layer in this tree is intentionally separate from
the UOp core:

- `tinygrad/runtime/support/comm.py`
  - MPI rank/size discovery and point-to-point transport via ctypes;
  - dense ring reduce-scatter/allgather;
  - sparse top-k payload exchange, including uint16 indices and optional fp16 values;
  - hierarchical sparse allreduce: merge local ranks first, ring node leaders, then broadcast;
  - one-shot and explicit P2P sparse exchange modes;
  - `TopologyGraph`/`TransportPlan` with `measure_link`/`measure_ring_links`;
  - `DeviceSparseGradient` device-resident path, with pinned-staging fallback.
- `tinygrad/runtime/support/sparse.py`
  - top-k and cache-line block compression with residual compensation;
  - NumPy codec used by host-side tests;
  - `TensorSparseCodec` and `TensorSparseSGD` for tinygrad-native compression/update;
  - `SparseSGD`/`TensorSparseSGD` sparse optimizer paths;
  - `merge_sparse_device` with a MUSA atomic scatter-add kernel for dense-bounded sums and a
    segmented sort path for larger index spaces.
- `tinygrad/runtime/support/transport.py`
  - `MUSAPeerCopier` executes raw `muMemcpyPeerAsync` copies;
  - `execute_p2p_plan` runs an explicit P2P plan with that copier;
  - `MusaP2PTransport` maps runtime IPC handles for cross-process sparse P2P;
  - device-native D2D staging and on-device merge for `DeviceSparseGradient`; indices/values stay
    on the MUSA device, with host packing fallback;
  - measures raw MUSA peer-copy and pinned-staging paths;
  - measures all directed GPU pairs into a local `TopologyGraph`.
- `tinygrad/runtime/support/trainer.py`
  - `SparseTrainingRuntime` with parameter versions and `staleness=1` forward gating.

Local verification (CPU multi-device and 4-rank MPI):

```sh
python -m pytest test/null/test_sparse.py test/runtime/test_mpi_comm.py -q
# On a machine with at least two MUSA GPUs:
python -m pytest test/device/musa/test_musa_comm.py test/device/musa/test_musa_mpi.py -q
```

Current limitations:

- Cross-process MUSA P2P now does device-native D2D staging and on-device merge for sparse
  indices/values. Sums with `numel <= 1<<24` use an atomic scatter-add kernel and only return a
  dense-bounded sparse view; larger index spaces use the segmented path, which synchronizes one
  scalar unique-count to allocate the result shape. Zero-copy GPU-aware MPI is still pending.
- The topology planner is static: callers currently provide measured or default link
  bandwidth/latency; automatic link discovery and dynamic feedback are not implemented yet.
- All-pair MPI link measurement is O(P²) and intended for topology setup, not every iteration.
- Two-GPU MUSA validation covers direct peer copy, pinned staging, all-pair planning, and
  cross-process runtime IPC P2P for the 2-rank sparse runtime. Device merge covers the atomic
  dense-bounded path and the segmented path; multi-node MUSA and hierarchical MUSA merge remain
  pending. On 2x MTT S4000, 2M sparse indices/rank merged in about 0.018 s/step versus about
  0.20 s/step for pinned-host merge.
- `TensorSparseCodec` uses an exact bitonic top-k, so very large gradients will need a threshold-v
  or custom CPU/UOp kernel.

## Installation

The current recommended way to install tinygrad is from source.

### From source

```sh
git clone https://github.com/tinygrad/tinygrad.git
cd tinygrad
python3 -m pip install -e .
```

### Direct (master)

```sh
python3 -m pip install git+https://github.com/tinygrad/tinygrad.git
```

## Documentation

Documentation along with a quick start guide can be found on the [docs website](https://docs.tinygrad.org/) built from the [docs/](/docs) directory.

### Quick example comparing to PyTorch

```python
from tinygrad import Tensor

x = Tensor.eye(3).clone()  # clone to make it a buffer
y = Tensor([[2.0,0,-2.0]])
z = y.matmul(x).sum()
z.backward()

print(x.grad.tolist())  # dz/dx
print(y.grad.tolist())  # dz/dy
```

The same thing but in PyTorch:
```python
import torch

x = torch.eye(3, requires_grad=True)
y = torch.tensor([[2.0,0,-2.0]], requires_grad=True)
z = y.matmul(x).sum()
z.backward()

print(x.grad.tolist())  # dz/dx
print(y.grad.tolist())  # dz/dy
```

## Contributing

There has been a lot of interest in tinygrad lately. Following these guidelines will help your PR get accepted. If you do submit a PR, please include a sentence or two about why you want this merged and why you think it will improve the project.

If you are a new contributor with something that looks even close to AI written, it will be closed without feedback and you may be banned from our GitHub. No human should waste time reading AI slop. And for everyone, if you used AI, disclose what you used it for.

We'll start with what will get your PR closed with a pointer to this section:

- No code golf! While low line count is a guiding light of this project, anything that remotely looks like code golf will be closed. The true goal is reducing complexity and increasing readability, and deleting `\n`s does nothing to help with that.
- All docs and whitespace changes will be closed unless you are a well-known contributor. The people writing the docs should be those who know the codebase the absolute best. People who have not demonstrated that shouldn't be messing with docs. Whitespace changes are both useless *and* carry a risk of introducing bugs.
- Anything you claim is a "speedup" must be benchmarked. In general, the goal is simplicity, so even if your PR makes things marginally faster, you have to consider the tradeoff with maintainability and readability.
- In general, the code outside the core `tinygrad/` folder is not well tested, so unless the current code there is broken, you shouldn't be changing it.
- If your PR looks "complex", is a big diff, or adds lots of lines, it won't be reviewed or merged. Consider breaking it up into smaller PRs that are individually clear wins. A common pattern I see is prerequisite refactors before adding new functionality. If you can (cleanly) refactor to the point that the feature is a 3 line change, this is great, and something easy for us to review.

Now, what we want:

- Bug fixes (with a regression test) are great! This library isn't 1.0 yet, so if you stumble upon a bug, fix it, write a test, and submit a PR, this is valuable work.
- Solving bounties! tinygrad [offers cash bounties](https://docs.google.com/spreadsheets/d/1WKHbT-7KOgjEawq5h5Ic1qUWzpfAzuD_J06N1JwOCGs/edit?usp=sharing) for certain improvements to the library. All new code should be high quality and well tested.
- Features. However, if you are adding a feature, consider the line tradeoff. If it's 3 lines, there's less of a bar of usefulness it has to meet over something that's 30 or 300 lines. All features must have regression tests. In general with no other constraints, your feature's API should match torch or numpy.
- Refactors that are clear wins. In general, if your refactor isn't a clear win it will be closed. But some refactors are amazing! Think about readability in a deep core sense. A whitespace change or moving a few functions around is useless, but if you realize that two 100 line functions can actually use the same 110 line function with arguments while also improving readability, this is a big win. Refactors should pass [process replay](#process-replay-tests).
- Tests/fuzzers. If you can add tests that are non brittle, they are welcome. We have some fuzzers in here too, and there's a plethora of bugs that can be found with them and by improving them. Finding bugs, even writing broken tests (that should pass) with `@unittest.expectedFailure` is great. This is how we make progress.
- Dead code removal from core `tinygrad/` folder. We don't care about the code in extra, but removing dead code from the core library is great. Less for new people to read and be confused by.

### Running tests

You should install the pre-commit hooks with `pre-commit install`. This will run the linter, mypy, and a subset of the tests on every commit.

For more examples on how to run the full test suite please refer to the [CI workflow](.github/workflows/test.yml).

Some examples of running tests locally:
```sh
python3 -m pip install -e '.[testing]'  # install extra deps for testing
python3 test/runtime/test_ops.py        # just the ops tests
python3 -m pytest test/                 # whole test suite
```

For agents, always run tests with `-n12` for speed.

#### Process replay tests

[Process replay](https://github.com/tinygrad/tinygrad/blob/master/test/external/process_replay/README.md) compares your PR's generated kernels against master. If your PR is a refactor or speedup without any expected behavior change, It should include [pr] in the pull request title.
