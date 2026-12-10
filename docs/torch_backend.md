# PyTorch compatibility mode

tinygrad can run as a PyTorch 2.x device: PyTorch remains the front end (tensors, autograd, `nn`, `torch.compile`) while the ops execute through tinygrad. The device is named `tiny` and is implemented with PyTorch's `privateuse1` mechanism in `extra/torch_backend/`.

This mode targets the PyTorch version pinned by the project (`torch==2.9.1`). Building the C++ tensor extension requires a C++17 compiler and `ninja`.

## Enabling the mode

```python
import torch
from tinygrad.nn.torch import enable_torch_backend

enable_torch_backend()       # registers `tiny` and makes it the default device; idempotent
x = torch.randn(4, 4)         # a tiny tensor, computed by tinygrad
print((x @ x.T).sum().item())
```

For a scoped default device, use the context manager. Op/device registration is process-global and is not undone on exit; only the default device is restored.

```python
from tinygrad.nn.torch import torch_mode

with torch_mode():            # default device is `tiny` inside the block
  y = torch.ones(2, 2)
```

Existing scripts can keep using the environment variable `TINY_BACKEND=1`: importing `tinygrad.nn.torch` then enables the backend automatically. This is how the test suite and the training examples activate it.

You can query the state with `tinygrad.nn.torch.is_torch_backend_enabled()`.

## torch.compile

`extra/torch_backend/test_compile.py` registers a `torch.compile(backend="tiny")` prototype backed by `TinyJit`. It is **experimental**: it still needs warm-up runs to capture a graph and cannot take tensors already on the `tiny` device directly.

## Limitations

- Strides and storage are approximated as contiguous. Views such as `permute`, `expand`, `pad` and `flip` report approximate storage offsets, and `empty_strided` ignores the requested strides.
- Some ops (a few linalg/upsample backward kernels, SVD, `shape_funcs` in PyTorch's own test harness) fall back to CPU or are not implemented.
- `torch.distributed` is not supported. Streams and events are no-ops, and the device count reported to PyTorch (from `GPUS`) only permits device indices; it does not add multi-device isolation.
- The mode is developed against torch 2.9.1; other 2.x versions may work but are not supported.
