# type: ignore
"""PyTorch compatibility mode: use PyTorch as the front end and tinygrad as the device."""
import contextlib, pathlib, sys, warnings

from tinygrad.helpers import getenv

_backend = None
_enabled = False
_warned = False


def _load_backend():
  global _backend, _warned
  if _backend is None:
    try:
      import torch
    except ImportError as e:
      raise ImportError("the tiny torch backend requires torch==2.9.1 (pip install torch==2.9.1)") from e
    if not _warned:
      _warned = True
      if not torch.__version__.startswith("2.9.1"):
        warnings.warn(f"tiny torch backend is developed against torch 2.9.1, found {torch.__version__}")
    # a checkout keeps the backend in extra/, a wheel installs it as a package
    if str(pathlib.Path(__file__).parent.parent) not in sys.path:
      sys.path.append(pathlib.Path(__file__).parent.parent.as_posix())
    try:
      import extra.torch_backend.backend as backend
    except ImportError as e:
      raise ImportError("extra.torch_backend.backend is missing, reinstall from a source checkout with pip install -e .") from e
    except RuntimeError as e:
      raise RuntimeError("the tiny torch backend needs a C++17 compiler and ninja to build wrapped_tensor.cpp") from e
    _backend = backend
  return _backend


def enable_torch_backend(device:str="tiny", *, set_default:bool=True) -> None:
  """Register the `tiny` privateuse1 device with PyTorch. Idempotent, safe to call repeatedly."""
  global _enabled
  _load_backend()
  _enabled = True
  if set_default:
    import torch
    torch.set_default_device(device)


@contextlib.contextmanager
def torch_mode(device:str="tiny"):
  """Use the tiny device inside the block, then restore the previous default device.
  Op and device registration is process-global and is not undone on exit."""
  import torch
  previous = torch.get_default_device() or torch.device("cpu")
  enable_torch_backend(device)
  try: yield
  finally: torch.set_default_device(previous)


def is_torch_backend_enabled() -> bool: return _enabled


# TINY_BACKEND registers the backend without changing PyTorch's default device (the old shim's behavior);
# callers that want tiny as the default set it themselves or call enable_torch_backend()
if getenv("TINY_BACKEND"): enable_torch_backend(set_default=False)
