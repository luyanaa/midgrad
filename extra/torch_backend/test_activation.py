import unittest
import torch

from tinygrad import Tensor
from tinygrad.helpers import getenv
from tinygrad.nn.torch import enable_torch_backend, torch_mode, is_torch_backend_enabled


class TestTorchBackendActivation(unittest.TestCase):
  @classmethod
  def setUpClass(cls): enable_torch_backend(set_default=False)

  def test_enable_is_idempotent(self):
    enable_torch_backend(set_default=False)
    enable_torch_backend(set_default=False)
    self.assertTrue(is_torch_backend_enabled())

  def test_enable_sets_default_device(self):
    previous = torch.get_default_device()
    try:
      enable_torch_backend()
      self.assertEqual(torch.get_default_device().type, "tiny")
    finally: torch.set_default_device(previous)

  def test_enable_after_direct_import(self):
    # tests and users may import the backend directly before using the public API
    import extra.torch_backend.backend  # noqa: F401
    enable_torch_backend(set_default=False)
    self.assertTrue(is_torch_backend_enabled())

  def test_torch_mode_restores_default(self):
    previous = torch.get_default_device()
    with torch_mode():
      self.assertEqual(torch.get_default_device().type, "tiny")
    self.assertEqual(torch.get_default_device(), previous)

  def test_device_count_matches_guard(self):
    import extra.torch_backend.backend as backend
    self.assertEqual(backend.TinyBackend().device_count(), backend.mod.get_device_count())
    self.assertEqual(backend.mod.get_device_count(), getenv("GPUS", 1))

  def test_unsupported_dtype_error(self):
    import extra.torch_backend.backend as backend
    with self.assertRaisesRegex(TypeError, "does not support torch dtype"):
      backend._from_torch_dtype(torch.complex64)

  def test_nested_shrink_storage_offset(self):
    import extra.torch_backend.backend as backend
    # the two shrinks compose: 3*10 + 3 = 33, not 29 from recomputing strides per shrink
    t = Tensor.arange(100).reshape(10, 10)[2:8, 2:8][1:3, 1:3]
    self.assertEqual(backend.calculate_storage_offset(t), 33)
    np = t.numpy()
    self.assertEqual(np.reshape(-1)[0], 33)


if __name__ == "__main__":
  unittest.main()
