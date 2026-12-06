import unittest
from tinygrad import Device, Tensor
from tinygrad.runtime.support.sparse import DeviceSparseGradient, TensorSparseCodec
from tinygrad.runtime.support.transport import MUSAPeerCopier, execute_p2p_plan, measure_musa_topology, measure_musa_transports, write_measurements
from tinygrad.runtime.support.comm import TopologyGraph

class TestMUSASparse(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    try: Device["MUSA"].synchronize()
    except Exception as e: raise unittest.SkipTest(f"MUSA unavailable: {e}")

  def test_tensor_sparse_codec(self):
    grad = Tensor([5.0, -3.0, 1.0, 4.0], device="MUSA").realize()
    idx, vals, residual = TensorSparseCodec(0.5).compress(grad)
    self.assertEqual(sorted(idx.tolist()), [0, 3])
    self.assertEqual(sorted(vals.tolist()), [4.0, 5.0])
    np_res = residual.tolist()
    self.assertEqual(np_res[1], -3.0)
    self.assertEqual(np_res[2], 1.0)

  def test_device_payload(self):
    grad = Tensor([5.0, -3.0, 1.0, 4.0], device="MUSA").realize()
    idx, vals, _ = TensorSparseCodec(0.5).compress(grad)
    got = DeviceSparseGradient(idx, vals, 4).to_host()
    self.assertEqual(sorted(got.indices.tolist()), [0, 3])

class TestMUSATransport(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    try:
      if Device["MUSA"].count() < 2: raise unittest.SkipTest("need at least two MUSA devices")
      Device["MUSA:0"].synchronize(); Device["MUSA:1"].synchronize()
    except unittest.SkipTest: raise
    except Exception as e: raise unittest.SkipTest(f"MUSA unavailable: {e}")

  def test_p2p_and_pinned_measurements(self):
    measurements = measure_musa_transports(numel=1 << 16, repeats=2)
    self.assertIn("p2p", measurements)
    self.assertIn("pinned", measurements)
    self.assertGreater(measurements["p2p"].bandwidth_gbps, 0)
    self.assertGreater(measurements["pinned"].bandwidth_gbps, 0)
    self.assertGreaterEqual(measurements["p2p"].latency_us, 0)
    self.assertIn("p2p-raw", measurements)
    self.assertIn("p2p-direct", measurements)
    src = Tensor.ones(128, dtype="float32", device="MUSA:0").realize()
    dst = Tensor.empty(128, dtype="float32", device="MUSA:1").realize()
    MUSAPeerCopier("MUSA:0", "MUSA:1").copy(src, dst)
    self.assertEqual(dst[0].item(), 1.0)
    graph = TopologyGraph(2, 2)
    chosen = write_measurements(graph, measurements, 0, 1)
    self.assertEqual(graph.links[(0, 1)].kind, chosen.kind)
    self.assertEqual(execute_p2p_plan(graph.plan(1 << 20, one_shot_limit=0), src, dst)[0].item(), 1.0)
    all_pairs = measure_musa_topology(numel=1 << 12, repeats=1)
    self.assertEqual(len(all_pairs.links), 2)
