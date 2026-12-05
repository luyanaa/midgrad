import array, os, shutil, subprocess, sys, unittest
from tinygrad import Tensor

class TestLocalShard(unittest.TestCase):
  def test_replicated_alu(self):
    devices = ("CPU:1", "CPU:2")
    a = Tensor.ones(8, device=devices).realize()
    self.assertEqual((a + 1).tolist(), [2.0] * 8)

  def test_sharded_matmul(self):
    devices = ("CPU:1", "CPU:2")
    a = Tensor.ones(16, 16).shard(devices, axis=0).realize()
    b = Tensor.ones(16, 16).shard(devices, axis=None).realize()
    out = (a @ b).realize()
    self.assertEqual(out.shape, (16, 16))
    self.assertEqual(out.tolist()[0][0], 16.0)

  def test_sharded_reduce(self):
    devices = ("CPU:1", "CPU:2")
    x = Tensor.ones(16).shard(devices, axis=0).realize()
    self.assertEqual(x.sum().tolist(), 16.0)

class TestMPIComm(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    if shutil.which("mpirun") is None: raise unittest.SkipTest("mpirun not found")

  def test_ring_allreduce(self):
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    r = subprocess.run(["mpirun", "-n", "4", sys.executable, __file__, "--worker"], capture_output=True, text=True, env=env, timeout=120)
    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
    self.assertIn("RING_OK", r.stdout)

if __name__ == "__main__":
  if "--worker" in sys.argv:
    from tinygrad.runtime.support.comm import MPIComm
    # four ranks are simulated as two nodes x two local ranks
    comm = MPIComm(local_size=2)
    data = array.array("f", [float(comm.rank+1)] * 8)
    comm.allreduce(memoryview(data), dtype="f")
    assert all(v == 10.0 for v in data), (comm.rank, data.tolist())
    data = array.array("f", [float(comm.rank+1)] * 8)
    comm.allreduce(memoryview(data), op="max", dtype="f")
    assert all(v == 4.0 for v in data), (comm.rank, data.tolist())
    import numpy as np
    from tinygrad.runtime.support.sparse import SparseGradient, SparseSGD
    from tinygrad.runtime.support.trainer import SparseTrainingRuntime
    dense = np.full(8, float(comm.rank+1), dtype=np.float32)
    comm.allreduce_auto(dense)
    np.testing.assert_array_equal(dense, np.full(8, 10.0, dtype=np.float32))
    sp = SparseGradient(np.array([comm.rank, comm.rank+4], dtype=np.uint32), np.array([1.0, 2.0], dtype=np.float32), 16)
    merged = comm.sparse_allreduce(sp)
    flat = comm.sparse_allreduce(sp, hierarchical=False)
    np.testing.assert_array_equal(merged.indices, np.arange(8))
    np.testing.assert_array_equal(merged.values, [1,1,1,1,2,2,2,2])
    np.testing.assert_array_equal(flat.indices, merged.indices)
    np.testing.assert_array_equal(flat.values, merged.values)
    one = comm.sparse_allreduce(sp, mode="one-shot")
    p2p = comm.sparse_allreduce(sp, mode="p2p")
    np.testing.assert_array_equal(one.values, merged.values)
    np.testing.assert_array_equal(p2p.values, merged.values)
    if comm.rank in (0, 1):
      link = comm.measure_link(0, 1, nbytes=1024, repeats=1)
      assert link is not None and link.bandwidth_gbps > 0
    measured = comm.measure_ring_links(nbytes=1024, repeats=1)
    assert measured[(comm.rank, (comm.rank+1)%comm.size)].bandwidth_gbps > 0
    all_links = comm.measure_all_links(nbytes=64, repeats=1)
    assert len(all_links) == comm.size * (comm.size - 1)
    topo = comm.topology(local_gbps=20, remote_gbps=1)
    plan = topo.plan(128)
    assert plan.est_us > 0
    # end-to-end sparse data-parallel update: local grad -> sparse ring -> SGD
    param = np.arange(16, dtype=np.float32)
    initial = param.copy()
    sgd = SparseSGD(lr=0.5, ratio=0.0)
    local = sgd.compress("w", np.full(16, float(comm.rank+1), dtype=np.float32))
    avg = comm.allreduce_auto(local, average=True)
    sgd.apply("w", param, avg)
    np.testing.assert_allclose(param, initial - 1.25)
    # versioned runtime: same update, staleness=1 gates forward at version 2
    rt = SparseTrainingRuntime(comm=comm, topology=topo, plan=plan, lr=0.5, ratio=0.0, staleness=1)
    rparam = Tensor(initial.tolist())
    rt.register("w", rparam)
    rt.step("w", Tensor(np.full(16, float(comm.rank+1), dtype=np.float32)))
    np.testing.assert_allclose(rparam.numpy(), initial - 1.25)
    assert rt.version("w") == 1
    rt.begin_forward("w", 2, wait=False)
    try: rt.begin_forward("w", 3, wait=False)
    except RuntimeError: pass
    else: raise AssertionError("staleness=1 should reject version 2")
    comm.barrier()
    if comm.rank == 0: print("RING_OK SPARSE_OK")
  else: unittest.main()
