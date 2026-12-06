import os, shutil, subprocess, sys, unittest
from tinygrad import Device, Tensor

class TestMUSAMPI(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    try:
      if Device["MUSA"].count() < 2: raise unittest.SkipTest("need two MUSA devices")
    except unittest.SkipTest: raise
    except Exception as e: raise unittest.SkipTest(f"MUSA unavailable: {e}")
    if (mpirun:=shutil.which("mpirun")) is None: raise unittest.SkipTest("mpirun not found")
    cls.mpirun = mpirun

  def test_two_rank_sparse_runtime(self):
    env = {**os.environ, "PYTHONPATH": os.getcwd(), "DEV": "MUSA", "OMPI_ALLOW_RUN_AS_ROOT": "1",
           "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1"}
    if os.path.isdir("/usr/local/openmpi/lib"):
      env["LD_LIBRARY_PATH"] = "/usr/local/openmpi/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    cmd = [self.mpirun, "-n", "2", "--bind-to", "none", sys.executable, __file__, "--worker"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
    self.assertIn("MUSA_MPI_OK", r.stdout)

if __name__ == "__main__":
  if "--worker" in sys.argv:
    import numpy as np
    from tinygrad.runtime.support.comm import MPIComm, TransportPlan
    from tinygrad.runtime.support.sparse import DeviceSparseGradient
    from tinygrad.runtime.support.trainer import SparseTrainingRuntime
    comm = MPIComm(local_size=2)
    dev = f"MUSA:{comm.rank}"
    param = Tensor(np.arange(16, dtype=np.float32), device=dev).realize()
    rt = SparseTrainingRuntime(comm=comm, lr=0.5, ratio=0.0, staleness=1,
                               plan=TransportPlan("p2p-test", "p2p", 128, 0.0, 1))
    rt.register("w", param)
    rt.step("w", Tensor(np.full(16, float(comm.rank+1), dtype=np.float32), device=dev).realize())
    assert rt.version("w") == 1
    assert abs(param[0].item() - (-0.75)) < 1e-5, (comm.rank, param[0].item())
    # second step exercises cached IPC handles and peer mappings
    rt.step("w", Tensor(np.full(16, float(comm.rank+1), dtype=np.float32), device=dev).realize())
    assert rt.version("w") == 2
    assert abs(param[0].item() - (-1.5)) < 1e-5, (comm.rank, param[0].item())
    assert comm._musa_p2p_transport._device_d2d_ok, "device-native D2D should be active on S4000"
    # Force the segmented device-merge path: sparse union above the dense bound.
    large_numel = 20_000_000
    dev_sparse = DeviceSparseGradient(Tensor([0, 2, 5], dtype="int32", device=dev).realize(),
                                      Tensor([float(comm.rank+1)] * 3, device=dev).realize(), large_numel)
    merged = comm.sparse_allreduce_musa_p2p(dev_sparse, average=True)
    assert merged.indices.tolist() == [0, 2, 5]
    np.testing.assert_allclose(merged.values.numpy(), [1.5, 1.5, 1.5])
    links = comm.measure_ring_links(nbytes=1 << 20, repeats=2)
    assert links[(comm.rank, (comm.rank+1)%comm.size)].bandwidth_gbps > 0
    comm.barrier()
    if comm.rank == 0: print("MUSA_MPI_OK")
  else: unittest.main()
