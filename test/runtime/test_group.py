import os, shutil, subprocess, sys, unittest

class TestProcessGroup(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    if shutil.which("mpirun") is None: raise unittest.SkipTest("mpirun not found")

  def test_tensor_collectives(self):
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    r = subprocess.run(["mpirun", "-n", "2", sys.executable, __file__, "--worker"], capture_output=True, text=True, env=env, timeout=120)
    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
    self.assertIn("GROUP_OK", r.stdout)

  def test_rank_mesh(self):
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    r = subprocess.run(["mpirun", "-n", "4", sys.executable, __file__, "--mesh"], capture_output=True, text=True, env=env, timeout=120)
    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
    self.assertIn("MESH_OK", r.stdout)

  def test_dp_trainer(self):
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    r = subprocess.run(["mpirun", "-n", "2", sys.executable, __file__, "--dp"], capture_output=True, text=True, env=env, timeout=300)
    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
    self.assertIn("DP_OK", r.stdout)

  def test_tp_trainer(self):
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    r = subprocess.run(["mpirun", "-n", "2", sys.executable, __file__, "--tp"], capture_output=True, text=True, env=env, timeout=300)
    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
    self.assertIn("TP_OK", r.stdout)

  def test_ep_moe(self):
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    r = subprocess.run(["mpirun", "-n", "2", sys.executable, __file__, "--ep"], capture_output=True, text=True, env=env, timeout=300)
    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
    self.assertIn("EP_OK", r.stdout)

  def test_ep_trainer(self):
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    r = subprocess.run(["mpirun", "-n", "2", sys.executable, __file__, "--ep-train"], capture_output=True, text=True, env=env, timeout=300)
    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
    self.assertIn("EP_TRAIN_OK", r.stdout)

  def test_rl_dp_trainer(self):
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    r = subprocess.run(["mpirun", "-n", "2", sys.executable, __file__, "--rl-dp"], capture_output=True, text=True, env=env, timeout=600)
    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
    self.assertIn("RL_DP_OK", r.stdout)

if __name__ == "__main__":
  if "--worker" in sys.argv:
    import numpy as np
    from tinygrad import Tensor
    from tinygrad.runtime.support.comm import MPIComm
    from tinygrad.runtime.support.group import ProcessGroup

    comm = MPIComm()
    grp = ProcessGroup.world(comm, ["CPU"] * comm.size)
    r, n = grp.rank, comm.size
    def cpu(a) -> Tensor: return Tensor(a, device="CPU").realize()

    # allreduce: every rank ends with the sum
    y = grp.allreduce(cpu(np.full((2, 3), r + 1, dtype=np.float32)))
    np.testing.assert_array_equal(y.numpy(), np.full((2, 3), sum(range(1, n + 1)), dtype=np.float32))

    # broadcast: root's value on every rank
    b = grp.broadcast(cpu(np.full((2, 2), 100.0 * r, dtype=np.float32)), root=0)
    np.testing.assert_array_equal(b.numpy(), np.zeros((2, 2), dtype=np.float32))

    # allgather: rank order along the chosen axis
    a0 = cpu(np.arange(r * 6, r * 6 + 6, dtype=np.float32).reshape(2, 3))
    np.testing.assert_array_equal(grp.allgather(a0, axis=0).numpy(), np.arange(n * 6, dtype=np.float32).reshape(n * 2, 3))
    a1 = cpu(np.arange(r * 6, r * 6 + 6, dtype=np.float32).reshape(3, 2))
    np.testing.assert_array_equal(grp.allgather(a1, axis=1).numpy(),
                                  np.concatenate([np.arange(i * 6, i * 6 + 6, dtype=np.float32).reshape(3, 2) for i in range(n)], axis=1))

    # reduce_scatter: the group sum, this rank's slice kept
    rs = grp.reduce_scatter(cpu(np.full((n * 2, 2), 1.0 + r, dtype=np.float32)), axis=0)
    np.testing.assert_array_equal(rs.numpy(), np.full((2, 2), n + sum(range(n)), dtype=np.float32))

    # alltoall: block j goes to rank j, block i arrives from rank i
    base = np.arange(n * 2 * 3, dtype=np.float32).reshape(n * 2, 3)
    at = grp.alltoall(cpu(base + 1000.0 * r), axis=0)
    want_at = np.concatenate([base[2 * r:2 * r + 2] + 1000.0 * i for i in range(n)])
    np.testing.assert_array_equal(at.numpy(), want_at)

    # gradient through allgather is reduce_scatter: a sum of per-rank losses, so every rank contributes
    p = cpu(np.arange(r * 4, r * 4 + 4, dtype=np.float32).reshape(2, 2))
    grad = (grp.allgather(p, axis=0) * 2.0).sum().gradient(p)[0]
    np.testing.assert_array_equal(grad.numpy(), np.full((2, 2), 2.0 * n, dtype=np.float32))

    # gradient through reduce_scatter is allgather
    qr = cpu(np.full((n * 2, 2), 1.0, dtype=np.float32) * 3.0)
    grad_q = (grp.reduce_scatter(qr, axis=0) * 5.0).sum().gradient(qr)[0]
    np.testing.assert_array_equal(grad_q.numpy(), np.full((n * 2, 2), 5.0, dtype=np.float32))

    # gradient through alltoall: its own adjoint, no chunk is summed across ranks
    s = cpu(base)
    grad_s = (grp.alltoall(s, axis=0) * 2.0).sum().gradient(s)[0]
    np.testing.assert_array_equal(grad_s.numpy(), np.full((n * 2, 3), 2.0, dtype=np.float32))

    # shard: this rank's slice of a tensor every rank holds whole
    full = Tensor(np.arange(n * 4, dtype=np.float32).reshape(n, 4), device="CPU")
    np.testing.assert_array_equal(full.shard(grp, axis=0).numpy(), np.arange(n * 4, dtype=np.float32).reshape(n, 4)[r:r+1])

    comm.barrier()
    if comm.world_rank == 0: print("GROUP_OK")

  elif "--mesh" in sys.argv:
    import numpy as np
    from tinygrad.runtime.support.comm import MPIComm
    from tinygrad.runtime.support.group import RankMesh

    comm = MPIComm()
    r, n = comm.rank, comm.size
    mesh = RankMesh.create(("dp", 2), ("tp", 2))
    assert mesh.world_size == n
    groups = mesh.build_groups(comm, [f"CPU:{i}" for i in range(n)])
    for name, g in groups.items():
      assert g.size == mesh.axis_size(name), (name, g.size)
      assert g.rank == mesh.axis_index(name, r), (name, g.rank)
      # a group communication over the sub-communicator sees exactly its members
      x = np.full(4, float(r), dtype=np.float32)
      g.comm.allreduce(memoryview(x), dtype="f")
      np.testing.assert_allclose(x, sum(float(m) for m in g.ranks))
    # the dp and tp groups this rank belongs to intersect in exactly this rank
    assert set(groups["tp"].ranks) & set(groups["dp"].ranks) == {r}
    comm.barrier()
    if comm.world_rank == 0: print("MESH_OK")

  elif "--dp" in sys.argv:
    import numpy as np
    from tinygrad import Tensor, dtypes, Context
    from tinygrad.runtime.support.comm import MPIComm
    from tinygrad.runtime.support.group import ProcessGroup
    from tinygrad.nn.state import get_parameters
    from extra.sft.model import PackedTransformer
    from extra.sft.dataloader import pack_batch
    from extra.sft.trainer import SFTConfig, SFTTrainer

    comm = MPIComm()
    grp = ProcessGroup.world(comm, ["CPU"] * comm.size)
    r, n = grp.rank, comm.size

    def piece(k, start=0, mask_from=None):
      tokens = np.arange(start, start + k, dtype=np.int32)
      loss_mask = np.zeros(k, dtype=np.float32)
      if mask_from is not None: loss_mask[mask_from:] = 1.0
      return {"tokens": tokens, "loss_mask": loss_mask}

    batch = pack_batch([piece(4, mask_from=2), piece(3, start=10, mask_from=1)], seq_len=8)

    class Repeat:
      def __next__(self): return batch

    def mk_model():
      return PackedTransformer(dim=16, hidden_dim=32, n_heads=2, n_layers=1, norm_eps=1e-5,
                               vocab_size=32, max_context=8, dtype=dtypes.float32)

    with Context(DEV="CPU"):
      init_model = mk_model()
      params = get_parameters(init_model)
      Tensor.realize(*params)
      # every rank starts from rank 0's weights so the comparison is rank-independent
      for p in params: grp.broadcast(p)
      init = [p.numpy().copy() for p in params]

      cfg = SFTConfig(seq_len=8, grad_acc=2, lr=1e-3, warmup_steps=1, decay_steps=10, clip_norm=1e9)

      # reference: the same step with no group on this rank
      ref_model = mk_model()
      for p, a in zip(get_parameters(ref_model), init): p.assign(a)
      ref = SFTTrainer(ref_model, Repeat(), cfg)
      m_ref = ref.step()

      # data parallel: two ranks with the same data, gradients summed then averaged
      dp_model = mk_model()
      for p, a in zip(get_parameters(dp_model), init): p.assign(a)
      dp = SFTTrainer(dp_model, Repeat(), cfg, group=grp)
      m_dp = dp.step()

    assert np.isfinite(m_dp["loss"]) and np.isfinite(m_dp["grad_norm"]), (r, m_dp)
    assert np.isclose(m_ref["loss"], m_dp["loss"], rtol=1e-5), (r, m_ref["loss"], m_dp["loss"])
    assert np.isclose(m_ref["grad_norm"], m_dp["grad_norm"], rtol=1e-5), (r, m_ref["grad_norm"], m_dp["grad_norm"])
    for i, (a, b) in enumerate(zip(ref.params, dp.params)):
      np.testing.assert_allclose(b.numpy(), a.numpy(), rtol=1e-5, atol=1e-6, err_msg=f"rank {r} param {i}")
    # every rank updated in lockstep: a copy summed over the group must give n times the local value
    for i, p in enumerate(dp.params):
      buf = p.numpy().copy()
      grp.comm.allreduce(memoryview(buf).cast("B"), dtype="f")
      np.testing.assert_allclose(buf, n * p.numpy(), rtol=1e-5, atol=1e-6, err_msg=f"rank {r} param {i}")

    comm.barrier()
    if comm.world_rank == 0: print("DP_OK")

  elif "--tp" in sys.argv:
    import numpy as np
    from tinygrad import Tensor, dtypes, Context
    from tinygrad.runtime.support.comm import MPIComm
    from tinygrad.runtime.support.group import ProcessGroup
    from tinygrad.nn.state import get_parameters, get_state_dict
    from extra.sft.model import PackedTransformer
    from extra.sft.tp import tp_shard_state_dict, tp_merge_state_dict
    from extra.sft.dataloader import pack_batch, block_causal_mask
    from extra.sft.loss import masked_cross_entropy, vocab_parallel_masked_cross_entropy
    from extra.sft.trainer import SFTConfig, SFTTrainer

    comm = MPIComm()
    grp = ProcessGroup.world(comm, ["CPU"] * comm.size)
    r, n = grp.rank, comm.size

    def piece(k, start=0, mask_from=None):
      tokens = np.arange(start, start + k, dtype=np.int32)
      loss_mask = np.zeros(k, dtype=np.float32)
      if mask_from is not None: loss_mask[mask_from:] = 1.0
      return {"tokens": tokens, "loss_mask": loss_mask}

    batch = pack_batch([piece(4, mask_from=2), piece(3, start=10, mask_from=1)], seq_len=8)

    class Repeat:
      def __next__(self): return batch

    def mk_model(tp=None):
      return PackedTransformer(dim=16, hidden_dim=32, n_heads=4, n_kv_heads=2, n_layers=1, norm_eps=1e-5,
                               vocab_size=32, max_context=8, dtype=dtypes.float32, tp=tp)

    with Context(DEV="CPU"):
      # the reference weights are rank-independent: same seed, same rank; its shards feed every rank
      ref_model = mk_model()
      Tensor.realize(*get_parameters(ref_model))
      sd = {k: t.numpy().copy() for k, t in get_state_dict(ref_model).items()}

      # the numpy layout roundtrips before any training
      merged = tp_merge_state_dict(tp_shard_state_dict(sd, n))
      for k in sd: np.testing.assert_array_equal(merged[k], sd[k], err_msg=k)

      cfg = SFTConfig(seq_len=8, grad_acc=2, lr=1e-3, warmup_steps=1, decay_steps=10, clip_norm=1e9)

      # tensor parallel forward on the initial weights: local logits and the sharded CE match the dense ones
      tp_model = mk_model(grp)
      for k, t in get_state_dict(tp_model).items(): t.assign(tp_shard_state_dict(sd, n)[r][k])
      v_local = 32 // n
      tks = Tensor(batch["tokens"]).reshape(1, -1)
      lbs = Tensor(batch["labels"]).reshape(1, -1)
      lmsk = Tensor(batch["loss_mask"]).reshape(1, -1)
      pid = Tensor(batch["position_id"])
      amask = Tensor(block_causal_mask(batch["cu_seqlens"], cfg.seq_len)).reshape(1, 1, cfg.seq_len, cfg.seq_len)
      ref_logits = ref_model(tks, pid, amask)
      tp_logits = tp_model(tks, pid, amask)
      np.testing.assert_allclose(tp_logits.numpy(), ref_logits.numpy()[:, :, r*v_local:(r+1)*v_local], rtol=1e-5, atol=1e-5)
      tp_loss = vocab_parallel_masked_cross_entropy(tp_logits, lbs, lmsk, grp, tp_model.tp_vocab_start)
      np.testing.assert_allclose(tp_loss.numpy(), masked_cross_entropy(ref_logits, lbs, lmsk).numpy(), rtol=1e-5, atol=1e-5)

      ref = SFTTrainer(ref_model, Repeat(), cfg)
      m_ref = ref.step()
      ref_sd = {k: t.numpy().copy() for k, t in get_state_dict(ref_model).items()}

      # tensor parallel: same weights, each rank keeps its shard, the model runs the collectives itself
      tp = SFTTrainer(tp_model, Repeat(), cfg)
      m_tp = tp.step()

    assert np.isfinite(m_tp["loss"]) and np.isfinite(m_tp["grad_norm"]), (r, m_tp)
    assert np.isclose(m_ref["loss"], m_tp["loss"], rtol=1e-5), (r, m_ref["loss"], m_tp["loss"])
    assert np.isclose(m_ref["grad_norm"], m_tp["grad_norm"], rtol=1e-5), (r, m_ref["grad_norm"], m_tp["grad_norm"])
    # every parameter of every rank matches its slice of the single-process reference after the step
    for k, t in get_state_dict(tp_model).items():
      np.testing.assert_allclose(t.numpy(), tp_shard_state_dict(ref_sd, n)[r][k], rtol=1e-5, atol=1e-6,
                                 err_msg=f"rank {r} {k}")

    comm.barrier()
    if comm.world_rank == 0: print("TP_OK")

  elif "--ep" in sys.argv:
    import numpy as np
    from tinygrad import Tensor, Context
    from tinygrad.runtime.support.comm import MPIComm
    from tinygrad.runtime.support.group import ProcessGroup
    from extra.sft.moe import ExpertParallelMoE
    from test.null.test_moe import dense_moe

    comm = MPIComm()
    grp = ProcessGroup.world(comm, ["CPU"] * comm.size)
    r, n = grp.rank, comm.size
    dim, hidden, n_experts, top_k, seq_len = 16, 32, 4, 2, 8

    np.random.seed(0)
    gate_np = (np.random.randn(n_experts, dim) * 0.3).astype(np.float32)
    w1_np = (np.random.randn(n_experts, hidden * 2, dim) * 0.2).astype(np.float32)
    w2_np = (np.random.randn(n_experts, dim, hidden) * 0.2).astype(np.float32)
    x_np = np.random.randn(seq_len, dim).astype(np.float32)
    proj_np = np.random.randn(seq_len, dim).astype(np.float32)

    with Context(DEV="CPU"):
      # dense reference with every expert (no collectives), identical on every rank
      xr, gr, w1r, w2r = Tensor(x_np), Tensor(gate_np), Tensor(w1_np), Tensor(w2_np)
      ref = dense_moe(xr, gr, w1r, w2r, top_k)

      # expert parallel: dropless with capacity_factor=n, so the dispatcher must match branch for branch
      moe = ExpertParallelMoE(dim, hidden, n_experts, top_k, grp, capacity_factor=float(n))
      es = moe.expert_start
      moe.gate.assign(Tensor(gate_np))
      moe.w1.assign(Tensor(w1_np[es:es + moe.n_local]))
      moe.w2.assign(Tensor(w2_np[es:es + moe.n_local]))
      xe = Tensor(x_np)
      got = moe(xe)

      # build both gradient graphs before realizing anything: realize would splice away the captures
      proj = Tensor(proj_np)
      gl, rl = (got * proj).sum(), (ref * proj).sum()
      gx, ggate, gw1, gw2 = gl.gradient(xe, moe.gate, moe.w1, moe.w2)
      rx, rgate, rw1, rw2 = rl.gradient(xr, gr, w1r, w2r)

    np.testing.assert_allclose(got.numpy(), ref.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gx.numpy(), rx.numpy(), rtol=1e-5, atol=1e-6, err_msg=f"rank {r} d/dx")
    # the router only sees this rank's token shard, so its partial sums over the group (like tp norms)
    ggate_sum = ggate.numpy().copy()
    grp.comm.allreduce(memoryview(ggate_sum).cast("B"), dtype="f")
    np.testing.assert_allclose(ggate_sum, rgate.numpy(), rtol=1e-5, atol=1e-6, err_msg=f"rank {r} d/dgate sum")
    # expert grads are complete for the local slice: no group sum, just the matching rows of the dense grad
    np.testing.assert_allclose(gw1.numpy(), rw1.numpy()[es:es + moe.n_local], rtol=1e-5, atol=1e-6, err_msg=f"rank {r} d/dw1")
    np.testing.assert_allclose(gw2.numpy(), rw2.numpy()[es:es + moe.n_local], rtol=1e-5, atol=1e-6, err_msg=f"rank {r} d/dw2")

    comm.barrier()
    if comm.world_rank == 0: print("EP_OK")

  elif "--ep-train" in sys.argv:
    import numpy as np
    from tinygrad import Tensor, dtypes, Context
    from tinygrad.runtime.support.comm import MPIComm
    from tinygrad.runtime.support.group import ProcessGroup
    from tinygrad.nn.state import get_parameters, get_state_dict
    from extra.sft.model import PackedTransformer
    from extra.sft.ep import ep_shard_state_dict, ep_merge_state_dict
    from extra.sft.dataloader import pack_batch
    from extra.sft.trainer import SFTConfig, SFTTrainer

    comm = MPIComm()
    grp = ProcessGroup.world(comm, ["CPU"] * comm.size)
    r, n = grp.rank, comm.size

    def piece(k, start=0, mask_from=None):
      tokens = np.arange(start, start + k, dtype=np.int32)
      loss_mask = np.zeros(k, dtype=np.float32)
      if mask_from is not None: loss_mask[mask_from:] = 1.0
      return {"tokens": tokens, "loss_mask": loss_mask}

    batch = pack_batch([piece(4, mask_from=2), piece(3, start=10, mask_from=1)], seq_len=8)

    class Repeat:
      def __next__(self): return batch

    def mk_model(ep=None):
      return PackedTransformer(dim=16, hidden_dim=32, n_heads=4, n_kv_heads=2, n_layers=1, norm_eps=1e-5,
                               vocab_size=32, max_context=8, dtype=dtypes.float32, ep=ep, n_experts=4, top_k=2,
                               moe_capacity_factor=float(n))

    with Context(DEV="CPU"):
      # the reference weights are rank independent: same seed, the local dispatcher for every expert
      ref_model = mk_model()
      Tensor.realize(*get_parameters(ref_model))
      sd = {k: t.numpy().copy() for k, t in get_state_dict(ref_model).items()}

      # the numpy layout roundtrips before any training
      shards = ep_shard_state_dict(sd, n)
      merged = ep_merge_state_dict(shards)
      for k in sd: np.testing.assert_array_equal(merged[k], sd[k], err_msg=k)

      # clipping is part of the comparison: a small clip_norm forces the global-norm path on both sides
      cfg = SFTConfig(seq_len=8, grad_acc=2, lr=1e-3, warmup_steps=1, decay_steps=10, clip_norm=0.05)

      # reference: the same step on one process, experts not sharded
      ref = SFTTrainer(ref_model, Repeat(), cfg)
      m_ref = ref.step()
      ref_sd = {k: t.numpy().copy() for k, t in get_state_dict(ref_model).items()}

      # expert parallel: same weights sliced per rank, the model runs the collectives itself
      ep_model = mk_model(grp)
      for k, t in get_state_dict(ep_model).items(): t.assign(Tensor(shards[r][k]))
      ep = SFTTrainer(ep_model, Repeat(), cfg)
      m_ep = ep.step()

    assert np.isfinite(m_ep["loss"]) and np.isfinite(m_ep["grad_norm"]), (r, m_ep)
    # the norm includes the expert weights: it exceeds the clip, so both sides scaled their grads by the same factor
    assert m_ref["grad_norm"] > cfg.clip_norm, m_ref["grad_norm"]
    assert np.isclose(m_ref["loss"], m_ep["loss"], rtol=1e-5), (r, m_ref["loss"], m_ep["loss"])
    assert np.isclose(m_ref["grad_norm"], m_ep["grad_norm"], rtol=1e-5), (r, m_ref["grad_norm"], m_ep["grad_norm"])
    # every parameter of every rank matches its slice of the single-process reference after the step
    ref_shards = ep_shard_state_dict(ref_sd, n)
    for k, t in get_state_dict(ep_model).items():
      np.testing.assert_allclose(t.numpy(), ref_shards[r][k], rtol=1e-5, atol=1e-6, err_msg=f"rank {r} {k}")

    comm.barrier()
    if comm.world_rank == 0: print("EP_TRAIN_OK")

  elif "--rl-dp" in sys.argv:
    import itertools
    import numpy as np
    from tinygrad import Tensor, dtypes, Context
    from tinygrad.runtime.support.comm import MPIComm
    from tinygrad.runtime.support.group import ProcessGroup
    from tinygrad.nn.state import get_parameters, get_state_dict
    from extra.sft.model import PackedTransformer
    from extra.rl.trainer import PPOConfig, PPOTrainer

    comm = MPIComm()
    grp = ProcessGroup.world(comm, ["CPU"] * comm.size)
    r, n = grp.rank, comm.size

    PROMPTS = [[1, 5], [2, 6], [4, 1], [6, 2], [5, 3], [2, 7], [1, 4], [3, 6]]
    TARGET = 3

    def reward_fn(traj):
      return 1.0 if any(t == TARGET and g for t, g in zip(traj.trajectory, traj.is_gen_mask)) else 0.0

    def mk_triple():
      def mk(**kw):
        return PackedTransformer(dim=16, hidden_dim=32, n_heads=2, n_layers=1, norm_eps=1e-5, vocab_size=12,
                                 max_context=16, dtype=dtypes.float32, **kw)
      return mk(), mk(value_head=True), mk()  # actor, critic, reference

    def copy_weights(dst, src):
      sd = get_state_dict(src)
      copied = [v.assign(sd[k]) for k, v in get_state_dict(dst).items() if k in sd]
      Tensor.realize(*copied)

    cfg = PPOConfig(seq_len=16, prompt_batch=8, max_new_tokens=6, actor_lr=1e-2, critic_lr=1e-2,
                    actor_clip_norm=0.05, critic_clip_norm=0.05, warmup_steps=1, decay_steps=10, min_lr=1e-4)

    with Context(DEV="CPU"):
      # everyone starts from rank 0's weights; the critic's transformer comes from the actor, its head keeps init
      actor, critic, reference = mk_triple()
      for m in (actor, critic, reference):
        Tensor.realize(*get_parameters(m))
        for p in get_parameters(m): grp.broadcast(p)
      copy_weights(critic, actor)

      # the single-process reference: same weights, same prompts, sampled under the same seed, so the DP
      # rank-0 rollout and the local rollout produce the identical global trajectory list
      ref_actor, ref_critic, ref_reference = mk_triple()
      copy_weights(ref_actor, actor)
      copy_weights(ref_critic, critic)
      copy_weights(ref_reference, reference)
      init_actor = [p.numpy().copy() for p in get_parameters(actor)]

      ref = PPOTrainer(ref_actor, ref_critic, ref_reference, itertools.cycle(PROMPTS), reward_fn, cfg)
      Tensor.manual_seed(1234)
      m_ref = ref.step()

      dp = PPOTrainer(actor, critic, reference, itertools.cycle(PROMPTS), reward_fn, cfg, group=grp)
      Tensor.manual_seed(1234)
      m_dp = dp.step()

    # one DP iteration equals the single-process iteration over the same global rollout and weights
    assert m_dp["num_samples"] == cfg.prompt_batch and m_dp["num_dropped"] == 0
    assert m_dp["num_packs"] == m_ref["num_packs"] == 4 and m_dp["num_packs"] % n == 0
    for k in ("reward_mean", "adv_mean", "adv_std", "critic_loss", "critic_grad_norm", "actor_loss", "kl",
              "clipfrac", "actor_grad_norm"):
      assert np.isclose(m_ref[k], m_dp[k], rtol=1e-4, atol=1e-5), (r, k, m_ref[k], m_dp[k])
    assert np.isfinite(m_dp["actor_loss"]) and np.isfinite(m_dp["critic_loss"])
    # the step did something: the policy moved off its init (the rollout mixes rewarded and unrewarded samples)
    assert any(not np.allclose(b.numpy(), a) for a, b in zip(init_actor, get_parameters(actor))), f"rank {r} actor did not move"
    # every rank lands on the reference weights: the allreduced grads and the global mean agree
    for name, ref_m, m in (("actor", ref_actor, actor), ("critic", ref_critic, critic)):
      for i, (a, b) in enumerate(zip(get_parameters(ref_m), get_parameters(m))):
        np.testing.assert_allclose(b.numpy(), a.numpy(), rtol=1e-5, atol=1e-6, err_msg=f"rank {r} {name} param {i}")
    # and the ranks stayed in lockstep: the group sum of each param is n times the local copy
    for i, p in enumerate(get_parameters(actor)):
      buf = p.numpy().copy()
      grp.comm.allreduce(memoryview(buf).cast("B"), dtype="f")
      np.testing.assert_allclose(buf, n * p.numpy(), rtol=1e-5, atol=1e-6, err_msg=f"rank {r} actor param {i}")

    comm.barrier()
    if comm.world_rank == 0: print("RL_DP_OK")

  else: unittest.main()
