import numpy as np
import pytest

from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_state_dict

from extra.rl.data import EnvTrajectory, balanced_split, group_trajectories, pack_trajectories
from extra.rl.math import compute_gae, critic_mse, normalize_advantages, ppo_actor_loss, response_gae, token_logprobs
from extra.rl.sampler import LocalSampler
from extra.rl.trainer import PPOConfig, PPOTrainer
from extra.sft.dataloader import block_causal_mask
from extra.sft.model import PackedTransformer

TARGET = 3


def _traj(ids, gen_from, logprobs=None, reward=0.0):
  mask = [i >= gen_from for i in range(len(ids))]
  return EnvTrajectory(trajectory=list(ids), is_gen_mask=mask, logprobs=logprobs or [0.0] * sum(mask), raw_reward=reward)


def _copy_weights(dst, src):
  # keep the destination's own buffers: load_state_dict would replace() them with the source's, and the
  # trainer's in-place updates would then leak into the source model. Realize now so the snapshot is taken
  # before anyone trains.
  sd = get_state_dict(src)
  copied = [v.assign(sd[k]) for k, v in get_state_dict(dst).items() if k in sd]
  Tensor.realize(*copied)


def _model(**kw):
  return PackedTransformer(dim=16, hidden_dim=32, n_heads=2, n_layers=1, norm_eps=1e-5, vocab_size=12, max_context=16,
                           dtype=dtypes.float32, **kw)


def _forward(model, ids, packed=None):
  n = len(ids)
  if packed is None:
    mask, position_id = np.arange(n)[None, :] <= np.arange(n)[:, None], np.arange(n, dtype=np.int32)
  else:
    mask, position_id = block_causal_mask(packed.cu_seqlens, n), packed.position_id
  return model(Tensor(np.array([ids], np.int32)), Tensor(position_id), Tensor(mask).reshape(1, 1, n, n))


class TestPacking:
  def test_shift_left_labels_and_gen_mask_alignment(self):
    # prompt 2 + gen 2, then prompt 1 + gen 1: packed at seq_len 8 with a 2-token zero pad segment
    packs, dropped = pack_trajectories([_traj([10, 11, 20, 21], 2, [-0.1, -0.2]),
                                        _traj([30, 40], 1, [-0.3])], seq_len=8)
    assert dropped == 0 and len(packs) == 1
    p = packs[0]
    assert p.tokens.tolist() == [10, 11, 20, 21, 30, 40, 0, 0]
    assert p.labels.tolist() == [11, 20, 21, 0, 40, 0, 0, 0]
    assert p.gen_mask.tolist() == [False, True, True, False, True, False, False, False]
    assert p.cu_seqlens.tolist() == [0, 4, 6, 8]
    assert p.position_id.tolist() == [0, 1, 2, 3, 0, 1, 0, 1]
    # the generated tokens sit exactly at the label positions the mask selects, in logprob order
    assert p.labels[p.gen_positions].tolist() == [20, 21, 40]
    assert np.allclose(p.logprobs, [-0.1, -0.2, -0.3])
    assert p.gen_counts.tolist() == [2, 1]

  def test_greedy_packing_and_oversize_drop(self):
    trajs = [_traj([1, 2, 3], 1), _traj([4, 5, 6], 1), _traj([7, 8, 9], 1), _traj(list(range(20)), 10)]
    packs, dropped = pack_trajectories(trajs, seq_len=8)
    assert dropped == 1
    assert [p.num_samples for p in packs] == [2, 1]  # 3+3 fits, the third would overflow

  def test_group_divisibility_trim(self):
    # seq_len 8 fits two 4-token samples, so five samples make three packs [2, 2, 1]; DP trims to a multiple
    trajs = [_traj(list(range(10 * i, 10 * i + 4)), 1) for i in range(5)]
    groups, dropped = group_trajectories(trajs, seq_len=8)
    assert [len(g) for g in groups] == [2, 2, 1] and dropped == 0
    groups, dropped = group_trajectories(trajs, seq_len=8, divisible_by=2)
    assert [len(g) for g in groups] == [2, 2] and dropped == 1  # the trailing pack is dropped whole
    groups, dropped = group_trajectories(trajs, seq_len=8, divisible_by=4)
    assert groups == [] and dropped == 5

  def test_balanced_split_fills_every_rank(self):
    groups = [[_traj(list(range(n)), 1)] for n in (8, 5, 3, 2)]
    out = balanced_split(groups, 2)
    loads = [sum(len(t.trajectory) for g in b for t in g) for b in out]
    assert loads == [10, 8]  # largest first onto the least-loaded bucket
    assert all(b for b in out)
    flat = [g for b in out for g in b]
    assert sorted(map(id, flat)) == sorted(map(id, groups))  # every pack lands in exactly one bucket
    with pytest.raises(ValueError):
      balanced_split(groups, 5)

  def test_no_gen_tokens_or_empty_rejected(self):
    with pytest.raises(ValueError):
      pack_trajectories([_traj(list(range(10)), 10)], seq_len=8)
    with pytest.raises(ValueError):
      EnvTrajectory(trajectory=[1, 2], is_gen_mask=[True, False], logprobs=[0.0])

  def test_pack_forward_matches_per_sample_forward(self):
    # segment isolation: each sample's response logprobs must be the same packed and alone
    model = _model()
    trajs = [_traj([1, 2, 3, 4, 5], 3, [-0.1, -0.2]), _traj([6, 7, 8], 2, [-0.3])]
    packs, _ = pack_trajectories(trajs, seq_len=8)
    p = packs[0]
    nll = token_logprobs(_forward(model, p.tokens.tolist(), packed=p), Tensor(p.labels)).numpy()
    offset = 0
    for t in trajs:
      alone = token_logprobs(_forward(model, t.trajectory), Tensor(np.array(t.trajectory[1:] + [0], np.int32))).numpy()
      gen = [i for i in range(len(t.trajectory)) if (t.is_gen_mask[1:] + [False])[i]]
      assert np.allclose(nll[offset + np.array(gen)], alone[gen], atol=1e-4)
      offset += len(t.trajectory)


class TestGAE:
  def test_matches_hand_computed_recursion(self):
    values = np.array([0.5, 1.0, 0.2], dtype=np.float32)
    rewards = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    adv, ret = compute_gae(values, rewards, lambd=0.5, gamma=1.0)
    assert np.allclose(adv, [0.3, -0.4, 0.8], atol=1e-6)
    assert np.allclose(ret, [0.8, 0.6, 1.0], atol=1e-6)
    assert np.allclose(ret, adv + values)

  def test_reward_lands_on_the_last_generated_token(self):
    packs, _ = pack_trajectories([_traj([10, 11, 20, 21], 2, reward=1.0), _traj([30, 40], 1, reward=0.5)], seq_len=8)
    p = packs[0]
    values = np.zeros(8, dtype=np.float32)
    values[p.gen_positions] = [0.5, 1.0, 0.2]
    adv, ret = response_gae(p, values, lambd=0.5, gamma=1.0)
    assert np.allclose(adv, [0.5, 0.0, 0.3], atol=1e-6)
    assert np.allclose(ret, [1.0, 1.0, 0.5], atol=1e-6)

  def test_normalization_is_global_with_a_std_floor(self):
    normed, mean, std = normalize_advantages([np.array([1.0, 2.0], np.float32), np.array([3.0, 4.0], np.float32)])
    cat = np.concatenate(normed)
    assert np.isclose(mean, 2.5) and np.isclose(cat.mean(), 0.0, atol=1e-6) and np.isclose(cat.std(), 1.0, atol=1e-6)
    flat, _, floor = normalize_advantages([np.array([5.0, 5.0], np.float32)])
    assert np.isclose(floor, 0.01) and np.allclose(flat[0], 0.0)

  def test_group_statistics_match_duplicated_data(self):
    class TwoCopies:
      size = 2
      def allreduce(self, x): return x * 2
    rng = np.random.default_rng(0)
    advs = [rng.standard_normal(7, dtype=np.float32), rng.standard_normal(3, dtype=np.float32)]
    local, mean, std = normalize_advantages(advs)
    grouped, gmean, gstd = normalize_advantages(advs, group=TwoCopies())
    # allreducing two identical ranks is z-scoring the data set twice: mean and std must not move
    assert np.isclose(gmean, mean) and np.isclose(gstd, std)
    for a, b in zip(local, grouped): assert np.allclose(a, b)


class TestTokenLogprobs:
  def test_matches_numpy_log_softmax(self):
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((1, 4, 6), dtype=np.float32)
    labels = np.array([5, 0, 3, 1], dtype=np.int32)
    lp = np.log(np.exp(logits) / np.exp(logits).sum(-1, keepdims=True))
    expected = np.take_along_axis(lp, labels[None, :, None], -1)[..., 0][0]
    got = token_logprobs(Tensor(logits), Tensor(labels)).numpy()
    assert np.allclose(got, expected, atol=1e-5)

  def test_temperature_scales_the_distribution(self):
    logits = np.array([[[1.0, 2.0, 3.0]]], dtype=np.float32)
    labels = Tensor(np.array([2], np.int32))
    hp = token_logprobs(Tensor(logits), labels, temperature=0.5).item()
    expected = logits[0, 0, 2] / 0.5 - np.log(np.exp(logits[0, 0] / 0.5).sum())
    assert np.isclose(hp, expected, rtol=1e-5)


class TestPPOActorLoss:
  def test_hand_computed_clipped_surrogate_and_kl(self):
    new = Tensor(np.log(np.array([2.0, 1.5, 3.0], np.float32)))
    loss, kl, clipfrac = ppo_actor_loss(new, Tensor(np.zeros(3, np.float32)), Tensor(np.ones(3, np.float32)),
                                        Tensor(np.zeros(3, np.float32)), Tensor(np.array([1.0, 1.0, 0.0], np.float32)))
    expected_kl = (np.log(2.0) + np.log(1.5)) / 2
    assert np.isclose(loss.item(), -1.2 + 0.05 * expected_kl, rtol=1e-5)
    assert np.isclose(kl.item(), expected_kl, rtol=1e-5)
    assert np.isclose(clipfrac.item(), 1.0)

  def test_negative_advantage_is_not_clipped_above(self):
    # A<0 and ratio>1+c: min(r*A, clamped*A) = r*A, so the gradient survives
    new = Tensor(np.log(np.array([2.0], np.float32)))
    loss, _, clipfrac = ppo_actor_loss(new, Tensor(np.zeros(1, np.float32)), Tensor(-np.ones(1, np.float32)),
                                       Tensor(np.zeros(1, np.float32)), Tensor(np.ones(1, np.float32)), ref_kl_loss_coeff=0.0)
    assert np.isclose(loss.item(), 2.0, rtol=1e-5) and np.isclose(clipfrac.item(), 1.0)
    assert np.isclose(loss.gradient(new)[0].item(), 2.0, rtol=1e-4)

  def test_masked_positions_get_no_gradient(self):
    new = Tensor(np.log(np.array([2.0, 1.5, 3.0], np.float32)))
    loss, _, _ = ppo_actor_loss(new, Tensor(np.zeros(3, np.float32)), Tensor(np.ones(3, np.float32)),
                                Tensor(np.zeros(3, np.float32)), Tensor(np.array([1.0, 1.0, 0.0], np.float32)))
    g = loss.gradient(new)[0].numpy()
    assert np.allclose(g[2], 0.0)
    # both live positions are clipped by the surrogate and only carry the KL term's gradient
    assert np.allclose(g[:2], 0.05 / 2, rtol=1e-4)


class TestCriticMSE:
  def test_masked_mean(self):
    values = Tensor(np.array([1.0, 2.0, 3.0], np.float32))
    loss = critic_mse(values, Tensor(np.array([1.0, 1.0, 1.0], np.float32)), Tensor(np.array([1.0, 1.0, 0.0], np.float32)))
    assert np.isclose(loss.item(), 0.5)
    assert np.allclose(loss.gradient(values)[0].numpy(), [0.0, 1.0, 0.0])


class TestValueHead:
  def test_critic_swaps_the_vocab_head(self):
    actor, critic = _model(), _model(value_head=True)
    _copy_weights(critic, actor)
    sd = get_state_dict(critic)
    assert "value_head" in sd and "output" not in sd
    assert np.allclose(sd["wqkv"].numpy(), get_state_dict(actor)["wqkv"].numpy())
    values = critic.values(Tensor(np.ones((1, 4), np.int32)), Tensor(np.arange(4, dtype=np.int32)),
                           Tensor(np.tril(np.ones((4, 4), bool))).reshape(1, 1, 4, 4))
    assert values.shape == (1, 4) and np.isfinite(values.numpy()).all()
    with pytest.raises(ValueError): actor.values(Tensor(np.ones((1, 4), np.int32)), Tensor(np.arange(4, dtype=np.int32)),
                                                 Tensor(np.tril(np.ones((4, 4), bool))).reshape(1, 1, 4, 4))
    with pytest.raises(ValueError): critic(Tensor(np.ones((1, 4), np.int32)), Tensor(np.arange(4, dtype=np.int32)),
                                           Tensor(np.tril(np.ones((4, 4), bool))).reshape(1, 1, 4, 4))


class TestSampler:
  def test_trajectory_shape_determinism_and_logprob_consistency(self):
    model = _model()
    sampler = LocalSampler(model, max_new_tokens=3)
    Tensor.manual_seed(0)
    traj = sampler.sample([1, 2])
    assert traj.trajectory[:2] == [1, 2] and traj.is_gen_mask == [False, False, True, True, True]
    assert len(traj.logprobs) == 3 and traj.prompt_len == 2
    Tensor.manual_seed(0)
    assert sampler.sample([1, 2]).trajectory == traj.trajectory
    # the first recorded logprob is the sampled token's log-softmax under the prompt forward
    lp = sampler._forward([1, 2])[0, -1].float().log_softmax(-1)
    assert np.isclose(traj.logprobs[0], lp[traj.trajectory[2]].item(), atol=1e-5)

  def test_stop_ids_ends_generation(self):
    model = _model()
    Tensor.manual_seed(1)
    first = LocalSampler(model, max_new_tokens=5).sample([4, 5]).trajectory[2]
    Tensor.manual_seed(1)
    traj = LocalSampler(model, max_new_tokens=5, stop_ids=(first,)).sample([4, 5])
    assert traj.trajectory == [4, 5, first]

  def test_max_context_caps_generation(self):
    traj = LocalSampler(_model(), max_new_tokens=5, max_context=4).sample([1, 2, 3])
    assert len(traj.trajectory) == 4 and sum(traj.is_gen_mask) == 1


def _eval_rewards(model, prompts, seed=1234):
  sampler = LocalSampler(model, max_new_tokens=2, max_context=16)
  Tensor.manual_seed(seed)
  return float(np.mean([1.0 if TARGET in t.trajectory[t.prompt_len:] else 0.0 for t in map(sampler.sample, prompts)]))


def _target_prob(model, prompts):
  probs = []
  for p in prompts:
    lp = _forward(model, p)[0, -1].float().log_softmax(-1)
    probs.append(float(lp[TARGET].exp().item()))
  return float(np.mean(probs))


PROMPTS = [[1, 5], [2, 6], [4, 1], [6, 2]]


class TestPPOTrainer:
  def test_warmup_holds_the_actor_then_actor_trains(self):
    actor, critic, reference = _model(), _model(value_head=True), _model()
    _copy_weights(critic, actor)
    _copy_weights(reference, actor)
    cfg = PPOConfig(seq_len=16, prompt_batch=2, max_new_tokens=2, critic_warmup_iters=2, actor_lr=1e-3, critic_lr=1e-3,
                    decay_steps=100, ref_kl_loss_coeff=0.0)
    trainer = PPOTrainer(actor, critic, reference, PROMPTS * 10, lambda t: 1.0 if TARGET in t.trajectory else 0.0, cfg)
    before = [p.numpy().copy() for p in trainer.actor_role.params]
    critic_before = [p.numpy().copy() for p in trainer.critic_role.params]
    m = trainer.step()
    assert m["actor_trained"] is False and m["actor_loss"] is None and np.isfinite(m["critic_loss"])
    assert all(np.array_equal(a, p.numpy()) for a, p in zip(before, trainer.actor_role.params))
    assert any(not np.allclose(a, p.numpy()) for a, p in zip(critic_before, trainer.critic_role.params))
    trainer.step()
    m = trainer.step()
    assert m["actor_trained"] is True and np.isfinite(m["actor_loss"]) and np.isfinite(m["kl"])
    assert any(not np.allclose(a, p.numpy()) for a, p in zip(before, trainer.actor_role.params))

  def test_policy_moves_toward_a_verifiable_reward(self):
    Tensor.manual_seed(0)
    actor, critic, reference = _model(), _model(value_head=True), _model()
    _copy_weights(critic, actor)
    _copy_weights(reference, actor)
    initial = _model()
    _copy_weights(initial, actor)
    cfg = PPOConfig(seq_len=16, prompt_batch=4, max_new_tokens=2, actor_lr=1e-2, critic_lr=1e-2, decay_steps=1000,
                    ref_kl_loss_coeff=0.0)
    reward_fn = lambda t: float(TARGET in t.trajectory[t.prompt_len:])
    trainer = PPOTrainer(actor, critic, reference, PROMPTS * 100, reward_fn, cfg)
    metrics = [trainer.step() for _ in range(30)]
    assert all(np.isfinite(m["reward_mean"]) and np.isfinite(m["critic_loss"]) and np.isfinite(m["actor_loss"]) for m in metrics)
    assert all(0.0 <= m["reward_mean"] <= 1.0 for m in metrics)
    prob_before, prob_after = _target_prob(initial, PROMPTS), _target_prob(actor, PROMPTS)
    assert prob_after > 1.2 * prob_before, f"target probability did not move: {prob_before:.4f} -> {prob_after:.4f}"
    reward_before, reward_after = _eval_rewards(initial, PROMPTS * 8), _eval_rewards(actor, PROMPTS * 8)
    assert reward_after > reward_before, f"eval reward did not improve: {reward_before:.3f} -> {reward_after:.3f}"
