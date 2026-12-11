"""RLVR/PPO trainer, single process.

Ported from SteptronOss `steptronoss/core/trainers/ppo_trainer.py:train_step` and
`playground/rlvr/qwen3_1p5b_rlvr_math.py:RLVRTrainerConfig`: roll out one sample per prompt, score it with a
rule-based reward, pack the trajectories, run the reference model for the KL anchor and the critic for
pre-update values, compute per-sample GAE, z-score the advantages globally over the iteration, then run
critic epochs of the return MSE followed by actor epochs of the clipped surrogate. The critic warms up for
`critic_warmup_iters` steps before the actor takes its first update; actor and critic keep separate
optimizers and schedules.

The generation backend is StepTron's vLLM/redis/flow-controller stack; here `LocalSampler` fills that role.
`old_logprobs` for the PPO ratio are the sampler's own logprobs (Steptron's demo falls back to zeros when the
sampler did not record them -- a known flaw this port does not repeat). The critic must start from the
actor's transformer weights, copied INTO the critic's own buffers (`param.assign`, as a checkpoint load
does). `load_state_dict` would `replace` the critic's params with the actor's buffers, and the critic's
in-place updates would then write through into the actor. The value head keeps its own tiny init.
Model-parallel actors (tp/ep groups) go through `SFTTrainer`'s norm branch instead and are rejected here.
"""
import time
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
from tinygrad import Tensor

from examples.mlperf.lr_schedulers import CosineAnnealingLRWithWarmup
from examples.mlperf.optim import GradAccClipAdamW, clip_grads
from extra.rl.data import EnvTrajectory, PackedPPO, pack_trajectories
from extra.rl.math import critic_mse, normalize_advantages, ppo_actor_loss, response_gae, token_logprobs
from extra.rl.sampler import LocalSampler
from extra.sft.dataloader import block_causal_mask
from tinygrad.nn.state import get_parameters


@dataclass
class PPOConfig:
  seq_len: int
  prompt_batch: int = 4
  max_new_tokens: int = 8
  temperature: float = 1.0
  ppo_clip: float = 0.2
  ref_kl_loss_coeff: float = 0.05
  sample_kl_loss_coeff: float = 0.0
  advantage_clip_min: float = -5.0
  advantage_clip_max: float = 4.5
  ppo_actor_lambda: float = 0.95
  ppo_gae_gamma: float = 1.0
  actor_epoch: int = 1
  critic_epoch: int = 1
  critic_warmup_iters: int = 0
  actor_lr: float = 1e-5
  critic_lr: float = 1e-5
  actor_clip_norm: float = 1.0
  critic_clip_norm: float = 1.0
  weight_decay: float = 0.0
  min_lr: float = 1e-6
  warmup_steps: int = 1
  decay_steps: int = 1000
  std_floor: float = 0.01


class _Role:
  """One trainable model with its own grad buffers, optimizer and schedule."""
  def __init__(self, model, *, lr: float, min_lr: float, warmup_steps: int, decay_steps: int, clip_norm: float,
               weight_decay: float):
    if getattr(model, "tp", None) is not None:
      raise NotImplementedError("the ppo trainer runs a plain model, model parallelism goes through SFTTrainer")
    # fused=False: fstep feeds per-parameter grads, and the fused path builds a single flat state tensor instead
    self.optim = GradAccClipAdamW(get_parameters(model), lr=lr, grad_acc=1, clip_norm=clip_norm,
                                  weight_decay=weight_decay, fused=False)
    self.scheduler = CosineAnnealingLRWithWarmup(self.optim, lr, min_lr, warmup_steps, decay_steps)
    self.params = self.optim.params
    self.grads = [p.zeros_like().contiguous() for p in self.params]
    Tensor.realize(*self.params, *self.grads)

  def accumulate(self, loss: Tensor) -> None:
    for g, new_g in zip(self.grads, loss.gradient(*self.params)): g.assign(g + new_g.cast(g.dtype))
    loss.realize(*self.grads)

  def step(self) -> tuple[float, float]:
    """One optimizer step over the accumulated pack. Returns (grad_norm, lr)."""
    grad_norm = clip_grads(self.grads, 1, self.optim.clip_norm)
    self.optim.fstep(self.grads, grad_norm)
    self.scheduler.step()
    for g in self.grads: g.assign(0)
    grad_norm_cpu, lr_cpu = grad_norm.float().to("CPU"), self.optim.lr.float().to("CPU")
    Tensor.realize(grad_norm_cpu, lr_cpu, *self.grads)
    return grad_norm_cpu.item(), lr_cpu.item()


@dataclass
class _PackBatch:
  """Tensors of one pack plus the per-position constants the losses read."""
  tokens: Tensor
  labels: Tensor
  position_id: Tensor
  attn_mask: Tensor
  mask: Tensor                 # float 0/1 over the response positions
  old_logprobs: np.ndarray     # (S,) sampler logprobs at the response positions
  ref_logprobs: np.ndarray     # (S,) reference logprobs at the response positions
  advantages: np.ndarray       # (S,) globally normalized advantages at the response positions
  returns: np.ndarray          # (S,) GAE returns at the response positions


class PPOTrainer:
  def __init__(self, actor, critic, reference, prompts: Iterable[list[int]],
               reward_fn: Callable[[EnvTrajectory], float], cfg: PPOConfig):
    self.cfg = cfg
    self.actor, self.critic, self.reference = actor, critic, reference
    if getattr(critic, "value_head", None) is None: raise ValueError("the critic must be built with value_head=True")
    if getattr(critic, "ep", None) is not None: raise NotImplementedError("the ppo trainer runs a plain critic")
    if cfg.seq_len > getattr(actor, "max_context", cfg.seq_len):
      raise ValueError(f"seq_len {cfg.seq_len} exceeds the model's max_context {actor.max_context}")
    self.sampler = LocalSampler(actor, cfg.max_new_tokens, cfg.temperature, max_context=getattr(actor, "max_context", None))
    self.prompts = iter(prompts)
    self.reward_fn = reward_fn
    self.actor_role = _Role(actor, lr=cfg.actor_lr, min_lr=cfg.min_lr, warmup_steps=cfg.warmup_steps,
                            decay_steps=cfg.decay_steps, clip_norm=cfg.actor_clip_norm, weight_decay=cfg.weight_decay)
    self.critic_role = _Role(critic, lr=cfg.critic_lr, min_lr=cfg.min_lr, warmup_steps=cfg.warmup_steps,
                             decay_steps=cfg.decay_steps, clip_norm=cfg.critic_clip_norm, weight_decay=cfg.weight_decay)
    self.iteration = 0

  def rollout(self) -> list[EnvTrajectory]:
    trajs = []
    for _ in range(self.cfg.prompt_batch):
      traj = self.sampler.sample(next(self.prompts))
      traj.raw_reward = float(self.reward_fn(traj))
      trajs.append(traj)
    return trajs

  def _batch(self, packed: PackedPPO) -> _PackBatch:
    seq_len = packed.seq_len
    gen = packed.gen_positions
    old = np.zeros(seq_len, dtype=np.float32)
    old[gen] = packed.logprobs
    return _PackBatch(
      tokens=Tensor(packed.tokens).reshape(1, -1), labels=Tensor(packed.labels), position_id=Tensor(packed.position_id),
      attn_mask=Tensor(block_causal_mask(packed.cu_seqlens, seq_len)).reshape(1, 1, seq_len, seq_len),
      mask=Tensor(packed.gen_mask.astype(np.float32)), old_logprobs=old,
      ref_logprobs=np.zeros(seq_len, dtype=np.float32), advantages=np.zeros(seq_len, dtype=np.float32),
      returns=np.zeros(seq_len, dtype=np.float32))

  def _prepare(self, packed: PackedPPO, batch: _PackBatch) -> None:
    """Reference logprobs and pre-update critic values, then per-sample GAE spread back to positions."""
    cfg, gen = self.cfg, packed.gen_positions
    ref_lp = token_logprobs(self.reference(batch.tokens, batch.position_id, batch.attn_mask), batch.labels, cfg.temperature)
    values = self.critic.values(batch.tokens, batch.position_id, batch.attn_mask)[0]
    ref_np = ref_lp.detach().float().numpy()
    adv, ret = response_gae(packed, values.detach().float().numpy(), cfg.ppo_actor_lambda, cfg.ppo_gae_gamma)
    batch.ref_logprobs[gen] = ref_np[gen]
    batch.advantages[gen] = adv
    batch.returns[gen] = ret

  def _actor_step(self, batch: _PackBatch) -> tuple[float, float, float, float, float]:
    cfg = self.cfg
    new_lp = token_logprobs(self.actor(batch.tokens, batch.position_id, batch.attn_mask), batch.labels, cfg.temperature)
    loss, kl, clipfrac = ppo_actor_loss(new_lp, Tensor(batch.old_logprobs), Tensor(batch.advantages),
                                        Tensor(batch.ref_logprobs), batch.mask, ppo_clip=cfg.ppo_clip,
                                        advantage_clip=(cfg.advantage_clip_min, cfg.advantage_clip_max),
                                        ref_kl_loss_coeff=cfg.ref_kl_loss_coeff, sample_kl_coeff=cfg.sample_kl_loss_coeff)
    self.actor_role.accumulate(loss)
    grad_norm, lr = self.actor_role.step()
    return loss.float().item(), kl.float().item(), clipfrac.float().item(), grad_norm, lr

  def _critic_step(self, batch: _PackBatch) -> tuple[float, float, float]:
    values = self.critic.values(batch.tokens, batch.position_id, batch.attn_mask)[0]
    loss = critic_mse(values, Tensor(batch.returns), batch.mask)
    self.critic_role.accumulate(loss)
    grad_norm, lr = self.critic_role.step()
    return loss.float().item(), grad_norm, lr

  def step(self) -> dict[str, float | int | None]:
    """One iteration: fresh rollouts, one critic pass, critic epochs, then actor epochs. Returns metrics."""
    st = time.perf_counter()
    cfg = self.cfg
    trajs = self.rollout()
    packs, dropped = pack_trajectories(trajs, cfg.seq_len)
    batches = [self._batch(p) for p in packs]
    for packed, batch in zip(packs, batches): self._prepare(packed, batch)
    adv_norm, adv_mean, adv_std = normalize_advantages([b.advantages[p.gen_positions] for b, p in zip(batches, packs)],
                                                       cfg.std_floor)
    for batch, packed, adv in zip(batches, packs, adv_norm): batch.advantages[packed.gen_positions] = adv

    critic_losses, critic_norms, critic_lrs = [], [], []
    for _ in range(cfg.critic_epoch):
      for batch in batches:
        loss, grad_norm, lr = self._critic_step(batch)
        critic_losses.append(loss)
        critic_norms.append(grad_norm)
        critic_lrs.append(lr)

    train_actor = self.iteration >= cfg.critic_warmup_iters
    actor_losses, kls, clipfracs, actor_norms, actor_lrs = [], [], [], [], []
    if train_actor:
      for _ in range(cfg.actor_epoch):
        for batch in batches:
          loss, kl, clipfrac, grad_norm, lr = self._actor_step(batch)
          actor_losses.append(loss)
          kls.append(kl)
          clipfracs.append(clipfrac)
          actor_norms.append(grad_norm)
          actor_lrs.append(lr)

    self.iteration += 1
    rewards = np.asarray([t.raw_reward for t in trajs])
    metrics = {
      "step": self.iteration, "num_samples": len(trajs), "num_packs": len(packs), "num_dropped": dropped,
      "reward_mean": float(rewards.mean()), "reward_max": float(rewards.max()), "reward_min": float(rewards.min()),
      "response_len": float(np.mean([sum(t.is_gen_mask) for t in trajs])),
      "adv_std": adv_std, "adv_mean": adv_mean,
      "critic_loss": float(np.mean(critic_losses)), "critic_grad_norm": float(np.mean(critic_norms)),
      "critic_lr": float(np.mean(critic_lrs)),
      "actor_trained": train_actor,
      "actor_loss": float(np.mean(actor_losses)) if actor_losses else None,
      "kl": float(np.mean(kls)) if kls else None,
      "clipfrac": float(np.mean(clipfracs)) if clipfracs else None,
      "actor_grad_norm": float(np.mean(actor_norms)) if actor_norms else None,
      "actor_lr": float(np.mean(actor_lrs)) if actor_lrs else None,
      "step_time": time.perf_counter() - st,
    }
    return metrics
