import numpy as np
import pytest

from tinygrad import Tensor, dtypes

from extra.sft.dataloader import MixedPackedDataloader, block_causal_mask, pack_batch
from extra.sft.dataset import DataSourceFile, StepChatJsonDataset
from extra.sft.loss import masked_cross_entropy
from extra.sft.model import PackedTransformer
from extra.sft.nextable import DPMux
from extra.sft.packing import pack
from extra.sft.samplers import LoopedSequentialSampler, LoopedShuffleSampler, WeightedRandomSampler
from extra.sft.trainer import SFTConfig, SFTTrainer


def _piece(n, start=0, mask_from=None):
  tokens = np.arange(start, start + n, dtype=np.int32)
  loss_mask = np.zeros(n, dtype=np.float32)
  if mask_from is not None: loss_mask[mask_from:] = 1.0
  return {"tokens": tokens, "loss_mask": loss_mask}


class TestPacking:
  def test_packs_greedily_without_truncation(self):
    # sizes 3,3,2 into max_len 6 -> [0,1] and [2]
    r = pack([3, 3, 2], max_len=6, oversize_policy="drop")
    assert r.packed_sample_ranges == [(0, 2), (2, 1)]
    assert r.num_droped == 0

  def test_exact_fill_flushes(self):
    r = pack([2, 2], max_len=4, oversize_policy="drop")
    assert r.packed_sample_ranges == [(0, 2)]

  def test_oversize_drop_and_extend(self):
    assert pack([10], max_len=4, oversize_policy="drop").num_droped == 1
    assert pack([10], max_len=4, oversize_policy="drop").packed_sample_ranges == []
    ext = pack([10], max_len=4, oversize_policy="extend")
    assert ext.num_droped == 0 and ext.packed_sample_ranges == [(0, 1)]

  def test_every_sample_is_used_exactly_once(self):
    sizes = [5, 1, 7, 3, 2, 9, 4]
    r = pack(sizes, max_len=10, oversize_policy="drop")
    used = [i for start, count in r.packed_sample_ranges for i in range(start, start + count)]
    assert len(used) == len(set(used)) == len(sizes) - r.num_droped
    for start, count in r.packed_sample_ranges:
      assert sum(sizes[i] for i in range(start, start + count)) <= 10


class TestPackBatch:
  def test_shift_and_segments(self):
    b = pack_batch([_piece(4, mask_from=2), _piece(3, start=100)], seq_len=8)
    assert b["tokens"].shape == b["labels"].shape == b["loss_mask"].shape == (8,)
    assert list(b["cu_seqlens"]) == [0, 3, 5, 8]
    # labels are the next token within a piece, so piece 1 ends at token 3 and piece 2 starts at 100
    assert list(b["tokens"][:3]) == [0, 1, 2] and list(b["labels"][:3]) == [1, 2, 3]
    assert list(b["tokens"][3:5]) == [100, 101] and list(b["labels"][3:5]) == [101, 102]
    # loss_mask is shifted like labels: position i is trained when its target token i+1 is masked in
    assert list(b["loss_mask"][:3]) == [0, 1, 1]
    assert list(b["loss_mask"][3:5]) == [0, 0]
    assert list(b["position_id"]) == [0, 1, 2, 0, 1, 0, 1, 2]

  def test_padding_is_masked_out(self):
    b = pack_batch([_piece(4, mask_from=1)], seq_len=8)
    assert b["loss_mask"][3:].sum() == 0
    assert b["cu_seqlens"][-1] == 8

  def test_rejects_oversized_pack(self):
    with pytest.raises(ValueError): pack_batch([_piece(10)], seq_len=4)


class TestBlockCausalMask:
  def test_segments_do_not_leak(self):
    m = block_causal_mask(np.array([0, 3, 5], dtype=np.int32), 5)
    assert m[0].tolist() == [True, False, False, False, False]
    assert m[2].tolist() == [True, True, True, False, False]
    assert m[3].tolist() == [False, False, False, True, False]
    assert m[4].tolist() == [False, False, False, True, True]

  def test_every_row_has_a_valid_key(self):
    # a fully masked row would make softmax produce NaN
    cu = np.array([0, 2, 5], dtype=np.int32)
    assert block_causal_mask(cu, 5).any(axis=1).all()


class TestSamplers:
  def test_sequential_loops(self):
    s = LoopedSequentialSampler(3)
    assert [next(s) for _ in range(7)] == [0, 1, 2, 0, 1, 2, 0]

  def test_shuffle_is_a_permutation_per_epoch(self):
    s = LoopedShuffleSampler(size=5, base_seed=1234)
    first = [next(s) for _ in range(5)]
    second = [next(s) for _ in range(5)]
    assert sorted(first) == sorted(second) == list(range(5))
    assert first != second

  def test_shuffle_state_roundtrip(self):
    a, b = LoopedShuffleSampler(size=7, base_seed=99), LoopedShuffleSampler(size=7, base_seed=99)
    for _ in range(9): next(a)
    b.load_state_dict(a.state_dict())
    assert [next(a) for _ in range(20)] == [next(b) for _ in range(20)]

  def test_weighted_sampler_balances_by_weight(self):
    s = WeightedRandomSampler(size=2, weights=[1.0, 3.0])
    counts = np.zeros(2)
    for _ in range(400): counts[next(s)] += 1
    assert counts[1] > counts[0]


class TestDPMux:
  def test_ranks_see_disjoint_batches(self):
    base = MixedPackedDataloader([_FakeDataset(8)], [1.0], max_length=4, transform=lambda p: pack_batch(p, 4))
    a, b = DPMux(base, dp_size=2, dp_rank=0), DPMux(base, dp_size=2, dp_rank=1)
    seen_a, seen_b = [next(a)["tokens"].tolist() for _ in range(4)], [next(b)["tokens"].tolist() for _ in range(4)]
    assert seen_a != seen_b

  def test_dataloader_state_roundtrip(self):
    base = MixedPackedDataloader([_FakeDataset(8)], [1.0], max_length=4, transform=lambda p: pack_batch(p, 4))
    for _ in range(3): next(base)
    other = MixedPackedDataloader([_FakeDataset(8)], [1.0], max_length=4, transform=lambda p: pack_batch(p, 4))
    other.load_state_dict(base.state_dict())
    assert next(base)["tokens"].tolist() == next(other)["tokens"].tolist()


class _FakeDataset:
  def __init__(self, n): self.data = [_piece(5, start=i * 2, mask_from=2) for i in range(n)]
  def __len__(self): return len(self.data)
  def __getitem__(self, i): return self.data[i]
  def get_sample_sizes(self): return [len(x["tokens"]) for x in self.data]


class TestDataset:
  def test_reads_jsonl_and_rejects_bad_dialogs(self, tmp_path):
    f = tmp_path / "d.jsonl"
    f.write_text("\n".join([
      '{"conversations": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}',
      '{"conversations": [{"role": "user", "content": "hi"}]}',  # does not end on assistant
      '{"conversations": [{"role": "user", "content": "a"}, {"role": "assistant", "content": []}]}',  # empty assistant
    ]))
    ds = StepChatJsonDataset([DataSourceFile(str(f))], template=lambda d: {"tokens": np.zeros(4, np.int32), "loss_mask": np.zeros(4, np.float32)})
    assert len(ds) == 1

  def test_subsample_is_deterministic(self, tmp_path):
    rows = [{"conversations": [{"role": "user", "content": str(i)}, {"role": "assistant", "content": "x"}]} for i in range(20)]
    f = tmp_path / "d.json"
    f.write_text(__import__("json").dumps(rows))
    tpl = lambda d: {"tokens": np.zeros(4, np.int32), "loss_mask": np.zeros(4, np.float32),
                     "first": d["conversations"][0]["content"][0]["value"]}
    a = StepChatJsonDataset([DataSourceFile(str(f), subsample_rate=0.5)], template=tpl)
    b = StepChatJsonDataset([DataSourceFile(str(f), subsample_rate=0.5)], template=tpl)
    assert len(a) == 10 and [x["first"] for x in a.data] == [x["first"] for x in b.data]


class TestMaskedCrossEntropy:
  def test_matches_reference_on_unmasked(self):
    logits = Tensor(np.random.randn(1, 5, 7).astype(np.float32))
    labels = Tensor(np.random.randint(0, 7, (1, 5)).astype(np.int32))
    ref = -np.log(np.exp(logits.numpy()) / np.exp(logits.numpy()).sum(-1, keepdims=True))
    expected = np.take_along_axis(ref, labels.numpy()[..., None], -1)[..., 0].mean()
    assert np.isclose(masked_cross_entropy(logits, labels, Tensor.ones(1, 5)).item(), expected, rtol=1e-5)

  def test_masked_positions_are_excluded_from_the_mean(self):
    logits = Tensor(np.zeros((1, 4, 3), dtype=np.float32))
    labels = Tensor(np.array([[0, 0, 0, 0]], dtype=np.int32))
    full = masked_cross_entropy(logits, labels, Tensor.ones(1, 4)).item()
    half = masked_cross_entropy(logits, labels, Tensor([[1.0, 1.0, 0.0, 0.0]])).item()
    assert np.isclose(full, half)  # uniform logits give the same per-token loss, so only the denominator differs

  def test_gradients_skip_masked_positions(self):
    logits = Tensor(np.random.randn(1, 4, 3).astype(np.float32))
    labels = Tensor(np.zeros((1, 4), dtype=np.int32))
    mask = Tensor([[1.0, 1.0, 0.0, 0.0]])
    g = masked_cross_entropy(logits, labels, mask).gradient(logits)[0].numpy()
    assert np.allclose(g[0, 2:], 0) and not np.allclose(g[0, :2], 0)


class TestPackedTransformer:
  def test_forward_shape_and_segment_isolation(self):
    model = PackedTransformer(dim=32, hidden_dim=64, n_heads=4, n_layers=2, norm_eps=1e-5, vocab_size=37, max_context=16, dtype=dtypes.float32)
    b = pack_batch([_piece(4), _piece(4, start=20)], seq_len=8)
    tokens, pos = Tensor(b["tokens"]).reshape(1, -1), Tensor(b["position_id"])
    mask = Tensor(block_causal_mask(b["cu_seqlens"], 8)).reshape(1, 1, 8, 8)
    out = model(tokens, pos, mask)
    assert out.shape == (1, 8, 37)
    # changing the second segment must not move the first segment's logits
    b2 = dict(b, tokens=b["tokens"].copy())
    b2["tokens"][4:] = 30
    out2 = model(Tensor(b2["tokens"]).reshape(1, -1), pos, mask)
    assert np.allclose(out.numpy()[0, :4], out2.numpy()[0, :4], atol=1e-4)


class TestSFTTrainer:
  def test_single_step_runs_and_updates_params(self):
    model = PackedTransformer(dim=32, hidden_dim=64, n_heads=4, n_layers=2, norm_eps=1e-5, vocab_size=37, max_context=16, dtype=dtypes.float32)
    dl = MixedPackedDataloader([_FakeDataset(8)], [1.0], max_length=8, transform=lambda p: pack_batch(p, 8))
    trainer = SFTTrainer(model, dl, SFTConfig(seq_len=8, grad_acc=2, lr=1e-3, warmup_steps=1, decay_steps=10))
    before = [p.numpy().copy() for p in trainer.params]
    m = trainer.step()
    assert np.isfinite(m["loss"]) and np.isfinite(m["grad_norm"]) and m["grad_norm"] > 0
    assert any(not np.allclose(a, b.numpy()) for a, b in zip(before, trainer.params))

  def test_grad_buffers_are_zeroed_between_steps(self):
    model = PackedTransformer(dim=32, hidden_dim=64, n_heads=4, n_layers=2, norm_eps=1e-5, vocab_size=37, max_context=16, dtype=dtypes.float32)
    dl = MixedPackedDataloader([_FakeDataset(8)], [1.0], max_length=8, transform=lambda p: pack_batch(p, 8))
    trainer = SFTTrainer(model, dl, SFTConfig(seq_len=8, grad_acc=1, lr=1e-3, warmup_steps=1, decay_steps=10))
    trainer.step()
    assert all(np.allclose(g.numpy(), 0) for g in trainer.grads)

  def test_checkpoint_roundtrip(self, tmp_path):
    model = PackedTransformer(dim=32, hidden_dim=64, n_heads=4, n_layers=2, norm_eps=1e-5, vocab_size=37, max_context=16, dtype=dtypes.float32)
    dl = MixedPackedDataloader([_FakeDataset(8)], [1.0], max_length=8, transform=lambda p: pack_batch(p, 8))
    trainer = SFTTrainer(model, dl, SFTConfig(seq_len=8, lr=1e-3, warmup_steps=1, decay_steps=10))
    trainer.step()
    trainer.save(str(tmp_path / "m.safe"))
    saved = [p.numpy().copy() for p in trainer.params]
    for p in trainer.params: p.assign(p.zeros_like()).realize()
    trainer.load(str(tmp_path / "m.safe"))
    assert all(np.allclose(a, p.numpy()) for a, p in zip(saved, trainer.params))


CHAT_TEMPLATE = """{% for m in messages %}<|im_start|>{{ m['role'] }}
{{ m['content'] }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""


def _toy_tokenizer():
  from tinygrad.llm.tokenizer import SimpleTokenizer
  # SimpleTokenizer maps each vocab string through its own byte decoder, so build one entry per byte
  bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
  byte_decoder = {chr(b): b for b in bs} | {chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in bs)}
  normal = {c: i for i, c in enumerate(byte_decoder)}
  special = {"<|im_start|>": 300, "<|im_end|>": 301}
  return SimpleTokenizer(normal, special, "qwen2", bos_id=None, add_bos=False, eos_id=301, chat_template=CHAT_TEMPLATE)


class TestChatTemplate:
  def test_loss_mask_covers_only_assistant_turns(self):
    from extra.sft.chat_template import ChatTemplate
    tpl = ChatTemplate(_toy_tokenizer())
    dialog = {"conversations": [
      {"role": "system", "content": [{"type": "text", "value": "S"}], "loss_mask": 1},
      {"role": "user", "content": [{"type": "text", "value": "U"}], "loss_mask": 1},
      {"role": "assistant", "content": [{"type": "text", "value": "A"}], "loss_mask": 1},
    ]}
    out = tpl(dialog)
    assert out["tokens"].dtype == np.int32 and out["loss_mask"].shape == out["tokens"].shape
    # everything up to the end of the user turn is prompt, only the assistant span is trained
    assert out["loss_mask"][0] == 0
    assert out["loss_mask"][-1] == 1
    assert 0 < out["loss_mask"].sum() < len(out["loss_mask"])

  def test_loss_mask_zero_disables_a_turn(self):
    from extra.sft.chat_template import ChatTemplate
    tpl = ChatTemplate(_toy_tokenizer())
    def dialog(mask):
      return {"conversations": [
        {"role": "user", "content": [{"type": "text", "value": "U"}], "loss_mask": 1},
        {"role": "assistant", "content": [{"type": "text", "value": "A"}], "loss_mask": mask},
      ]}
    assert tpl(dialog(0))["loss_mask"].sum() == 0
    assert tpl(dialog(1))["loss_mask"].sum() > 0

  def test_mask_aligns_with_the_rendered_text(self):
    from extra.sft.chat_template import ChatTemplate
    tok = _toy_tokenizer()
    tpl = ChatTemplate(tok)
    dialog = {"conversations": [
      {"role": "user", "content": [{"type": "text", "value": "question"}], "loss_mask": 1},
      {"role": "assistant", "content": [{"type": "text", "value": "answer"}], "loss_mask": 1},
    ]}
    out = tpl(dialog)
    trained = tok.decode([t for t, m in zip(out["tokens"], out["loss_mask"]) if m == 1])
    assert "answer" in trained and "question" not in trained

  def test_rejects_dialog_without_user_turn(self):
    from extra.sft.chat_template import ChatTemplate
    tpl = ChatTemplate(_toy_tokenizer())
    with pytest.raises(ValueError):
      tpl({"conversations": [{"role": "system", "content": "S"}, {"role": "assistant", "content": "A"}]})


class TestOverfit:
  def test_loss_decreases_on_a_repeated_batch(self):
    model = PackedTransformer(dim=64, hidden_dim=128, n_heads=4, n_layers=2, norm_eps=1e-5, vocab_size=64, max_context=32, dtype=dtypes.float32)
    batch = pack_batch([_piece(6, mask_from=3), _piece(6, start=20, mask_from=3)], seq_len=12)

    class Repeat:
      def __next__(self): return batch

    trainer = SFTTrainer(model, Repeat(), SFTConfig(seq_len=12, lr=3e-3, warmup_steps=1, decay_steps=100))
    first = trainer.step()["loss"]
    for _ in range(25): last = trainer.step()["loss"]
    assert last < first * 0.3, f"loss did not drop: {first:.4f} -> {last:.4f}"
