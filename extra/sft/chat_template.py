"""Chat template that renders a dialog and derives a per-token loss mask.

Ported from SteptronOss `steptronoss/data/chat_templates/text_template.py`, retargeted at
`tinygrad.llm.tokenizer.SimpleTokenizer` instead of a HF tokenizer. The loss mask is derived by
tokenizing growing prefixes of the conversation and marking the spans that belong to assistant
turns with `loss_mask == 1`.
"""
import json
import re
import time

import numpy as np

from tinygrad.llm.tokenizer import SimpleTokenizer


def _build_env():
  import jinja2
  # {% generation %} only marks training spans, keep it as a plain block
  env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
  env.filters['tojson'] = lambda obj, **kwargs: json.dumps(obj, **kwargs)  # jinja2's tojson escapes <>& for HTML safety
  env.filters['fromjson'] = json.loads
  env.globals['raise_exception'] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
  env.globals['strftime_now'] = lambda fmt: time.strftime(fmt)
  return env


def _normalize(messages: list[dict]) -> list[dict]:
  """Flatten StepChat content parts into the plain string a jinja chat template expects."""
  out = []
  for m in messages:
    content = m.get("content")
    if isinstance(content, list):
      content = "".join(p["value"] for p in content if p.get("type") == "text")
    out.append({**m, "content": content or ""})
  return out


class ChatTemplate:
  def __init__(self, tokenizer: SimpleTokenizer, chat_template: str | None = None):
    self.tokenizer = tokenizer
    self._template = None
    if (ct := chat_template if chat_template is not None else tokenizer.chat_template) is not None:
      ct = re.sub(r"(\{%-?\s*)(end)?generation\b", lambda m: m[1] + ("endif" if m[2] else "if true"), ct)
      env = _build_env()
      env.globals['bos_token'] = tokenizer.decode([tokenizer.bos_id]) if tokenizer.bos_id is not None else ""
      env.globals['eos_token'] = tokenizer.decode([tokenizer.eos_id])
      self._template = env.from_string(ct)
    if self._template is None:
      raise ValueError("no chat template available: pass chat_template= or use a tokenizer that carries one")

  def render(self, messages: list[dict], tools=None, add_generation_prompt: bool = True) -> str:
    kwargs = dict(messages=_normalize(messages), add_generation_prompt=add_generation_prompt)
    if tools: kwargs['tools'] = tools
    return self._template.render(**kwargs)

  def apply_chat_template(self, messages: list[dict], tokenize: bool = True, tools=None) -> list[int] | str:
    add_generation_prompt = messages[-1]["role"] != "assistant"
    rendered = self.render(messages, tools=tools, add_generation_prompt=add_generation_prompt)
    return self.tokenizer.encode(rendered) if tokenize else rendered

  def __call__(self, dialog: dict) -> dict:
    data = dialog["conversations"]
    assert data[-1]["role"] == "assistant"
    tool_schemas = data[0].get("tool_schemas")

    all_tokens = self.apply_chat_template(data, tokenize=True, tools=tool_schemas)

    last_user_idx = -1
    for i in range(len(data) - 1, -1, -1):
      if data[i]["role"] == "user":
        last_user_idx = i
        break
    if last_user_idx == -1:
      raise ValueError("No user turn found in dialog data. This indicates problematic data.")

    loss_mask = np.zeros(len(all_tokens), dtype=np.float16)
    current_pos = len(self.apply_chat_template(data[:last_user_idx + 1], tokenize=True, tools=tool_schemas))
    for i in range(last_user_idx + 1, len(data)):
      tokens_up_to_current = self.apply_chat_template(data[:i + 1], tokenize=True, tools=tool_schemas)
      if data[i]["role"] == "assistant" and data[i]["loss_mask"] == 1.0:
        loss_mask[current_pos:len(tokens_up_to_current)] = 1.0
      current_pos = len(tokens_up_to_current)

    return {"tokens": np.asarray(all_tokens, dtype=np.int32), "loss_mask": loss_mask}
