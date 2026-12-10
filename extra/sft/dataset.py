"""StepChat json/jsonl dataset.

Ported from SteptronOss `steptronoss/data/datasets/stepchat_dataset.py`. Unlike the original, the chat
template is applied once at load time so the packed dataloader can read token lengths without
re-tokenizing every sample.
"""
import json
import random
from dataclasses import dataclass
from typing import Any, Callable, Literal, TypedDict

VALID_MESSAGE_CONTENT_TYPES = {"text", "call", "token"}


class JSONMessage(TypedDict):
  role: str
  content: str
  name: str
  loss_mask: Literal[0, 1] | None
  ground_truth: Any | None


class JSONSample(TypedDict):
  conversations: list[JSONMessage]
  images: list[str] | None


class StepChatSampleFormatError(TypeError, ValueError):
  """Raised when a StepChat sample does not match the expected mapping shape."""


@dataclass
class DataSourceFile:
  path: str
  subsample_rate: float = 1.0

  def __post_init__(self):
    if not self.path:
      raise ValueError("DataSourceFile 'path' cannot be empty.")
    if not (0.0 < self.subsample_rate <= 1.0):
      raise ValueError(f"DataSourceFile 'subsample_rate' must be in the range (0.0, 1.0]. Got: {self.subsample_rate}")


def _load_raw(path: str) -> list[dict]:
  with open(path, "r", encoding="utf-8") as f:
    head = f.read(1)
    while head and head.isspace():
      head = f.read(1)
    if not head:
      raise ValueError(f"empty json file: {path}")
    f.seek(0)
    if head == "[":
      raw = json.load(f)
      if not isinstance(raw, list):
        raise TypeError(f"StepChat json file must be a top-level list of samples: {path}")
      return raw
    return [json.loads(line) for line in f if line.strip()]


class StepChatJsonDataset:
  """Dataset for the StepChat json format, where a dialog is formatted like ChatML."""

  def __init__(self, filelist: list[DataSourceFile], template: Callable | None = None):
    self.filelist = filelist
    self.template = template
    self.data: list[dict] = []
    self.valid_dialog_nums_per_file: dict[str, int] = {}
    self._read_from_file(filelist)

  def __len__(self):
    return len(self.data)

  def __getitem__(self, idx: int) -> dict:
    return self.data[idx]

  def get_sample_sizes(self) -> list[int]:
    return [len(x["tokens"]) for x in self.data]

  def _read_from_file(self, filelist: list[DataSourceFile]) -> None:
    for source in filelist:
      raw_dialogs = _load_raw(source.path)
      if 0.0 < source.subsample_rate < 1.0:
        origin_len = len(raw_dialogs)
        raw_dialogs = random.Random(1234).sample(raw_dialogs, int(origin_len * source.subsample_rate))
      valid = 0
      for idx, raw in enumerate(raw_dialogs):
        try:
          dialog = self.convert_dialog(raw, source.path)
        except (StepChatSampleFormatError, ValueError, KeyError, TypeError) as e:
          print(f"Invalid dialog ({e}) from {source.path}: {idx}")
          continue
        err = self.check_error(dialog)
        if err is not None:
          print(f"Invalid dialog ({err}) from {source.path}: {idx}")
          continue
        self.data.append(self.template(dialog) if self.template else dialog)
        valid += 1
      self.valid_dialog_nums_per_file[source.path] = valid

  @classmethod
  def convert_content_part(cls, p: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(p, str):
      return {"type": "text", "value": p}
    if not isinstance(p.get("type"), str) or not isinstance(p.get("value"), str):
      raise ValueError(f"Invalid content message part: {p}")
    if p["type"] not in VALID_MESSAGE_CONTENT_TYPES:
      raise ValueError(f"Invalid content message part type: {p['type']}")
    part = {"type": p["type"], "value": p["value"]}
    if "loss_mask" in p:
      if int(p["loss_mask"]) not in (0, 1):
        raise ValueError(f"Invalid content message part loss_mask: {p}")
      part["loss_mask"] = int(p["loss_mask"])
    return part

  @classmethod
  def convert_message_item(cls, item: JSONMessage) -> list[dict[str, Any]]:
    content = item["value"] if "content" not in item else item["content"]  # "value" for backward compatibility
    if not isinstance(content, list):
      content = [content]
    return [cls.convert_content_part(c) for c in content if c is not None]

  @classmethod
  def convert_dialog(cls, raw_dialog: JSONSample, f_path: str = "") -> dict:
    if not isinstance(raw_dialog, dict):
      raise StepChatSampleFormatError(f"StepChat sample must be a dict with 'conversations' list: {type(raw_dialog)}")
    if not isinstance(raw_dialog.get("conversations"), list):
      raise ValueError(f"StepChat sample must contain a 'conversations' list: {f_path}")

    def get_tool_schemas(item: JSONMessage) -> list[dict] | None:
      return item.get("tools") or item.get("tool_schemas")

    return {
      "conversations": [
        {
          "role": item["role"].lower(),
          "content": cls.convert_message_item(item),
          "name": (item.get("name", "") or "").strip(),
          "loss_mask": item.get("loss_mask", 1),
          "ground_truth": item.get("ground_truth"),
          "tool_calls": item.get("tool_calls"),
          "reasoning_content": item.get("reasoning_content"),
          "tool_schemas": get_tool_schemas(item),
        }
        for item in raw_dialog["conversations"]
      ],
      "images": raw_dialog.get("images"),
    }

  @classmethod
  def check_error(cls, dialog: dict) -> str | None:
    conversations = dialog["conversations"]
    if len(conversations) < 2:
      return "less than 2 msgs"
    for msg in conversations:
      if msg["name"] and "\n" in msg["name"]:
        return "name contains newline"
      if msg["role"] == "assistant" and not msg["content"] and not msg["tool_calls"]:
        return "empty or invalid content and toolcall"
    if conversations[-1]["role"] != "assistant":
      return "the last message is not assistant"
    return None
