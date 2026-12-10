from abc import ABCMeta, abstractmethod
from collections.abc import Callable, Iterator
from typing import Any

# Alias for items yielded by Nextable implementations.
DataItem = object


class Nextable(metaclass=ABCMeta):
  """Abstract iterator that can save and restore its progress."""

  def __iter__(self) -> Iterator[DataItem]:
    return self

  @abstractmethod
  def __next__(self) -> DataItem:
    raise NotImplementedError

  @abstractmethod
  def state_dict(self) -> dict[str, Any]:
    raise NotImplementedError

  @abstractmethod
  def load_state_dict(self, state_dict: dict[str, Any]) -> None:
    raise NotImplementedError

  @classmethod
  def __subclasshook__(cls, __subclass: type) -> bool:
    def has_callable(obj: Any, name: str) -> bool:
      return hasattr(obj, name) and isinstance(getattr(obj, name), Callable)

    return (has_callable(__subclass, "__next__") and has_callable(__subclass, "state_dict")
            and has_callable(__subclass, "load_state_dict"))


class SlowFastNextable(Nextable):
  """Iterator that separates fast state updates from slow work."""

  def fast_step(self) -> None:
    raise NotImplementedError

  def __next__(self) -> DataItem:
    self.fast_step()
    raise NotImplementedError


class LazyUpdateNextable(SlowFastNextable):
  def get(self) -> DataItem:
    raise NotImplementedError

  def update(self) -> None:
    raise NotImplementedError

  def fast_step(self) -> None:
    self.update()

  def __next__(self) -> DataItem:
    data = self.get()
    self.update()
    return data


class DPMux(SlowFastNextable):
  def __init__(self, slowfast: SlowFastNextable, dp_size=1, dp_rank=0):
    assert isinstance(slowfast, SlowFastNextable), "SlowFastNextable Required!"
    self.nextable = slowfast

    self.dp_size = dp_size
    self.dp_rank = dp_rank

  def fast_step(self):
    for _i in range(self.dp_size):
      self.nextable.fast_step()

  def __next__(self):
    for i in range(self.dp_size):
      if i == self.dp_rank:
        my_batch = next(self.nextable)
      else:
        self.nextable.fast_step()
    return my_batch

  def __len__(self):
    return len(self.nextable)

  def state_dict(self):
    return self.nextable.state_dict()

  def load_state_dict(self, state):
    self.nextable.load_state_dict(state)
