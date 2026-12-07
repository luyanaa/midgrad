import unittest

from tinygrad import Context, Device
from tinygrad.renderer.llvmir import CPULLVMRenderer
from tinygrad.helpers import Target
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import KernelInfo, Ops, UOp
from tinygrad.plan import (
  CompiledDeviceRuntime, DevicePlan, DmaOp, KernelTask, LocalBuffer, LockOp, TargetProfile, run_plan,
)


def write_body(name):
  out = UOp.param(0, dtypes.int32, (4,))
  i = UOp.range(4, 0)
  return out[i].store(i.cast(dtypes.int32) + 1).end(i).sink(arg=KernelInfo(name=name, opts_to_apply=()))


def make_plan(lock=False):
  dmas = [DmaOp(2, "l", "out", 16, tag=7, deps=(1,))]
  locks = []
  deps = (2,)
  if lock:
    locks.append(LockOp(3, "wait", lock_id=7, deps=(2,)))
    deps = (3,)
  dmas.append(DmaOp(4 if lock else 3, "out", "copy", 16, deps=deps))
  return DevicePlan(
    target=TargetProfile(device="CPU", local_memory=1 << 20),
    buffers=[
      LocalBuffer("l", dtypes.int32, (4,)),
      LocalBuffer("out", dtypes.int32, (4,), AddrSpace.GLOBAL),
      LocalBuffer("copy", dtypes.int32, (4,), AddrSpace.GLOBAL),
    ],
    dmas=dmas,
    locks=locks,
    kernels=[KernelTask(1, "k", body=write_body("k"), bufs=("l",))],
  )


def buffer_values(linked):
  return [list(u.arg.buffer.host.view(fmt="i")) for u in linked.toposort()
          if u.op is Ops.BUFFER and u.arg.buffer is not None]


class TestPlanExec(unittest.TestCase):
  def test_run_plan_cpu(self):
    linked = run_plan(make_plan())
    self.assertIn([1, 2, 3, 4], buffer_values(linked))

  def test_run_plan_lock(self):
    linked = run_plan(make_plan(lock=True))
    self.assertIn([1, 2, 3, 4], buffer_values(linked))

  def test_run_plan_llvm(self):
    with Context(DEV="CPU:LLVM"):
      linked = run_plan(make_plan())
    self.assertIn([1, 2, 3, 4], buffer_values(linked))

  def test_compiled_runtime_llvm_ir(self):
    ren = CPULLVMRenderer(Target("CPU", arch=Device["CPU"].arch))
    rt = CompiledDeviceRuntime("CPU", renderer=ren)
    src = rt.render_source(make_plan().kernels[0])
    self.assertIn("define void", src)
    self.assertIn("getelementptr", src)
    self.assertIn("load", src)
    self.assertIn("store", src)
