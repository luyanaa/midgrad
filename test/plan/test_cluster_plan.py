import unittest

from tinygrad.dtype import dtypes
from tinygrad.uop.ops import UOp
from tinygrad.plan import (
  ClusterPlan, CommTask, DeviceInfo, DevicePlan, Link, PlanError, ShardSpec, Topology,
)


def make_topology() -> Topology:
  return Topology(
    devices={"d0": DeviceInfo("d0"), "d1": DeviceInfo("d1")},
    links=(Link("d0", "d1"), Link("d1", "d0")),
  )


class TestClusterPlan(unittest.TestCase):
  def test_topology(self):
    topo = make_topology()
    topo.verify()
    self.assertEqual(topo.neighbors("d0"), ["d1"])

  def test_bad_link(self):
    topo = Topology(devices={"d0": DeviceInfo("d0")}, links=(Link("d0", "d1"),))
    with self.assertRaises(PlanError):
      topo.verify()

  def test_cluster_verify(self):
    topo = make_topology()
    plan = ClusterPlan(
      topology=topo,
      shards=[ShardSpec("x", tensor=UOp.const(0, dtypes.int32), mesh=(2,), slices={"d0": UOp.const(0, dtypes.int32)})],
      comms=[CommTask(1, "allreduce", ("d0", "d1"), ("d0", "d1"), 16)],
      devices={"d0": DevicePlan(), "d1": DevicePlan()},
    )
    plan.verify()

  def test_unknown_device(self):
    topo = make_topology()
    plan = ClusterPlan(topology=topo, devices={"d2": DevicePlan()})
    with self.assertRaises(PlanError):
      plan.verify()

  def test_unknown_comm_device(self):
    topo = make_topology()
    plan = ClusterPlan(topology=topo, comms=[CommTask(1, "allreduce", ("d0", "d2"), ("d0", "d1"), 16)])
    with self.assertRaises(PlanError):
      plan.verify()

  def test_lower_not_implemented(self):
    with self.assertRaises(NotImplementedError):
      ClusterPlan().lower()
