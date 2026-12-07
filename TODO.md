# TODO

## DSP / Hexagon

- [x] Re-run the full DSP qemu suite once `suzhou` is reachable:
  `test/null/test_renderer_capabilities.py`, `test/null/test_dsp_llvm_renderer.py`,
  `test/null/test_dsp_llvm_compiler.py`, `test/plan` (92 passed).
- [ ] Split qemu-dependent tests from the normal test run so a dead remote
  qemu host cannot time out the suite.
- [x] Investigate `DSPPlanRuntime(prefetch="tile", overlap=True)` with remote
  qemu: the full suite now passes with the 30s qemu timeout; the earlier hang
  was remote qemu contention.
- [ ] Add an end-to-end postrange test that actually selects
  `dsp_int8_dot4` and checks the generated WMMA against qemu numerics.
- [ ] Validate the DSP overread/FastRPC path on real Hexagon hardware when
  available.

## Cost model

- [x] Add DMA latency/bandwidth and compute latency/throughput to
  `TargetProfile` and `CostModel`.
- [x] Estimate a DevicePlan's critical path with per-stream serialization and
  cross-stream overlap.
- [x] Add leading-axis exhaustive tile search over contiguous candidates.
- [x] Add `DmaSegment`/segment setup and cache-line/L2/prefetch cost fields.
- [x] Estimate instruction work and vector utilization from `KernelTask.body`.
- [x] Add explicit kernel launch and lock latency.
- [x] Add AOT/JIT autotuner sample cache.
- [x] Add parallel execution to `MockDeviceRuntime` for stream scheduling tests.
- [x] Add seeded simulated-annealing tile search for large candidate spaces.
- [x] Add deterministic branch-and-bound over the bounded candidate set, with a
  resource-path lower bound.
- [x] Add deterministic lower-bound beam search and width-limited DP over axis tile sizes.
- [x] Add quality regression tests comparing beam/DP against exhaustive.
- [x] Add deterministic auto width tuning for beam/DP (`search="auto"`).
- [ ] Benchmark larger shapes and tune the auto schedule from JIT measurements.
- [x] Add DEBUG>=4 search summaries and VIZ DevicePlan graphs.
- [ ] Tune annealing schedule from JIT measurements.
- [ ] Calibrate cache hit rates and prefetch behavior from runtime measurements.

## TilePlanner

- [x] Add remote qemu validation for segmented/non-contiguous DevicePlan execution.

- [x] Support segmented DMA for non-contiguous tiles when `segmented=True`.
- [x] Extend the tile optimizer to search non-contiguous tile shapes; `non_contiguous=True`
  expands to N-D axis splits with a bounded fallback.
- [ ] Support multiple outputs and output dtypes different from inputs.
- [ ] Add real stream concurrency to `CompiledDeviceRuntime`; `MockDeviceRuntime(parallel=True)`
  exists for stream-scheduling tests, but qemu/DSP execution remains serial.
- [ ] Use `TileGrid.order` and per-kernel `grid` for traversal/workgroup
  geometry; both are currently unused by `SimpleTilePlanner`.
