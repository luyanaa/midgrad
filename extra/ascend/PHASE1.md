# 第一期报告（离线部分）：tinygrad offload 到昇腾（ccec / dav-m100）

> 这份文档是**没有卡的时候**得出的编译/ELF 结论。真 310B1（dav-m300）上量到的结果、被证伪的推断、
> 以及上卡期间修的四个 bug，见同目录 `REPORT1.md`。

机器：无 AI 卡（无 `/dev/davinci_manager`，无 `libascend_hal.so`）。CANN 8.3.RC1 @
`/usr/local/Ascend/ascend-toolkit/latest`，ccec = clang 15.0.5 的 bisheng/LLVM 分支。
本期所有结论都是**编译/链接/ELF 检查**得出的，没有一条依赖上卡。

## 交付物

| 文件 | 作用 |
|---|---|
| `tinygrad/renderer/cce.py` | `CCERenderer`（CCE `[aicore]` 代码生成，含 UB 布局）+ `CCECompiler`（调 ccec） |
| `tinygrad/runtime/ops_ascend.py` | `AscendDevice/AscendAllocator/AscendProgram`，ctypes 绑 `libruntime.so` 的 `rt*` |
| `extra/ascend/probes.py` | 112 个 probe（P1 28 条 + P1.5–P2 新增），全绿才算过 |
| `extra/ascend/vec_add.cce`、`host_run.cpp` | 你的参考实现，改成可编译形态（`[aicore]`、`rtMalloc` 4 参、AIV magic） |
| `extra/ascend/DESIGN.md` | 方案（架构、概念映射、分期、风险） |

## probe 结果：28 / 28 通过

```
P1 toolchain
  [OK] ccec present, clang 15.0.5 bisheng
  [OK] dav-m100 是已知 arch（29 个 dav-* 之一）
  [OK] CANN 8.3.RC1
  [INFO] 65 个 SoC platform ini，0 个是 dav-m100 -> 只能直调 ccec，走不了 ATC
  [OK] libruntime.so 存在
  [OK] driver 缺失 -> 只编译，不下发

P2 kernel ABI
  [OK] 参考 vec_add.cce -> dav-m100 编译通过（3888 B），产物含 __aicore_rel_binary
  [OK] __gm__ 解引用 -> 被拒
  [OK] __ubuf__ 数组声明 -> 被拒
  [OK] 栈数组 cast 成 __ubuf__ -> 被拒
  [OK] 标量浮点 ALU -> 被拒（dav-m100 没有标量 FP）
  [OK] 标量整型 ALU -> 通过
  [OK] 向量 intrinsic（vadd）-> 通过
  [OK] 一个 .o 放两个 kernel -> 通过
  [OK] intrinsic 类型检查在编译期生效

P3 host 侧
  [OK] host_run.cpp 编译 + 链接通过
  [OK] 运行期缺 libascend_hal.so（这台机器上没有 driver）
  [OK] rtDevBinaryRegister 在 libruntime.so 里

P4 tinygrad
  [OK] ASCEND 设备打开（mock allocator）
  [OK] tinygrad 图跑通：2 个 kernel，ELF 3872 / 3928 B
  [OK] 每个 kernel 都真的过了 ccec
  [OK] 产出的是 [aicore] + copy_gm_to_ubuf 的 kernel
  [OK] GM->UB staging（#define + __ubuf__）正确生成
  [OK] grid 来自 get_block_idx()
  [OK] 重新编译出的 ELF 是 AIV 可重定位对象
  [INFO] float32 elementwise：暂时被阻断（见下）
```

## tinygrad 侧打通到什么程度

`DEV=ASCEND A_MOCK=1` 下，`Tensor` 图能真正走完 schedule → 代码生成 → ccec → ELF：

```python
from tinygrad import Tensor, Device, dtypes
with Context(DEV="ASCEND"):                       # 先 export A_MOCK=1
  a = Tensor.ones(1024, dtype=dtypes.int32).realize()
  b = (a + 2).realize()                            # 2 个 kernel 由 ccec 编成 ELF
  Device["ASCEND"].launches                        # [('E_8_32_4', 8, 3872), ...]
```

生成的设备代码见 `DESIGN.md`「生成的 kernel 长什么样」：`#define` 把 tinygrad 的访问表达式
重定向到 UB 偏移，前后是 `copy_gm_to_ubuf` / `copy_ubuf_to_gm`，中间是 `for (int lid ...)` 的
lane 循环，grid 走 `get_block_idx()`。

## 已知限制（都写进了 DESIGN.md 的「风险与未决」）

1. **浮点 elementwise 在 dav-m100 上编不过**（其他 arch 可以，见 `ARCHS.md`）。dav-m100 禁掉了标量浮点，
   tinygrad 逐 lane 的 `+`/`*` 必须换成 `vadd`/`vmuls` 这类向量指令，这是第二期的主体工作。整型路径已经全通。
2. **单 tile**：整个 buffer 必须塞进 UB（暂按 192KB 假设）。超了就 assert 报错，等第二期分块。
3. **每 launch 块数上限 65535**，超过报错，同样等分块。
4. **UB 容量 / AI core 数 / blockDim 上限**在 dav-m100 上没有 platform ini，只能从真卡读，
   上卡第一件事就是核实这三个数。
5. **同步**：显式 `set_flag/wait_flag` 与 ccec 默认的 `--cce-auto-sync` 同时开着，需要上卡确认
   二者不冲突（冲突就只留 auto-sync）。
6. **没有仿真兜底**：`tools/tikicpulib` 只有 dav-c220/m200/m300 目标，没有 dav-m100，
   所以数值回归只能上卡，或者先在 910B 上跑 tikicpulib 做近似验证。

## 建议的下一步

1. 上卡跑一次 `extra/ascend/host_run.cpp`（带 driver 的机器），确认 `vec_add` 数值 = 0x4200；
   这一步验证的是 runtime 装载路径，与 tinygrad 无关，最便宜。
2. 核实 `rtGetDeviceInfo` 里的 UB 大小、AI core 数、blockDim 上限，回填到 `CCERenderer.ub_size`。
3. 开始 P2：给 `CCERenderer` 加向量指令表（fp16/fp32 的 `vadd/vsub/vmul/vmax/vmin/vmuls/vadds/vcmp/vsel/vcvt`），
   顺手把 UB tile loop 和双缓冲做掉。

---

## P1.7 补记：elementwise 向量降级 + fp fill

第一期之后又推了四步（P1.5 逐 arch 分档、P1.6 AscendC emitter、P1.7 向量降级、P1.8 拓扑分档），probe 从 28 条长到 106 条。
这一节只记 P1.7，因为它改了**代码生成模型的形状**，其余两节的结论见 `ARCHS.md`。

### 问题
`dav-m100` / `dav-c310` 没有标量浮点单元，而 tinygrad 的 codegen 是"一个 lane 一条语句"的 SIMT 形状，
所以 m100 上任何浮点 kernel 都被 `require_scalar_fp` 挡在门外——第一期只覆盖了整型。

### 做法
新增 `tinygrad/renderer/cce_vec.py`：认出"一个 STORE、值是一棵 ALU/LOAD 树、所有访问共享同一 index base
且只差 lane 常量"的 kernel，降成 `VecPlan`；组内 `lanes` 个元素 = **一条**向量指令，组与组之间才循环。

- 认得：`ADD/SUB/MUL/MAX`（`vadd/vsub/vmul/vmax`）、`ADD/MUL` 的立即数形式（`vadds/vmuls`）、
  `RECIP/SQRT`（`vrec/vsqrt`）、`NEG`（`vmuls -1`）、buffer→buffer 拷贝（`vmuls 1`，保留 -0/NaN）
- 认不得就返回 `None`，退回原来的逐 lane body——**正确性优先**，识别器出 bug 也不会让能编的 kernel 编不了
- 立即数识别覆盖 `CONST` 和 `CAST(CONST)`（tinygrad 把 `x*3.0` 写成 `MUL(x, CAST(CONST 3.0))`）
- 常量 fill（`ones/zeros/full`）走**位型存储**：m100 拒标量浮点，但整数 store 合法，所以 fill 直接写
  `0x3f800000`；AscendC 侧用 `Duplicate`。这样 fill 在不支持标量 fp 的核上也能编
- dtype 维度必须查：m100 的 `vadds/vmuls` 支持 half/float 但**不支持 int**（实测），
  所以 gate 是 `arch.has(op, kind) is not True -> 不走向量路径`

### 验收（全部实测）
| 检查 | 结果 |
|---|---|
| `probes.py p7` | 13/13 通过 |
| `(Tensor.ones(1024,f32)*3.0).realize()` @ dav-m100 | 通过（以前被拒），fill=位型存储 + `vmuls` 整块 |
| 同图 @ dav-c100 / c220-vec / m200-vec | 通过，raw intrinsic |
| 同图 @ dav-m300 / dav-m310 | 通过，AscendC `Duplicate` / `Muls` |
| fill/add/mul/fma/双 op 五类图 x 6 arch | 30 个 kernel 全部 ccec 编成 ELF |
| `dav-310r6` / `dav-s200` | **拒绝猜**：ISA 行没有 `y` 标注就不走向量路径 |

### 遗留（必须上卡才能定）
1. `vadd(dst,s0,s1,repeat=1,blkStride*3,repStride*3)` 的 `repeat=1` 由你的参考核证实，
   但 `repStride=8`、`+lid*lanes` 的组内偏移是从 256B/repeat 的窗口推出来的，**未在硅上验证**
2. 每个 block 只搬自己 `per_block` 个元素（per-block DMA）——语义上是对的（index base 用 substitute+vmin/vmax
   证明过是 `gidx*E + lid*lanes`），但多 block 的实际切分同样未上卡
3. `dav-310r6` / `dav-s200` 的 intrinsic 是另一套签名（`does not support the given target feature`），
   要支持它们得按 arch 建签名变体表；当前策略是拒绝猜
4. CAST / WHERE / 归约仍走逐 lane body，所以 m100 上 `float->int`、`x>0` 这类图还编不了（P2/P3）

## P1.8 补记：Cube/Vector 拓扑（A1 紧耦合 vs A2 解耦）

代际/架构类/ISA 之外还有一条更本质的轴：**Cube 与 Vector 是不是同一个核**。它决定一个算子是写成一个
kernel，还是拆成两次 launch 加跨核同步，所以必须先进架构表。

结论全部来自 `platform_config/*.ini`（不是推断，`probes.py p8` 整张固化）：

| SoC | core_type_list | combine | ai_core / vector_core | L1 | L0C | UB | 拓扑 |
|---|---|---|---|---|---|---|---|
| `Ascend910A` | `AICore` | — | 32 / 0 | 1 MB | 256 KB | 256 KB 共享 | `coupled` |
| `Ascend310P3` | `AICore,VectorCore` | — | 8 / 7 | 1 MB | 256 KB | 256 KB 共享 | `coupled` |
| `Ascend910B1` | `CubeCore,VectorCore` | `split` | 24 / **48** | 512 KB | 128 KB | **192 KB × 2** | `decoupled` |
| `Ascend310B1` | `AICore,VectorCore,CubeCore` | `fuse,split` | 1 / 1 | 1 MB | 128 KB | 248 KB | `hybrid` |

`vector_core_cnt / ai_core_cnt` 就是配比（910B = 48/24 = 1 AIC : 2 AIV）。代码落地：
`CCEArch.coupling / aiv_per_aic / cube_vector_path / needs_crosscore / ub_total_vector / max_blocks / strategy()`。

对我们排布的三个直接后果：

1. **UB 预算按 AIV 算**：A2 的 192KB 是每个 AIV 的（整芯片 384KB），`assert ub <= ub_size` 是 per-AIV 口径，
   报错文案现在会写 `per AIV`。
2. **blockDim = 向量核数**：A2 上是 48 不是 24；`AscendProgram.warn_grid()` 在 `blocks > max_blocks` 时提示一次。
3. **cube 与 vector 的拆合按拓扑分**：A1 融进一个 kernel（L0C→UB 直连）；A2 必须两次 launch、中间结果过
   GM/L2、`CrossCoreSetFlag/CrossCoreWaitFlag` 显式同步（`needs_crosscore` 对 A2 为 True）。

顺带修掉一个 probe 可靠性问题：`DEBUG=4` 抓 kernel 源码时，两 kernel 的图会走 worker 进程，输出可能丢
（实测同一命令 6 次有 2 次丢源）。改成"一次 realize 一个 kernel"后 6/6 稳定，P7 不再 flaky。

## P2 补记：UB 分块

分块前每个 kernel 都得把**整个 block 的 slice** 塞进 UB，放不下就 assert（"tiling is next"）。现在放不下时
kernel 里多一层 chunk 循环，两个 emitter 同一套计划：

```c
for (int c = 0; c < 2; ++c) {
  copy_gm_to_ubuf(ub0, (g0+(int)get_block_idx()*128+c*64), 0, 1, 8, 0, 0);   // 8 burst x 32B = 256B
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  vmuls(ub0+c*64+lid*4, ub1+c*64+lid*4, (float)(3.0), 1, 1, 1, 8, 8);      // 16 组 x 4 lane = 64
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  copy_ubuf_to_gm((g0+(int)get_block_idx()*128+c*64), ub0, 0, 1, 8, 0, 0);
}
```

三个关键约束：

1. chunk 必须是 **32B 的整数倍**（DMA 以 block 为单位）且是 **lane 组的整数倍**（向量指令按组走）。
2. chunk **必须整除 per_block**，否则最后一轮会写越界。不能整除就从 cap 往下减一个 lane 组，直到能整除；
   减到小于一组就退回"不分块 + assert"（部分尾块需要 mask + 短 DMA，那是另一个 kernel）。
3. 临时变量（`t0..`）**不随 chunk 缩小**：它是向量寄存器那么大的 scratch，每条指令都会覆盖，所以
   `room = ub_size - ntemps*32B` 之后剩下的才是给 buffer 的。

`A_UB_SIZE=<bytes>` 现在覆盖任何 arch（原来只作用于没有 ini 的 m100），这是无卡验证分块的手段：
`A_ARCH=dav-c100 A_ASCENDC=1 A_UB_SIZE=768` 就能让 AscendC 路径也走进 chunk 循环。

验收：`probes.py p9` 6 条——raw（m100）与 AscendC（c100）在 768B UB 下都分成 `2 x 64`，并且抓到的源码
**再次送进 ccec 编译通过**；UB 充裕或 UB 未知（m100 不给 `A_UB_SIZE`）时不产生分块。

剩下：双缓冲（两块 UB 交替，让 MTE2 与 V 重叠）、`vcmp*/vsel/vcvt`。

## P2 续：双缓冲 + grid 的 SPLIT 策略

### 双缓冲（已落地）
tiling 时每个 buffer 开两块 UB，chunk c 落在 bank `c&1`，循环按 2 展开：

```c
for (int c = 0; c < 4; c += 2) {
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);                       // 另一个 bank 上一轮已放行
  copy_gm_to_ubuf(ub0+32, (g0+…+(c+1)*32), …);                   // 预取下一块 → bank1
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);                       // 本 bank 数据到位
  vmuls(ub0+lid*4, ub1+lid*4, (float)(3.0), …);                  // 算 bank0
  …
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);                        // bank0 放行
  if (c + 2 < 4) { … 预取 (c+2) → bank0 … }
  …                                                              // 算 bank1、存、放行
}
```

为什么按 2 展开：`set_flag/wait_flag` 的 event id 必须是字面量，`EVENT_ID(c&1)` 写不出来，所以两个 bank 的
语句必须各自成为一段代码。为什么 prologue 要 `set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1)`：bank1 从没被 V 写过，
但循环里第一个 `wait_flag` 就会等它，没有对应的 set 会**永久阻塞**。

代价与回退：两 bank 让 chunk 减半，`_tiling()` 先按两 bank 试算，块数是奇数（成对循环装不下）或分不开，
或者 kernel 是 fill（没有可预取的数据），都退回单 bank。`A_PINGPONG=0` 关掉。

### grid 的 SPLIT 策略（读通，未改）
块数 = `N/(upcast × local)`；local 上限 32、workgroup 上限 128 元素写死在 `codegen/opt/heuristic.py`；
`local_max` 只重排 local 轴、不改乘积（所以 `A_LOCAL` 那次实验没效果）。实测 910B 上 1024 元素 → 8 块
（48 个 AIV 的 17%），1M 元素 → 8192 块（170 波、每块 512B）。结论与落点见 `ARCHS.md`「grid 是怎么来的」；
现在只加了双向诊断 `check_grid()`（占用率过低 / 波次过多）和 `p11` 的钉子，没动共享启发式。
