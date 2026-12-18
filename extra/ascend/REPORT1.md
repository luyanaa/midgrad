# 第一期报告：tinygrad 在真 310B1（dav-m300）上跑通了什么

这份报告分两段：**离线**（无卡的开发机上得出的编译/ELF 结论，见 `PHASE1.md`）和**上卡**（用户那张
310B1 上 `max_abs_err=0` 的实测）。这里只写后者，以及它推翻了哪些离线推断。

机器：Ascend 310B1（`npu-smi` 报 `310B1`，arch = `dav-m300`），CANN 8.0.0，ccec 8.0.0，
`npu-smi` 健康状态显示 `Alarm`（原因未查，见"未验证"）。开发机是 CANN 8.3.RC1。

## 一句话结论

`fill/mul/add/fma/two_ops/neg/half/multi_block/int32/permute` 十类 kernel 在这块硅上**数值精确**
（`max_abs_err=0`），走的是 ccec → `elf64-hiipu` → `rtDevBinaryRegister/rtKernelLaunch` 的真实路径；
`tile*` 三个分块用例在 micro tier 上**不适用**（明确 SKIP，不是失败）。毫秒级耗时是 grid 问题，不是算力。

## 13 个 case（`python extra/ascend/oncard.py --arch dav-m300`）

```
CASE fill        OK  n=1024 max_abs_err=0  ms=5.335   常量填充（一个 bit pattern，m300 没有标量浮点）
CASE mul         OK  n=1024 max_abs_err=0  ms=6.908   x*3.0 -> MulsImpl
CASE add         OK  n=1024 max_abs_err=0  ms=13.181  x+y -> AddImpl，两次 load 一次 store
CASE fma         OK  n=1024 max_abs_err=0  ms=13.544  x+y*2，一个临时槽
CASE two_ops     OK  n=1024 max_abs_err=0  ms=13.737  (x+y)*(x-y)，四条语句
CASE neg         OK  n=1024 max_abs_err=0  ms=7.007   x*(-1)
CASE half        OK  n=1024 max_abs_err=0  ms=13.229  fp16，元素宽度不同
CASE multi_block OK  n=8192 max_abs_err=0  ms=13.320  64 个 block，每个只搬自己那一片
CASE tile        SKIP  micro tier 不分块（每个语句一条覆盖整块的调用）
CASE tile_pp     SKIP  同上，双缓冲 bank 也还没在 micro tier 上落地
CASE tile_nosync SKIP  同上
CASE int32       OK  n=256  max_abs_err=0  ms=6.205   整型
CASE permute     OK  n=1024 max_abs_err=0  ms=6.595   转置+contiguous，走 per-lane 标量 body

13 cases, 10 ok, 3 skipped, 0 failed
```

耗时口径：预热后 20 次 `Tensor.numpy()` 的平均，包含拷回。**不要拿它当带宽**：1024 元素 = 8 个 block ×
512B，8 个 block 在这块卡上是一个向量核跑 8 波（`check_grid()` 会警告），每波的开销是启动而不是搬运。

## 证据链：每条结论是怎么钉住的

`oncard.py bare` 是一组手写内核的阶梯，**第一个失败的层就是问题所在层**，上面的都是已知好的。钉的过程中
被它证伪、又被它修正的东西：

| 结论 | 怎么证明的 |
|---|---|
| 产物必须是 `elf64-hiipu` | 缺 `--cce-aicore-only` 时出的是 `elf64-littleaarch64` 主机对象，驱动把 `.text` 当内核跑 → 连 `nop` 都报 507035 |
| `AARF`→AIV，`CUBE`→AIC | 同一批内核换个 magic，错误码在 507035（vector core exception）与 507015（aicore exception）之间跳 |
| `TPipe` 在 AIV-only 上必挂 | `asc_nop`（只有 include + 空 body）OK，一加 `TPipe::InitBuffer` 就 507035；根因在 `kernel_tpipe_impl.h` 的 `__NPU_ARCH__==3002` 分支缺 `if ASCEND_IS_AIC` 守卫 |
| 内存形式的向量指令不存在 | `vmuls(mem, mem, s, ...)` 报 `no matching function`；换成 `MulsImpl<T>(ptr,...)` 就精确 |
| 一次 repeat = 128B | 按 256B 写过一次，前 32 个元素对、其余是 0 |
| `copy_*` 的 lenBurst 单位是 32B 块 | 128 个 float 写 4（当字节算）时**不报错**，只是搬得少；这个错在无数值校验的 `dma` case 里活了六轮 |
| 标量写 UB 必须等 `PIPE_S` | 见下面 bug 3 |

完整的表在 `ARCHS.md`「一块真 310B1（dav-m300）量出来的事」。

## 上卡期间修掉的四个真 Bug

前两个是上卡前静态审出来的（`A_MOCK=1` 编得过、上硅会静默算错）：

1. **UB 地址越界**：单 bank 多块时 `c*chunk` 加在了 UB 指针上（只能加在 GM 指针上），临时槽 `t{k}` 也拼上了
   `lane_off`（临时槽是单步 scratch，永远从偏移 0 读写）。
2. **只写的 buffer 也在做 GM→UB**：`ins` 收了所有非 ALU buffer，`fill` 会先把未初始化的 GM 脏数据搬进来。
   改成只放真正被 `Ops.LOAD` 引用过的。
3. **`permute` 全 0（同步 pipe 用错）**：per-lane body 用**标量** store 写 UB，却发 `set_flag(PIPE_V, PIPE_MTE3)` —
   等的是一个什么都没做的流水。改成 `PIPE_MTE2→PIPE_S→PIPE_MTE3`。
4. **`permute` 还是全 0（整块 DMA 竞争）**：修完同步仍然全 0。dump 生成码就看到两个 block 各自
   `copy_ubuf_to_gm(g0, data0_1024, ...)`（**没有 block 偏移**），而 body 的 store 偏移是 `gidx*512` 起的：
   每个核只算了自己那半块 UB，整块写回同一段 GM，对方那半是没算过的 → 谁后写谁赢，结果是 0。
   因为"整块 DMA"是这个 fallback 路径的设计，所以修法是只让 block 0 跑，核内 `for gb` 遍历每个 block 的切片。

四个 bug 的形态都一样：**不报错，只是数值不对**。这也说明了为什么 `bare` 阶梯每一步都要带数值校验。

## micro tier（这块卡的 tier）现在长什么样

`mul`（1024 个 fp32，8 个 block，每 block 128 个 = 512B）真实生成码：

```c
#define ub0 ((__ubuf__ float*)0)
#define ub1 ((__ubuf__ float*)512)

extern "C" __global__ [aicore] void E_8_32_4(__gm__ float* g0, __gm__ float* g1) {
  for (int c = 0; c < 1; ++c) {
    copy_gm_to_ubuf(ub1, (g1+(int)get_block_idx()*128), 0, 1, 16, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint64_t vmask[2] = {0xffffffffffffffffULL, 0xffffffffffffffffULL};
    UnaryRepeatParams urp; urp.srcRepStride = 4; urp.dstRepStride = 4;
    MulsImpl<float>(ub0, ub1, (float)(3.0), vmask, 4, urp);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm((g0+(int)get_block_idx()*128), ub0, 0, 1, 16, 0, 0);
  }
}
```

- 语句层面调用厂商的指针级 `*Impl`（`Muls/Add/Sub/Mul/Max/Duplicate`），`repeats = bytes/128`，mask 全 1；
- UB 布局仍由离线 planner 决定（`#define ub0 ((__ubuf__ float*)0)`），不用 `TPipe`/`LocalTensor`；
- 每 block 只搬自己那 512B（`get_block_idx()*128`），blockDim 由 tinygrad 的 grid 决定。

## 明确没有验证的东西

| 项 | 状态 |
|---|---|
| micro tier 的分块（`A_UB_SIZE` 生效后的 chunk 循环） | 未做：这个 tier 是"每语句一条覆盖整块"的形态，分块还没有落地。三个 `tile*` case 因此 SKIP |
| micro tier 的双缓冲（MTE2 与 V 重叠） | 未做，同上 |
| 满 128B×N 的 repeat 铺满 / 256B 宽度 | 只用过 `repeats = bytes/128`，没有针对吞吐调过；`repeat=1` 的历史结论已作废（micro tier 一上来就是多 repeat） |
| Cube / `Ops.WMMA`（mmad、L1/L0A/L0B/L0C） | 完全没碰。m300 是 hybrid，但 `TPipe` 都挂，Cube 这条路要先解决 AIC 侧 |
| AscendC emitter（`TPipe`/`LocalTensor`/`DataCopy`）在这块卡上 | 不可用，`TPipe` 本身 507035。A2（`dav-c220`）上没测过 |
| A2 解耦路径（1 AIC : 2 AIV、`CrossCoreSetFlag`、FixPipe） | 无卡，只有文档级结论 |
| 其它 dav arch（m100/m200/m310/c100/c220…） | 只有离线编译证据，没上过硅 |
| `npu-smi` 的健康状态 `Alarm` | 没查。数值全对，但状态位本身需要解释 |
| 性能 | 毫秒级是 grid 问题：1024 元素 → 8 个 block × 512B → 单向量核 8 波。`ARCHS.md`「grid 是怎么来的」有推导 |

## 复现

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh        # CANN 8.0.0
python extra/ascend/oncard.py --arch dav-m300             # 13 个 case，见上表
python extra/ascend/oncard.py --arch dav-m300 bare        # 手写内核阶梯：dispatch/DMA/AscendC/向量
python extra/ascend/oncard.py --arch dav-m300 whoami      # 芯片名 -> arch 的映射
python extra/ascend/probes.py                             # 151 条离线 probe（不需要卡）
python extra/ascend/oncard.py --arch dav-m300 --mock      # 只编译，不上卡
```

env：`A_ARCH`（同 `--arch`）、`A_MOCK`、`A_MAGIC=aivec|cube|auto`、`A_BLOCKS`、`A_CCE_FLAGS`（透传 ccec）、
`A_UB_SIZE`、`A_PINGPONG`、`A_SYNC`、`A_ASCENDC`、`A_VEC_DEBUG`、`CCACHE=0 CACHELEVEL=0`。

## P2 第一项：grid-stride（一个 launch 走完整个 grid）

tinygrad 的 grid 是每 128 元素一个 block（`codegen/opt/heuristic.py` 把 local×upcast 卡在 128），
这块卡只有 **1 个向量核**，所以 1024 元素 = 8 个 block = 8 波 512B，每次 launch 的固定开销就是那 5–13ms。

改法分两半，都离线可验：

1. **host 侧钳制**：`AscendProgram` 按 `arch_info.max_blocks`（每向量核一个 block）把 blockDim 压到
   `min(tinygrad 的 grid, 核数)`。`A_GRID=0` 关掉钳制，`A_GRID=3` 直接钉住 —— 实验和对照都靠它。
2. **kernel 侧接管**：tile emitter 在外层套一层 stride 循环，GM 指针用 `vb` 而不是 `get_block_idx()`：

```c
extern "C" __global__ [aicore] void E_8_32_4(__gm__ float* g0, __gm__ float* g1) {
  for (int vb = (int)get_block_idx(); vb < 8; vb += (int)get_block_num()) {
    for (int c = 0; c < 1; ++c) {
      copy_gm_to_ubuf(ub1, (g1+vb*128), 0, 1, 16, 0, 0);
      ...
      MulsImpl<float>(ub0, ub1, (float)(3.0), vmask, 4, urp);
      ...
      copy_ubuf_to_gm((g0+vb*128), ub0, 0, 1, 16, 0, 0);
    }
  }
}
```

`get_block_num()` 是**实际 blockDim**，所以同一份内核在钳制到 1 与钳制到 48 上都成立；grid 只有 1 块时不生成
这层循环（单块内核与之前逐字节相同）。`p11` 现在钉住四条：大 grid 被钳到核数、单核卡拿到 1 个 block、
`A_GRID=3` 钉住 3、`A_GRID=0` 拿回 8，外加"内核确实有 stride 循环"和"单块内核不长循环"。

**上卡时暴露的第五个 bug（单 bank 的循环从来没排过序）**：改成 stride 循环后 `mul` 立刻算错
（`got[0]=-8.86` 而 `want[0]=-3.0`，误差随元素线性增长），而 `fill` 仍然精确。原因是单 bank 的循环体
里只有 `MTE2→V` 和 `V→MTE3` 两对 flag：

- 下一轮的 load 会覆盖 ub-in，而这一轮的 compute 可能还在读它（缺 `V→MTE2`）；
- 下一轮的 compute 会覆盖 ub-out，而这一轮的 MTE3 可能还在读它（缺 `MTE3→V`）。

一 block 一次 launch 时这两件事由 stream 保证，搬进同一个 kernel 的循环后就没人保证了。`fill` 之所以
照样过，是因为它没有输入 —— ub-in 被踩也看不出来。tiling 的单 bank 路径本来就有同样的洞（`tile` 在
micro tier 上是 SKIP，所以从未在硅上跑过）。现在单 bank 循环补齐四对 flag，并在循环前各 seed 一次。

**第六个 bug（event id 是共享池，不是按管道对分配）**：补上四对 flag 之后第一次上卡，内核**直接挂死**
（`sweep` 一行数字都没打出来）。原因是 `set_flag/wait_flag` 的 id 是一个全局池，按 **id** 索引而不是按
`(src, dst)` 管道对索引：`EVENT_ID0` 同时被 `V→MTE2` 和 `V→MTE3` 两对用，于是 MTE2 的 wait 吃掉了
MTE3 的 set，另一边的 wait 等一个永远不会来的 flag。现在四对各自独占一个 id：

| 管道对 | id |
|---|---|
| `V → MTE2`（ub-in 空闲） | `EVENT_ID0` |
| `MTE2 → V`（数据到位） | `EVENT_ID1` |
| `V → MTE3`（可以写回） | `EVENT_ID2` |
| `MTE3 → V`（ub-out 空闲） | `EVENT_ID3` |

双 bank 每个 bank 需要四对，一共 8 个 id —— 而 **100 类核只有 4 个**（`EVENT_ID4..7` 仅在
`__CCE_AICORE__ >= 200` 存在，ccec 对 `dav-c100/l100/m100/t100` 直接报错拒绝，实测见 `p11`）。所以
`arch_info.event_ids`（gen1 = 4，其余 8）现在是一等公民：不到 8 个 id 的核**永远单 bank**，双 bank 只在
8 个 id 的核上生成。

**第七个发现（更根本）：这块硅上，raw DMA + 向量 intrinsic 放进标量循环里不迭代**。手写阶梯给出的证据：

| case | 内容 | 结果 |
|---|---|---|
| `sysvars` | 把 `get_block_idx()` / `get_block_num()` 当浮点写出来 | `[2, 3]`（blockDim=3）——**两个寄存器都对**，`get_block_num()` 就是 blockDim |
| `loop_addr` | 8 个切片的循环，普通计数器、普通地址、**没有我们任何 flag** | 错：只有 `[0]`、`[1]` 非零且值离谱，其余全 0 |
| `grid_mul` | 同样的循环，用 `get_block_idx/get_block_num` 做 stride | 错，输出和 `loop_addr` **逐字节相同** |
| `grid_mul_sync` | 同样的循环 + 我们那四对 flag | 挂死 |

所以：不是 flag，也不特殊寄存器，而是**循环本身**。每个内核的 ELF 里都有
`<kernel>` 和 `<kernel>.vector.thread` 两个符号 —— 向量代码被拆成独立的 thread 体，
标量侧那个 `for` 无法让它重复执行（`-mllvm -cce-aicore-hwloops=false` /
`-backend-loop-lower=true` 等参数我都试过，`.text` 一个字节都不变）。

因此 grid-stride 立刻**降级为 opt-in**：`A_GRID` 不设时行为与之前完全一致（一 block 一次
launch，实测精确）；`A_GRID=0`（每核一块）或 `A_GRID=n` 才会钳制并生成 stride 循环——那是给
"哪天把循环弄对"准备的实验开关。默认路径的 flag 也退回最小两对（单趟不需要循环携带的那两对）。

**替代方案（已上卡验证并落地）**：不用循环，把 `nblk` 个切片**展开成直线代码**。手写探针给出判决：

| case | 内容 | 结果 |
|---|---|---|
| `unroll_mul` | 直线 8 个切片，只靠 ccec 自动同步 | 错（1020/1024 元素偏） |
| `unroll_mul_sync` | 同样 8 个切片，每片带四对 flag | **`max_abs_err=0`** |

也就是说：**多切片可以，但排序必须由我们来给**（自动同步对 raw intrinsic 不管用）。于是 emitter 现在按
`unroll` 展开（`k` 从 1 逐次翻倍，直到 `ceil(nblk/k)` 不超过向量核数，上限 32 片），内核符号名带
`__b<blocks>` 后缀，host 从 ELF 字符串表里把这个后缀读回来再决定 launch 的 blockDim——符号名是
`rtFunctionRegister` 唯一认的字符串，所以这条契约不会漂。`A_UNROLL=0` 回到一 block 一 launch。

**但这个"发射出来的多切片"在卡上是错的**（三组数据）：

| 运行 | 结果 |
|---|---|
| `A_UNROLL=0`（一 block 一 launch） | `mul/add/half/int32` 全 `max_abs_err=0` |
| `bare emitted`（发射器自己的内核） | 错，576/1024 |
| `bare emitted_const`（把 `get_block_idx()*1024` 换成 `0`） | 也错，608/1024 → **不是地址问题，是内核体** |
| `A_UNROLL=2`（只 2 个切片） | 只有第 0 块的范围（0..255）对，后面全错 |

而结构等价的手写 `unroll_mul_sync` 是精确的。所以差异藏在发射文本里（每片重复声明
`vmask/urp/brp`、`#define` 的 UB 指针、或那个运行期守卫里），不在地址、也不在 flag 方案本身。

结论：`A_UNROLL` **默认关闭**，改成 **coalescing**（`A_COALESCE`，默认开）：把相邻的 K 个 tinygrad
block 合并成**一次 DMA + 一条向量调用**，形状与实测精确的单趟内核完全相同，只是尺寸变大：

```c
extern "C" __global__ [aicore] void E_8_32_4__b1(__gm__ float* g0, __gm__ float* g1) {
  copy_gm_to_ubuf(ub1, (g1+(int)get_block_idx()*1024), 0, 1, 128, 0, 0);   // 4KB, 128 个 32B 块
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  MulsImpl<float>(ub0, ub1, (float)(3.0), vmask, 32, urp);                // 32 × 128B = 4KB
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  copy_ubuf_to_gm((g0+(int)get_block_idx()*1024), ub0, 0, 1, 128, 0, 0);
}
```

K 取 `nblk` 的**约数**（除不尽就会需要运行期 DMA 长度，或者越界写），上限由 `repeats ≤ 255` 与 UB 容量
共同决定。8192 元素因此从 64 次 launch 变成 **2 次**（每次 16KB、`repeats=128`）；1024 元素变成 1 次。

同时把发射文本对齐到手写那一版：`vmask/urp/brp` 现在**只声明一次、在所有切片之前**（`micro_decls`），
这是 `A_UNROLL=2` 那条实验要验证的假设。

**没有解决的事**：每个 tinygrad block 仍然是 128 元素 / 512B，stride 循环只是把 8 次 launch 变成 1 次。
要真的把每核的工作变成几十 KB，得把 DMA 合并成一段连续 span（要按 span 重写索引，或从 scheduler 侧抬
128 元素这个上限），那是下一步。

## P2 复核：重读 `lch` 之后，排序全变了

`95e22e9c0` 的三列计时（`host` 整个 realize / `lch` 一次 launch / `copy` D2H）：

```
         N     tb  blocks      host       lch      copy     GB/s
       256      2       1     2.440     66.50     1.717     0.03
      1024      8       1     2.449     66.80     1.713     0.12
     65536    512      16     2.572    111.82     2.069     4.69
    262144   2048      64     2.887    208.61     2.844    10.05
   1048576   8192     256     3.637    661.52     5.762    12.68
   4194304  32768    1024     6.297   2399.90    17.352    13.98
```

这里有个陷阱，我第一遍读错了：**每次 realize 只发一次 launch**（coalescing 把 grid 折进 blockDim
里了，`AscendProgram.__call__` 一次调用带 `blocks=1024`）。所以 `lch` 是"那一次 launch（含全部 block）"
的价格，设备时间 = `lch × lchs`，其中 `lchs` 现在是独立一列，就是为了让这个读错不可能再发生。据此：

| 事实 | 数字 | 证据 |
|---|---|---|
| 一次 launch + sync 的地板 | **66µs**，与数据量无关（64.5 / 66.2 / 66.8 全一样） | 1 block 的 4KB 与 32KB 行 |
| host 侧的调度 | **2.37ms**（`host 2.44` − `lch 0.067`） | `prof` 在 mock 下也是同量级的 1.15ms/realize，全在 `ops.py` 的 rewrite/walk |
| 设备侧 | **14 GB/s**，单核（CANN 的 `platform.ini` 里 `vector_core_cnt=1`，不是兜底值） | 4M 元素 33.5MB / 2.4ms |
| D2H | 固定 1.7ms + 边际约 1.0GB/s | 1KB 与 16MB 两端 |

于是原先的四条必须重排：

| 原 P2 候选 | 结论 |
|---|---|
| 1. grid-stride / persistent block | **删**。动机（"per-launch 成本是全部"）来自被污染的计时；机制（kernel 内循环）这颗核不跑 |
| 2. micro tier 分块 + 双缓冲 | **删**（同上：循环 + 多片都在坏掉的那一类）。剩下的等价物是"把 coalescing 加宽" |
| 3. 并发/流水 | kernel 内**删**；launch 层面**降级**：地板只有 66µs，而 host 是 2.37ms，去 sync 最多省 2% |
| 4. Cube（WMMA） | **不变** |

新的排序：

| 优先级 | 项 | 依据 |
|---|---|---|
| 1 | **host dispatch 2.37ms/realize** | 占了小张量 realize 的 97%；`prof` 指向 `ops.py` 的 rewrite/walk。这是 tinygrad 级的开销，不是 ASCEND 特有的，但它是现在唯一的墙 |
| 2 | **设备侧 14GB/s 是带宽还是每 block 延迟** | 未测。`A_COALESCE=8/16` 固定每 block 大小、成倍增加 block 数：若 `lch` 不变 ⇒ 带宽墙（单核到此为止）；若随 block 数变 ⇒ 延迟墙 ⇒ 值得突破 `repeats<=255`（一个 block 里两条直线向量调用，用不同的 UB 对，没有 WAR/RAW —— 和已证伪的"同一对 UB 跑多片"不是一回事） |
| 3 | D2H（固定 1.7ms + 1.0GB/s） | 只影响 `.numpy()` |
| 4 | Cube | 能力项 |

`_unroll` / `A_UNROLL` 已删（依据见 `ARCHS.md`：两份同一份机器码在卡上错法不同 ⇒ 竞态）。

## `model`：第一个端到端（2 层 MLP，前向 + 反向）

逐元素 case 只能证明管线；它证明不了 tinygrad 能在这颗核上跑**一个网络**。所以在搞清楚
"设备侧 14GB/s、host 2.4ms 都是别人的账" 之后，下一步是问"除了逐元素，还算得出什么"。
答案是：出一个网络要求的第一个东西就编不过 —— 而且是我们自己的 bug。

### 修掉的第五个真 bug：`__ubuf__` 数组

```
error: array buf2 is only valid for Local Memory(default), which is not allowed to have any memory
       attribute: __gm__, __cbuf__, __ca__, __cb__, __cc__, __ubuf__, __fbuf__, __ssbuf__
    __ubuf__ float buf2[16];
```

ccec 规定 **C 数组不能带任何内存属性**。基类 `render_buffer` 给 LOCAL 缓冲加 `smem_prefix`
（CUDA 的 `__shared__` 很合法），到这颗核上就是硬错误。于是整张量归约（`sum()`/`mean()`）和
"收缩维要落本地数组"的 matmul 全部编不过 —— `(8,8)@(8,8)` 能过，`(8,16)@(16,32)` 不能。

修法：`smem_prefix_for_cast = False` + 覆写 `render_buffer`，LOCAL 缓冲声明成裸数组
（`float buf2[16];`，默认就是 local memory）。UB 真身不走这条路 —— tile 路径自己发
`#define ub0 ((__ubuf__ float*)0)`，那里的 `__ubuf__` 保留。

回归面：13 个逐元素 case 的生成源码里**没有任何 local 数组声明**，所以它们逐字节不变；
只有以前编不过的内核变了。

### 现在 `model` 做什么

```
x[8,16] @ w1[16,32] + b1  ->  relu  ->  @ w2[32,8] + b2  ->  mse(o, y)  ->  backward
```

5 个量（loss + 4 个梯度）逐个和手写 numpy 参考比，报 `max_abs_err`，`rtol/atol=2e-2`。
8 个内核；matmul 走的是 per-lane 标量路径（整块 DMA 进一个核的 UB + 每个输出一条标量循环），
所以尺寸故意小 —— 它证明的是"能算对"，不是"算得快"。

一个坑记在这里：**`backward()` 必须在 realize 之前调**。这个 fork 的 `realize()` 会把图折叠掉，
之后再读 `.grad` 全是 `None`（`DEV=CPU` 上一样，所以不是卡的问题）。fork 自己的 `test_tiny.py`
也是先 `backward()` 再 `Tensor.realize(*[x.grad ...])`。

## `model` 第二次：找错了层 —— 归约被拆到"并行 lane"上

第一次上卡（`30ca2b9a5`）的结果是：`loss = nan`，4 个梯度全是 0，8 个内核跑了 10.7 秒，
退出时还有 `507035`。当时看起来像"matmul 不对"，其实不是。

**症状与定位**：整张量 `sum()` 生成的代码是

```c
for (int lid = 0; lid < 16; ++lid) {
  float buf1[16];                       // 没有初始化
  *(buf1+lidx0) = (*(buf1_prev_sum));   // 只写 lidx0 = lid 这一格
  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) sum += *(buf1+Lidx101);   // 却读 0..15
```

这是 tinygrad 的**跨 lane 归约**：由一个 lane 写出部分和，另一个 lane 去读，屏障在 gpudims 步里补
（`fix_group_for_reduce` 的注释写着 "if/barrier are added in gpudims step"）。它在 GPU 上成立，
因为那里的 local 轴是真线程。**这颗核的 `l` 是串行的 `for (int lid ...)`**，所以读发生在写之前 ——
读到未初始化内存，于是 NaN。

来源是 `codegen/opt/heuristic.py` 里那段"保守地"把归约轴 split 成 `LOCAL(16)`：
门槛只有 `upcastable_dims` 的乘积 ≤ 2048，与"这台机器有没有并行 lane"无关。

**修法**：给渲染器一个能力位 `no_local_reduce`（只有 CCE 打开），把那段 split 关掉。修完：

```
n=4    for (int lid = 0; lid < 1; ...)                                  ← 单 lane，串行归约
n=16   for (int lid = 0; lid < 1; ...)                     arrays=[]     
n=1024 for (int lid = 0; lid < 1; ...) + for (Lidx0 < 256)  arrays=[buf0[1]]  ← 唯一的数组是标量累加器
```

跨 lane 数组消失，归约变成"一个 lane 里串行累加"。逐元素内核**逐字节不变**（还是
`E_8_32_4__b1`、一条 `MulsImpl`、`repeats=32`、无数组），所以 13 个已验证 case 的行为没被动。

### `model` 现在是一道阶梯

失败落在哪一层，一眼就能看出来（和 `bare` 同一套纪律）：

```
sum_all / mean_all / matmul / bias / relu / mse / mlp(fwd+bwd)
```

每一项都和手写 numpy 比，报 `max_abs_err` 与首元素。第一个 WRONG 就是地板。

## 第六个真 bug：内核符号按名字缓存，`sum` 和 `mean` 撞名

第二次 `model` 的阶梯给出了一件很干净的事：`sum_all` / `matmul` / `bias` / `relu` / `mse` 全对，
只有 `mean_all` 错，而且**错得正好是 sum 的值**（`want +0.0363, got +4.6517`，而 4.6517 正是 sum，
0.0363 = 4.6517/128）。生成的代码是对的（`*(data0_1+0) = ((*(buf0+0))*0.0078125f);`），CPU 上也对。

根因在内核名字：

```
p = a*a;  p.sum();  p.mean()   ->  kernel names: ['r_32_4', 'r_32_4']
```

tinygrad 用**形状模式**给内核起名，两个体不同的内核可以同名（它自己不怕，因为程序缓存按源码哈希）。
但这个名字在这里是**运行期查符号的名字**，而 `AscendDevice.register_kernel` 是按名字缓存的：

```python
if (stub:=self.binaries.get(name)) is not None: return stub
```

于是 mean 的 ELF 从没注册过，launch 拿到的是 sum 的 stub ⇒ 卡上跑的是 sum 的代码。
MLP 的 loss 和 4 个梯度也是同一批撞名，所以一起错。

修法：缓存键换成 `(name, sha256(ELF))`，并在同名不同体时打一行提示（这是预期内的，不是错误）。
同一批还收紧了一处**测量自身的问题**：`model` 的容差原来固定 `atol=2e-2`，导致 MLP 的 `w1`
在"全 0 梯度"下也显示 OK（`max_abs_err=0.0184`）。现在 `atol` 随该张量自身的幅值缩放，
全 0 不可能蒙过去。

## 第一期结论（`1637a2cd1` 之后，真 310B1 实测）

```
sum_all  OK  4.77e-07     mean_all OK  3.73e-09     matmul OK  2.98e-08
bias     OK  0            relu     OK  0            mse    OK  1.86e-08
mlp  loss OK 0   w1 OK 1.86e-09   b1 OK 7.45e-09   w2 OK 1.86e-09   b2 OK 0
0 wrong
```

一个两层 MLP 的**前向 + 反向**在这张卡上数值精确（误差 ~1e-9，fp32）。至此能说清的三件事：

1. **逐元素、拷贝、归约、matmul、反向**都能出码并在 310B1 上算对（13 个 case + 7 级 `model` 阶梯）。
2. 这条路上修的六个 bug 全部在**我们自己的代码或对这颗核的错误假设**里，没有一个是"驱动不配合"：
   `elf64-hiipu`、`TPipe` 在 AIV-only 下必挂、UB 越界/临时槽、只写 buffer 也做 GM→UB、
   `__ubuf__` 数组、跨 lane 归约、内核符号撞名。
3. **时间账要按三段读**，混在一起就会得出错误结论（我连续错了两次）：

| 段 | 数字 | 怎么量 |
|---|---|---|
| lowering（一次性） | 卡上 **1040ms**、x86 上 1880ms | 第一次 realize，包含 tinygrad 的 rewrite 和跑 ccec 的进程池 |
| 稳态每步 | x86 上 **20–26ms** | 同形状的新 tensor 再来两步（`model` 现在跑三步取中位数） |
| 设备侧 | 这 8 个内核共 **0.8ms** | 重放录到的 launch |

所以"这个 MLP 要 1 秒"是错的，那是 lowering；真正每步 20ms 量级，其中设备只占 0.8ms，
其余是 host dispatch（和 `sweep` 里 2.4ms/realize 那个数一致）。

### host 那 33ms 有个现成的解：TinyJit

`warm 34ms / device 0.9ms` 说明稳态全在 host。我们的后端自己（`pack_params` + `rtKernelLaunch` + 一次 sync）
在 8 个 launch 里只要 ~1ms（重放就是这个数），所以那 33ms 是 tinygrad 每步重新走图。

`TinyJit` 把发射录下来重放，x86 上实测：

```
call 0 (capture): 2561 ms      <- 含 lowering
call 1 (capture): 16425 ms     <- jit 捕获那一轮又 lower 了 12 个内核
call 2 (replay):     1.2 ms
call 3 (replay):     0.9 ms
```

即**每步 20ms → 1ms**，而且设备侧那 0.9ms 没变 —— 省掉的全是 host 的重复调度。
`model` 现在会跑这一段，并对**重放出来的 loss 和四个梯度**做同样的 numpy 校验（重放必须给同样的数，
否则这个加速没意义）。卡上第一次跑就抓到了它：`replay 5 ms`，loss 精确，但四个梯度错了，而且
`w1` 的首元素正好是真值的 4 倍 —— 因为**捕获重放会重复累加**：

```python
# tinygrad/tensor.py 的 backward()
if t.grad is None: t.grad = g
else: t.grad.assign(t.grad + g.to(t.grad.device))   # 这是内核
```

`t.grad = None` 是 Python，只在捕获时发生一次；`assign(grad + g)` 是内核，每次重放都再跑一遍。
所以 **jit 里的反向必须用函数式的 `loss.gradient(*params)`**（每次都算出新的 buffer，没有累加）。
换成它之后 CPU 上 0.7ms/步、五个量全部精确（~1e-9）。这是使用约定，不是这颗卡的毛病 ——
但它会安静地把梯度乘以步数，所以写在这儿。

### 收尾数字（全绿）

```
sum_all OK   mean_all OK   matmul OK   bias OK   relu OK   mse OK
mlp      cold 1061 ms (lowering), warm 34 ms per step
mlp jit  capture 144 ms, replay 3 ms per step
  jit loss/w1/b1/w2/b2 全部 OK（~1e-9）
device   8 kernels replayed: 0.8 ms
0 wrong
```

即：**一个能训练的 MLP，每步 3ms，其中卡上 0.8ms**。这就是第一期"能算对 + 能跑"的收尾。

### 第二期按这个排序

| 顺序 | 做什么 | 依据 |
|---|---|---|
| 1 | ~~稳态用 `TinyJit`~~ **已完成**：卡上 34ms → 3ms，数值不变 | 34ms 里 33ms 是 host 重新走图 |
| 2 | **Cube**（`mad` / `load_cbuf_to_ca|cb` / `copy_matrix_cc_to_ubuf`）接 `Ops.WMMA` | 现在每步 3ms 里 0.8ms 是卡：8 个内核里有 6 个是 `r_*`，单核标量路径，每个约 100µs（已是 launch 地板）。真模型要靠 Cube |
| 3 | lowering 1040ms 能不能靠缓存摊掉 | 每个新图一次；多内核模型会放大到分钟级 |
