# `--arch` 分档：三代、两类、每个核自己的 ISA

`--cce-aicore-arch=` 不是一维的开关。三个维度互相独立，必须分开记：

1. **代际（generation）**：Atlas 三代，1 = `dav-c100`/`dav-m100`，2 = `dav-c220`/`dav-m200(-vec)`，3 = `dav-c310`/`dav-m300`/`dav-m310`。
2. **架构类（family）**：`split` = cube 与 vector 是物理分开的两个核（`cube_vector_combine=split`、`core_type_list=CubeCore,VectorCore`、`vector_core_cnt = 2×ai_core_cnt`）；`fused` = 一个 AICore 内含 cube+vector、共享 UB；`hybrid` = 同一硅片上两种模式都有。
3. **ISA**：那个核上有哪些 intrinsic、支持哪些 dtype。

**代际和架构类不可互推**：第一代 fused、第二代 split、第三代又 fused 回去。这正是不能只按一个维度分档的原因。

前两个维度在 `compiler/data/platform_config/*.ini` 里能读到；第三个维度**任何文件都没写**，只存在于 ccec 的 feature gate 里，所以是**测出来的**（`extra/ascend/probe_archs.py`）。

## 分档总表（ISA 列全部实测）

| arch | 代 | 类 | tier | UB | core | 标量浮点 | vadd(f32) | vexp(f32) | vsqrt(f32) |
|---|---|---|---|---|---|---|---|---|---|
| `dav-c100` | 1 | fused | `classic` | 262144 | 32 | 是 | 是 | 是 | 是 |
| `dav-m100` | 1 | fused | `classic` | — | — | **否** | 是 | **否** | **否** |
| `dav-c220-cube` | 2 | split | `no-dma` | — | — | ? | ? | ? | ? |
| `dav-c220-vec` | 2 | split | `classic` | 196608 | 24 | 是 | 是 | 是 | 是 |
| `dav-m200` | 2 | fused | `classic` | 262144 | 10 | 是 | 是 | 是 | 是 |
| `dav-m200-vec` | 2 | fused | `classic` | 262144 | 10 | 是 | 是 | 是 | 是 |
| `dav-m201` | 2 | fused | `classic` | — | — | 是 | 是 | 是 | 是 |
| `dav-m210-vec` | 2 | fused | `unprobed` | 262144 | 10 | ? | ? | ? | ? |
| `dav-c310` | 3 | hybrid | `no-kernel-api` | 253952 | 8 | ? | 否 | 否 | 否 |
| `dav-c310-vec` | 3 | split | `no-kernel-api` | — | — | 否 | 否 | 否 | 否 |
| `dav-m300` | 3 | hybrid | `ascendc` | 253952 | 1 | 是 | 否 | 否 | 否 |
| `dav-m310` | 3 | fused | `ascendc` | 253952 | 4 | 是 | 否 | 否 | 否 |
| `dav-310r6` | — | hybrid | `unprobed` | 253952 | 24 | ? | ? | ? | ? |
| `dav-l100` | — | fused | `classic` | — | — | 是 | **否** | 否 | 否 |
| `dav-l200` | — | fused | `classic` | — | — | 是 | **否** | 否 | 否 |
| `dav-l210` | — | fused | `no-dma` | — | — | ? | ? | ? | ? |
| `dav-l300` | — | fused | `no-kernel-api` | — | — | 是 | 否 | 否 | 否 |
| `dav-n350` | — | fused | `no-dma` | 32768 | 1 | ? | ? | ? | ? |
| `dav-s200` | — | fused | `classic` | 196608 | 1 | 是 | **否** | 否 | 否 |
| `dav-t100` | — | fused | `classic` | — | — | 是 | **否** | 否 | 否 |
| `dav-t200` | — | fused | `classic` | — | — | 是 | **否** | 否 | 否 |
| `dav-t300` | — | hybrid | `no-kernel-api` | 30720 | 1 | 是 | 否 | 否 | 否 |

`—` = 这个 toolkit 没说（不猜，代码里是 `None`，用之前必须补上）；`?` = 没测。

## 拓扑：A1（紧耦合）vs A2（解耦）—— 排布数据流的分水岭

代际/架构类/ISA 之外还有一条更本质的轴：**Cube 与 Vector 是不是同一个核**。这条轴决定了同一个算子
该在一个 kernel 里写完，还是拆成两次 launch 加跨核同步。

前一代（Ascend 310 / 310P / 910A）：一个 AI Core 内含 Cube + Vector + Scalar，**共享 UB 与 L0C**，
Cube 的结果（L0C）可以直接交给 Vector，不经过外部存储。

Atlas A2（Ascend 910B）：AIC 与 AIV 是**物理分离**的两个核，各自有独立的 Scalar 控制流与指令队列，
**1 AIC : 2 AIV**；L1（512KB）/ L0C（128KB）归 AIC，UB（192KB）归每个 AIV 各自所有。两者之间
**没有片上私有总线**，只能经 GM（实际驻留 L2）交换，并且要用 `CrossCoreSetFlag/CrossCoreWaitFlag` 显式同步。

这两句话在 `platform_config/*.ini` 里是**明文**的，不需要猜：

| SoC | `core_type_list` | `cube_vector_combine` | ai_core | vector_core | L1 | L0C | UB | 拓扑 |
|---|---|---|---|---|---|---|---|---|
| `Ascend910A` | `AICore` | — | 32 | 0 | 1 MB | 256 KB | 256 KB（共享） | `coupled` |
| `Ascend310P3` | `AICore,VectorCore` | — | 8 | 7 | 1 MB | 256 KB | 256 KB（共享） | `coupled` |
| `Ascend910B1` | `CubeCore,VectorCore` | `split` | 24 | **48** | 512 KB | 128 KB | **192 KB × 2** | `decoupled` |
| `Ascend310B1` | `AICore,VectorCore,CubeCore` | `fuse,split` | 1 | 1 | 1 MB | 128 KB | 248 KB | `hybrid` |
| `dav-m100` | 无 ini | — | — | — | — | — | 未知 | `coupled`（按代际） |

`vector_core_cnt / ai_core_cnt` 就是配比：910B 的 `48 / 24 = 2`，即 1 AIC : 2 AIV。
代码里对应 `CCEArch.coupling / aiv_per_aic / cube_vector_path / needs_crosscore / ub_total_vector / max_blocks /
strategy()`，`probes.py p8` 把上表整张固化。

### 数据流：两条路不能混用

```
【紧耦合, A1】GM ─(MTE2)→ L1 ─(MTE1)→ L0A/L0B → Cube → L0C ─(直连/经 UB)→ Vector ─(MTE3)→ GM
【解耦,   A2】[AIC] GM ─(MTE2)→ L1 → L0A/L0B → Cube → L0C ─(FixPipe: 量化/转精度/bias/ReLU)→ GM / L2
              [AIV] GM/L2 ─(MTE2)→ UB(192KB) → Vector ─(MTE3)→ GM
```

A2 多出来的 **FixPipe + BiasTable / Fixpipe Buffer** 让反量化、FP32→FP16/BF16、加 bias、ReLU 在 L0C
写回的沿途就做完，不唤醒 AIV；真正需要 Vector 的复杂后处理（Softmax/LayerNorm/RoPE）才落 L2 再被 AIV 读回。

### 对我们的排布的实际影响

1. **UB 预算按 AIV 算**：A2 的 `ub_size=196608` 是**每个 AIV** 的，整芯片 384KB。我们的 emitter 现在的
   `assert ub <= ub_size` 正好是 per-AIV 口径（对），但绝不能拿 384KB 去分块。
2. **blockDim = 向量核数**：A2 上 `blockDim` 是 48 而不是 24。按 AI 核数切的 grid 会让一半向量单元闲着
   ——`AscendProgram.warn_grid()` 现在会在 `blocks > max_blocks` 时打一次提示。
3. **cube 与 vector 的拆合**：A1 上应该把后处理**融进同一个 kernel**（L0C→UB 不过内存）；A2 上必须拆成
   两次 launch，中间结果过 GM/L2，并用 `CrossCoreSetFlag/CrossCoreWaitFlag` 同步（FlashAttention 那种
   Cube-Vector 流水就是靠这个 + L2 带宽掩盖往返延迟）。
4. **所以 P2 的分块参数要分档**：A1 一个 block 可用满 256KB UB；A2 每 AIV 192KB、块数是 2×AI 核数，
   ping-pong 双缓冲的粒度也不同。这就是"排布 A1 和 A2 的数据流要用不同策略"的代码落点。

## grid 是怎么来的：SPLIT 策略（读出来的，不是猜的）

`blockDim` 不是后端定的，也不是 `local_max` 定的。链路是这样：

1. `codegen/opt/heuristic.py` 决定把哪个轴切成 `LOCAL`、切多大：
   ```python
   local_sz = next((x for x in ([32] * (axis == 0) + [16,8,4,3,2])
                    if k.full_shape[axis] % x == 0 and local_size * x <= 128), None)
   ```
   —— **local 上限 32、整个 workgroup 上限 128 元素**，写死的（GPU/OpenCL 的直觉）。
2. `codegen/gpudims.py::get_grouped_dims` 把 `local_shape` 按 `local_max` 重新分组：`local_max` 只是
   **改变 local 轴的形状，不改变它的乘积**。所以 `A_LOCAL=8` 试过没用——本地元素数还是 32。
3. 块数 = `N / (upcast × local)`。upcast 来自同一函数里的 `[3,4]`（非 vector 目标），于是：

| N (fp32, 910B) | 生成的 kernel | blocks | 48 个 AIV 上的占用 |
|---|---|---|---|
| 256 | `E_2_32_4` | 2 | 4% |
| 1024 | `E_8_32_4` | 8 | 17% |
| 4096 | `E_32_32_4` | 32 | 67% |
| 8192 | `E_64_32_4` | 64 | 1.3 波 |
| 65536 | `E_512_32_4` | 512 | 10.7 波 |
| 1M | `E_8192_32_4` | 8192 | 170 波 |

两头都不对：小张量喂不饱 48 个 AIV；大张量每个 block 只有 128 元素 = 512B，DMA 启动开销占比很高。
对昇腾想要的恰好相反——**per_block 应该按 UB 预算（十几~几十 KB）定，块数按向量核数定**。

**没有改 tinygrad 的启发式**：那是所有后端共享的路径，没有卡没法验证收益，改错了影响面很大。
现在只做两件事：`AscendProgram.check_grid()` 把两个方向都报出来（占用率过低 / 波次过多），
`probes.py p11` 把上面这张表和"两个常量还在不在"钉住（上游一改，probe 就响）。

真要做，落点很清楚，二选一：
- 给 `Renderer` 加一个"每 block 目标字节数"之类的钩子，在 `heuristic.py` 那段读它，而不是写死 32/128；
- 或者走 `BEAM=1` 让 tinygrad 自己按实测时间搜（需要真卡，且要能跑 benchmark）。

顺带一个没敢碰的相邻问题：`renderer.vector_bytes` 我们没设（默认 0），所以 upcast 走的是 `[3,4]` 而不是
vector 目标的 `[128]`。设成 128B 会让它一次 upcast 到 128 个元素 = 32 个 fp32 lane 的 4 倍，和我们的
`lanes`/mask 窗口对不上，得先想清楚再动。

## 五个 tier，各自的规则

`--arch` 的第二条正交轴是**用哪套编程接口**，同样是测出来的：

| tier | arch | 可用接口 | codegen |
|---|---|---|---|
| `classic` | c100, m100, c220-vec, m200(-vec), m201, l100, l200, s200, t100, t200, 310r6 | 裸 intrinsic（部分还有 AscendC） | `CCERenderer` |
| `micro` | **m300, m310** | 只有寄存器+谓词形式（`vsldb/vmuls/vsstb`），内存形式被 ccec 拒绝 | `CCERenderer`（micro body） |
| `ascendc` | c100, c220-vec, m200(-vec) | AscendC 张量层（`TPipe`/`TBuf`/`DataCopy`） | `CCEAscendCRenderer` |
| `no-kernel-api` | c310, c310-vec, t300, l300 | 两套都没有 | 无法 target |
| `no-dma` | c220-cube, n350, l210, m210-vec | 连 `copy_gm_to_ubuf` 都没有 | 无法 target |
| `unprobed` | — | 名字 ccec 认识但没测 | 不 gate，让 ccec 判定 |

`ascendc` 这一列同样是实测的，而且和 toolkit 里每架构的 impl 目录一一对上：

```
ascendc/include/basic_api/impl/dav_{c100,c220,m200,m300,m310}     ← 有目录
ascendc=yes : dav-c100 c220-vec m200 m200-vec m300 m310
ascendc=error: dav-m100 m201 m210-vec c310(-vec) l100 l200 s200 t100 t200 t300 l300 310r6
```

注意两个反直觉的点：**`dav-m100` 没有 AscendC 后端**（它只能走裸 intrinsic，而裸 intrinsic 又不给标量浮点 —— 所以 m100 的浮点必须由我们自己发向量指令）；**`dav-m201` 也没有**，尽管它和 m200 是同一代。

## AscendC 这条路长什么样

同一套单 tile 模型，只是换一套原语。`CCEAscendCRenderer` 生成的东西：

```cpp
#include "kernel_operator.h"
using namespace AscendC;
#define data0_1024 d0
#define data1_1024 d1

extern "C" __global__ [aicore] void E_8_32_4(GM_ADDR p0, GM_ADDR p1) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> b0;
  TBuf<TPosition::VECCALC> b1;
  pipe.InitBuffer(b0, 4096);
  LocalTensor<float> d0 = b0.Get<float>();
  GlobalTensor<float> g0;  g0.SetGlobalBuffer((__gm__ float*)p0);
  ...
  DataCopy(d1, g1, 1024);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  for (int lid = 0; lid < 32; ++lid) {
    int gidx0 = (int)GetBlockIdx();   /* 8 */
    data0_1024(alu0) = (val3*3.0f);   /* 元素访问，不是指针运算 */
  }
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  DataCopy(g0, d0, 1024);
}
```

关键点：AscendC 的 `LocalTensor` **有元素访问 `d(i)` 但没有指针运算**（`d + i` 会被解析成向量加法的重载，直接编译失败）。所以 `render_access` 被重写成 `d(idx)`，tinygrad 逐 lane 的 body 其余部分原样保留。

**选哪个 emitter 不需要配置**：两个 renderer 各自在构造时 gate 自己的 arch，tinygrad 的 `select_first_inited` 自然选出能用的那个；`A_ASCENDC=1` 可以在两套都支持的 classic arch 上强制走 AscendC。

## AscendC 的头文件

```
-I<toolkit>/aarch64-linux/ascendc/include
-I.../ascendc/include/basic_api
-I.../ascendc/include/basic_api/interface
-I.../ascendc/include/basic_api/impl        ← kernel_tpipe_impl.h / kernel_tensor_impl.h 在这
-I.../ascendc/include/highlevel_api
```

注意 toolkit 里有两套 `ascendc`：`aarch64-linux/include/ascendc/`（有 `kernel_operator.h` 但**没有** `impl/`，直接 `#include` 会 `kernel_tpipe_impl.h not found`）和
`aarch64-linux/ascendc/include/`（完整）。只有后者能用。

## 三条必须遵守的硬规则（都由 probe 得出）

1. **永远不要用 `-cube` 的 arch 名**。`dav-c220-cube` 上 `copy_gm_to_ubuf` 直接
   `does not support the given target feature` —— 我们的 kernel 是 AIV 代码，必须用 SoC 的 `-vec` arch。
   `cce_arch.arch("dav-c220")` 会自动解析成 `dav-c220-vec`。
2. **`vadd` 存在 ≠ 全 dtype 存在**。`dav-s200`/`dav-t100`/`dav-t200`/`dav-l100`/`dav-l200` 上 `vadd` 只有
   fp16 和 int，**没有 fp32**；`dav-m100` 有 fp32 的 `vadd/vmul`，但 `vexp/vln/vrelu` 只有 fp16、`vsqrt` 完全没有。
   所以 dtype 必须逐 op 查表，不能按 arch 一把梭。
3. **标量浮点只有 m100 和 c310 不支持**。其余 arch 上逐 lane 的 `uc[i] = ua[i] + 1.0f` 是合法的，
   所以"per-lane 标量 emitter"在 `classic` tier 上（除 m100）今天就能跑；m100 才是必须走向量路径的那个。

## 代码里怎么体现

`tinygrad/runtime/support/cce_arch.py`：

- `soc_table()` 解析 65 个 SoC ini → `CCEArch`（ub_size / ub_block / ub_burst / vec_calc / core 数 / l1 / l0c / smask / family / generation）；
  **优先取 `CCEC_AIV_version`**，绝不悄悄落到 cube arch。
- `ISA` / `SCALAR_FP` 是上表的机器可读版本，注释里写明是 probe 生成、不要手改。每格三字符
  `hfi`，取值为 `y`（编译通过）/ `n`（该核 gate 掉）/ `u`（不知道，probe 的签名写错了 → 不 gate）。
- `arch(name)` 接受 dav 名或 SoC 名；裸 split arch → 落到 `-vec`。
- `CCEArch.require_vectors()` 按 tier 抛 `ArchNotSupported`，把"为什么不行"写进异常。
- `CCEArch.require_scalar_fp()` 在 `render_kernel` 里检查 kernel 是否含逐元素浮点运算。
- `ub_size is None` 时**不**给默认值：`dav-m100` 没有 platform ini，就必须 `A_UB_SIZE` 或从真卡读。

`extra/ascend/probe_archs.py` 重新生成上表：

```
python extra/ascend/probe_archs.py                       # 打印
python extra/ascend/probe_archs.py --json arch.json      # 落盘，用来 diff 我们的表
```

CANN 升级后跑一次 diff，任何一格变了都是必须跟的变更。

## 本机实测的端到端结果

同一段 tinygrad 图（int 一份 + float 一份），每个 arch 一个进程，全部由 ccec 编出真 ELF。
P1.7 之后 float 不再靠标量浮点，所以 dav-m100 也从"被拒绝"变成"走向量指令编过去"：

```
dav-c100        int OK, fp OK      裸 intrinsic
dav-c220-vec    int OK, fp OK      裸 intrinsic
dav-m200(-vec)  int OK, fp OK      裸 intrinsic
dav-m201/l200   int OK, fp OK      裸 intrinsic（无 platform ini，UB 未知）
dav-s200        int OK, fp OK      裸 intrinsic（fp 走标量；向量路径对它拒绝猜）
dav-t200        int OK, fp OK      裸 intrinsic
dav-m100        int OK, fp OK      fp = 整块向量指令（fill 走位型存储）
dav-m300        int OK, fp OK      AscendC emitter（fp 走 Duplicate/Muls/Adds）
dav-m310        int OK, fp OK      AscendC emitter
dav-c220-cube   int 被拒绝（cube 核没有 MTE2）
dav-c310        int 被拒绝（两套接口都没有）
dav-310r6       int 被拒绝（ccec 认识 copy_ubuf_to_gm 的签名，但对这个 arch 关掉了这个 feature）
```

`python extra/ascend/probes.py p5` 固化前两项，`p7` 固化"每个 arch 生成的到底是哪种形态"。

## P1.7 之后：ISA 又多了一维 dtype

`arch.has(op, dtype)` 的第二维是必须的：`dav-m100` 的 `vadds/vmuls` 对 half/float 是 `y`，对 **int 是 `n`**，
而 `vadd/vmul/vmax` 对 int 是 `y`。所以"m100 能不能做这个算子"必须连 dtype 一起问，
gate 写成 `has(op, kind) is not True -> 退回逐 lane`（kind ∈ half/float/int）。
AscendC 侧同理：int 的 `Adds/Muls/Duplicate` 在 c100/m300 上会命中一个被 gate 掉的 `vadds` 变体，
所以 AscendC 只对 float tile 走向量路径，int 保留原来的逐 lane body。

## 一块真 310B1（dav-m300）量出来的事

本机没有卡，所以这一节每一条都来自用户那张 310B1 的实测（`oncard.py bare` 的九级阶梯 + `--only=` 系列）。
它推翻了"m300 应该走 AscendC 张量层"这个纯离线推断：

| 事实 | 证据 |
|---|---|
| 产物必须是 `elf64-hiipu` | 不加 `--cce-aicore-only` 时 ccec 出的是 `elf64-littleaarch64` 主机对象（`.text` 是 aarch64 桩、内核塞在 `__aicore_rel_binary` 里），驱动把 `.text` 当内核跑 → 空内核也报 507035/507015 |
| `AARF` 派到 AIV，`CUBE` 派到 AIC | 同一批内核换个 magic，错误码从 507035（vector core exception）变成 507015（aicore exception） |
| **`TPipe` 在 AIV-only 下发必挂** | `impl/kernel_tpipe_impl.h` 的 `TPipe::Init()` 里，`__NPU_ARCH__ == 3002` 分支**没有** 2201 分支那句 `if ASCEND_IS_AIC` 守卫，直接 `SetFlag<HardEvent::M_MTE1>`（cube 的 M 流水）×3 → 507035，函数体为空也一样 |
| 内存形式向量指令在这块硅上不存在 | `vmuls(dst, src, s, rep, ...)` 对 dav-m300 报 `no matching function`；同一条源码 m100/m200 能过 |
| 寄存器+谓词形式能跑且精确 | `__VEC_SCOPE__{ preg=movp_b32(); vsldb/vmuls/vsstb }`，`max_abs_err=0`；`__VEC_SCOPE__` 的循环计数器必须是 `uint16_t` |
| 一次 repeat = 128B = 32 个 fp32 | 只写一条 256B 的猜想被证伪：前 32 个元素对、后面是 0 |
| 厂商的指针级 `*Impl` 也能直接调 | `MulsImpl<float>(dst, src, s, mask, repeats, UnaryRepeatParams)` 取裸 `__ubuf__` 指针，同样 `max_abs_err=0` —— 这是 micro tier 采用的形态 |
| `copy_*` 的 lenBurst 单位是 32B 块 | 128 个 float 要 16 而不是 4；写错时不会报错，只是搬得少（`dma` case 因为没有数值校验活过了六轮） |
| 标量写 UB 后必须等 `PIPE_S`，不是 `PIPE_V` | per-lane body（`permute` 的拷贝 kernel）用 `set_flag(PIPE_V, PIPE_MTE3)` 等了一个什么都没做的流水，MTE3 读到未落地的 UB → 输出全 0；改成 `PIPE_MTE2→PIPE_S→PIPE_MTE3` 后 `max_abs_err=0` |
| 整块 DMA 的 kernel 只能单核跑 | 同一个 kernel 修完同步仍全 0：两个 block 各自 `copy_ubuf_to_gm(g0, ub, …)`（没有 block 偏移）而 body 只算自己那半块 UB，整块写回同一段 GM → 互相覆盖。改成只让 block 0 跑、核内 `for gb` 遍历各 block 切片后精确 |

所以 tier 从"m300/m310 用 AscendC"改成 **micro**：同一个 tile planner、同一套 DMA 与事件（实测可用），
向量语句换成 `MulsImpl/AddImpl/DuplicateImpl` 这类指针级入口，`repeats = bytes/128`。
`TPipe`/`LocalTensor`/UB 分配器一概不要 —— UB 布局仍归离线 planner。

实测的端到端结果见 `REPORT1.md`：13 个 case，10 ok / 3 skip / 0 failed，全部 `max_abs_err=0`。

```
fill  max_abs_err=0  5.3 ms      mul  max_abs_err=0  6.9 ms
add   max_abs_err=0 13.2 ms      half max_abs_err=0 13.2 ms
permute max_abs_err=0 6.6 ms     int32 max_abs_err=0 6.2 ms
```

毫秒级不是算力问题，是 P11 里那个 grid：每 block 只有 128 元素，8 波 512B 的启动/搬运开销。
性能工作（grid-stride / persistent block、dual-buffer）排在数值正确之后。

### 多切片体：先证伪"守卫"假设（离线，看的是 `.text` 而不是源码）

`A_UNROLL` 的发射体在卡上错（`got[i] = 9·x[8+32i]`：乘了两次、按 32 元素 = 128B = 一个 repeat 的步长错位），
而手写的同形状 8 片精确。源码层面发射体只比手写版多三处：`#define` 指针、内联的 `get_block_idx()`、
和包住尾部切片的 `if`。**用 `llvm-objdump -d --section=.text` 把这三处的假设逐个钉死：**

| 比较 | 结果 |
|---|---|
| `bare unroll_mul_blocks`（无守卫）vs `unroll_mul_guard`（加那个 `if`） | `.text` 都是 `0x224`、135 条指令，**反汇编逐条相同**（只有符号名不同）→ ccec 直接把守卫消掉，守卫不是 bug |
| 发射器的 2 片体（`A_UNROLL=2 A_COALESCE=0`）vs 手写 `unroll_mul_blocks` | 同样 `0x224` / 135 条，**逐条相同**（只差一个 `<not available>` 对齐偏移）→ 2 片体编译出来的机器码与手写版是同一份 |

结论：**"分支/重复声明"两个假设都死了**。指令相同而卡上结果不同，差异只能在运行期
（blockDim、参数、或这颗核对"一个 block 跑多片"这件事本身）。所以那两个 bare case 保留下来当**对照组**：
它们和发射体是同一份机器码，卡上若 `unroll_mul_blocks` 精确而 `emitted` 不精确，问题就不在内核里。

方法上值得记一笔：`unroll_mul_blocks` 与 `unroll_mul_guard` 的 ELF 长度都是 35464 字节但 sha 不同 ——
长度相同并不等于代码相同，要看 `.text` 反汇编；而 sha 不同也不等于代码不同（`.symtab`/`.comment` 也在内）。

### 结论：一个 block 只能跑一片，`unroll` 整条路径删掉

上一节把"守卫"和"重复声明"排除之后，卡上给了最后一组数（`bare unroll_mul_blocks` / `unroll_mul_guard`）：

```
unroll_mul_blocks WRONG  max_abs_err=0.751, 448/1024 off, first [0,1,2,3,4,5]
unroll_mul_guard  WRONG  max_abs_err=0.751, 384/1024 off, first [256,257,258,...]
```

两份**同一份机器码**（`.text` 逐条相同，见上一节），错法却不一样 —— 错的位置集合和个数都不同。
这不是"发射器写错了"，是**竞态**：一个 block 里让同一条向量流水先后碰同一对 UB，靠 flag 配对
在这颗核上是不可靠的。再叠加旧事实（标量循环里的 DMA + 向量 intrinsic 不迭代：`loop_addr` / `grid_mul`），
规则可以写成一句：

> **dav-m300 上一个 launch 的一个 block 只跑一片；片数只能靠 coalescing 变大（一次 DMA + 一条向量调用），
> 不能靠"多片/循环/ping-pong"。**

于是 `_unroll` 连同 `A_UNROLL` 一起删掉（`unroll_mul_sync` 那个 8 片精确的例子保留为反例：
它是 blockDim=1 且地址里没有 `get_block_idx()`，说明"多片"不是完全不可能，只是不可靠到不能当基础）。
`decls=False` 那个只为多片存在的参数也一起去掉。

## 第二期第一问：这颗核的 Cube 能不能用（离线结论）

厂商 8.3 这套头文件里**没有**老的裸 intrinsic（`copy_gm_to_cbuf` / `load_cbuf_to_ca` / `mad` 在整个
toolkit 里都搜不到），Cube 只有 AscendC 张量 API 一种形态：
`TPipe` + `TBuf<TPosition::A1|B1|A2|B2|CO1>` + `LocalTensor` + `LoadData(LoadData2DParams)` +
`Mmad(dst, fm, filter, MmadParams{m,n,k,unitFlag,cmatrixSource,cmatrixInitVal})` + `DataCopy`。

这里有个反转：`TPipe` 在 AIV 上必挂，是因为 `TPipe::Init()` 的 `__NPU_ARCH__ == 3002` 分支少了
`if ASCEND_IS_AIC` 守卫；**AIC 分支是有那句守卫的**。所以离线先钉住"能不能编"：

```
ccec --cce-aicore-arch=dav-m300 --cce-aicore-only → 编过了
产物 elf64-hiipu，.text 0x7ac（1964 字节 / 491 条指令），符号只有 cube_mm / cube_mm$local
没有 .vector.thread（AIV 内核才有）
```

于是第二期的门槛从"有没有 Cube 指令"变成"**AIC 分支的 TPipe 在硅上跑不跑**"——
那正是 `oncard.py cube` 要回答的：16×16×16 fp16，全 1 输入（任何布局都得 16.0，只证明流水活），
magic 必须用 `CUBE`（AIC 内核注册成 AARF 会被派到向量核）。

## 第二期第二问：Cube 在硅上的实测配方（`dav-m300`，310B1）

16×16×16 fp16 单块**精确**：`mm_bt` `max_abs_err=0`，256/256 个输出全部写出。配方逐条照抄即可：

```
A: GM(ND) --DataCopy 平搬--> L1(A1) --LoadData ifTranspose=false--> L0A
B: GM(ND) --DataCopy 平搬--> L1(B1) --LoadData ifTranspose=true --> L0B    ← 只有 B 要转置
Mmad(l0c, l0a, l0b, MmadParams(16, 16, 16, 0, /*cmatrixSource*/false, /*cmatrixInitVal*/true))
出: DataCopy(gm, l0c, DataCopyCO12DstParams(16, 16, /*dstStride*/2, 0, NoQuant, 0, false, /*nz2nd*/false))
同步: MTE2_MTE1 / MTE1_M / M_FIX 各一对，三处都不能省
```

### 布局是拟合出来的，不是猜的

`mm_rand` 用两个互质的小整数图案相乘（fp16 精确、和值远小于 2048），错的时候让探针把
A/B/输出三个位置各"平读/转置"共 8 种组合都拿去和实测输出比，报出能解释的那一组：

```
mm_rand   layout fit: A:nd B:nz out:nd
```

注意 `mm_pat`（`A @ I = A`）对布局是**盲**的：装载和落盘施加同一个置换时会互相抵消，它精确
并不说明布局对。要判布局必须用非平凡的 B。

### 五个事实，全部有卡上证据

| 事实 | 证据 |
|---|---|
| AIC 内核体执行、参数打包正确 | `store`：一个 `SetValue(0,123)`，读到 123 |
| `TPipe::Init()` 在 AIC 分支合法 | `tpipe`：同上一句加一个 `InitBuffer`，仍是 123（AIV 上必挂，见上文） |
| CO1 是独立地址空间 | `regs`：A1=0 B1=512 A2=0 B2=0 CO1=0，`pos=7`，`GetSize()=256`（1024B） |
| L0C 只有 fixpipe 一条出路 | `DataCopyL0C2L1` 在 `__NPU_ARCH__==3002` 上 `ASCEND_ASSERT(false)` |
| 标量单元写不进 L0C | `l0c_store` 读回的是 L0C 残留（每次运行不同），不是写进去的 7 |

### 两个静默失败，是这一期最贵的两个坑

1. **`nz2ndEn=true` + 元素 stride = 一个字节都不写**，不报错、不写半行，输出缓冲里的哨兵原样
   返回。只有 `nz2ndEn=false` + `dstStride` 以 32B block 计（16 个 fp32 = 64B = 2 block）才动。
   之前所有"全 0"都是这一个参数，与流水序无关。
2. **`DataCopy(gm, local, count)` 解析到 `UB->GM` 重载**（唯一吃纯 count 的那个），把 L0C 张量
   传进去会被当成 UB 地址读，同样静默返回全 0。L0C 出 GM 必须用 `DataCopyCO12DstParams`。

### 队列是独立的：flag 不能省

M / MTE1 / MTE2 各自排队，无 flag 时指令**可以任意顺序执行**。实测同一份无 flag 的代码两次
运行结果不同（一次精确、一次垃圾），所以 `SET/WAIT` 三对是必需项，不是优化。`mm_blk` 和
`mm_bt_race` 两级现在只报 `RACE`（这次谁赢了），不计入通过——"赢过一次"不构成证据。

判据只看一条：`python extra/ascend/oncard.py --arch dav-m300 cube` 里 `mm_bt` 是否
`max_abs_err=0`。

### 一次 mad 的 K 到 1024（`dav-m300` 实测，生成器直出）

`k32e`/`k32f` 当初只把 K 推到 32，是因为手写的那份就停在那里，不是因为卡到了上限。生成器接手后
一路走上去，`emit_k32/64/128/256/512/1024` **全部 `max_abs_err=0`**：

| K | `repeatTimes` | `srcStride` | L1 每份 | 结果 |
|---|---|---|---|---|
| 16 | 1 | 0 | 512B | OK |
| 32 | 2 | 1 | 1KB | OK |
| 64 | 4 | 1 | 2KB | OK |
| 128 | 8 | 1 | 4KB | OK |
| 256 | 16 | 1 | 8KB | OK |
| 512 | 32 | 1 | 16KB | OK |
| 1024 | 64 | 1 | 32KB | OK |

两件事因此改写：

1. **"累加不可达"不再挡路**。K 到 1024 一次 mad 就能装下（fp16 时 L0A/L0B 各 64KB，K=1024 只吃
   32KB），所以大 K 的 matmul 不需要 L0C 累加这条路——那条路已经四组 flag 试死（见下）。
2. **操作数契约要写清**：K>16 时 host 必须把 k 切片排成 `k/16` 个连续的 16×16 tile，因为 nd 排布
   在这种位置上是交织的，cube 只认 fractal 顺序。`k32`（内核自己按 `srcStride` 取）只在 K=32 验过，
   更大 K 走的是 `nk=` 堆叠输入。

判据：`python extra/ascend/oncard.py --arch dav-m300 cube emit_k32 emit_k64 emit_k128 emit_k256 emit_k512 emit_k1024`。

### M/N tiling：一次 mad 一个 16×16 输出 fractal（`dav-m300` 实测）

K 能到 1024 之后，剩下的 tile 轴只有 M/N。卡上的结论不是"能"或"不能"，而是**两个轴不对称**：

| rung | 形状 | 做法 | 结果 |
|---|---|---|---|
| `m32` | 32×16×16 | 一次 mad `m=32`（A 两个 fractal） | **OK**，`max_abs_err=0` |
| `tile_m2` | 32×16×16 | 两次 `m=16` mad，各写自己的 L0C fractal | **OK** |
| `n32` | 16×32×16 | 一次 mad `n=32` | WRONG，288/512 写，正确行散落 |
| `tile_n2f` | 16×32×16 | 两次 `m=16,n=16` mad + 出盘按 fractal 拼 | **OK** |
| `tile_2x2f` | 32×32×16 | 四次 mad | **OK**，1024/1024 |
| `tile_2x2k32f` | 32×32×32 | 四次 mad，K=32，host 按 fractal 打包输入 | **OK** |

所以排布规则是：

1. **M 轴一次 mad 可以 >16**（`m32` 精确）；N 轴不行，必须按 16 切片。
2. **L0C 的 1KB fractal 偏移是可寻址的**（`tile_m2`/`bis_off`）：每个 mad 写自己的 fractal 完全可行。
3. **出盘必须按 fractal 拼**：把每个 16×16 fractal 用 `DataCopyCO12DstParams(16,16,2,...)` 落到下一个
   1KB。用 `dstStride` 当"GM 行 pitch"去摆一个宽输出（`tile_n2`/`tile_2x2`）**会丢 burst**：512 个字
   里只写进去 272~288，正确的行是散的，而 `touched` 看着像"写了一部分"，很容易误判成布局问题。
4. **输入按 fractal 打包由 host 负责**：K>16 或 N>16 时，把切片排成连续的 16×16 tile，A 的顺序是
   `[m fragment][k slice]`、B 是 `[n fragment][k slice]`，与 `LoadData` 的 `srcStride=1` 走法一致。

判据：`python extra/ascend/oncard.py --arch dav-m300 cube m32 tile_m2 tile_n2f tile_2x2f tile_2x2k32f`。

### 这一节踩的两个坑，都不是硬件

1. **`if` 写成了两个而不是 `elif`**：`mn` 分支之后那个 `if ... else` 的 `else` 会把 `a`/`b` 换成
   全 1 的 16×16，于是内核收到全 1、参考是真正的图案，读回来是一整片 16.0（= ones@ones，k=16）。
   这个"常数 16"看上去像 L0C 残留/标志位问题，花了一整轮 bisect 才发现是 harness 自己。
2. **拟合器替我们说假话**：同一个 bug 让 `_mn_fit` 用全 1 参考去比，于是它对一个明显错的输出报
   "nd row-major 拟合"。**拟合器的输出必须能和同一条日志里的 `got/want` 对得上**，对不上就是 harness 有病。

### 生成器现在出的是一整个 matmul（`dav-m300` 实测）

`cce_cube.cube_mm_src(m, n, k)` 覆盖 m/n 为 16 的任意倍数、k 到 1024，一次 launch 就是一个完整 matmul：

| rung | 形状 | 结果 |
|---|---|---|
| `emit_tile` | 32×32×32（4 个输出 fractal） | OK |
| `emit_wide` | 16×48×64（3 个） | OK |
| `emit_big` | 32×32×256 | OK |
| `emit` / `emit_f16` | 16×16×16，fp32 / fp16 出 | OK（未变） |

契约（都由 rung 反推，不是猜的）：输入 fractal-major（A `[m][k]`、B `[n][k]`），输出 fractal-major
（`[m][n]`，每个 1KB）。越界（m/n 非 16 倍数、k>1024、L0A/L0B 超 64KB、L0C 超 128KB）直接 raise。

### 从 Tensor 调：一条真实 matmul 已经走在 cube 上

`extra/ascend/cube_tensor.cube_mm(a, b)` 接受任意合法形状，`tensor`/`tensor_wd`/`tensor_64` 全部
`max_abs_err=0`——**64×64×64 两次 Tensor 进、一次 launch、16 个输出 fractal**。

但这条路上现在有一个**本仓库的 bug**，不是硬件的：`pack_32` 与 numpy 完全一致，`pack_64` 不一致。
也就是说 64×64 的 `reshape+permute+contiguous` 在 ASCEND 后端上把元素搬错了位置（`tensor_wd` 更早就
报过 `cannot limit dim dims=(8,3,4), max_sizes=(32,1,1)`，同一个方向）。所以 `cube_mm` 暂时改走
host 侧打包 + 传输，并在注释里写明"`pack_64` 一过就删掉 `_pack_host`"。

**这比它听起来重要**：一个静默搬错位置的分块拷贝，会让任何真实模型的重排结果错，而 cube 内核本身是
精确的——这正是最容易被误判成"硬件不行"的那类失败。

### 后端的分块拷贝 bug：拆开的 grid 需要每个轴一个索引（已修）

`pack_32` 与 numpy 逐位相同，`pack_64` 不同。精确到根因是渲染器的一段：

* 逐 lane 路径把整个 buffer 搬进 UB，然后**只让 block 0 跑**，用一个串行循环 `for (gb = 0; gb < nblk; ++gb)`
  遍历整个 grid；
* 它把**每一个 grid 轴**都替换成同一个 `gb`。而 tinygrad 会把 grid 拆成多轴（64×64 的 copy 是 2×4），
  线性化时第一轴最慢——于是内核只走了对角线：1/4 的行对，其余是旧值。

为什么一直没被发现：32×32 是**单轴**，而这正是 cube 所有 rung 的尺寸。修法是一个轴一个数字：

```
int gidx0 = ((gb/4)%2);   /* 2 */
int gidx1 = ((gb/1)%4);   /* 4 */
```

判据：`pack_32`、`pack_64` 都 OK；顺带 `A_ARCH=dav-m300` 的 4096/16384 permute 也对。**`cube_mm` 的
打包因此回到设备上**（`_pack_host` 删掉了）——这才是修 bug 而不是绕过去的收益。

教训：**只在一波（wave）的尺寸上验正确性等于没验**。以后凡是"分块 + 多波"的 kernel，测试尺寸必须让
grid 大于一次 launch 的块数，且形状要能触发 grid 拆轴。

### 两个还活着的限制（都写在 rung 里）

| 限制 | 现象 | 现状 |
|---|---|---|
| 逐 lane 路径只认一个 local 轴 | `local_max=(LANES,1,1)`；把三条轴放宽会同时弄坏 32×32 的 pack 和 `permute` 向量例 | 保持 `(LANES,1,1)` |
| 三轴 local 的形状无法渲染 | `cannot limit dim dims=(8, 3, 4), max_sizes=(32, 1, 1)`，例如 16×48 的 standalone permute | **不再挡 matmul**：内核自己用 2D DMA 打包，`tensor_wd`（16×48×32）现在精确 |

### 透明化走到哪一步：内核自己打包，输出还是 fractal-major

`cube_mm_src(..., layout="rowmajor")` 现在接受**普通 row-major** 的 A[m,k] 和 B[k,n]，打包由内核自己做：

* 一个 fractal 就是 16 行 × 16 个元素，行间距离是矩阵的行 pitch —— 这正是 `DataCopyParams` 描述的东西，
  所以 `DataCopy(l1a[off], ga[gmoff], DataCopyParams(16, 1, gap, 0))` 一次搬一个 fractal；
* 之后每个 fractal 一次 `LoadData` 进 L0 的对应位置（`16*k*i + 256*t`），mad 与出盘不变。

卡上判据：`emit_row`（32×32×32）、`emit_row64`（64×48×64）**都是 `max_abs_err=0`**。因此
`extra/ascend/cube_tensor.cube_mm` 已经不再在 host 侧打包：它把 row-major 张量直接交给内核，只剩
"fractal-major 结果 → 矩阵"这一处重排（在设备上做，走的就是刚修好的那条拷贝路径）。

**还差最后一步才能做到 renderer 级替换**：出盘必须是 row-major 的行宽（n 元）。这个参数已经证伪了：

| `dstStride` | 结果 |
|---|---|
| 4（32B block 读法） | 544/1024 字，第一个错元素 [358] |
| 8 | 与 4 **逐字节相同** |
| 16 | 同上 |
| 32（元素读法） | 同上 |

四条结果一模一样，说明 fixpipe **在建这个范围里根本不看 stride**，它把 16×16 fractal 当成一个连续的
1KB 块写出去。已验证的 16×16 出盘里的那个 `2` 也不是 pitch（64B 行、本来就没得 stride）。

所以宽输出走**两段式**，已经做出来并在卡上验过：

```
fixpipe:  L0C -> gs[fractal]        每个 16x16 落成一个连续 1KB 块（scratch 在 GM）
同步:     SetFlag/WaitFlag<FIX_MTE2>
搬入 UB:  DataCopy(ubc[..], gs[..],   DataCopyParams(16, 行块数, 0, 0))     // 16 行 burst
搬出:     DataCopy(gc[行偏移], ubc[..], DataCopyParams(16, 行块数, 0, gap))  // gap = n 行宽 - 64B
```

判据：`emit_rm`（32×32×32）、`emit_rm64`（64×48×64）**都是 `max_abs_err=0`**，而参考值就是普通 row-major
的 `A @ B`——没有 fractal 重排。多出来的代价只有一个 1KB/fractal 的 GM 往返。

于是内核签名终于是**一个普通 matmul**：`(a, b, c, s)`，A[m,k]、B[k,n]、C[m,n] 全 row-major，`s` 是
m*n 元素的 scratch。`extra/ascend/cube_tensor.cube_mm` 已经切到这个形态：launch 之后**没有任何重排**，
`tensor`（16³）与 `tensor_64`（64×64×64）仍精确。

**scratch 已经通了**：符号名里带 `__s<bytes>`，`AscendProgram` 解析出字节数并在参数尾巴追加一个设备侧
scratch 地址（`AscendDevice.scratch(size)` 按大小缓存、进程内不释放——因为要 scratch 的内核本身也被缓存了）。
这正是 `__b<blocks>` 那条边的同一个用法。`cube_mm` 已经改走它，`tensor` / `tensor_wd` / `tensor_64` 全绿，
所以"内核要 scratch"这件事不再是 renderer 换核的障碍。

**renderer 换核还差的最后一件**：认出"这个 kernel 就是 `c[i,j] = sum_k a[i,k]*b[k,j]`"并拿到 `(m,n,k)`。
`render_kernel` 手上只有线性化后的 uops 和 buffer 列表，形状信息在 `extra_matcher` 那一层（pre-linearization）
还在，所以落点应该是 `extra_matcher` 里匹配 `(x*w).sum(-1)` 这个 `dot` 的规范形态（`OpMixin.dot` 就是那么写的），
再让渲染器吐 cube 体。这一步没做：它是这期唯一剩下的部分，而且做错会静默换掉别的内核，必须一次做对。

### 透明化的落点：`a @ b` 现在会走到 cube（`A_CUBE_MM=1`）

renderer 换核还差一个 scratch 指针（tinygrad 只按它知道的 buffer 打包参数），所以落点暂时在 Python 侧：
一个 `Tensor.matmul` 包装，规则统一、条件明确，不满足就原样走老路。

判据（`mm_hook`，卡上）：

| 形状 / dtype | gate | 走谁 | 结果 |
|---|---|---|---|
| 32×32×32 fp16 | true | cube | `max_abs_err=0` |
| 64×64×64 fp16 | true | cube | `max_abs_err=0` |
| 32×32×32 fp32 | false | 向量路径 | 精确（"没被动过"也要验） |

三点经验，都是这一轮踩出来的：

1. **`getenv` 是 `functools.cache` 的**：进程里第一次读某个键就定终身。`A_CUBE_MM` 是在开设备时读的，
   所以测试要在**开设备之前**把它塞进环境；我在 rung 里晚设了一行，gate 就一直读到缓存的 0，hook 静默不触发。
2. **打 `OpMixin.matmul` 没用**：tinygrad 的 mixin 在类创建时就组装进 `Tensor`，`Tensor.matmul` 是另一个
   函数对象，必须打 `Tensor.matmul`。
3. 拒绝路径要用 **fp32** 测：fp16 被拒绝会落到向量路径，而那条路会生成 `half` 标量运算，ccec 直接拒绝
   —— 那是更早的限制，测不到 hook 本身。

### 为什么不走 `Ops.WMMA`

tinygrad 里 `Ops.WMMA` 由 `codegen/opt/postrange.py` 的 tensor-core upcast 生成，前提是设备声明
`TensorCore`（`tinygrad/renderer/tc.py`）。那是**线程级**概念：`frag_a/frag_b` 是 lane 轴上的
fragment 排布，用于 warp 内每线程持有一小片。Cube 不是 SIMT——整块 16×16 tile 就住在 L0A/L0B 里，
没有"每线程持有什么"。硬套 `TensorCore` 是范畴错误，会把 lane 轴塞进一个没有 lane 的硬件。

所以接法改成**整内核替换**：tinygrad 的 matmul 通常自成一个 kernel（K 方向是 reduce 轴），在
`render_kernel` 里识别"整个内核就是 `sum_k a[i,k]*b[k,j]`"这种形态，直接把 `cce_cube` 生成的
cube 体换进去，其余情况一律走原有向量路径。条件是 fp16 入、fp32 累加、tile 恰好 16³——也就是卡上
验过的包线。

### 变精度：三处独立，两处已实测

| 位置 | 取值 | 状态 |
|---|---|---|
| `dtype_in`（L0A/L0B） | fp16 / **bf16** | 两者都实测精确；int8 **未打通**，见下 |
| `dtype_acc`（L0C） | fp32（int8 时是 int32） | fp32 实测精确 |
| `dtype_out`（GM） | `NoQuant` fp32 / `F322F16` fp16 / `F322BF16` **bf16** | 三个都实测精确（`emit`、`emit_f16`、`bf16_out`） |

`F322F16` 是**纯转换**，与 numpy 的 `round_fp16` 逐位一致（容差 0 通过）。

**bf16 进料已实测**（`cube mm_bf16`，两条路都过）：

```
16x16x16 eager ok, 16x16x16 graph ok  32x32x64 eager ok, 32x32x64 graph ok
64x48x32 eager ok, 64x48x32 graph ok
```

这条值得单独说，因为 **bf16 在这条指令里不占任何位**：`Mmad` 的操作数类型是从 `LocalTensor<bfloat16_t>`
推出来的，没有任何参数写着 bf16。所以"这颗片子的 cube 乘不乘 bf16"只能靠卡回答——答案是乘，且 fp32 累加。
numpy 没有 bfloat16，所以 rung 自己造比特：fp32 取高 16 位、就近舍偶（`+0x7FFF + ((u>>16)&1)`），
以 uint16 比特送进设备，参考值用同一批比特左移 16 位还原——设备侧不做任何 cast，比的就是kernel 实际乘的
那份数据。

**bf16 出也实测了**（`cube bf16_out`）：16×16×16 与 16×32×32 都与"fp32 乘积按就近舍偶压成 bf16"逐位相同。

### Ops 覆盖：先做审计，再谈"补齐"（实测）

`python extra/ascend/ops_audit.py` 是这一轮的账本：55 个 tensor op，每个几千个元素（**小到尺寸不可能是
失败原因**），与 numpy 比。四种结论分开报，因为修法不同：`unsupported`/`UB-overflow` = 生成器没有形式、
`compile` = ccec 拒了我们发的形式、`WRONG` = 跑通了但数不对（只有这一种是 bug）。

起点 **26/55**，这一轮做到 **27/55**。期间最重要的一条不是补了哪个 op，而是：

**`dav-m300` 上 ccec 没有任何 raw 向量 intrinsic。** 探针（`probe_archs.py --archs dav-m300`）对每一项都报
"not on this core"，**连 `vadd` 都是**；而 rung 表里那些"vadd 系"用例之所以过，是因为它们走的是 **per-lane
标量路径**（ccec 在 `-O2` 下自己向量化）。也就是说 `cce_vec.py` 那套整块向量 lowering 在这颗片子上**从来没
有生效过**（`ISA["dav-m300"]` 全 `nnn`，`_vec_plan` 永远返回 None）。

这条直接解释了上一节的三处阻塞点里的头一处：per-lane 路径**整块 DMA**（`keep = u.max_numel()*itemsize`），
所以 49152 个 fp32 的一元 op 就要 393216B UB。**真正的修法是把 per-lane 路径也切块**，不是继续往向量表里
加 op —— 那在本目标上不会被执行到。

这一轮落下的修复（都在卡上验过）：

| 修的东西 | 之前 | 现在 |
|---|---|---|
| 3 维 local shape | `cannot limit dim dims=(4,3,3)` | `permute3` OK（`LANE_LIMIT` 32→1024；向量路径 >128 车道自动退回 per-lane） |
| `INFINITY` / `NAN` | `use of undeclared identifier` | 常量字面量 → `Tensor.max()` OK |
| float→bool cast | `cast between floating and unsigned integer` | 渲染成 `(v != 0)` |
| ccec 无 `<math.h>` | `exp2/log2/sin/trunc` 全缺 | 前置里加了 `cce_exp2`/`cce_log2`/`cce_sin`/`cce_trunc`/`cce_round`（1e-7 量级）**但还没编过**，见下 |

**没有做完、且必须说清楚的三件（下一轮直接从这里接）：**

1. `cce_exp2` 等 helper 已经写进每个 kernel 的前置，但**调用点仍然编不过**：`static inline` 的函数不能被
   `[aicore]` kernel 调用（报 "no matching function"，看着像类型错但不是），而 `__aicore__` 这个拼写只在
   AscendC 头文件在场时存在（改了它之后所有 kernel 第 2 行就 `unknown type name`，已回滚）。还差一次探针：
   `[aicore]` / `__attribute__((aicore))` 到底哪个拼写被 ccec 接受（我那次探针 kernel 自己有错，三个形式
   都是 2 errors，没区分开）。
2. **per-lane 路径切块**：上面那条根因。`_per_lane_body` 现在是 `for gb / for lid` 包住整块 DMA，要加一层
   chunk 循环并把 UB/GM 指针按 chunk 偏移 —— 这是解锁 `examples/` 里所有模型的那一处。
3. **CPU fallback 还没写**。按"向量/矩阵表达不了就回落 CPU"的约定，它要落在 `Tensor.alu` 这一层（每个 op
   一个钩子，`Device` 声明自己做不到的 op 集合，默认开）。这一轮只把"哪些 op 需要它"测清楚了：
   `exp/log/sin/trunc/round` 在 helper 修好前就是这一集合。

### examples/ 兼容性：三个阻塞点，一个例子都跑不起来（实测）

用 `python extra/ascend/compat.py` 把 `examples/` 里三个模型原样建起来，跑一次 forward + backward（参数用
numpy 播种，所以任何 backend 上权重都一样）：

```
transformer.py      extra.models.transformer.Transformer(10,6,2,128,4,32)   bs=64 → UB 459264B
                                                              bs=8/16 → ccec: undeclared 'exp2'
                                                              bs=1/2/4 → cannot limit dim (4,3,3)
beautiful_mnist.py  Model()（conv+bn+池化）                    bs=64/8/2 → UB 4922624/618240/352896B
                                                              bs=1 → cannot limit dim (16,3,2)
beautiful_cifar.py  SpeedyConvNet（conv+bn+quick_gelu+pool）    bs=64/8/2/1 → UB 6691392B / exp2
```

三个阻塞点都不是模型的问题，各是后端的一处缺口，且都有两行以内的最小复现（`compat.py --limits`）：

| 阻塞点 | 最小复现 | 数字 |
|---|---|---|
| 一元逐元素不切块 | `Tensor.rand(49152).relu()` | 需要 393216B UB，只有 253952B |
| 同尺寸的二元逐元素**会**切块 | `Tensor.rand(49152) + Tensor.rand(49152)` | OK |
| 整个张量 reduce 也行 | `Tensor.rand(49152).sum()` | OK |
| `exp` 根本编不过 | `Tensor.rand(4096).exp()` | `ccec: use of undeclared identifier 'exp2'` |
| 3 维 local shape | `Tensor.rand(4,3,3).permute(0,2,1).contiguous()` | `cannot limit dim dims=(4,3,3), max_sizes=(32,1,1)` |
| 大矩阵乘 | `Tensor.rand(384,128) @ Tensor.rand(128,32)` | 需要 262144B UB（K 方向必须整块常驻） |

所以"能不能跑模型"的真正边界不是 tensor 有多大，而是**这个 kernel 的形状 emitter 能不能切开**。

三处修改的位置：

1. **一元逐元素切块**：`cce.py` 的 `_vec_plan` 对二元 op 已经按 chunk 切，一元（`relu`/`max(x,0)`）没有。同一条路
   补上即可 —— 这一处解锁三个模型里大部分的激活。
2. **`exp2` → `vexp`**：卡上头文件写死了 `vexp`（fp32/fp16）与 `vln`
   （`basic_api/impl/dav_m300/kernel_operator_vec_unary_impl.h:279-289`），CCE 没有 `exp2`。渲染器把
   `Ops.EXP2` 发成 `vexp(x * ln2)`（或先看 `vexp` 的 mask/repeat 签名）即可，softmax/log_softmax 通。
3. **3 维 local shape**：`_vec_plan` 的 limiter 只接受两个非 reduce 维（`dims=(4,3,3)` 报错）；`max_sizes=(32,1,1)`
   说明它想保留最内维、其余压平，但对 3 维不做这个折叠。

**一条都没有被修**——这一轮只做到"确定边界"，`test/device/ascend/test_limits.py` 把 5 条边界钉住了（一旦
某条被修，测试会失败提醒删掉它和这一段）。

### Ops 缺口清零：55/55（`dav-m300` 实测，2026-12-20）

上一节那三条"没修"的，加上审计里其余 20 个 op，这一轮一起清了。卡上最后一次全量：

```
55 ops, 55 ok, 0 not ok            # python extra/ascend/ops_audit.py
27 tests OK                        # python -m unittest discover -s test/device/ascend -t .
```

起点 27/55，中间真正的原因只有四个，都不是"缺某个 op"：

**1. 同名 kernel 会被当成同一个（静默错，最贵的一个）。** tinygrad 按**形状**给 kernel 命名，`x*2` 和 `x+3`
在 64 个元素上都是 `E_16_4`；而 `rtFunctionRegister` 是按**名字**登记的。于是第二个注册被丢掉，启动的是第一个
的代码 —— 卡上实测：`x*2` 和 `x+3` 返回同一串数。审计里 add/sub/mul/pow/neg 之类"单算子进程里都对、连着跑
就错"全是这一个。修法：渲染器把 body 的 sha256 前 8 位拼进符号（`E_16_4_f590a46c`），运行时再从 ELF 的
字符串表里把真实符号读回来（`rtFunctionRegister` 查的就是这串，唯一不会漂的通道），`__s`/`__b` 后缀照旧从
符号里解析。

**2. 单 block 的 launch 证不出 `per_block`。** `plan_elementwise` 用索引基址在角点 `gidx=1` 上的取值当
`per_block`；grid 只有一个 block 时，opt 的 SPLIT 轴把 `gidx` 折没了，那个角点返回 0 —— 于是 plan 带着
`per_block=0` 往下走：DMA 搬 0 字节、两个 GM 指针都是 `blockidx*0`、整个 tile 只发一次 128B repeat。卡上
`x*2` 在 64 个 fp32 上返回 64 个垃圾数，而且**每个算子返回同一串垃圾**。一个 block 覆盖整个 lane sweep，
所以那里就该用 `at(0, lanes 数)`。顺手把 `per_block == 0` 变成 bail，不再让它往下走。

**3. `[aicore]` 属性：aicore 函数只能调 aicore 函数。** `static inline` 的 helper 一律报 "no matching function
for call to 'cce_exp2'"（看着像类型错，其实是地址空间）。卡上逐个拼写探过：

| 拼写 | 无 AscendC 头 | 有 AscendC 头 |
|---|---|---|
| `static inline` | ✗ | ✗ |
| `[aicore] static inline` | ✓ | ✓ |
| `static [aicore] inline` | ✓ | ✓ |
| `__attribute__((aicore))` | ✗ | ✗ |
| `__aicore__` | ✗ `unknown type name` | ✓ |
| 宏 | ✓ | ✓ |

`CCE_MATH` 里那 7 个 helper 现在都是 `[aicore] static inline`，exp/log/sin/cos/tanh/sigmoid/erf/floor/ceil/
trunc/round 以及 softmax/log_softmax 一起通了。

**4. bool 和 float 两个方向都不许 cast。** `(unsigned char)(x)` 和 `(float)(x < y)` 都是
"cast between floating and unsigned integer variable is not allowed in aicore function"。一个字节本来就装得下
一个 bool，存下去不用 cast；反向读出来发成 `((v) ? 1 : 0)`。cast_bool / cmplt 就是这么通的。

### 一元逐元素现在会切块（UB 的真正修法）

上一节的三个例子阻塞点里，最要命的是"一元逐元素整块 DMA"：`relu(49152)` 要 393216B，只有 253952B。现在
`_per_lane_body` 的 block 循环可以按 pass 重基址（`gb - c*K`），每次 DMA `pass_elems` 并在 GM 上偏移
`c*pass_elems`，pass 之间补一对 `MTE3 -> MTE2` 旗标（否则下一趟的 load 会落在这一趟 store 还在读的 UB 上）。
4096 个 96 元素的 block 变成 2 趟 256，每 buffer 98304B。卡上实测：

```
16384 OK   49152 OK   131072 OK        # relu，与 numpy 逐位比
```

**还活着的一条，而且原因不是"buffer 尺寸不相等"**：`Tensor.rand(131072)` 和三个 conv/BN 的 kernel 仍然要一个
整 buffer 的 UB。把每个 buffer 的索引表达式按 g/l 逐个求值（`A_MOCK` + 一个 spy，见下面那张表）才看清：
**这些 kernel 在同一个 block 里用多个基址访问同一个 buffer**，所以 UB 索引是*绝对*的，任何 chunk 都压不下去：

| kernel | buffer | 一个 block 里的基址 | 每 g 的增量 |
|---|---|---|---|
| `E_2048_32_2`（threefry fill） | 输出 131072 | 0 和 **65536** | 32 和 **65568** |
| `r_12_3_8_2_8_4_32_6_6`（mnist conv） | in/out 18432 | 0 / 576 / 1152 / 1728 | 56（`gidx1` 不动） |

真正的修法是**按访问重映射 UB 索引**（给每个基址分配一段 UB 并把渲染出的索引减掉基址），那是改地址生成，不是改
chunk 大小。它现在有自己的测试钉着
（`test_limits.py::test_a_kernel_that_addresses_one_buffer_at_two_bases_needs_the_whole_buffer`）。

### 审计脚本自己错了 5 个（不是后端）

`div`/`where`/`shrink`/`matmul`/`gather` 这 5 条一直是 FAIL，查下去全是用例写错：64 除 2 的广播、把 float 当
`where` 的 condition、`shrink` 用了这个 API 没有的 (low, high) 形式、把 256 向量 tile 成 (32,32)、`gather`
的参数序和参考语义都不对。`DEV=CPU python extra/ascend/ops_audit.py` 现在也是 55/55，所以这 55 条确实是后端
的账。

### BEAM：值，但先把三件事修掉（`dav-m300` 实测，2026-12-20）

tinygrad 的 BEAM（`BEAM=<n>`，实现在 `codegen/opt/search.py`）是"枚举候选 opt → 编译 → 上卡计时 → 留最快的 n 个 →
下一层"。在这颗片子上第一次跑，撞到三件事；前两件是后端的 bug，第三件是它的价钱。

**1. 每个候选都计时成 `inf`（已修）。** `time_call` 的数字来自 `Program.__call__` 的返回值，`unwrap(None)` 直接断言，
`_time_program` 把断言吞成 `[inf]*cnt`。我们的 launch 一直 `return None`，于是 BEAM 眼里所有候选一样快：它永远不会选，
只会一层层展开到候选耗尽（一个 1024 元素的 kernel 搜了 **157 s** 还没结论）。修法：`wait=True` 时返回 launch 之后的
drain 时间（秒，和 CPU backend 的约定一致）。主机入队 ~66 µs 且与候选无关，设备时间才是 BEAM 要比的东西。

**2. BEAM 选出来的 tile 会算错（已修两处）。** 计时修好后它立刻开始挑"更快"的候选，而那些候选全错——都是**启发式
永远不会产生的形状**，所以一直没暴露：

| 挑出来的 | 症状 | 修法 |
|---|---|---|
| `SPLIT LOCAL 2`（1024 向量） | 一个 block 只覆盖 512 元素，后一半没写（索引基址的 lane sweep 只到一半） | `per_block` 把**所有**非 global 轴取到最大值，不只看第一个 lane 轴 |
| `SPLIT LOCAL 256 padto`（65536） | grid 64 个 block 而 tile 只有 256 元素，launch 被钳到 1 核 → 63 个 block 从没跑（65536 里只对 256 个，而且"快"40%，BEAM 当然选它） | `nblk * per_block` 必须等于输出元素数，否则整个 plan 退回 per-lane |

**3. 价钱：一个形状 ~2.5 min。** 每个候选都要过一次 ccec，micro 档的 kernel 还要 include `kernel_operator.h`，
在 1 核 A55 上单次编译 ~9.5 s（卡上实测），一级 25 个候选 ≈ 157 s。好消息是选择会落盘
（`diskcache_put("beam_search", ast, opts)`），同一个形状第二次免费。

**值不值：大张量值，小张量看不出来。** `BEAM=0` vs `BEAM=2`（`IGNORE_BEAM_CACHE=1` 重搜、全部 `ok=True`）：

| N（fp32 `x*3.0`） | BEAM=0 kernel | BEAM=2 kernel | 差 | BEAM 选的 |
|---|---|---|---|---|
| 1 024 | 26.7 µs | **23.3 µs** | −13% | `SPLIT UPCAST 4` |
| 65 536 | 30.8 µs | **29.4 µs** | −5% | `LOCAL 32` + `LOCAL 4` |
| 1 048 576 | 1 029.8 µs | **638.0 µs** | **−38%** | `LOCAL 32` + `LOCAL 16` |

1M 那一行把带宽从 8.15 GB/s 推到 13.15 GB/s，已经贴着这颗片子实测的 ~14 GB/s 上限。但 **e2e 三行都是 ~2.0 ms**：
一个 realize 的 2.4 ms 里 ~97% 是 tinygrad 自己的调度，kernel 时间根本不在用户的表里。所以 BEAM 的收益**只对
"kernel 占主导"的负载成立**（在这个后端的经验线是 ≥ 1M fp32 的逐元素；矩阵乘/多 kernel 的模型要另算），
而且它换的是**首次编译的一次性成本**（每个形状一次，落盘后免费）。

用法：

```bash
A_ARCH=dav-m300 DEV=ASCEND BEAM=2 python extra/ascend/beam.py 1024,65536,1048576   # 基线/对比
A_ARCH=dav-m300 DEV=ASCEND BEAM=2 IGNORE_BEAM_CACHE=1 BEAM_DEBUG=1 python ...      # 强制重搜，看它选什么
```

**端到端（MLP，`oncard.py model`，卡上实测，已闭合）：** `BEAM=0` 和 `BEAM=2` 现在都是 **0 wrong**。

| | cold | warm/step | jit replay | 正确性 |
|---|---|---|---|---|
| `BEAM=0` | 1093 ms | 36 ms | 3 ms | 0 wrong |
| `BEAM=2` | 360623 ms（搜索，落盘后免费） | 37 ms | 4 ms | **0 wrong** |

model 上 warm 没有变快（模型是 launch/dispatch 受限），BEAM 的价值仍然只在"kernel 占主导"的大张量上（1M 逐元素 −38%）。
闭合过程里修掉的是**五类静默错**，全部是启发式永远不会产生、BEAM 才会走到的 tile：

| 症状（卡上实测） | 根因 | 修法 |
|---|---|---|
| 1024 上只写前一半 | 单 block 的 tile 宽度只按第一个 lane 轴算 | 所有非 global 轴取最大值 |
| 65536 上"快 40% 但只对 256 个" | grid 64 / tile 256，launch 钳到 1 核 → 63 个 block 没跑 | `nblk*per_block` 必须等于写出的 buffer |
| `sum` 得 0.0070（应 4.6517） | 展开的 reduce 被当成连续 map，向量调用把 64 个元素写进 1 元素槽 | 写出的 buffer 必须正好是 tile；只有只读的小 buffer 能算广播 |
| `(x*x).sum()` 得 0.636（应 10.4995） | tile 把 reduce 拆到 **lane** 上，32 个 lane 写同一地址 | 任一"有多个值"的轴不动写地址 → 拒绝这个 tile（BEAM 就会丢掉该候选） |
| `b1`/`b2` 正好是一半 | 同一条 reduce 拆在 **block** 轴上 | 同上，但要按轴逐个判断，不是"所有轴都不动"才算 |

一条工程约定：`CCERenderer.suffix` 参与 tinygrad 的缓存 key（kernel 与 BEAM 选择都按 AST 缓存），**改发射器形状就 bump 它**
—— 否则缓存里那个现在会被拒绝的 BEAM 选择会变成运行期异常，而不是重新搜。

**一条纪律**：BEAM 的候选空间变了（换 opt 集合、改 `_vec_plan`、改 tile 规则）就要把 `ops_audit.py` 和
`test/device/ascend/` 再跑一遍。上面那两个"算错"的 tile 就是这么发现的——**BEAM 是一个很好用的 fuzz 器，
不是一个可信的优化器**：它只保证"快"，正确性得由我们保证。

### 回归防线在 test/，不在 oncard.py（约定）

`oncard.py` 的 rung 表是**探路**用的：新形状、新指令先在这里出一个 rung，读一行输出。一旦结论站住，就
promote 进测试，之后由测试守：

```
test/device/ascend/test_cube_src.py   生成器吐出来的形状，不需要卡：K0 表、int8 不得用 transpose load、
                                      512B 的 k 切片步长、dtype 对、各种拒绝
test/device/ascend/test_cube.py       卡上的数字：fp16/bf16/int8 走 cube_mm，int32 与 bf16 累加器，
                                      能暴露真 bug 的 shape，以及两个 gate（子进程，因为 getenv 会缓存）
```

两者在没有 NPU 的机器上都是 skip，所以 `python -m unittest discover -s test/device/ascend -t .` 到处可跑：

```
没有卡                                Ran 21 tests ... OK (skipped=9)
卡上 A_ARCH=dav-m300                  Ran 21 tests ... OK        (~48s)
```

rung 已经等于测试覆盖的，就是历史记录（否定结论尤其值得留），不再当防线用。

### int8：打通了（实测，逐位精确）

配方三句话，全部有卡上证据：

```
A 按侧轴主序（[m][k]），B 按 n 主序（[n][k] = b.T），两侧都用 plain LoadData
k0 = 32（GetHwK0()），一次 mad 走 k=32，累加器是 int32
模式 S82S32 由目的类型（int32_t）选，元件与 fp16 共用 MmadCal，没有第二种指令
```

卡上：

```
i8_nd       16x16x32 diag + rand 逐位精确
mm_i8_gen   生成器直出 16x16x32       逐位精确
mm_i8_k64   生成器直出 32x32x64 (kf=2) 逐位精确
emit_int8   生成器 + emit 路径 int8->int32 逐位精确
```

**上一版两个结论都要撤回**，它们错在同一处——把 transpose load 的症状算在 fractal 和 fixpipe 头上：

* "int8 是另一种取数方式"：错。指令一样，`GetMode()` 返回 `S82S32`，`MmadImpl` 的
  `Tuple<int32_t,int8_t,int8_t,int32_t>` 分支调的就是 `MmadCal`（`kernel_operator_mm_base_impl.h`）。
* "fixpipe 把 int32 当 16 位读、需要半字重组"：错。`CO12DstBlk()` 对 int32 就是对的；`i8_dump` 里那些
  "even slots"、`i8_fix` 里失败的重组，都是上游取数错造成的假象。
* 真正的元凶：**int8 的 `LoadDataWithTranspose` 把非 k 轴按 2 展开**。A 侧用它，行变成 2i；B 侧用它，
  列变成 2i（`i8_wt` 的 diag 1 落在 `[i,2i]`，`i8_awt` 落在 `[2i,i]`）。`dstStride` 扫 1..4 一动不动，
  因为它根本不是输出问题。

形状对照（`GetHwK0()`，同一文件里写死了，不用猜）：

| dtype | K0 | L0 fractal | 累积器 |
|---|---|---|---|
| fp16 / bf16 | 16 | 16x16 = 512B | fp32 |
| int8 | **32** | 16x32 = 512B | **int32** |
| fp32 | 8 | 16x8 | fp32 |

三个排查教训，都写进 rung 里了：

1. **`diag`（A=I、B=I）对 k 方向的重排完全不敏感**——任何一致的 k 置换都过。它只能测 m/n 落位与输出映射。
   判断 k 打包必须用 `rand`。
2. `i8_nd` 第一次"编不过"不是硬件拒绝，是我自己 codegen 出两个同名 `ld`（`redefinition of 'ld'`）。
   差点被读成"plain LoadData 不支持 int8"。
3. 远端样例（`gitee.com/ascend/samples/operator/ascendc`）与本问题相关的三个 README 都是"待补充"空壳；
   唯一权威来源是安装的 AscendC 头文件。

int8 的 rung 阶梯（全部保留，作为否定证据）：

```
i8_nd / i8_wt / i8_awt   三种取数组合：nd/nd 通过，带 transpose 的两个都出 2i
i8_dump / i8_dump_a      16x32 宽拷贝，看 L0C 真实内容
i8_out                   dstStride 1..4 扫描：钉死"调 stride 无用"
i8_fix                   半字重组：否掉（这条结论本身也是错的，留着当教训）
mm_i8                    最早那四种盲读，XFAIL，注释指向 i8_nd
mm_i8_gen / mm_i8_k64    生成器直出，kf=1 与 kf=2
emit_int8                生成器 + emit 路径
```

### 一个 fp16 matmul 到渲染器手里长什么样（实测，离线）

16×16 @ 16×16 → 16×16，fp16：内核 `r_2_8_16_16`，**217 个 uop**，3 个 256 元素的 f16 buffer：

```
CAST 47, ADD 47, INDEX 33, LOAD 32, CONST 31, MUL 16, PARAM 3, STORE 1
body: int gidx0 = get_block_idx(); int lidx0 = lid;  /* 2 blocks x 128 lanes */
      half val0 = *(data1_256+(alu1+1)); half val1 = *(data1_256+(alu1+10)); ...
```

两个结论：

1. **没有 `REDUCE`**。K 方向的归约在到达渲染器之前已经被完全展开：一个 lane 算一个输出元素，
   K=16 展成 16 个 `MUL` + 15 个 `ADD`，`LOAD` 一共 32 个（A 16 个 + B 16 个）。所以"在
   `render_kernel` 里认出 `sum_k a[i,k]*b[k,j]`"这个计划**做不到**——到那一层模式已经被打散了，
   硬匹配这串 16 乘 15 加的展开形态既脆又难。
2. 现在的 matmul 是**标量点积**：256 个 lane 各做一次深度 16 的点积。这也解释了 model 的
   `cold 1056ms` 和 warm 34ms/step 里 matmul 那部分为什么这么慢。

于是接 Cube 的位置要往前挪，候选两个：

| 位置 | 形态 | 代价 |
|---|---|---|
| `codegen` 里加一条 rewrite，在 linearize **之前**匹配 `REDUCE(ADD, k)` 且两个操作数分别只依赖 `(i,k)` 和 `(k,j)` | REDUCE 还在，索引可判定 | 要处理 broadcast/expand 的索引分析，得保证不误伤别的归约 |
| 张量层给 `Tensor.dot` 一个专用路径 | 最干净 | 要离开现有 kernel 生成流程，等于自建一条 matmul 通道 |

倾向第一个：它留在现有流程内，fp32 的路径完全不受影响（只在 fp16 且 16³ 时命中）。

### ccec 不允许 aicore 函数里做 fp16 的标量运算

实测（`model16` 第一次跑）：把 MLP 写成 fp16 走向量路径，ccec 直接拒绝：

```
error: half precision operation is not allowed in aicore function
  float alu4 = ((float)(((half)(((float)(val15*val31)) + ... )))) + val32;
```

16 个错误全指向同一个东西：逐元素路径里 `half` 的乘加/转换。这不是我们渲染器的 bug，是这条工具链的规则——
**在这颗核上 fp16 只能走 Cube，走不到向量单元**。所以：

- 想用 fp16，就必须整层交给 Cube（这也反过来解释了为什么 `emit_f16` 这类 rung 有意义）；
- 逐元素的部分（bias、relu、cast）只能留在 fp32；
- 任何"fp16 模型"在这块硬件上都得是"Cube 做矩阵乘 + fp32 做逐元素"，不是全 fp16。

`model16` 因此把向量对照改成 fp32，并在文件里写明为什么。

### 16³ cube 的端到端计时（`model16`），以及为什么这个尺寸不能下结论

一次 `cube_mm` 的分相位（稳态，`A_CUBE_TIMING=1`）：

| 相位 | 耗时 | 说明 |
|---|---|---|
| `cast` | 3–5 µs | dtype 已是 fp16 时直接跳过 |
| `realize in` | 41–55 µs | 两个输入已 realize 时只是查一下 |
| `pick out` | 7–9 µs | 输出 tile 走 4 个的环形复用（新分配是 250 µs） |
| `register` | 29–38 µs | 缓存命中 |
| `launch` | 63–85 µs | 设备侧 |
| `sync` | 17–25 µs | 设备侧，和 launch 一起贴着 66 µs 地板 |

合计 host ~160 µs，设备 ~80 µs。这个数已经压到接近地板，再抠意义不大。

**但 step 级的数字不稳定，不能下结论**：

```
                 run A     run B
cube step        5.55 ms   6.82 ms     ← 中间层的 realize in ≈ 2.8–3.0 ms 为主
vector step      1.75 ms   9.14 ms     ← 同一份代码，差 5 倍
```

原因是 16³ 只有 4096 次乘加，整个 step 的真实工作量远小于 tinygrad 每次 realize 的开销，数字由 host
抖动、内核注册状态（`r_2_8_16_16 is registered twice with different code` 那条）主导。**在 `model16`
这个尺寸上，"cube 比向量快"和"cube 比向量慢"都不是可靠结论。**

可靠的结论只有两条：① cube 的数值是对的（`max_abs_err=4e-4`，参考值同为 fp16 输入在 fp32 里算）；
② 每一步剩下的 3 ms 花在逐元素链的 realize 上，与 cube 无关。要让它变成有意义的比较，必须先解决
"cube 不是图里的算子"这件事——即 `Ops.CALL` + `UPat.native("cube_mm")` 执行器那条路，让
bias/relu/cast 和它一起落进同一次 realize。

## 透明化的落点：渲染器换不了核（离线实测，2026-12）

上一轮把"renderer 换核"写成待办，落点是 `CCERenderer.extra_matcher`：认出"整个 kernel 就是
`c[i,j]=sum_k a[i,k]*b[k,j]`"，直接吐 `cube_mm_src`。**这条路是死的**，两个探针各自给出了理由。

**探针一：`extra_matcher` 触发的时候，reduce 已经不在了。** 把一个只打印的 `PatternMatcher` 挂到
`CCERenderer.extra_matcher` 上，跑 16³ 的 `a @ b`（`A_MOCK=1 A_ARCH=dav-m300`，`PARALLEL=0`）：

```
HIT store srcs=['Ops.INDEX', 'Ops.ADD']     ← 5 个 STORE，值全是 ADD 链
CNT: [0, 5]                                  ← REDUCE 命中 0 次
```

即 `pm_final_rewrite` 里 reduce 已经被展开成 k 项的 `ADD` 链，形状（m/n/k）在索引里，识别等于从
`ADD` 链反推——比在张量图上认要难，也没有"整块"的概念了。

**探针二：`lower_sink`（张量级、未线性化）里 REDUCE 还在，但形状只剩 loop 的大小。**

```
UOp(Ops.SINK, arg=KernelInfo(name='test', ...), src=(
  UOp(Ops.END, src=(UOp(Ops.STORE, src=(
    UOp(Ops.INDEX, src=(UOp(Ops.PARAM, arg=ParamArg(0,...)),          ← c
                        UOp(Ops.ADD, src=(x6:=UOp(Ops.MUL, src=(x7:=UOp(Ops.RANGE, arg=(AxisType.WEAK, 1), src=(x8:=UOp(Ops.CONST, arg=16),)), x8)),
                                          x9:=UOp(Ops.RANGE, arg=(AxisType.WEAK, 2), src=(x8,)))))),   ← c[i*16 + j]
    UOp(Ops.REDUCE, arg=(Ops.ADD, 0), src=(UOp(Ops.MUL, src=(
      UOp(Ops.INDEX, src=(UOp(Ops.PARAM, arg=ParamArg(1,...)),        ← a
                          UOp(Ops.ADD, src=(x6, x15:=UOp(Ops.RANGE, arg=(AxisType.WEAK, 0), src=(x8,)))))),  ← a[i*16 + t]
      UOp(Ops.INDEX, src=(UOp(Ops.PARAM, arg=ParamArg(2,...)),        ← b
                          UOp(Ops.ADD, src=(UOp(Ops.MUL, src=(x15, x8)), x9))))),                       ← b[t*16 + j]
      x15)),), x7, x9))))
```

这里能读出的关键事实，两条都很要命：

1. **每个 UOp 的 `shape` 都是 `()`**。m/n/k 只以 `RANGE` 的 `src`（`CONST 16`）加上索引代数存在，
   不再有 `(m,k)` 这样的形状。所以要认出 matmul，得反解 `i*k+t / t*n+j / i*n+j` 这套地址式。
2. **`n == k` 时两个乘积被 CSE 合成同一个节点**（上面 `x6` 同时出现在 `c` 和 `a` 的索引里）。
   也就是说同一段代码在 16×16×16 与 16×32×32 下长得不一样，识别器必须对"合并过的表达式"也成立。

结论：渲染器这一层拿不到"这是一个 m×n×k 的 matmul"，因为它看到的已经是地址。**透明化真正的落点是
图（scheduler 之前）**，也就是这份文档末尾提到的那条：`Ops.CALL` + 一个 native 执行器
（`OPAQUE_CALL_BODIES` 里 `Ops.NATIVE` 是明确允许的 CALL body），或者暂时保留 Python 侧的
`Tensor.matmul` hook。`lower_sink` 是退一步的选项：REDUCE 还在，可以只认"一个 STORE + REDUCE 在
单 RANGE 上 + 三段索引是 matmul 地址式"，代价是要像 `stablehlo` 那样**自己造 PROGRAM**
（`ProgramInfo`、`SOURCE`、`BINARY` 都要自己填）。

## 透明化第二步：cube matmul 成了图里的一个算子（`dav-m300` 实测）

`Ops.CALL` 那条路没有直接用上：`Ops.NATIVE` 作 CALL body 在 cstyle 里是**内核内的一次函数调用**
（`extern void <code>(); ... <code>()`），不是一次独立发射。真正可用的机制 tinygrad 已经有了，就是
`UOp.custom_kernel`（`nn.embedding` 的反向就用它）：它把一段手写的 sink 包成 `Ops.CALL`，进调度，
和后面的算子落在同一次 realize 里。落地在 `extra/ascend/cube_graph.py`。

### 三段拼起来是这样的

1. **名字带 tile**：内核自称 `cce_cube_mm<m>_<n>_<k>__s<bytes>`。渲染器只从名字认（`cce.cube_tile`），
   因为它是唯一还没被线性化拆掉的东西——上面两个探针说明形状已经不在图里了。`__s` 复用既有的
   scratch 侧信道。
2. **body 只是为了让三个 buffer 成为参数**：`pc[0,0].store((pa[0,0]+pb[0,0]).cast(f32))`。一开始写的是
   完整的 dot 表达式，`add_control_flow` 在 16³ 上直接 `assert r not in deps[x]`（16×16×32 却能过），
   而这段 body 根本不会被渲染，为一个没人读的 body 跟线性化器较劲不值得。
3. **渲染器按名字换核**：`CCERenderer.render_kernel` 开头 `if (mm:=cube_tile(function_name))`，直接
   返回 `cube_mm_src(...)`。

### 卡上踩到的两个坑，都是"静默错"，不是崩

| 现象 | 原因 | 修法 |
| --- | --- | --- |
| 每个 tile 都错（16³ 差 118），无异常 | `AscendProgram` 找的是 `<name>__s<bytes>`，自命名内核的名字里已经带了 `__s1024`，于是去找 `...__s1024__s1024`，没找到 → **没传 scratch** | 先解析名字自己的后缀（`ops_ascend.py`） |
| 输出全 0 + `507035 (vector core exception)` | 设备默认按 AARF（向量核）注册 ELF；AIC 内核被丢到向量核上跑 | 名字是 `cce_cube_mm*` 时用 CUBE magic（`0x43554245`）注册 |

两个都是"参数/注册全对、结果全错"的类型，只有把 `dev.launches` 打出来才看得到线索
（`('cce_cube_mm16_16_16__s1024', 1, 32)` —— 32 字节 = 三个指针 + scratch，说明侧信道通了）。

### 定量结果（`cube graph_mm graph_fuse`，卡上）

```
graph_mm    OK   16x16x16 ok, 32x32x32 ok, 16x48x32 ok, 64x64x64 ok
graph_fuse  OK   32x32x32 fused 2 launches, 32x32x32 ok, 64x64x64 fused 2 launches, 64x64x64 ok
```

`fused 2 launches` 是关键：`(cube_matmul(a,b) + 1.0).relu()` 在一次 realize 里只发两个内核（cube 一个，
逐元素一个）。eager 的 `cube_mm` 是每次 matmul 一次同步，后面那串只能另起 realize。

打开方式：`A_CUBE_GRAPH=1`（配合 `A_CUBE_MM=1` 的 hook 走图这条路，否则仍走 eager 的 `cube_mm`）。

## `mmbench`：cube 值不值（`dav-m300` 实测），以及顺手挖出的向量路径 bug

16³ 比不出东西，所以加了 `oncard.py mmbench`：64³/96³/128³，同一步骤跑 20 次取平均（3 次预热），
三列是同一道 matmul 的三种实现，外加 `TinyJit` 录制后的重放。

```
          tile   GFLOP    vector  cube eager  cube graph    +relu     jit  launches
64x64x  64     0.1      6.68        0.51        3.76     5.04    0.81  1.0/2.0
96x96x  96     0.4      6.88        0.91        3.95     5.12    0.96  1.0/2.0
128x128x 128     1.1      8.52        1.38        3.82     5.13    1.01  1.0/2.0
```

三件事：

1. **cube 本身快 5–12 倍**（0.51 vs 6.68 @64³；1.38 vs 8.52 @128³），而且这个尺寸上 GFLOP 才 1.1，
   说明还在搬运主导区，不是算力区。
2. **eager 的 `cube_mm` 比图里那条快**：图这条路每步多花 ~3.3ms，是 tinygrad 重新走图（调度 + 缓存键
   + kernel 参数装配）的固定开销，`launches=1.0` 说明设备侧只有一个内核，钱全在 host。**所以"进图"的
   收益不是单步更快，而是能融合**（`+relu` 一次 realize 两个内核），以及能被 `TinyJit` 录下来：
   **jit 列 0.81–1.01ms，比 eager 的 0.51–1.38 还低**，那才是真实训练循环里会出现的样子。
3. 对照列（`vector`）当时**本身是坏的**——拷贝与内核不在同一条 stream，见下一节。修好后同尺寸的
   `vector(same inputs)` 相对误差是 `0.00e+00`（逐位相同），耗时基本没变（6.8 / 6.9 / 9.0ms），
   所以这一列现在是可信的基线：**cube 快 5–12 倍**。

### 向量路径的 fp32 matmul 静默算错：拷贝和内核不在同一条 stream（已修）

`oncard.py vecmm` 跑两种变体：一种把输入的上传和 matmul 放同一次 realize，另一种先把输入
`realize()`。修之前（重启后重跑，数字一模一样，所以不是芯片状态）：

```
32x32x384   same-realize: WRONG 4.2e-01 x3      realized: ok 8.9e-07 x3
32x32x448   same-realize: WRONG 2.7e-01 x3      realized: ok 1.2e-06 x3
32x32x512   same-realize: WRONG 2.1e-01 x3      realized: ok 9.6e-07 x3
96x96x96    两边都会"首跑全 0"，第二次正常
```

**根因**：`AscendAllocator._copyin/_copyout` 用的是 `rtMemcpy`（同步形式），它同步的是**默认 stream**，
而所有内核都跑在设备自己 `rtStreamCreate` 出来的 `self.stream` 上。两条 stream 之间没有顺序关系，
所以内核可以在输入还在路上的时候就开跑。928 个检查里它表现为：新形状的**第一次**发射读到半份输入
（差 0.2–0.42）或什么都没读到（全 0），而把输入先 realize 一步、让上一轮的拷贝"额外"完成之后，就全对。

**修法**：两个方向都改成 `rtMemcpyAsync(..., self.dev.stream)`。拷入不需要再等（同一条 stream 上内核在
它后面）；拷出后补一次 `rtStreamSynchronize`，因为调用方立刻要读那份内存——这一次同步也顺带把排在前面
的内核全排空。

**证据链**（同一进程、同一份代码，只改这一处）：

```
修前  vecmm: 8 of 18 variants wrong   （k=384/448/512 每次都是 4.2e-1 / 2.7e-1 / 2.1e-1）
修后  vecmm: 0 of 18 variants wrong   （同样的形状，8.9e-07 / 1.2e-06 / 9.6e-07，两边变体都是）
```

值得记的排查路径，因为前面三条都不成立：

| 猜测 | 怎么被否掉的 |
| --- | --- |
| 分块累加没做（k 分块） | 打出来的内核里根本没有 k 的 chunk 循环，`Lidx0 < 96` 一次算完 384 |
| 两个 bank 乒乓的奇偶守卫 | `_tiling` 只在 `n2 % 2 == 0` 时才用两 bank，奇数走不到那条路 |
| 同一个内核名两副 body | 失败进程里 `r_2_16_8_4_96_4` 的 sha 与离线完全一致（`61c338a0b5`） |
| 参数块被提前释放 | 把 `cbuf` 全留活，现象一模一样 |
| 芯片 Alarm 状态 | 重启后数字逐位相同；且换 stream 后立刻全对 |

最后定位靠的是"把设备上的输入读回来"：`ta.numpy()` 与 numpy 逐位相等（拷贝最终是到了的），
但同一个进程里第二次调用仍然错同样的数 —— 说明错在时序，不在公式，也不在数据。

## 现在的全表（`dav-m300`，最后一次回归）

```
75 cube rungs, 71 ok, 4 XFAIL (the int8 negatives), 0 failed
vector: 13 cases, 10 ok, 3 skipped, 0 failed
vecmm  : 0 of 18 variants wrong
model16: output OK max_abs_err=0.0004（A_CUBE_MM=1 A_CUBE_GRAPH=1）
```

表里会翻的只有两条**故意不带 flag pair**的 rung（`mm_blk`、`mm_bt_race`），它们报 `RACE`。单独连跑三次
`mm_blk` 就是掷硬币的样子：

```
RACE fail this run, max_abs_err=192
RACE fail this run, max_abs_err=90
RACE pass this run, max_abs_err=0
```

这正是当初加 flag pair 的理由（`mm_ok` 是带 flag 的版本，从没翻过）。所以看到 `63/64` 时先看是不是这两条。
