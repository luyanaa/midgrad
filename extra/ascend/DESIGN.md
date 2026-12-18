# Ascend 昇腾 offload 方案（ccec / dav-m100）

把 tinygrad 的 `Compiled` 后端接到华为 CANN 上。第一期只做**能编译**：环境、kernel ABI、ELF 装载与
launch 的管线全部打通，用 `A_MOCK=1` 在没有卡的机器上跑完整的 tinygrad 计算图。

## 1. 已确认的硬件/软件事实

这些不是查文档得到的，是 `extra/ascend/probes.py` 在本机跑出来的（CANN 8.3.RC1，ccec = clang
15.0.5 的 bisheng/LLVM 分支）：

| 事实 | 含义 |
|---|---|
| `ccec --cce-aicore-arch=dav-m100` 直接可用，编译器内部认识 29 个 `dav-*` arch | 不需要 ATC / 不需要 SoC 型号，编译器直调即可 |
| `compiler/data/platform_config` 里 65 个 SoC ini，**0 个** 是 dav-m100 | 任何走 ATC/tikcpp（依赖 SoC）的路径在这个 toolkit 上不可用，只能直调 ccec |
| `[aicore]` 取代 `__aicore__` 后编译通过，产物是 **可重定位 ELF**，`.text` 里是 host 侧桩，真正设备码在 `__aicore_rel_binary` / `__aicore_rel_rec` | 正好对应 `rtDevBinaryRegister(RT_DEV_BINARY_MAGIC_ELF_AIVEC)` |
| 一个 `.o` 里可以放**多个** kernel 符号（`ka`、`kb` 都是 global `.text` 符号） | 一次 `rtDevBinaryRegister` + 每个符号一次 `rtFunctionRegister` |
| `__gm__` 指针**不能被解引用**（`only __ubuf__ and local memory pointer can be dereferenced`） | tinygrad 的 load/store 必须落成显式 DMA |
| `__ubuf__ float a[64];` 声明 UB 数组**被拒**；`(__ubuf__ float*)stack_array` **被拒** | UB 只能写成 `(__ubuf__ T*)固定偏移`，**UB 布局归 codegen 管** |
| 标量浮点运算**被拒**（`floating-point operation is not allowed for aicore arch dav-m100`） | 这条**只有 dav-m100 和 dav-c310 成立**，别的 arch 上逐 lane 标量 fp 是合法的（见 `ARCHS.md`） |
| `dav-m100` 有 fp32 的 `vadd/vmul/vmax/vmin/vabs`，但 `vexp/vln/vrelu` 只有 fp16、`vsqrt` 没有 | 不是"m100 没有浮点"，而是"m100 的浮点只能走部分向量指令" |
| intrinsic 有编译期类型检查（`the 3rd parameter maybe need a type 'int'`） | 生成错类型会在编译期报错，不会带病上硅 |
| `libruntime.so` 提供 `rtDevBinaryRegister`/`rtFunctionRegister`/`rtKernelLaunch`；**没有** `libascend_hal.so`（driver） | 能链、能编，不能真正下发 |

其他版本细节：这版 `rtMalloc` 要 4 个参数（多一个 `moduleId`）；`rtMemcpy` 的 `H2D=1, D2H=2`；
`RT_MEMORY_HBM=0x2`；向量核要用 `RT_DEV_BINARY_MAGIC_ELF_AIVEC=0x41415246`（"AARF"），
用 `RT_DEV_BINARY_MAGIC_ELF`（"CUBE"）会被当成立方核。

## 2. 架构

与 tinygrad 其他外设后端同构，四层：

```
tinygrad 计算图
   │  schedule → linear uops
   ▼
tinygrad/renderer/cce.py       CCERenderer(CStyleLanguage)   ─┬─ 生成 .cce 源码
   │                                                     CCECompiler → ccec → ELF
   ▼
tinygrad/runtime/ops_ascend.py AscendDevice(Compiled)
   ├── AscendAllocator   rtMalloc / rtFree / rtMemcpy
   └── AscendProgram     rtDevBinaryRegister + rtFunctionRegister + rtKernelLaunch
```

`A_MOCK=1` 时换 `HostAllocator` + `MockAscendProgram`：内存是宿主内存，`Program` 只记录不派发，
但 **kernel 源码生成和 ccec 编译全都真实发生**，所以这条路径是完整的编译 smoke test。

### 概念映射

| tinygrad | Ascend |
|---|---|
| `Ops.PARAM` + `AddrSpace.GLOBAL` | `__gm__ T*` 形参 + 一段 UB 槽 `(__ubuf__ T*)offset` |
| `Ops.SPECIAL("g")` | `get_block_idx()`，一个 block = 一个 AI core |
| `Ops.SPECIAL("l")`（"thread"） | **不是硬件线程**：降成 `for (int lid = 0; lid < LANES; ++lid)` 的串行 lane 循环，靠 ccec 向量化 |
| `Ops.PARAM` + `AddrSpace.ALU` | 按值标量形参（走 1536B 的参数缓冲） |
| `AddrSpace.LOCAL`（shared） | 暂不支持（`has_shared=False`），需要时映射到 UB 偏移 |
| `TinyELF.lib` | ccec 产出的 `.o` 原始字节 |
| `global_size` | `rtKernelLaunch` 的 `blockDim`（≤65535） |

### 生成的 kernel 长什么样

`tinygrad/renderer/cce.py` 对每个 buffer 分配 32B 对齐的 UB 槽，用 `#define` 把 tinygrad 生成的
访问表达式重定向到 UB，前后各插一段 DMA。从 P1.7 起 body 不再是逐 lane 标量，而是**整块向量调用**：
一个 UPCAST 组（`lanes` 个元素）对应一条 `vadд/vmuls/...`，组内偏移就是 `+lid*lanes`：

```c
#define ub0 ((__ubuf__ float*)0)        /* 本 block 的 tile, 512B */
#define ub1 ((__ubuf__ float*)512)

extern "C" __global__ [aicore] void E_8_32_4(__gm__ float* g0, __gm__ float* g1) {
  copy_gm_to_ubuf(ub0, (g0+(int)get_block_idx()*128), 0, 1, 16, 0, 0);
  copy_gm_to_ubuf(ub1, (g1+(int)get_block_idx()*128), 0, 1, 16, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  set_vector_mask((uint64_t)0x0, (uint64_t)0xf);      /* 4 个 fp32 lane */
  for (int lid = 0; lid < 32; ++lid) {                 /* 32 组 x 4 lane = 128 元素/block */
    vmuls(ub0+lid*4, ub1+lid*4, (float)(3.0), 1, 1, 1, 8, 8);
  }

  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  copy_ubuf_to_gm((g0+(int)get_block_idx()*128), ub0, 0, 1, 16, 0, 0);
}
```

第三代核（m300/m310）同一个计划换成 AscendC，`limit` 换成 `calCount`，指针换成张量视图：

```c
Duplicate(d0, (float)(1.0), 128);              /* fill: 一条广播，不是 128 次标量写 */
Muls(d0[lid*4], d1[lid*4], (float)(3.0), 4);   /* LocalTensor 没有指针运算，d[off] 是视图 */
```

第一期是**单 tile**：整个 buffer 必须放进 UB（暂按 192KB 假设），一个 kernel 一次 launch 把整块
搬进去算完搬出来。块数 = `N / (LANES × upcast)`。

## 3. 分期

### P1 管线打通（本次交付）
- `CCERenderer` / `CCECompiler` / `AscendDevice` 三件套，`A_MOCK=1` 无卡可跑
- 整型 elementwise 全链路：schedule → `.cce` → ccec → ELF；有卡时 `rt*` 下发
- 验收：`python extra/ascend/probes.py` 全绿；`DEV=ASCEND` 下 tinygrad 图跑通并产出真 ELF

### P1.5 逐 arch 分档（本次交付）
- `tinygrad/runtime/support/cce_arch.py`：65 个 SoC ini 解析 + 实测 ISA 表 + tier 判定
- `A_ARCH=<dav arch>` 选核；不支持的核心给出可读原因而不是 ccec 报错
- `extra/ascend/ARCHS.md`：三代 / 两类 / 四 tier 的完整表格与规则
- 验收：`python extra/ascend/probes.py p5` 全绿；7 个 classic arch 的 int+fp 图都能编出 ELF

### P1.6 AscendC emitter（第三代核）
- `CCEAscendCRenderer`：同一套单 tile 模型，换成 `TPipe`/`TBuf`/`DataCopy`/`SetFlag`/`GetBlockIdx()`，
  body 只改元素访问语法 `*(p+i)` → `d(i)`
- 两个 emitter 各 gate 自己的 arch，tinygrad 的 `select_first_inited` 自动选
- 覆盖 `dav-m300`/`dav-m310`；`dav-c310`/`t300`/`l300` 两套接口都没有，明确报错
- 验收：`probes.py p6` 全绿；m300/m310 上 int+fp 图都能编出 ELF

### P1.7 elementwise 向量降级 + fp fill（本次交付）
- `tinygrad/renderer/cce_vec.py`：认出"一个 STORE、值是一棵 ALU/LOAD 树、所有访问共享一个 index base
  且只差 lane 常量"的 kernel，降成 `VecPlan`（每条 `VecStep` = 一条向量指令）；认不出来就返回 None 退回逐 lane
- 生效范围：`ADD/SUB/MUL/MAX`、`ADD/MUL` 的立即数形式 `vadds/vmuls`、`RECIP/SQRT`、`NEG`（`vmuls -1`）、
  buffer→buffer 拷贝（`vmuls 1`，保留 -0/NaN）
- 立即数识别覆盖 `CONST` 和 `CAST(CONST)`（tinygrad 把 `x*3.0` 写成 `MUL(x, CAST(CONST))`）
- 常量 fill（`Tensor.ones/zeros/full`）走**位型存储**：m100/c310 没有标量浮点，但整数 store 合法，
  所以 fill 在任何 arch 上都能编；AscendC 侧用 `Duplicate`
- 两项收益：① m100/c310 上浮点 elementwise 终于能编（之前被 `require_scalar_fp` 拒）；
  ② AscendC 侧顺带修好 tile 语义——每个 block 只搬自己那 `per_block` 个元素（不再整块搬运互相踩）
- 验收：`probes.py p7` 全绿；m100/c100/c220-vec/m200-vec（raw）与 m300/m310（AscendC）六个 arch
  上 fill/add/mul/fma/双 op 五类图的 kernel 全部经 ccec 编成 ELF

### P2 分块 + 多核（已落地分块，双缓冲未完）
- **UB 分块循环（本次交付）**：一个 block 的 slice 放不进 UB 时，kernel 里多一层 `for (int c = 0; c < K; ++c)`，
  每轮只搬一个 chunk（`copy_*` 的 GM 地址加 `c*CH`，UB 槽复用），V/MTE2/MTE3 的 flag 每轮各一次
  - chunk 的算法：`room = ub_size - ntemps*32B`，`chunk = room/每个 buffer/元素宽度` 向下取到 32B 与 lane 的整数倍，
    并且**必须整除 per_block**（否则最后一轮会越界；不能整除就逐步减一个 lane 组，直到能整除）
  - 两个 emitter 同一套计划：raw 用 `+c*CH`，AscendC 用 `d[c*CH]` + `DataCopy(g[c*CH], …)`
  - `A_UB_SIZE=<bytes>` 可覆盖任何 arch 的 UB 大小（不只是没 ini 的 m100），这是无卡环境验证分块的手段
  - 验收：`probes.py p9`（6 条）——两个 emitter 在 768B UB 下都分成 2×64，且**真的经 ccec 编过**
- **grid 的 SPLIT 策略（已读通，未改）**：块数 = `N/(upcast×local)`，而 local 的上限 32 / workgroup 上限
  128 元素是 `codegen/opt/heuristic.py` 里写死的，`local_max` 只重排轴不改乘积。详见 `ARCHS.md`「grid 是怎么来的」
- **多核**：grid 的 g/l 切分是 tinygrad optimizer 的事（它按形状选），本后端负责的是
  "一个 block = 一个向量核"这条口径；块数超过核数只是多跑几波，`AscendProgram.warn_grid()` 提示一次。
  A2 的 1 AIC : 2 AIV 意味着上界是**向量核数**（910B = 48），不是 AI 核数
- **双缓冲（本次交付）**：tiling 时每个 buffer 开两块 UB（bank = c&1），循环按 **2 展开**（flag 只吃字面量
  event id，不能用变量），每半段先预取下一块到另一个 bank，再等本 bank → 算 → 存 → 放行。这样 MTE2 的预取
  与 V 的计算重叠。代价是 UB 减半（chunk 变小、块数变多），所以 `_tiling()` 会先算两 bank 能不能分；分不出、
  块数是奇数、或者是 fill（没有东西可预取）就退回单 bank。`A_PINGPONG=0` 可关
- 还没做：**输出侧双缓冲**（存的那一步仍是 in-order 等 DMA 完成；真要重叠得再开一个 out bank
  + MTE3→V 的事件，逻辑更绕，没有卡不敢上）
- 还没做：`vcmp*/vsel/vcvt` 与 `vexp/vln`（fp16-only），CAST/WHERE/归约仍走逐 lane body

### P3 reduce / 归约 / 其余 dtype
- `vcmax/vcadd/vcgmax` 做 UB 内归约 + `atomic` GM 归约
- int/uint/bf16/fp16 的 intrinsic 覆盖（注意 dav-m100 上 `vmuls` 不支持 int，需走 `vcvt` 或移位）
- 验收：`Tensor.sum/max` 数值对齐

### P4 cube / matmul
- `mmad` / L1-L0 搬运，`TensorCore` 接入 tinygrad 的 `Ops.WMMA`
- **数据流分档**：A1 上 Cube 与 Vector 同核共享 UB，后处理融进同一个 kernel（L0C→UB 直连）；
  A2 上 AIC/AIV 物理分离，必须是两次 launch + 中间结果过 GM/L2 + `CrossCoreSetFlag/CrossCoreWaitFlag`
  （`CCEArch.needs_crosscore` 已经是 True），FixPipe 顺带做反量化/bias/ReLU
- 验收：GEMM 吞吐有数

## 4. 分档

见 [ARCHS.md](ARCHS.md)。一句话：`--arch` 是三维的（代际 / 架构类 / ISA），
前两维从 `platform_config/*.ini` 读，第三维只能测。目前 `classic` tier 已经能跑，
第三代里 m300/m310 已经有 AscendC emitter；c310/t300/l300 在 CANN 8.3.RC1 上两套接口都不存在，
要等更新的 toolkit 或者 AscendC 2.0。

## 5. 风险与未决

1. **UB 容量、AI core 数、blockDim 上限**：dav-m100 没有 platform ini，这些只能从真卡
   （`rtGetDeviceInfo`）读。当前 192KB / 65535 是假设，需要上卡第一件事就核实。
2. **同步语义**：现在显式 `set_flag/wait_flag` 与 ccec 默认 `--cce-auto-sync` 并存。若两者冲突，
   应改为只留 auto-sync。只能在卡上验证。
3. **fp 标量缺失**对 codegen 影响大：P1 只能覆盖整型算子，浮点要等 P2 的向量指令表。
4. **没有 CPU 仿真兜底**：`tools/tikicpulib` 只有 `dav-c220/m200/m300` 的目标，没有 dav-m100，
   所以没有"不上卡也能验数值"的路子。P2 建议先在 dav-c220（910B）上跑 tikicpulib 做数值回归。
5. **tier 分界是实测的，会随 CANN 版本漂移**：`extra/ascend/probe_archs.py` 是唯一可信来源，升级 CANN 必须重跑并 diff。
6. **`unprobed` 的 arch 不能算"支持"**：`dav-m210-vec`、`dav-310r6` 还没测，代码里故意不 gate 也不承诺。
7. **`dav-310r6` / `dav-s200` 的 intrinsic 签名不同**：这两个 arch 连 `copy_ubuf_to_gm` 的 7 参形式、
   `vadd` 的 10 参形式都被 ccec 以 "does not support the given target feature" 拒掉，说明它们要另一套
   签名（`TensorTrait` 风格）。当前策略是**拒绝猜**：只要 ISA 行里没有 `y` 标注，就不走向量路径。
   要支持它们得先逐 arch 建签名变体表。
8. **`repeat>1` 的 stride 与多 block DMA 未上卡**：`vadd(dst,s0,s1,repeat=1,blkStride*3,repStride*3)` 的
   `repeat=1` 已由参考核证实，`repStride=8`（256B/repeat）与 `+lid*lanes` 的组内偏移是从 256B 窗口推出来的，
   真卡上要先做数值对齐。
9. **A2 的 grid 与 UB 口径**：`ub_size` 是 per-AIV、`blockDim` 上限是向量核数；按 AI 核数切的 grid 会让
   一半向量单元空转。`warn_grid()` 只提示不重排，真正的重排要等 P2 的 tiling。
10. **`__gm__` 不可解引用**意味着不能照抄 CUDA 后端的 load/store 模式，需要一层 tile/UB 抽象；
   这也决定了 future 的 `has_local`/shared 语义。
