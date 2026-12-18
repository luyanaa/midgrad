# 上卡复现与测试清单

这份是**有卡**时跑的。没卡时能做的在 `probes.py`（127 条，编译/ELF/行为探测）里，别混着跑。

按 A → E 顺序做，**每一阶段过了再进下一阶段**：A2 的 rt 路径没通之前，tinygrad 那边出的任何数字都没有
解释力；反过来，如果 tinygrad 数字不对而 A2 是对的，问题就一定在我们的 codegen，而不在 ABI。

环境变量一览：

| 变量 | 作用 |
|---|---|
| `DEV=ASCEND` | 选后端（`tinygrad/device.py` 已注册） |
| `A_ARCH=dav-xxx` | 目标 arch，不设默认 `dav-m100`；**必须换成你卡上的** |
| `A_MOCK` | **上卡要确保没设/为 0**。设了就是只编不跑 |
| `A_ASCENDC=1` | 强制走 AscendC emitter（第三代核默认就会走） |
| `A_UB_SIZE=<bytes>` | 覆盖 UB 大小（m100 没有 platform ini，必须给；也给分块测试用） |
| `A_PINGPONG=0` | 关双缓冲 |
| `A_SYNC=0` | 关掉我们显式的 `set_flag/wait_flag`，只信 ccec 的 auto-sync |
| `A_VEC_DEBUG=1` | 打印向量降级为什么 bail |
| `CCACHE=0 CACHELEVEL=0` | 不缓存，否则改了 codegen 也不会重编 |
| `DEBUG=4` | 打印生成的 kernel 源码 |

---

## 0. 先把 arch 钉死（310B1 不等于 m200）

芯片的**商品名**和 ccec 的 **arch 名**不是一套：

| 卡上看到的 | 本 toolkit（CANN 8.3.RC1 `platform_config`）里的 arch | 核数 / UB |
|---|---|---|
| Ascend 310B1 / B2 / B3 / B4 | **`dav-m300`** | 1 AIC + 1 AIV，1 个向量核，UB 248KB |
| Ascend 310P1 / P3 / P5 / P7 | `dav-m200-vec` | 8~10 核，UB 256KB（紧耦合，共享） |
| Ascend 610Lite / BS9SX2AA | `dav-m310` | 3~4 核，UB 248KB |
| Ascend 910B* | `dav-c220-vec` | 24 AIC + 48 AIV，UB 192KB/AIV |

所以 **310B1 对应 `dav-m300`，不是 `dav-m200`**：`dav-m200` 是 310P 那颗 die。
不过这张表来自**我这台机器**的 toolkit，你的 CANN 版本可能不同，所以别抄，直接问：

```bash
python extra/ascend/oncard.py whoami
# 它按顺序尝试 aclrtGetSocName() -> rtGetSocVersion() -> npu-smi，
# 然后拿**你本地** platform_config 的 ini 反查 arch，给出 tier / 核数 / UB / 该用哪个 emitter
```

如果 `whoami` 给出的不是 `dav-m300`，那就按它给的走——架构表是 toolkit 说了算，不是文档。
`A_ARCH` 也接受 SoC 名（`A_ARCH=Ascend310B1` 会解析到同一条 profile），可以用来交叉验证。

### 310B1（`dav-m300`）上要特别注意的四件事

1. **只有 1 个向量核** → `max_blocks=1`。而 tinygrad 每个 block 固定 128 元素，所以 `N` 个元素的图会有
   `N/128` 个 block，全部在**同一个核上串行**（8192 元素 = 64 波、每波 512B）。这是这张卡上最主要的性能问题，
   `oncard.py sweep` 的 `waves` 列会直接显示出来。
2. **只有 AscendC 一条路**：m300 把裸 intrinsic 全关了，`CCERenderer` 会明确拒绝，后端会自动选
   `CCEAscendCRenderer`。所以 `A_ASCENDC` 不需要设；如果看到 `emit=raw` 说明 arch 选错了。
3. **标量浮点是允许的**（`scalar_fp=True`），所以逐 lane body 也能编、也能跑；`int32`/`permute` 这类
   case 就是走它，不会像 m100 那样被 gate 掉。
4. **UB 248KB 是已知的**，但 per_block 只有 128 元素（512B），所以**分块在默认配置下永远不会触发**。
   `tile*` 三个 case 因此用 `A_UB_SIZE=512` 强制它分块（`oncard.py` 里已经绑好），
   否则你测的只是"不分块"那条路。

## A. 环境与 arch 确认

```bash
# 0) 先确认 arch（商品名 != arch 名）
python extra/ascend/oncard.py whoami

# 1) driver / 卡
npu-smi info                     # 有几张卡、芯片型号、固件版本
ls -l /dev/davinci* /dev/davinci_manager

# 2) CANN 环境（每个 shell 都要 source，或写进 ~/.bashrc）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
echo $ASCEND_HOME_PATH
ls $ASCEND_HOME_PATH/aarch64-linux/lib64/libruntime.so     # 有它才能下发

# 3) ccec 能跑
$ASCEND_HOME_PATH/aarch64-linux/ccec_compiler/bin/ccec --version

# 4) arch 对照：npu-smi 的芯片名 -> --cce-aicore-arch
#    Ascend 910B(1/2/3/4)  -> dav-c220-vec      （A2，解耦，1 AIC : 2 AIV，UB 192KB/AIV）
#    Ascend 310P           -> dav-m200-vec      （紧耦合，UB 256KB 共享）
#    Ascend 910A           -> dav-c100
#    Ascend 310B1/B4       -> dav-m300          （第三代，1 个向量核，走 AscendC emitter；见第 0 节）
#    其它                  -> python -c "from tinygrad.runtime.support import cce_arch as A; print(A.summary())"
```

## B. 先建立"工具链本身没问题"的基线（无卡可跑，但在卡机上也要跑一遍）

```bash
cd <repo>
python extra/ascend/probes.py                       # 期望 127 / 127
A_ARCH=dav-c220-vec python extra/ascend/oncard.py --mock   # 期望 13 条 SKIP（都编过）
```
`--mock` 只编译不执行：如果这一步有你卡上 arch 的 FAIL，先别看后面的数。

## C. 最小 rt 路径（不经 tinygrad）——**最关键的一步**

这一步只验证 `rtDevBinaryRegister/rtFunctionRegister/rtMalloc/rtMemcpy/rtKernelLaunch/blockDim` 这一串，
和我们的 codegen 无关。参考核在 `extra/ascend/vec_add.cce`（128 个 fp16，1+2=3）。

```bash
cd extra/ascend
CCEC=$ASCEND_HOME_PATH/aarch64-linux/ccec_compiler/bin/ccec
RT=$ASCEND_HOME_PATH/aarch64-linux

# 用你卡上的 arch 编译设备码
$CCEC --cce-aicore-arch=dav-c220-vec -x cce -std=c++17 -O2 -c vec_add.cce -o vec_add.o

# host 侧：有 driver 时应该能正常链上 libruntime
g++ -std=c++17 host_run.cpp -o host_run -I$RT/include -L$RT/lib64 -lruntime -Wl,-rpath,$RT/lib64
./host_run          # 期望：z[0]=0x4200, z[127]=0x4200（fp16 3.0）
```

可能的三类结果，处理方式不同：

| 现象 | 含义 | 下一步 |
|---|---|---|
| 链接报 `libascend_hal.so` 找不到 | driver 没装好 / 没 source | 先修环境，别往下走 |
| `rtDevBinaryRegister` 或 `rtKernelLaunch` 返回非 0 | 寄存器/下发接口和我们的假设不符 | 打 `rtGetErrorCode`/错误串（`rt()` 里会把非 0 抛出来），把返回码贴我 |
| 跑完但数值不对（全 0 或 0x3c00） | ELF magic / 参数打包 / blockDim 语义有偏差 | 见下面 D 的前三条 |

## D. tinygrad 的数字

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd <repo>
DEV=ASCEND A_ARCH=dav-c220-vec CCACHE=0 CACHELEVEL=0 python extra/ascend/oncard.py
```
每条 case 一个子进程、每条 180s 超时，**挂死会变成 timeout 而不是把整轮拖没**。输出形如
`CASE mul OK n=1024 max_abs_err=0 ms=0.42`。

| case | 验证哪条假设 | 不对时的开关/看哪里 |
|---|---|---|
| `fill` | fill 是**位型存储**（m100 没有标量浮点），`0x3f800000` 直接写整数 | 值不对 → `cce.py::fill_word` |
| `mul` / `neg` | `vmuls` 的立即数形式 + `set_vector_mask` 的 lane 数 | 只有每组的后几个元素错 → mask 位序；整组错 → 立即数类型 |
| `add` / `two_ops` | `vadd` 二元形式、两个 LOAD 的 UB 槽 | 只算对第一个元素 → 组内 stride |
| `fma` | 临时变量复用（`t0`） | 中间结果覆盖 → UB 槽分配 |
| `half` | fp16：元素宽度变了，mask 和 lane 数不同 | 只有 half 错 → dtype→mask/类型映射 |
| `multi_block` | **每 block 只搬自己那段**（`get_block_idx()*per_block`） | 后 3/4 是别人写的数 → 切片基址 |
| `tile` | 分块循环，chunk 必须**整除** per_block（`A_UB_SIZE=2048`） | 只有最后一段错 → chunk 取整 |
| `tile_pp` | 双缓冲：bank 事件、预取顺序（`A_PINGPONG=1`） | **挂死**或隔块错 → ping-pong 协议，先试 `A_PINGPONG=0` 对比 |
| `tile_nosync` | 我们的 flag 与 ccec auto-sync 是否打架（`A_SYNC=0`） | `tile` 对但 `tile_nosync` 错/挂 → 同步语义冲突 |
| `int32` | int 走逐 lane body（m100 的 `vadds/vmuls` 不支持 int） | int 错 → 走的是标量路径，和向量表无关 |
| `permute` | 拷贝 kernel（`vmuls 1`，保留 -0/NaN） | 错 → 拷贝降级那条 |

**必须按 arch 分别跑一遍**：`A_ARCH` 不同会换 emitter（raw / AscendC），而 renderer 是按 Target 缓存的，
所以不同 arch 一定要另起进程（`oncard.py` 已经是子进程隔离）。

## E. 性能：把 grid 那个问题量出来

```bash
# 1) 双缓冲到底有没有用（大张量、同一个 arch 下对比）
A_PINGPONG=1 ... python extra/ascend/oncard.py --only=tile_pp,tile
A_PINGPONG=0 ... python extra/ascend/oncard.py --only=tile

# 2) 分块与不分块（A_UB_SIZE 给大 = 不分块）
A_UB_SIZE=2048  ... python extra/ascend/oncard.py --only=tile
A_UB_SIZE=196608 ... python extra/ascend/oncard.py --only=tile

# 3) N 扫描：块数 vs 时间（这是"要不要改 SPLIT 策略"的唯一依据）
DEV=ASCEND A_ARCH=dav-c220-vec CCACHE=0 CACHELEVEL=0 python extra/ascend/oncard.py sweep
```

`sweep` 会打印 `N / blocks / ms / GB/s`。现在一个 block 恒等于 128 元素（见 `ARCHS.md`「grid 是怎么来的」），
所以这张表会呈现：小 N 块数远小于 48（喂不饱向量核）、大 N 块数是几百上千波。**如果 GB/s 在大 N 上明显低于
HBM 带宽的合理比例（比如 910B 上远低于 1 TB/s 的一半），那就证明"每 block 512B"的固定粒度是瓶颈**，
我们再动 `codegen/opt/heuristic.py` 那个钩子；如果 GB/s 已经很接近，就不该动。

## 需要回传的东西

1. `npu-smi info` 全文 + `A_ARCH` 你选的值；
2. `probes.py` 的汇总行（`127 probes, N ok`）；
3. `oncard.py --mock` 的汇总行；
4. `./host_run` 的输出（或它挂在哪一步）；
5. `oncard.py` 的完整表格（含 FAIL 的 `first_bad/got/want`）；
6. `sweep` 的表格；
7. 任何挂死的那条 case：`A_PINGPONG=0`、`A_SYNC=0` 两种对照的结果各一行；
8. 如果编译错：对应 case 的 `DEBUG=4` 源码（`A_VEC_DEBUG=1` 说明 bail 原因）。

## 危险动作（都会改变语义，用之前先记下来）

- `A_SYNC=0` 关掉显式同步，只剩 ccec auto-sync（同时强制单 bank）。**它可能让竞态变成偶发错数**，只在定位时用。
- `A_UB_SIZE` 给的值小于数组真实需求 → 分块更多但语义不变；给得**大于**真实 UB → 会写穿 UB，只能在确认芯片 UB 后给。
- `A_PINGPONG=0` 只影响性能与协议，语义不变，可以随时切。

## 已知未验证项（清单，逐条对应上面 D/E）

1. `vadd/vmuls` 的 `repeat=1` 由参考核证实；`blkStride=1,1,1` / `repStride=8` **没有**在硅上验证过 → `mul/add/multi_block`。
2. `set_vector_mask`（低位给前 64 lane，高位给后 64）的位序 → `mul` + `half`。
3. per-block 切片 `get_block_idx()*per_block` 的语义（blockDim == 网格大小）→ `multi_block`。
4. 我们显式 flag 与 `--cce-auto-sync` 共存时的行为（是否重复同步/死锁）→ `tile` vs `tile_nosync`。
5. 双缓冲的 bank 事件协议（尤其 prologue 那个 seed）→ `tile_pp`。
6. chunk 必须整除 per_block 的取整逻辑在真实 UB 大小下的分支 → `tile`（`A_UB_SIZE=2048`）。
7. `RT_DEV_BINARY_MAGIC_ELF_AIVEC`（AARF）与 `rtKernelLaunch` 在 A2 上是否路由到 AIV；若全 0，下一步试带 flag 的 launch 变体 → B 阶段。
8. `rtMalloc(ptr,size,RT_MEMORY_HBM,moduleId=0)` 与 `rtMemcpy` 的 5 参顺序 → B 阶段 + `_copyin/_copyout`。
9. AscendC 路径（`d0[off]` 视图 + `MTE3_V` 事件）→ 在 m300/m310 上跑一遍 D 全部。
10. 真实 UB 大小（m100 没有 ini）→ 用 `A_UB_SIZE` 从小说起，逐步逼近，看哪一步开始出错。
