# Strata · gfx906 Native Wave64 Release

A Linux HIP port of the regular Strata engine for AMD Vega 20. Native 64-lane kernels handle selected Q8 matrix-vector products, routing, DFlash2 Top-16, greedy sampling and optional peer tap transfers. This is an independent patch set, **not an upstream-supported Strata release**.

面向 Radeon Pro VII（`gfx906`）的 Linux x86-64 推理引擎。以 [Niko1221/Strata 的固定提交](https://github.com/Niko1221/Strata/tree/eb6613fa60b2cf8ce565bd240950988ff67baf22) 为底座，使用普通 HIP 后端，`flash_next`、Release、`-O3 -DNDEBUG`。不是把其他架构的 code object 改名，不需要设置 `HSA_OVERRIDE_GFX_VERSION`，也不启用上游社区 `STRATA_HIP_GFX906` 分支。

**范围**：Wave64 指以下新内核。其他算子仍可在物理 Wave64 上按 32 路逻辑分组运行，包括 IQ 专家内核及未命中调度表的 MMVQ 路径。这里不包含 AMD 驱动、全套 ROCm 源码、模型、桌面端、私有部署脚本和 Docker 镜像。实测结果和限制见 [VALIDATION.md](VALIDATION.md)。

## 官方的适配方式与本地实现

同一 GPU 架构的不同量化包复用已有引擎，**不是为每个 GGUF 做一个引擎**。以下结论针对本项目固定的上游源码，不等于所有版本或任意模型都能运行。

1. [AMD_HIP.md](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/docs/AMD_HIP.md#L29-L65)：Linux 的 `rx7900`（含 gfx1100）和 `rx9070`（含 gfx1201）是按 GPU 分包的普通 HIP 后端，而不是按量化分包。包里有对应的运行库、数学库数据和视觉组件。gfx906 不在这两个正式包中。
2. [arch_defaults.cpp](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/src/core/arch_defaults.cpp#L356-L447)：运行时读取 GPU 架构，应用 gfx11 / gfx12 的默认优化，显式设置优先。会改变舍入的优化与逐位一致的优化分开管理。不能直接把 RDNA 的矩阵指令或 Wave32 同步照搬到 Vega。
3. [generate.cpp](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/src/program/generate.cpp#L6212-L6227) 和 [iq_kernels.cu](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/src/kernels/cuda/iq_kernels.cu#L6415-L6426)：先检查模型家族及编译支持的结构，再读取各层 gate/up 和 down 的类型与尺寸，按算子分派。没有专用优化时可用已支持的普通路径；根本没有格式实现时明确报错。`--expert-support` 只查编译能力，不代表完整模型能跑。新结构可能需[独立组件](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/terminal/strata_control/shape_engine.py#L1-L15)。
4. [MULTI_GPU.md](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/docs/MULTI_GPU.md#L95-L114)：双卡按层切分，每卡缓存自己负责的专家，预填充可按块流水，解码不要求两卡同时满载。官方通路不依赖 P2P。[双窗口](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/docs/MULTI_GPU.md#L172-L190) 受 GPU、草稿模型和分层条件限制，并非张量并行。

## 当前发布：最高思考档与双窗口 MTP

本版使用原 `IQ3_S 256K` 预设，单请求，双向 P2P，GPU 视觉。启动配置顶层为 `reasoning_effort: high`，该 Flash-Next 模板映射到最高档 `xhigh`。网页选「高」；关掉显示过程与关掉思考不是一回事。显式客户端参数、网页共享设置可能覆盖服务默认值。**模型权重不变**，主模型仍逐个验证草稿。首次使用 MTP 要有与 Flash-Next 匹配的草稿层及词表，不要把 DFlash2 的权重当作 MTP。未配套的模型沿用自身自动选择。下文 R4、R3 的默认值是历史对照。

- [窗口交接修复](patches/17-vega20-pipeline.patch)：后卡先给出 A 的判定时，如果前卡 B 的图还需要主机响应，先服务到该阶段结束，再进入可能阻塞的下一轮。B 已确定不可能接续时才走原丢弃路径。延迟草稿链碰到截短窗口末尾而置信度仍满足要求时继续扩展；不跳过主模型核验。策略对照见 [CPU 测试](overlay/engine/tests/hip/vega20_schedule.cpp)。
- 本机设 `drafting=mtp`、`--spec 4`、`--spec-min-p 0.90`、`--short-read 128`、`STRATA_VEGA20_MTP_PIPE=1`，配合两级草稿词表及 HIP 优先级。两张卡按层分工，日志应出现 `entering two-window MTP decode` 和两条 `P2P VRAM` 交接记录。不是张量并行，不能由某一时刻的利用率判断是否工作。
- [发布参数](profiles/iq3_s-256k.json) 只含本机适用的非敏感字段，分 `preset` 与 `run_config` 两层。不要拿它整份覆盖已有文件。`--short-read` 让不超过阈值的短文本段走验证窗口，避免最高思考档的模板将常见短问题推入批量预填充。含图片嵌入的段不走这条路径。`--spec-min-p` 只控制何时停止继续起草，不修改用户的采样概率或主模型的核验标准。
- [发布检查](tools/bench-serving.py) 独立统计固定长度吞吐和完整回答。`release` 先对比默认与显式 High 的模板计数，再用 High 预热、测速并检查原题 20 道和新题 12 道。`qa-default` 不指定思考档位；`qa-high` 显式使用最高档。低档与关思考仅保留为历史对照，不用于发布验收。
- 组件的 `build_id` 固定为 `local:gfx906`，不含自定义版本、日期、速度或测试标签。上游组件协议所需的 `version`、安装目录与源码提交记录保留，部署时用校验值区分实际文件。

## R4：宿主机引擎与双卡检测

- [IQ 整数路径](patches/10-vega20-packed-iq.patch)：按数据布局、算子和目标架构复用 IQ2/IQ3 的整数符号处理、码表存储与有界乘法。没有重做量化，也没有启用 RDNA Wave32 归约或同步。当前发布构建显式传入 `VEGA20_PACKED_IQ=ON`；构建脚本不传时仍为 OFF，便于复现实验对照。
- [HIP 返回码](patches/11-hip-status.patch) 与 [编译诊断](patches/12-gfx906-diagnostics.patch)：分配、传输和同步失败时，相关可选跨卡专家路径拒绝不完整缓冲区；对原先未检查的调用补充状态报告。状态报告不是全局异常机制，不能替代调用点的恢复逻辑。编译开 `-Werror`，构建和检查脚本对诊断及异常 GPU 状态返回非零。
- [长上下文计分](patches/13-qsa-fp64.patch) 实际对照 warp 路径和抽样 FP64 参考，不能把不支持的矩阵指令当作通过。[映射内存](patches/14-hip-mapped-alias.patch) 支持主机和设备地址相同的 UVA，检查属性与实际传输，而非只比较指针。
- [双卡拓扑](patches/15-hip-peer-path.patch) 不再把 AMD 支持原子操作视为 NVLink。`strata topo --json` 在空闲时测双向实际复制，`strata topo --no-measure --json` 只列设备。两者都使用组件内工具和库。探测工具的自动选择与推理过程中 DFlash2 的实际交接是两条不同路径。
- 验收与边界见 [实测记录](VALIDATION.md)。没有使用测试预设或引入常驻的第二个推理服务。

## 换模型与复用引擎

**换量化包通常只换模型，不重装 HIP/ROCm，也不重新编译 gfx906。** 这个版本不是通用 GGUF 加载器。主几何 `flash_next`，该可执行文件实际报告 `qwen4exp qwen35moe`。前者走 Flash-Next 引擎，后者走单独编译进同一程序的 Qwen3.6 路径。以实机 `--families`、`--geometry`、分片首文件的 `general.architecture` 和模型形状为准，不能只看后缀或界面菜单。

- 实跑：Qwen3.8-Flash-Next GSQ-RCO IQ3_S。启动计划通过但未实跑：Flash-Next IQ3_XXS、Qwen3.6-35B-A3B UD-Q4_K_XL。不同系列的草稿模型、视觉投影、量化布局与显存切分不能混用。Qwen3.6 使用自己的 MTP 和专家分配，不能据此推断它使用 Flash-Next 双卡分层或有相同速度。
- 已有 `IQ3_S 256K` 预设时，从 `strata launch` 选择它，按 `e` 改选模型，再用新名称保存。也可从头建新预设。换权重或改变上下文后建议单独核对显存预算并按需重调。下面是只预览、不下载的例子：

```bash
bash tools/verify-models.sh "$HOME/.local/share/strata/components/engine/0.1.84-linux-x86_64-hip-local"
strata launch --plan --preset 'IQ3_S 256K' --family qwen --model IQ3_XXS --context 32k
strata launch --plan --preset 'IQ3_S 256K' --family qwen36 --model UD-Q4_K_XL --context 32k
```

[Terminal 补丁](terminal/10-model-switch.patch) 针对带 `STRATA_VEGA20_W64` 的预设，切换目录中的型号、量化、文件路径或自定义构建时，解除旧名称、旧调优标记、草稿覆盖和本项目的模型参数绑定。保留卡号、访问控制、视觉选择、硬件设置和无关手动参数。显式 `--set`、`--tune` 优先；原模型不变时不重置。它不会检测原路径下被原地替换的文件，也不会为从头新建的预设强制打开 P2P。新建预设请单独核对实际启动日志。未命中加速表的受支持算子走普通路径；新架构或新权重布局仍可能需要另一个构建或新增实现。

Terminal 补丁独立于 `tools/prepare.py` 的 17 份引擎补丁。针对固定源码，按顺序检查并应用 [基础修复](terminal/base-fixes.patch)、[启动状态](terminal/launch-status.patch)、[换模型](terminal/10-model-switch.patch) 和 [参数清理](terminal/11-vega20-mtp-reset.patch)。在上游源码根目录先 `git apply --check PATCH`，通过再 `git apply PATCH`。最后一份让换模型同时撤销短文本阈值、草稿、注意力和缓存覆盖；已有修改的 Terminal 不重复套补丁。可用 Terminal 自带的 Python 执行 `python3 -B terminal/test_model_switch.py /path/to/patched/terminal`，无需模型。

## R3.1：计算与调度分离

- **通用 HIP 底座**：复用与 gfx1100 相同的上游通用后端、量化布局和 `strata launch` 接口。通过 [计算补丁](patches/08-vega20-compute.patch) 把 gfx906 的有符号 `dp4a` 映射到不饱和的 `v_dot4_i32_i8`，不套用 gfx11/12 的混合符号指令或矩阵指令。
- **[Vega 20 计算内核](overlay/engine/src/kernels/cuda/vega20_mmvq.hip)**：Q8_0 权重 × Q8_1 输入，一条物理波处理一行，列间复用权重。分开保存两组累加器，按通用精确路径的合并顺序跨半波交换，不提前折叠 FP32 部分和。没有把 IQ3_S 模型改量化为 Q8。`STRATA_TSUM=1` 且精确模式下自动启用[双卡均有收益的 31 个形状](vega20-q8.csv)，其余形状沿用普通 HIP 路径。**微基准加速比不是整模加速比。**
- **[双卡调度](patches/09-vega20-schedule.patch)**：默认仍是分层 DFlash2、事件交接和预填充分块。仅在显式选择纯 MTP 且设置 `STRATA_VEGA20_MTP_PIPE=1` 时，尝试按 gfx12 的方案让首卡运行草稿、两张卡处理相邻的验证窗口。保留显存检查及用户禁用设置。双向直访生效时，奇偶窗口各用一份交接缓冲，不复用仍在计算中的数据。窗口流水线不等于张量并行，不能让两张卡每时每刻同时满载。在 R3.1/R4 仅作实验；当前双卡预设选择 MTP。
- 要核对执行路径，临时设置 `STRATA_VEGA20_TRACE=1` 并发起实际请求，看 `Wave64 Q8_0 MMVQ first dispatch`。只见 `early peer access` 不说明调度器已进入双窗口；应另查 `entering two-window MTP decode` 以及 `odd-window handoff`。

当时的 R3.1 预设在 R3.0 的 19 项设置上新增 `STRATA_REPEATABLE=1`。没有手动覆盖时，引擎固定验证窗口策略、不按耗时重叠调整专家缓存、关闭预填充的 CPU 分摊。缓存仍随请求历史改变，不能保证任意顺序下同题逐字相同。MTP 串行和双窗口在一组题上均比 DFlash2 多错一题，故当时的 R3.1 方案仍为 DFlash2。详见 [A/B 结果](VALIDATION.md)。

## 沿用 R3.0：Linux 双卡、P2P 与 DFlash2

这版针对分层运行的双卡服务，不是张量并行。不要用 GPU 占用率判断成功：在这台 Vega 20 上，旧 `STRATA_SPLIT_OVERLAP=1` 使接收端忙等，四道简单加法都答错。**R2.1 及更早版本不要开启这个开关。**

- [事件交接](patches/07-event-handoff.patch)：R3 的 Vega 20 后端禁用旧的轮询路径。`STRATA_SPLIT_OVERLAP=1` 只在双卡、两阶段、对端显存交接成功、非循环、无窗口流水线等条件下请求系统可见的 HIP 事件。源流记录、接收流等待。条件不足则保持顺序路径。生效看 `event-ordered P2P decode`，不能只看开关值。
- [提前传输](patches/06-dual-taps.patch) 和 [Wave64 行复制](overlay/engine/src/kernels/cuda/vega20_taps.hip)：`STRATA_SPLIT_DFLASH2=1` 配合 `STRATA_VEGA20_TAP_PEER=1`，把符合条件的多行草稿特征写到对端带步长的缓冲区。看 `fused P2P DFlash2 taps`。未命中时用原复制路径。`STRATA_VEGA20_W64` 不控制这个复制内核。
- 预填充用 `STRATA_PREFILL_PIPE=1024 STRATA_PREFILL_PIPE_FLOOR=1536`。1024 是启动成本与每 token 成本的比值，不是强制块长。实际块长由引擎计算。短输入避免强制切块。
- 这台机器用 `--spec 4 --draft-conf 0.75 --pcie-frac 0`。最后一个值针对解码时**未命中显存缓存的专家**，将这些任务交给 CPU，不关闭 GPU 间 P2P，也不关闭驻留专家的 GPU 计算。依赖 CPU 和 PCIe 条件，建议实测而不是直接作为所有机器的默认值。

以上是本机的可选参数，不覆盖上游全局默认值。主机和容器不要同时运行同一模型占用两张卡。见 [实机验证与可复测负载](VALIDATION.md)。

## 双卡交接基础设置（自 R2.1 起，可选）

[第 5 个补丁](patches/05-peer-handoff.patch) 已由 `tools/prepare.py` 应用。在双卡分层服务模式下，设置 `STRATA_P2P_HANDOFF=1`，引擎会在加载模型前尝试双向授权。预填充无需额外打开 `STRATA_MMQ_TIER_SORT`。在验证用的 HIP 7.17 环境中，同时为该进程设置 `HIP_MEM_POOL_USE_VM=0`，不修改系统级变量。保持开关未设置即可使用原来默认的交接策略。

看本次启动日志的 `strata gfx906:`：`early peer access` 的两个状态码应为 0，`decode ... P2P VRAM` 表示对端缓冲已分配；达到预填充条件后，`prefill ... hipMemcpyPeerAsync queued` 表示复制入队，仍需验证请求成功。`host fallback` 不是直访。双卡直访不代表所有数据都在显存中，可能延长启动时间，未测得稳定解码加速。

## R2 双卡实测（历史）

两张 Radeon Pro VII（每张 16 GiB），Qwen3.8-Flash-Next GSQ-RCO IQ3_S + DFlash2，贪心解码。同一模型、同一参数，对照已调优的 R1。

| 验证项 | 结果 |
| --- | --- |
| 最终可执行文件里的新增内核 | 8 个实例全部为物理 Wave64，固定私有段均为 0 字节 |
| 与普通 HIP 内核逐位比较 | 每卡 75 组，0 失败 |
| 12 次模型请求 | 2096 个输出 token ID 全部一致 |
| 其中 2048 个计时 token | 34.044 → **34.648 tok/s**（+1.77%） |
| DFlash2 Top-16 单算子，GPU 0，106299 × 4 行 | 102.418 → **33.044 µs**（约 3.10 倍） |

单个算子的倍数不是整模提速。查看 [测试方法与限制](VALIDATION.md) · [完整微基准](benchmarks.csv) · [配套 HIP / ROCm 适配源码](https://github.com/3129025464/gfx906-rocm-hip)。

## 代码入口

| 路径 | 实现与边界 |
| --- | --- |
| [HIP 实现](overlay/engine/src/kernels/cuda/vega20_native.hip) | 横跨两半波的 64 路 `__shfl_xor` 选择，对分数相同的候选优先选择较小的索引。 |
| [FP32 专用路由](patches/03-pinned-fp32.patch) | `512 → 10`、`256 → 8`。上下半波交换数据，对齐原始 FP32 累加顺序及入选专家归一化分组。 |
| [普通路由、DFlash2、贪心接入](patches/02-native-wave64.patch) | 普通路由 65–512 专家、k 1–32，舍入不确定时按序计算 FP64 和。DFlash2 分块选择后归并，复用原暂存区，最多 131072 项。贪心只接管原有无偏置、无需惩罚暂存且满足多路条件的路径，词表 4096–16777216。其他情况遵循原引擎行为。 |
| [兼容补丁](patches/01-vega20.patch) / [设备工具](patches/04-device-width.patch) | 保护既有逻辑 32 路算子，校验 gfx906 与物理波宽；`strata-device --selftest` 通过 HIP 实际查询波宽。 |
| [独立对照测试](overlay/engine/tests/hip/vega20_native.cpp) | 固定种子、边界值和并列值，对照普通 HIP 实现逐元素比特比较，附 HIP event 微基准。 |

## 从源码构建

需要 Linux、Git、Python 3.12+、CMake、Ninja、支持 C++20 的主机编译器及带 gfx906 支持的完整 HIP SDK（包括设备 bitcode、LLVM 工具、rocBLAS/hipBLAS 等开发库和匹配的设备数据）。验证环境为 Ubuntu 24.04 系列、GCC 13、CMake 3.28、HIP 7.17、Clang 24。仅有运行时容器不能用来编译。请先确保普通用户能访问 `/dev/kfd` 和对应的 DRM render 节点。

```bash
# 在源码目录运行，保留全部 17 份引擎补丁和 overlay。
test -f patches/17-vega20-pipeline.patch || exit 1
# src 必须是尚不存在的目录。
python3 tools/prepare.py src
# 也可离线使用指定归档，代替上一条命令：
# python3 tools/prepare.py src /path/to/upstream.tgz
export ROCM_PATH=/opt/rocm  # 按实际 SDK 修改
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
VEGA20_PACKED_IQ=ON JOBS=8 bash tools/build.sh src build
./build/strata --version
bash tools/verify.sh build 0  # 不需要模型。双卡改为 bash tools/verify.sh build 0 1
# 两张具备直访条件的卡：附加运行双向逐位比较
# HIP_MEM_POOL_USE_VM=0 CHECK_PEER=1 FULL=1 bash tools/verify.sh build 0 1
# 单卡算子对照（指定实际要测的卡，另一张卡同样执行）：
# HIP_VISIBLE_DEVICES=0 STRATA_TSUM=1 ./build/hip_vega20_mmvq --bench
```

验收时先看 `strata-device` 是否报告 `gfx906` 和 `wave64`，再看每张卡的 `WAVE64_RESULT` 是否为 `comparisons=75 failures=0`，Q8 算子是否报告 `48 bitwise comparisons + output guards`，最后确认脚本退出码为 0。推理参数可通过 `./build/strata --help` 查看。

`prepare.py` 校验上游 tar.gz 的 SHA-256 `f24f603368fe218bbf78b1c5e893aa6900817e2e1006e5b5e39c106878941c0e`，应用十七份引擎补丁，再复制 `overlay`。归档变化时会拒绝继续。`CONFIG_ONLY=1` 可只生成构建图。设备库或工具路径布局不同可分别设置 `HIP_DEVICE_LIB_PATH`、`LLVM_BIN`、`LIBOMP_PATH`。

`build.sh` 在完成链接后运行 `tools/check-binary.py`，检查 `build/strata` 中的 gfx906 设备代码，而非只看 CMake 开关。工具链须支持 `llvm-objdump --offloading` 提取 HIP 镜像、`llvm-readobj --notes` 和 `llvm-objcopy`。检查结果写入 `build/wave64-proof.txt`。`verify.sh` 在指定物理卡上依次跑自检、新内核对照、路由和指令测试；会清理子进程中的设备可见性过滤变量，请仅在有权使用这些卡的机器上运行。

### Linux 宿主机组件与扩展验证

`tools/package-host.py` 只在新目录生成**未签名的本地组件**。需已有完整、受信任、同一固定版本的 gfx906 基础组件以复用运行库与视觉程序；清单校验仅检查完整性。先在空闲 GPU 上通过上述 `FULL=1 CHECK_PEER=1`，再执行：

```bash
name=0.1.84-linux-x86_64-hip-local
mkdir -p stage/engine
python3 -B tools/package-host.py --base "$HOME/.local/share/strata/components/engine/$name" \
  --build build --source src --output "stage/engine/$name"
```

单独检查真实原始权重（可选，空闲时独占两张卡；不需要启动服务器）。只支持 Flash-Next 的 48 × 512、2560 × 640、v3 原生索引、全部专家位于同一 GGUF 分片的布局。指向可信且匹配的索引和分片；代码不自动搜索模型、下载或修改文件。各卡顺序运行 OFF 与 ON；每次只通过管道读取结果，不把权重或中间输出写入发布包。

```bash
VEGA20_PACKED_IQ=OFF bash tools/build.sh src ref
for b in ref build; do bash tools/build-expert-check.sh src "$b" || exit 1; done
python3 -B tools/compare-experts.py ref build /path/to/native_experts.txt /path/to/first-shard.gguf 0 1
```

### 最高档复测

在已启用鉴权、GPU 视觉和 256K 上限的空闲服务上执行。密钥由终端交互输入或由 `STRATA_API_KEY` 环境变量传入，不写入命令行、源码或发布包。测量期间请暂停其他客户端，近期请求会显示在监控页。

```bash
# 正式门槛：High 预热、6×160 吞吐、完整 20+12 答题
python3 -B tools/bench-serving.py release --min-decode 60
# 鉴权、文字、代码、提取、两张 PNG 与长检索。近 256K 的输入需数分钟。
python3 -B tools/verify-serving.py --near-limit
# 长输入后复测 High 吞吐，另用不带档位参数的请求核验服务默认值
python3 -B tools/bench-serving.py high --min-decode 60
python3 -B tools/bench-serving.py qa-default
```

`release` 只适用于此 IQ3_S 模板和预设。先确认模型、图像支持、MTP、窗口和默认/显式 High 的计数。固定长度测速按 960 除以累计解码秒数计算，包含思考 token，不等于可见答案速度；端到端另含请求和读入时间。测速截到 160，不计作答对；完整答题每题预算 1024，最终整数必须严格一致且正常结束。`high` 只测速，`qa-high` 只测完整作答。`verify-serving.py` 同样用 High，`--long` 只跨 32K，不跑近上限测试。以上工具不自动修改设置。旧 `mixed`、`qa-low`、`qa-off` 等仅供复现历史数据。

## 可选 Docker 部署

`Dockerfile` 只负责打包引擎。`RUNTIME` 必须是**自己准备的本地运行时镜像**，默认名称不是公共仓库下载地址。镜像需提供相同 ABI 的 HIP/ROCr、数学库、gfx906 设备包及其依赖，并让动态加载器找到这些库和 `/opt/gfx906/lib`。先用 `docker image inspect` 确认存在。不要把整个源码或模型目录作为 Docker 构建上下文。

```bash
base=gfx906/rocm-hip:10.2.0-hip7.17-release
docker image inspect "$base" >/dev/null || exit 1
bash tools/stage.sh build context
docker build --network=none --pull=false --build-arg RUNTIME="$base" -t local/strata:gfx906 context
# 用本机实际的 render 节点；这里示例只暴露一张卡。
node=/dev/dri/renderD128
docker run --rm --pull=never --network=none --device=/dev/kfd --device="$node" \
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g "$node")" \
  --entrypoint /opt/gfx906/bin/strata-device local/strata:gfx906 --selftest
```

## 运行时选择

在启动新进程、捕获计算图之前设置。默认启用符合条件的路径。Docker 里需要用 `-e` 显式传入环境变量。

- `STRATA_VEGA20_TRACE=1`：每个入口首次选择时打印一次日志，不是每次执行的计数器。
- `STRATA_VEGA20_W64=0`：保留相同二进制，关闭新增选择和 Q8 内核；不会关闭 `dp4a` 硬件指令、事件交接或 P2P 行复制。
- `STRATA_W64_Q8=0`：只关闭 Q8 专用调度。未设置或 `auto` 使用实测调度表。`1` 仅供强制测试已实现的形状，不建议全局设置。
- `STRATA_W64_ROUTER=0`、`STRATA_W64_DF2=0`、`STRATA_W64_GREEDY=0`：分别关闭路由、草稿 Top-16、贪心路径。

## 许可

本仓库的适配代码按 MIT 发布，保留 [Strata 许可](LICENSE) 和 [ggml 归属说明](NOTICE)。上游项目及第三方组件的原始声明仍适用。模型、SDK、驱动和其他运行时依赖由使用者另行取得。
