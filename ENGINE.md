# 引擎指南 · gfx906

[返回首页](README.md) · [构建与验收](BUILD.md) · [发布参数](profiles/q3_k_m-256k.json) · [实测与历史对照](VALIDATION.md)

面向 Radeon Pro VII（`gfx906`）的 Linux x86-64 推理引擎。以 [Niko1221/Strata 的固定提交](https://github.com/Niko1221/Strata/tree/eb6613fa60b2cf8ce565bd240950988ff67baf22) 为底座，使用普通 HIP 后端，`flash_next`、Release、`-O3 -DNDEBUG`。不是把其他架构的 code object 改名，不需要设置 `HSA_OVERRIDE_GFX_VERSION`，也不启用上游社区 `STRATA_HIP_GFX906` 分支。

**范围**：Wave64 指下文列出的专用内核。其他算子仍可在物理 Wave64 上按 32 路逻辑分组运行，包括 IQ 专家内核及未命中调度表的 MMVQ 路径。这里不包含 AMD 驱动、全套 ROCm 源码、模型、桌面端、私有部署脚本和 Docker 镜像。实测结果和限制见 [VALIDATION.md](VALIDATION.md)。

## 当前发布：最高思考档与双窗口 MTP

本版使用 **Qwen3.8-Flash-Next Q3_K_M** 三分片和 `Q3_K_M 256K` 预设，单请求，双向 P2P，GPU 视觉。启动配置顶层为 `reasoning_effort: high`，该 Flash-Next 模板映射到最高档 `xhigh`。网页选「高」；关掉显示过程与关掉思考不是一回事。显式客户端参数、网页共享设置可能覆盖服务默认值。**新旧引擎对照用同一份 Q3_K_M，不再量化**，主模型仍逐个验证草稿。首次使用 MTP 要有与 Flash-Next 匹配的草稿层及词表，不要把 DFlash2 的权重当作 MTP。未配套的模型沿用自身自动选择。旧版 DFlash2 的参数只用于历史对照。

- [窗口交接修复](patches/17-vega20-pipeline.patch)：后卡先给出 A 的判定时，如果前卡 B 的图还需要主机响应，先服务到该阶段结束，再进入可能阻塞的下一轮。B 已确定不可能接续时才走原丢弃路径。延迟草稿链碰到截短窗口末尾而置信度仍满足要求时继续扩展；不跳过主模型核验。策略对照见 [CPU 测试](overlay/engine/tests/hip/vega20_schedule.cpp)。
- 本机设 `drafting=mtp`、`--spec 3`、`--spec-min-p 0.70`、`--short-read 192`、`STRATA_VEGA20_MTP_PIPE=1`，配合两级草稿词表及 HIP 优先级。两张卡按层分工，日志应出现 `entering two-window MTP decode` 和两条 `P2P VRAM` 交接记录。不是张量并行，不能由某一时刻的利用率判断是否工作。
- **专家缓存**：23/25 层，配套[热表重建工具](tools/q3-cache-plan.py)对原表分层换位，不改模型权重。把新表作为此预设自己的 `--expert-profile`，不覆盖共享表。启用 [STRATA_VEGA20_ADAPT_WORKER](patches/21-vega20-adapt-worker.patch) 复用缓存工作线程；不打开异步适配模式或 CPU 专家批处理实验。
- **末卡优先**：[STRATA_VEGA20_BACK_FIRST](patches/23-vega20-back-first.patch) 先发出卡 1 已确定的验证任务，再让卡 0 投机处理下一窗口。卡 1 的主机请求优先于投机窗口。如果末卡结果已排除这一分支，首卡只排空剩余任务，仍执行原有状态恢复。预测窗口比当前宽 1 行或 2 行时，分别要求路径置信度至少 0.36 或 0.48。
- **草稿预算**：[STRATA_VEGA20_BOUND_FRESH](patches/22-vega20-fresh-chain.patch) 把三行模式下新起草链上限从 7 步收至 5 步。开启末卡优先时，0.70 至不足 0.90 的第一条草稿最多扩一行，投机后继还要求路径置信度至少 0.65；要用满三行则两条草稿均须达到 0.90。这是起草预算，不是降低主模型的判分标准。接受数、接受比例和回滚次数须分别比较。
- [发布参数](profiles/q3_k_m-256k.json) 只含本机适用的非敏感字段，分 `preset` 与 `run_config` 两层。不要拿它整份覆盖已有文件。`--short-read` 让不超过阈值的短文本段走验证窗口，避免最高思考档的模板将常见短问题推入批量预填充。含图片嵌入的段不走这条路径。`--spec-min-p` 只控制何时停止继续起草，不修改用户的采样概率或主模型的核验标准。
- [发布检查](tools/bench-serving.py) 独立统计固定长度吞吐和完整回答。`release` 先对比默认与显式 High 的模板计数，再用 High 预热、测速并检查原题 20 道和新题 12 道。`qa-default` 不指定思考档位；`qa-high` 显式使用最高档。低档与关思考仅保留为历史对照，不用于发布验收。
- 组件的 `build_id` 固定为 `local:gfx906`，不含自定义版本、日期、速度或测试标签。上游组件协议所需的 `version`、安装目录与源码提交记录保留，部署时用校验值区分实际文件。

## 换模型与复用引擎

**换量化包通常只换模型，不重装 HIP/ROCm，也不重新编译 gfx906。** 这个版本不是通用 GGUF 加载器。主几何 `flash_next`，该可执行文件实际报告 `qwen4exp qwen35moe`。前者走 Flash-Next 引擎，后者走单独编译进同一程序的 Qwen3.6 路径。以实机 `--families`、`--geometry`、分片首文件的 `general.architecture` 和模型形状为准，不能只看后缀或界面菜单。

- 实跑：Qwen3.8-Flash-Next Q3_K_M；历史记录另有 GSQ-RCO IQ3_S。启动计划通过但未实跑：Flash-Next IQ3_XXS、Qwen3.6-35B-A3B UD-Q4_K_XL。不同系列的草稿模型、视觉投影、量化布局与显存切分不能混用。Qwen3.6 使用自己的 MTP 和专家分配，不能据此推断它使用 Flash-Next 双卡分层或有相同速度。
- 已有 `Q3_K_M 256K` 预设时，从 `strata launch` 选择它，按 `e` 改选模型，再用新名称保存。也可从头建新预设。换权重或改变上下文后建议单独核对显存预算并按需重调。下面是只预览、不下载的例子：

```bash
bash tools/verify-models.sh "$HOME/.local/share/strata/components/engine/0.1.84-linux-x86_64-hip-local"
strata launch --plan --preset 'Q3_K_M 256K' --family qwen --model IQ3_XXS --context 32k
strata launch --plan --preset 'Q3_K_M 256K' --family qwen36 --model UD-Q4_K_XL --context 32k
```

[Terminal 补丁](terminal/10-model-switch.patch) 针对带 `STRATA_VEGA20_W64` 的预设，切换目录中的型号、量化、文件路径或自定义构建时，解除旧名称、旧调优标记、草稿覆盖和本项目的模型参数绑定。保留卡号、访问控制、视觉选择、硬件设置和无关手动参数。显式 `--set`、`--tune` 优先；原模型不变时不重置。它不会检测原路径下被原地替换的文件，也不会为从头新建的预设强制打开 P2P。新建预设请单独核对实际启动日志。未命中加速表的受支持算子走普通路径；新架构或新权重布局仍可能需要另一个构建或新增实现。

[Terminal 补丁应用与测试命令](BUILD.md#terminal-补丁)独立于 `tools/prepare.py` 的 23 份引擎补丁。针对固定源码，按顺序检查并应用 [基础修复](terminal/base-fixes.patch)、[启动状态](terminal/launch-status.patch)、[换模型](terminal/10-model-switch.patch) 、[参数清理](terminal/11-vega20-mtp-reset.patch) 和 [双卡参数清理](terminal/12-vega20-dual-reset.patch)。在上游源码根目录先 `git apply --check PATCH`，通过再 `git apply PATCH`。后两份让换模型同时撤销短文本阈值、草稿、注意力、专用专家表、分层和调度覆盖；已有修改的 Terminal 不重复套补丁。可用 Terminal 自带的 Python 执行 `python3 -B terminal/test_model_switch.py /path/to/patched/terminal`，无需模型。

## 计算与调度分离

- **通用 HIP 底座**：复用与 gfx1100 相同的上游通用后端、量化布局和 `strata launch` 接口。通过 [计算补丁](patches/08-vega20-compute.patch) 把 gfx906 的有符号 `dp4a` 映射到不饱和的 `v_dot4_i32_i8`，不套用 gfx11/12 的混合符号指令或矩阵指令。
- **[Vega 20 计算内核](overlay/engine/src/kernels/cuda/vega20_mmvq.hip)**：Q8_0 权重 × Q8_1 输入，一条物理波处理一行，列间复用权重。分开保存两组累加器，按通用精确路径的合并顺序跨半波交换，不提前折叠 FP32 部分和。没有把整模改量化为 Q8。`STRATA_TSUM=1` 且精确模式下自动启用[双卡均有收益的 31 个形状](vega20-q8.csv)，其余形状沿用普通 HIP 路径。**微基准加速比不是整模加速比。**
- **[双卡调度](patches/09-vega20-schedule.patch)**：默认仍是分层 DFlash2、事件交接和预填充分块。仅在显式选择纯 MTP 且设置 `STRATA_VEGA20_MTP_PIPE=1` 时，尝试按 gfx12 的方案让首卡运行草稿、两张卡处理相邻的验证窗口。保留显存检查及用户禁用设置。双向直访生效时，奇偶窗口各用一份交接缓冲，不复用仍在计算中的数据。窗口流水线不等于张量并行，不能让两张卡每时每刻同时满载。当前双卡预设显式选择 MTP。
- 要核对执行路径，临时设置 `STRATA_VEGA20_TRACE=1` 并发起实际请求，看 `Wave64 Q8_0 MMVQ first dispatch`。只见 `early peer access` 不说明调度器已进入双窗口；应另查 `entering two-window MTP decode` 以及 `odd-window handoff`。

## 代码入口

| 路径 | 实现与边界 |
| --- | --- |
| [HIP 实现](overlay/engine/src/kernels/cuda/vega20_native.hip) | 横跨两半波的 64 路 `__shfl_xor` 选择，对分数相同的候选优先选择较小的索引。 |
| [FP32 专用路由](patches/03-pinned-fp32.patch) | `512 → 10`、`256 → 8`。上下半波交换数据，对齐原始 FP32 累加顺序及入选专家归一化分组。 |
| [普通路由、DFlash2、贪心接入](patches/02-native-wave64.patch) | 普通路由 65–512 专家、k 1–32，舍入不确定时按序计算 FP64 和。DFlash2 分块选择后归并，复用原暂存区，最多 131072 项。贪心只接管原有无偏置、无需惩罚暂存且满足多路条件的路径，词表 4096–16777216。其他情况遵循原引擎行为。 |
| [兼容补丁](patches/01-vega20.patch) / [设备工具](patches/04-device-width.patch) | 保护既有逻辑 32 路算子，校验 gfx906 与物理波宽；`strata-device --selftest` 通过 HIP 实际查询波宽。 |
| [独立对照测试](overlay/engine/tests/hip/vega20_native.cpp) | 固定种子、边界值和并列值，对照普通 HIP 实现逐元素比特比较，附 HIP event 微基准。 |

## 宿主机引擎与双卡检测

- [IQ 整数路径](patches/10-vega20-packed-iq.patch)：按数据布局、算子和目标架构复用 IQ2/IQ3 的整数符号处理、码表存储与有界乘法。没有重做量化，也没有启用 RDNA Wave32 归约或同步。当前发布构建同时显式传入 `VEGA20_PACKED_IQ=ON` 和 [VEGA20_PACKED_K=ON](patches/18-vega20-packed-k.patch)；构建脚本不传时仍为 OFF，便于复现实验对照。
- [HIP 返回码](patches/11-hip-status.patch) 与 [编译诊断](patches/12-gfx906-diagnostics.patch)：分配、传输和同步失败时，相关可选跨卡专家路径拒绝不完整缓冲区；对原先未检查的调用补充状态报告。状态报告不是全局异常机制，不能替代调用点的恢复逻辑。编译开 `-Werror`，构建和检查脚本对诊断及异常 GPU 状态返回非零。
- [长上下文计分](patches/13-qsa-fp64.patch) 实际对照 warp 路径和抽样 FP64 参考，不能把不支持的矩阵指令当作通过。[映射内存](patches/14-hip-mapped-alias.patch) 支持主机和设备地址相同的 UVA，检查属性与实际传输，而非只比较指针。
- [双卡拓扑](patches/15-hip-peer-path.patch) 不再把 AMD 支持原子操作视为 NVLink。`strata topo --json` 在空闲时测双向实际复制，`strata topo --no-measure --json` 只列设备。两者都使用组件内工具和库。探测工具的自动选择与推理过程中 DFlash2 的实际交接是两条不同路径。
- 验收与边界见 [实测记录](VALIDATION.md)。没有使用测试预设或引入常驻的第二个推理服务。

## 双卡交接与日志

[第 5 个补丁](patches/05-peer-handoff.patch) 已由 `tools/prepare.py` 应用。在双卡分层服务模式下，设置 `STRATA_P2P_HANDOFF=1`，引擎会在加载模型前尝试双向授权。预填充无需额外打开 `STRATA_MMQ_TIER_SORT`。在验证用的 HIP 7.17 环境中，同时为该进程设置 `HIP_MEM_POOL_USE_VM=0`，不修改系统级变量。保持开关未设置即可使用原来默认的交接策略。

看本次启动日志的 `strata gfx906:`：`early peer access` 的两个状态码应为 0，`decode ... P2P VRAM` 表示对端缓冲已分配；达到预填充条件后，`prefill ... hipMemcpyPeerAsync queued` 表示复制入队，仍需验证请求成功。`host fallback` 不是直访。双卡直访不代表所有数据都在显存中，可能延长启动时间，未测得稳定解码加速。

## 另一条路径：DFlash2 与事件交接

以下说明适用于没有使用双窗口 MTP 的分层服务，不要把两套参数叠加。不要用 GPU 占用率判断成功：在这台 Vega 20 上，旧 `STRATA_SPLIT_OVERLAP=1` 使接收端忙等，四道简单加法都答错。**R2.1 及更早版本不要开启这个开关。**

- [事件交接](patches/07-event-handoff.patch)：R3 的 Vega 20 后端禁用旧的轮询路径。`STRATA_SPLIT_OVERLAP=1` 只在双卡、两阶段、对端显存交接成功、非循环、无窗口流水线等条件下请求系统可见的 HIP 事件。源流记录、接收流等待。条件不足则保持顺序路径。生效看 `event-ordered P2P decode`，不能只看开关值。
- [提前传输](patches/06-dual-taps.patch) 和 [Wave64 行复制](overlay/engine/src/kernels/cuda/vega20_taps.hip)：`STRATA_SPLIT_DFLASH2=1` 配合 `STRATA_VEGA20_TAP_PEER=1`，把符合条件的多行草稿特征写到对端带步长的缓冲区。看 `fused P2P DFlash2 taps`。未命中时用原复制路径。`STRATA_VEGA20_W64` 不控制这个复制内核。
- 预填充用 `STRATA_PREFILL_PIPE=1024 STRATA_PREFILL_PIPE_FLOOR=1536`。1024 是启动成本与每 token 成本的比值，不是强制块长。实际块长由引擎计算。短输入避免强制切块。
- 旧版 DFlash2 测试使用 `--spec 4 --draft-conf 0.75 --pcie-frac 0`。最后一个值针对解码时**未命中显存缓存的专家**，将这些任务交给 CPU，不关闭 GPU 间 P2P，也不关闭驻留专家的 GPU 计算。依赖 CPU 和 PCIe 条件，建议实测而不是直接作为所有机器的默认值。

以上是本机的可选参数，不覆盖上游全局默认值。主机和容器不要同时运行同一模型占用两张卡。见 [实机验证与可复测负载](VALIDATION.md)。

## 运行时选择

在启动新进程、捕获计算图之前设置。默认启用符合条件的路径。Docker 里需要用 `-e` 显式传入环境变量。

- `STRATA_VEGA20_TRACE=1`：每个入口首次选择时打印一次日志，不是每次执行的计数器。
- `STRATA_VEGA20_W64=0`：保留相同二进制，关闭新增选择和 Q8 内核；不会关闭 `dp4a` 硬件指令、事件交接或 P2P 行复制。
- `STRATA_W64_Q8=0`：只关闭 Q8 专用调度。未设置或 `auto` 使用实测调度表。`1` 仅供强制测试已实现的形状，不建议全局设置。
- `STRATA_W64_ROUTER=0`、`STRATA_W64_DF2=0`、`STRATA_W64_GREEDY=0`：分别关闭路由、草稿 Top-16、贪心路径。

## 与上游通用 HIP 后端的关系

同一 GPU 架构的不同量化包复用已有引擎，**不是为每个 GGUF 做一个引擎**。以下结论针对本项目固定的上游源码，不等于所有版本或任意模型都能运行。

1. [AMD_HIP.md](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/docs/AMD_HIP.md#L29-L65)：Linux 的 `rx7900`（含 gfx1100）和 `rx9070`（含 gfx1201）是按 GPU 分包的普通 HIP 后端，而不是按量化分包。包里有对应的运行库、数学库数据和视觉组件。gfx906 不在这两个正式包中。
2. [arch_defaults.cpp](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/src/core/arch_defaults.cpp#L356-L447)：运行时读取 GPU 架构，应用 gfx11 / gfx12 的默认优化，显式设置优先。会改变舍入的优化与逐位一致的优化分开管理。不能直接把 RDNA 的矩阵指令或 Wave32 同步照搬到 Vega。
3. [generate.cpp](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/src/program/generate.cpp#L6212-L6227) 和 [iq_kernels.cu](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/src/kernels/cuda/iq_kernels.cu#L6415-L6426)：先检查模型家族及编译支持的结构，再读取各层 gate/up 和 down 的类型与尺寸，按算子分派。没有专用优化时可用已支持的普通路径；根本没有格式实现时明确报错。`--expert-support` 只查编译能力，不代表完整模型能跑。新结构可能需[独立组件](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/terminal/strata_control/shape_engine.py#L1-L15)。
4. [MULTI_GPU.md](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/docs/MULTI_GPU.md#L95-L114)：双卡按层切分，每卡缓存自己负责的专家，预填充可按块流水，解码不要求两卡同时满载。官方通路不依赖 P2P。[双窗口](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/docs/MULTI_GPU.md#L172-L190) 受 GPU、草稿模型和分层条件限制，并非张量并行。

## 历史对照（不代表当前配置）

### R2 双卡实测

两张 Radeon Pro VII（每张 16 GiB），Qwen3.8-Flash-Next GSQ-RCO IQ3_S + DFlash2，贪心解码。同一模型、同一参数，对照已调优的 R1。

| 验证项 | 结果 |
| --- | --- |
| 最终可执行文件里的新增内核 | 8 个实例全部为物理 Wave64，固定私有段均为 0 字节 |
| 与普通 HIP 内核逐位比较 | 每卡 75 组，0 失败 |
| 12 次模型请求 | 2096 个输出 token ID 全部一致 |
| 其中 2048 个计时 token | 34.044 → **34.648 tok/s**（+1.77%） |
| DFlash2 Top-16 单算子，GPU 0，106299 × 4 行 | 102.418 → **33.044 µs**（约 3.10 倍） |

单个算子的倍数不是整模提速。查看 [测试方法与限制](VALIDATION.md) · [完整微基准](benchmarks.csv) · [配套 HIP / ROCm 适配源码](https://github.com/3129025464/gfx906-rocm-hip)。

### R3.1 双卡预设

当时的 R3.1 预设在 R3.0 的 19 项设置上新增 `STRATA_REPEATABLE=1`。没有手动覆盖时，引擎固定验证窗口策略、不按耗时重叠调整专家缓存、关闭预填充的 CPU 分摊。缓存仍随请求历史改变，不能保证任意顺序下同题逐字相同。MTP 串行和双窗口在一组题上均比 DFlash2 多错一题，故当时的 R3.1 方案仍为 DFlash2。详见 [A/B 结果](VALIDATION.md)。
