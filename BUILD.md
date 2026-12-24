# 构建与验收 · Strata Wave64

[返回首页](README.md) · [内核与调度](ENGINE.md) · [实测记录](VALIDATION.md) · [双卡参数](profiles/q3_k_m-256k.json)

**编译引擎不会自动安装 `strata launch`。** Terminal 补丁需要单独应用，打包宿主机组件还需完整的基础组件。

| 要做什么 | 需要准备 | 得到什么 |
| --- | --- | --- |
| [编译引擎](#从源码构建) | Linux x86-64、完整 HIP 开发环境 | `build/strata`、设备检查程序和 Wave64 检查结果 |
| [接入 Terminal](#terminal-补丁) | 同一提交的完整上游源码与 Terminal 环境 | 启动提示、切换模型和预设清理逻辑 |
| [打包宿主机组件](#linux-宿主机组件与扩展验证) | 已编好的引擎、同一上游提交的本地 gfx906 基础组件 | 独立暂存目录，不覆盖安装目录 |

已有运行中的服务可以直接看[最高档复测](#最高档复测)。[Docker](#可选-docker-部署) 是可选路径，同一对卡不要同时跑两个服务。

## 从源码构建

```bash
git clone https://github.com/3129025464/gfx906-strata-wave64.git
cd gfx906-strata-wave64
```

需要 Linux、Git、Python 3.12+、CMake、Ninja、支持 C++20 的主机编译器及带 gfx906 支持的完整 HIP SDK（包括设备 bitcode、LLVM 工具、rocBLAS/hipBLAS 等开发库和匹配的设备数据）。验证环境为 Ubuntu 24.04 系列、GCC 13、CMake 3.28、HIP 7.17、Clang 24。仅有运行时容器不能用来编译。请先确保普通用户能访问 `/dev/kfd` 和对应的 DRM render 节点。

```bash
# 在源码目录运行，保留全部 23 份引擎补丁和 overlay。
test -f patches/23-vega20-back-first.patch || exit 1
# src 必须是尚不存在的目录。
python3 tools/prepare.py src
# 也可离线使用指定归档，代替上一条命令：
# python3 tools/prepare.py src /path/to/upstream.tgz
export ROCM_PATH=/opt/rocm  # 按实际 SDK 修改
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
VEGA20_PACKED_IQ=ON VEGA20_PACKED_K=ON JOBS=8 bash tools/build.sh src build
./build/strata --version
bash tools/verify.sh build 0  # 不需要模型。双卡改为 bash tools/verify.sh build 0 1
# 两张具备直访条件的卡：附加运行双向逐位比较
# HIP_MEM_POOL_USE_VM=0 CHECK_PEER=1 FULL=1 bash tools/verify.sh build 0 1
# 单卡算子对照（指定实际要测的卡，另一张卡同样执行）：
# HIP_VISIBLE_DEVICES=0 STRATA_TSUM=1 ./build/hip_vega20_mmvq --bench
```

验收时先看 `strata-device` 是否报告 `gfx906` 和 `wave64`，再看每张卡的 `WAVE64_RESULT` 是否为 `comparisons=75 failures=0`，Q8 算子是否报告 `48 bitwise comparisons + output guards`，最后确认脚本退出码为 0。推理参数可通过 `./build/strata --help` 查看。

若 SDK 只含其他型号的 rocBLAS 数据，编译成功也可能在 `hip_prefill_gemm` 报缺少 gfx906 的 TensileLibrary。这时用与正式引擎相同、已验证的 gfx906 组件运行**整套**硬件测试。不要改系统链接、把其他架构数据改名或跳过 GEMM。以下例子只对本次测试进程设置动态库目录，要求两张卡已经空闲：

```bash
component=/path/to/verified-gfx906-component
test -s "$component/lib/rocblas/library/gfx906/TensileLibrary_lazy_gfx906.dat" || exit 1
LD_LIBRARY_PATH="$component/lib:$component" HIP_MEM_POOL_USE_VM=0 CHECK_PEER=1 FULL=1 \
  bash tools/verify.sh build 0 1
```

[prepare.py](tools/prepare.py) 校验上游 tar.gz 的 SHA-256 `f24f603368fe218bbf78b1c5e893aa6900817e2e1006e5b5e39c106878941c0e`，按序应用引擎补丁，再复制 `overlay`。归档变化时会拒绝继续。`CONFIG_ONLY=1` 可只生成构建图。设备库或工具路径布局不同可分别设置 `HIP_DEVICE_LIB_PATH`、`LLVM_BIN`、`LIBOMP_PATH`。

`build.sh` 在完成链接后运行 `tools/check-binary.py`，检查 `build/strata` 中的 gfx906 设备代码，而非只看 CMake 开关。工具链须支持 `llvm-objdump --offloading` 提取 HIP 镜像、`llvm-readobj --notes` 和 `llvm-objcopy`。检查结果写入 `build/wave64-proof.txt`。`verify.sh` 在指定物理卡上依次跑自检、新内核对照、路由和指令测试；会清理子进程中的设备可见性过滤变量，请仅在有权使用这些卡的机器上运行。

## Terminal 补丁

`tools/prepare.py` 只还原引擎和必要的构建文件。这里另需一份**完整、干净**的 [Strata 上游源码](https://github.com/Niko1221/Strata/tree/eb6613fa60b2cf8ce565bd240950988ff67baf22)，不要指向刚生成的 `src/`、已打过补丁的目录或正在运行的安装目录。

在本仓库根目录执行。把 `upstream` 改为完整源码根目录，使用已安装上游 Terminal 依赖（包括 `textual`）的 Python。如果某步失败，先检查差异；不要在应用了一部分补丁的副本上从头重跑。

```bash
(
  set -eu
  upstream=/path/to/clean/Strata
  for patch in base-fixes launch-status 10-model-switch 11-vega20-mtp-reset 12-vega20-dual-reset; do
    file="$PWD/terminal/$patch.patch"
    git -C "$upstream" apply --check "$file"
    git -C "$upstream" apply "$file"
  done
  python3 -B terminal/test_model_switch.py "$upstream/terminal"
)
```

这只修改指定的上游源码副本，不会替换系统中的 `strata` 命令。补丁对预设的影响见[换模型与复用引擎](ENGINE.md#换模型与复用引擎)。

## Linux 宿主机组件与扩展验证

`tools/package-host.py` 只在新目录生成**未签名的本地组件**。需已有完整、受信任、同一固定版本的 gfx906 基础组件以复用运行库与视觉程序；清单校验仅检查完整性。目录名里的数字是上游组件协议要求，不是本项目另加的版本。先在空闲 GPU 上通过上述 `FULL=1 CHECK_PEER=1`，再执行：

```bash
name=0.1.84-linux-x86_64-hip-local
mkdir -p stage/engine
python3 -B tools/package-host.py --base "$HOME/.local/share/strata/components/engine/$name" \
  --build build --source src --output "stage/engine/$name"
```

单独检查真实原始权重（可选，空闲时独占两张卡；不需要启动服务器）。适用于 Flash-Next 的 48 × 512、2560 × 640、v3/v4 原生索引，包括同一层的 gate、up、down 分布在不同 GGUF 分片的布局。指向可信且匹配的索引和第一分片，所有分片须位于同一目录。各卡顺序运行 OFF 与 ON；每次只通过管道读取结果，不把权重或中间输出写入发布包。

```bash
VEGA20_PACKED_IQ=OFF bash tools/build.sh src ref
for b in ref build; do bash tools/build-expert-check.sh src "$b" || exit 1; done
python3 -B tools/compare-experts.py ref build /path/to/native_experts.txt /path/to/first-shard.gguf 0 1
```

### Q3_K_M 双卡对照

见 [Q3_K_M 的 256K 参数快照](profiles/q3_k_m-256k.json)。这是已准备好自定义模型后供人工对照的非敏感字段，不是安装描述，也不包含权重、路径和密钥。`UD-Q4_K_XL` 只是该本地包在 Strata 里的布局模板；实际量化须从分片、专家索引和张量类型确认。不要直接加载同名 Q4 模型，也不要覆盖其他预设。补丁仅用于单目标 gfx906：Q5_0 在 640 列时每个 Wave64 分为四组，同一行的浮点乘加先后顺序与此处实测的 HIP Release 对照构建一致。更换工具链后应重新验证精度。

两次构建保持 IQ 路径一致，只改变 K 解码开关。真实权重测试比较 24,576 个专家的 FP32 输出（宽度 1、4），并检查非有限值、保护行和输出总长度。合成计时使用相同随机种子，默认 32 组，`--mixed` 每 token 选择 10 个专家（4 个共享，6 个独立）。合成时间只代表专家算子，不是服务吞吐。

```bash
set -euo pipefail
VEGA20_PACKED_IQ=ON VEGA20_PACKED_K=OFF bash tools/build.sh src k-ref
VEGA20_PACKED_IQ=ON VEGA20_PACKED_K=ON  bash tools/build.sh src k-opt
# Linux x86-64，使用构建引擎的 GCC，直接链接本次构建的量化库。
# 主机需支持 AVX2 + FMA + F16C。逐位对照包含 -128 激活的 49,152 行输入。
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc/engine/include -Isrc/engine/src/quant \
    tools/check-q3-host.cpp k-opt/libstrata_quant.a -o k-opt/check-q3-host
k-opt/check-q3-host
for b in k-ref k-opt; do
  bash tools/build-expert-check.sh src "$b"
  bash tools/build-expert-check.sh src "$b" --bench-packed-k
done
python3 -B tools/compare-experts.py --packed-k k-ref k-opt /path/to/native_experts.txt /path/to/first-shard.gguf 0 1
for b in k-ref k-opt; do
  HIP_VISIBLE_DEVICES=0 "$b/bench-packed-k" --mixed | sha256sum &
  left=$!
  HIP_VISIBLE_DEVICES=1 "$b/bench-packed-k" --mixed | sha256sum
  wait "$left"
done
```

### Q3_K / Q5_0 主机专家分组（可选）

补丁 20 只针对 Linux x86-64 的 gfx906 构建。沿用上面的 `k-opt`，选择 Strata 自带的 CPU 量化库。**运行时默认关闭**，只有给候选引擎进程设置 `STRATA_VEGA20_EXPERT_BATCH=1` 才选用新路径。此选项不改权重、提示、采样或 GPU 分工。无需改启动预设。

CPU 专家缓存未命中路径使用 AVX2、FMA、F16C。仅在 2560 × 640 的普通专家上共享 2–4 个 token 的 Q3_K 解包；Q5_0 对 1–4 个 token 复用每个行块内的激活缩放系数。Q5_1 的 down、特殊旋转/缩放格式、其他尺寸或不支持的指令集继续原路径。按单 token 的浮点顺序计算。

```bash
# 指向同版 Terminal 的 tools 目录（含 gguf_reader.py），不要填密钥。
export PYTHONPATH=/path/to/strata/terminal/tools
bash tools/verify-expert-batch.sh src k-opt /path/to/model/*-of-00003.gguf --pool
```

仅从本机 GGUF 每层读取一个专家，使用固定种子构造激活。样本是私有权重，不可发布；脚本退出时清理临时目录。省略 `--pool` 只测单线程，附加该选项使用 16 个工作线程加主线程，三组模拟路由另行对比抽样输出。日志中的 `POOL` 依次为组号、64 轮的中位数和 P95（纳秒），不是服务端 tok/s。实机发布还须按下文运行整模对照。

脚本先用 `check-packed-blocks.cpp` 按位标量解包，独立核对主机 AVX2 的 Q3_K、Q5_0、Q5_1 单块点积。稀疏激活保留实际块的缩放和偏置；稠密激活只在内存副本上统一缩放和偏置，令整数和可由 FP32 精确表示。两种都要求数值完全相等。之后再用未改动的样本比较分组开关两种输出。单块检查不代替跨块累加、整模或原题验收。

### 双窗口缓存工作线程与独立 CPU 诊断

补丁 21 只在 Linux gfx906 HIP 的双窗口解码、首卡起草的 MTP 路径上允许复用工作线程。只有给目标引擎进程传入 `STRATA_VEGA20_ADAPT_WORKER=1` 才启用。每个请求至多一个在途缓存更新任务；原有事件、槽位发布、错误处理和退出等待仍由引擎控制。不打开 `--adapt-async`，不自动写回缓存或改预设。下面只检查线程调度和回放逻辑。

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror -Ioverlay/engine/include \
    tools/check-adapt-worker.cpp -o check-worker
timeout 25 ./check-worker
python3 -B tools/test-placement.py
```

独立对照使用 **llama.cpp b13664** 的 CPU 版，动态库和头文件必须同一标签。以下为 Bash 示例，路径均为本机可信文件的绝对路径。`$PY` 为对应 Terminal 的 Python，`$TERM_ROOT` 为该 Terminal 目录，`$GGUF` 为 Q3_K_M 第一片，`$TPL` 为已部署模板，`$CORPUS` 为同提交完整上游源码的 `tools/bench/profile_corpus.json`，`$PROFILE` 为只读输入 `expert-profile.bin`。输入校验固定到本次验证的脚本、模板和语料，不是通用 GGUF 导入器。只用 CPU 动态库，不要在推理进程旁同时加载整模。

```bash
umask 077
repo=$PWD
scratch=$(mktemp -d)
# 指定匹配的 LLAMA_SRC 和 LLAMA_LIB，后者含 CPU 后端和共享库
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
    tools/reference-cpu.cpp -L"$LLAMA_LIB" -lllama -lggml -lggml-base -o "$scratch/reference"
"$PY" -B tools/prepare-replay.py "$TERM_ROOT" "$GGUF" "$TPL" "$CORPUS" "$scratch/inputs"
(
  set -e
  cd "$scratch/inputs"
  export LD_LIBRARY_PATH="$LLAMA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" OMP_NUM_THREADS=16
  ../reference "$GGUF" --check qa data{0..44}
  # 以下须确认整机内存充足、无其他推理进程，完成后恢复原服务。
  ../reference "$GGUF" --qa
  ../reference "$GGUF" --diagnose data{0,12,18,40,25,7,1,13,19,41,26,8}
)
"$PY" -B tools/placement.py "$PROFILE" "$scratch/inputs" --out "$scratch/candidate.bin"
```

`--check` 只读词表；`--qa` 上限 1024，`--diagnose` 上限 4096，仅供诊断。两者都不挂路由回调。只采集语料可用 `--collect` 加同样的 data 参数。只在独立的语料上下文捕获 32 次单 token 解码的 48 层 top-10 路由；预填充最后一层可能裁剪，不按整段读取。data 编号为语料索引，与考题无关。对照答案只看思考结束后的最终数字及是否自然停止。临时目录中的 token ID、路由和候选表均为私有诊断数据，复核后清理，不要分发。

`placement.py` 固定 23/25 层、4385/5074 个槽，按层互换，保留每层前半的常驻排名，每层最多换 8 对。只用训练组拟合，保留组只做验收。若任一窗口宽度在静态或模拟动态模式下单例或分卡汇总的未命中、主机任务数回退，或总命中率不升，则拒绝导出。成功也只新建离线文件，不能代替真实双卡 A/B。

### 复现 Q3_K_M 的热专家排序（不用再加载 CPU 整模）

`profiles/q3_k_m-23x25.ranks` 保存的是**排名位置**交换规则，每行一层、每层 8 对，以 0 为起点。它来自上面的非考题语料回放，不含模型权重、请求内容、输出 token、路由轨迹或原始 STRP 表。它只对本次验证的基础表有效。可在本机离线重建被测试的 384 对调整：

```bash
umask 077
scratch=$(mktemp -d)
# PROFILE 指向只读原表；输出文件必须不存在。
python3 -B tools/q3-cache-plan.py "$PROFILE" "$scratch/hot.bin"
```

脚本校验基础表哈希、正逆索引、每对交换是否在同一层、是否恰有一个原驻留位置、是否重复、结果表哈希和反向还原。错误时不生成表，不允许覆盖。基础 SHA-256 为 `8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf`，结果为 `b7a63a82f25d64b1d628d77385714ae48d3d4336e29c835debb0e3105ccf2bc4`。基础表哈希只确认表的版本，**不识别模型和设备**。

适用基线是同一 Q3_K_M、两张 16 GiB Radeon Pro VII、23/25 层，4385/5074 槽。不要替换 Terminal 的共享表。先在独占测试配置中把唯一的 `--expert-profile` 指向新文件。验证后将表放到单独的持久目录并只对这个 Q3_K_M 预设保留其绝对路径；不要让服务长期引用临时目录。改变分层或卡型必须重新验证实际槽数。执行脚本不会修改服务、预设或模型。

### 限制新起草链长度（引擎默认关闭，Q3_K_M 预设开启）

补丁 22 仅在 Linux gfx906 双卡、首卡起草、非按需延长模式下生效。设置 `STRATA_VEGA20_BOUND_FRESH=1` 启用。正式预设不保留时间线和调试开关。

重新起草时，设本次 MTP 窗口宽度为 W。当前窗口最多读取 W−1 个草稿，下一窗口最多读取 1 个衔接预测和 W−1 个草稿，合计不超过 2W−1。W=3 时只提交 5 步而非 7 步，保留原置信度判定、GPU 事件、逐行验证和回滚。只限制新起草链，不改已接纳窗口后的强制链、查表续写来源、串行和按需延长路径。**减少提交步数不代表等比例提速**。

运行 `build/hip_vega20_schedule` 核对窗口宽度 2–8、链上限 1–15 与所有提前结束位置。再按下文采集双卡整模记录。新开关启用时，`CF` 记录宽度与请求步数，随后须有同序号的新链启动事件 `CL`。对照 `fresh_launches`、`bounded_launches` 和 `bounded_outputs` 验证实际分支；旧引擎没有 `CF`，后两项记 0，不能据此认定旧引擎没起草。

### 双卡窗口重叠与回滚诊断

只在独占测试进程启用以下变量；不要写进日常预设。每组使用全新的私有目录，确认服务启动后无其他请求，连续跑两轮原生 High。每轮都含预热，不能把交互对话或功能测试夹进两轮中间。以下变量要传给**引擎进程**，不是事后在测速终端设置。

```bash
umask 077
trace_dir=$(mktemp -d)
export STRATA_PIPELINE_DEBUG=1 STRATA_PIPELINE_TRACE="$trace_dir/timeline"
# 先按文中的同一预设启动独占测试进程。确认无其他 STRATA_PIPELINE_* 调试选项。
# 在客户端各执行一次下列命令。速度门槛不通过时仍保留退出码和完整日志。
python3 -B tools/bench-serving.py high --timings --min-sample 60
python3 -B tools/bench-serving.py high --timings --min-sample 60
python3 -B tools/pipeline-report.py "$trace_dir/timeline" --high 2
python3 -B tools/test-pipeline-report.py
```

`--high 2` 校验前 14 条请求的预热和提示长度顺序，按用时加权，排除两次预热。省略该参数则分析文件中全部请求。该工具仅适用于有两个阶段、首卡在判定前完成在途验证的 gfx906 流水线。发现事件顺序错误、未完成窗口或非双阶段记录时拒绝统计。

- `first_pct / last_pct / both_pct / neither_pct`：首段、末段、两段同时、两段均无验证窗口在途的时间占比。区间从首个窗口提交到最后一次判定，按主机观测到的 L0/F0 与 L1/F1 计，不是 GPU 硬件忙碌率。
- `next_on_path / next_rolled_back`：下一窗口实际被接纳 / 回滚次数，不等同于草稿 token 接受数。回滚可能复用序号，按时间顺序配对。未启动的猜测不计入分母。
- `rejected_front_pct`：被回滚窗口占用首段的区间，相当一部分与末段重叠，**不是**取消它就能节省的时间。`rejected_tail_pct` 只计回滚窗口对应的末段完成到主机判定间隔。二者都不能直接换算成 tok/s。
- `accepted_overlap_pct / rejected_overlap_pct`：按接纳和回滚区分的首段与前一窗口末段在途交集。`rejected_overrun_pct` 只计回滚首段晚于末段完成的部分，不包括之后判定和恢复快照的时间。分母为全部有效请求的总跟踪时长。
- `low_*`：仅在已启动的 MTP 预测中按 CD 记录值小于 400/1000 分组，排除查表续写和未记录概率的情况。0.40 仅用于离线分析，不改变引擎门限。

### 新旧引擎交替测量

同一个自定义 Q3_K_M 模型、模板和 23/25 分层，按 A1、B1、A2、B2、A3、B3 顺序，每次完全退出前一个进程并独立加载下一个。每次先跑上面的两轮 High，保留预热；再做答题或视觉等测试。**不要并行启动引擎**。A 使用原表、原引擎；B 使用热表、复用线程和新起草链上限。此对照测的是整个组合，不能把差值归于某个开关。

离线分析要求每次启动独占目录，含 `engine.log`、`timeline`、两份测速输出 `high0.log`、`high1.log` 和对应的 `.gpu` 采样。每份 GPU 文件为六条 JSON 数组记录，每条含 `n`（解码区间采样数）、`both`（两卡均忙碌 ≥90% 的次数）和 `gpu`（按卡的 [忙碌率之和、显存忙碌率之和、占用字节之和]）。本次按约 50 ms 采样，以请求结束减解码时长估计解码区间，两端各排除 120 ms。仅对自己创建的独占测试日志执行，不要上传配置、日志或请求内容。

```bash
python3 -B tools/test-ab-report.py
python3 -B tools/ab-report.py A1 B1 A2 B2 A3 B3 > samples.csv
python3 -B tools/ab-report.py --summary A1 B1 A2 B2 A3 B3
```

工具核对提示长度、生成长度、解码时长和事件中的草稿数。MTP 接受率以总接纳、总提交分别减去查表续写计数后相除。命中率以总命中数除以总查询数。所有速度按总生成 token 除以总时长计算。`wait0_ms` 表示只有第 1 卡的验证窗口在途，`wait1_ms` 表示只有第 0 卡的验证窗口在途；与 `both_ms` 和 `neither_ms` 相加等于跟踪总时长。它们是主机观测到的验证阶段等待代理量，**不是 GPU 硬件空闲或纯 P2P 等待时间**，不应把它们全部视为可节省的时间。

`busy0/1`、`mem_busy0/1` 和 `vram0/1_gib` 分别为两张卡按有效采样数加权的 GPU 忙碌率、显存忙碌率和已用显存（GiB），`both90_pct` 是同时达到 90% GPU 忙碌率的样本比例。用 PCI 地址核实 DRM 顺序和 HIP 序号一致。显存忙碌率不是 HBM2 带宽利用率。

此前双组对照的 [72 条数值记录](docs/ab-q3-k-m.csv) 不含输入和回答。验证窗口数可按每行 `160 - mtp_ok - suffix_ok` 还原，分析时已逐条与末段启动次数比对。完整跑完但速度不足 60 的样本也要纳入分析，不能剔除或视为达标。测量脚本或验收脚本出现其他错误时不应发布。

### 新版三组交替与发布设置

[发布参数](profiles/q3_k_m-256k.json) 是给已准备好自定义模型包的参考值。这里 `model` 为基础布局，实际权重为 Q3_K_M 三分片，不能只选菜单中的 UD-Q4_K_XL。先按上文校验并生成专用表。下例假定模型、组件和访问控制已配好，`HOT` 是验证后保留的专用表绝对路径。先检查启动计划，不替换共享表。

```bash
test -f "$HOT" || exit 1
strata launch --plan --preset 'Q3_K_M 256K' \
  --set "expert-profile=$HOT" --set spec-min-p=0.70 \
  --set STRATA_VEGA20_BACK_FIRST=1 --set STRATA_VEGA20_BOUND_FRESH=1 \
  --set STRATA_VEGA20_ADAPT_WORKER=1
```

补丁 23 的末段优先只适用 Linux gfx906 两段 MTP、首卡起草、非延迟链、未打开异步适配及强制失配测试。使用上文同样的采集格式，按下列顺序分别独立加载。A 为原引擎与原表（0.90），B 为新版、专用表和三个开关（0.90），C 仅将 B 的门限改为 0.70。三组均为 3 行窗口。验证时以**进程实参**为准，不能只看预设。

```bash
python3 -B tools/test-dual-report.py
python3 -B tools/dual-report.py A1 B1 C1 A2 B2 C2 A3 B3 C3 > dual.csv
python3 -B tools/dual-report.py --summary A1 B1 C1 A2 B2 C2 A3 B3 C3
```

[108 条数值记录](docs/dual-q3-k-m.csv)。统计工具要求末段在下一次投机首段前发出，并逐条检查 `窗口数 + MTP 接纳 + 查表接纳 = 160`。`extra_proposals` 是中置信扩行决策，不是实际接纳数。`back_gap_ms` 从末段完成计到下一次末段启动，排除首尾；它和 `wait1_ms` 不能相加。

## 最高档复测

在已启用鉴权、GPU 视觉和 256K 上限的空闲服务上执行。密钥由终端交互输入或由 `STRATA_API_KEY` 环境变量传入，不写入命令行、源码或发布包。测量期间请暂停其他客户端，近期请求会显示在监控页。

```bash
MODEL=qwen3.8-flash-next-q3_k_m
# High 预热、6×160 吞吐、完整 20+12 答题。严格目标未达到会返回非零。
python3 -B tools/bench-serving.py release --expect-model qwen3.8-flash-next-q3_k_m --min-sample 60
# 鉴权、文字、代码、提取、两张 PNG 与长检索。近 256K 的输入需数分钟。
python3 -B tools/verify-serving.py --near-limit --timings --expect-model "$MODEL"
# 长输入后复测 High 吞吐，另用不带档位参数的请求核验服务默认值
python3 -B tools/bench-serving.py high --min-decode 60 --timings --expect-model "$MODEL"
python3 -B tools/bench-serving.py qa-default --expect-model "$MODEL"
```

同一份模型、同一套提示，分别在新旧引擎上运行至少两轮 `high --timings`，把成功的标准输出分别保存到不同日志。记录引擎二进制哈希、分层和草稿参数；门禁只核对日志里的模型 ID、上下文和长度，不能代替权重校验。固定输出长度下，逐题比较首 token、预填充、解码和整次请求的耗时中位数。第二条命令额外要求候选的**每次**解码都过线。图片或完整答题的输出长度不固定，须另外对比正确性与整次请求耗时。

```bash
python3 -B tools/compare-serving.py --before before1.log before2.log --after after1.log after2.log
python3 -B tools/compare-serving.py --before before1.log before2.log --after after1.log after2.log --min-sample 60
# 还原同机原 IQ3_S 发布记录；仍须在 before/after 两边使用同一份 Q3_K_M
python3 -B tools/compare-serving.py --before before1.log before2.log --after after1.log after2.log --iq3-reference --min-sample 60
```

`--iq3-reference` 不会把不同 GGUF 当作引擎 A/B。它另查 2026-12-21 的 12 个 High 样本：每条提示分别比较解码耗时中位数及最慢一次，汇总另需达到 63.18 解码、约 52.0 端到端 tok/s。历史日志精度为整毫秒。限同机、原六条提示、原顺序、同模板长度和 256K 上限。这个对照比较用户体验，输出内容不同，不能单独解释性能差异。通过计时也不能代替 `release`、`qa-default` 和视觉验收。

`release` 默认检查 IQ3_S；同一 Flash-Next 模板的其他量化用 `--expect-model` 指定实际服务 ID。先确认模型、图像支持、MTP、窗口和默认/显式 High 的计数。固定长度测速按 960 除以累计解码秒数计算，包含思考 token，不等于可见答案速度；端到端另含请求和读入时间。测速截到 160，不计作答对；完整答题每题预算 1024，最终整数必须严格一致且正常结束。`high` 只测速，`qa-high` 只测完整作答。`verify-serving.py` 同样用 High，`--long` 只跨 32K，不跑近上限测试。以上工具不自动修改设置。旧 `mixed`、`qa-low`、`qa-off` 等仅供复现历史数据。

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