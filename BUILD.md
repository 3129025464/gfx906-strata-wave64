# 构建与验收 · Strata Wave64

[返回首页](README.md) · [内核与调度](ENGINE.md) · [实测记录](VALIDATION.md) · [双卡参数](profiles/iq3_s-256k.json)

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

[prepare.py](tools/prepare.py) 校验上游 tar.gz 的 SHA-256 `f24f603368fe218bbf78b1c5e893aa6900817e2e1006e5b5e39c106878941c0e`，应用十七份引擎补丁，再复制 `overlay`。归档变化时会拒绝继续。`CONFIG_ONLY=1` 可只生成构建图。设备库或工具路径布局不同可分别设置 `HIP_DEVICE_LIB_PATH`、`LLVM_BIN`、`LIBOMP_PATH`。

`build.sh` 在完成链接后运行 `tools/check-binary.py`，检查 `build/strata` 中的 gfx906 设备代码，而非只看 CMake 开关。工具链须支持 `llvm-objdump --offloading` 提取 HIP 镜像、`llvm-readobj --notes` 和 `llvm-objcopy`。检查结果写入 `build/wave64-proof.txt`。`verify.sh` 在指定物理卡上依次跑自检、新内核对照、路由和指令测试；会清理子进程中的设备可见性过滤变量，请仅在有权使用这些卡的机器上运行。

## Terminal 补丁

`tools/prepare.py` 只还原引擎和必要的构建文件。这里另需一份**完整、干净**的 [Strata 上游源码](https://github.com/Niko1221/Strata/tree/eb6613fa60b2cf8ce565bd240950988ff67baf22)，不要指向刚生成的 `src/`、已打过补丁的目录或正在运行的安装目录。

在本仓库根目录执行。把 `upstream` 改为完整源码根目录，使用已安装上游 Terminal 依赖（包括 `textual`）的 Python。如果某步失败，先检查差异；不要在应用了一部分补丁的副本上从头重跑。

```bash
(
  set -eu
  upstream=/path/to/clean/Strata
  for patch in base-fixes launch-status 10-model-switch 11-vega20-mtp-reset; do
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

单独检查真实原始权重（可选，空闲时独占两张卡；不需要启动服务器）。只支持 Flash-Next 的 48 × 512、2560 × 640、v3 原生索引、全部专家位于同一 GGUF 分片的布局。指向可信且匹配的索引和分片；代码不自动搜索模型、下载或修改文件。各卡顺序运行 OFF 与 ON；每次只通过管道读取结果，不把权重或中间输出写入发布包。

```bash
VEGA20_PACKED_IQ=OFF bash tools/build.sh src ref
for b in ref build; do bash tools/build-expert-check.sh src "$b" || exit 1; done
python3 -B tools/compare-experts.py ref build /path/to/native_experts.txt /path/to/first-shard.gguf 0 1
```

## 最高档复测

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
