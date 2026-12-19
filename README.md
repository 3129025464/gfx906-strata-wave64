# Strata · gfx906 Native Wave64 Release R2

A Linux HIP port of the regular Strata engine for AMD Vega 20. Native 64-lane kernels handle routing, DFlash2 Top-16 and greedy sampling. This is an independent patch set, **not an upstream-supported Strata release**.

面向 Radeon Pro VII（`gfx906`）的 Linux x86-64 推理引擎。以 [Niko1221/Strata 的固定提交](https://github.com/Niko1221/Strata/tree/eb6613fa60b2cf8ce565bd240950988ff67baf22) 为底座，使用普通 HIP 后端，`flash_next`、Release、`-O3 -DNDEBUG`。不是把其他架构的 code object 改名，不需要设置 `HSA_OVERRIDE_GFX_VERSION`，也不启用上游社区 `STRATA_HIP_GFX906` 分支。

**范围**：Wave64 指以下新内核。其他算子仍可在物理 Wave64 上按 32 路逻辑分组运行，尤其是未改写的 IQ 和 MMVQ 路径。这里不包含 AMD 驱动、全套 ROCm 源码、模型、桌面端、私有部署脚本和 Docker 镜像。实测结果和限制见 [VALIDATION.md](VALIDATION.md)。

## 双卡实测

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
git clone https://github.com/3129025464/gfx906-strata-wave64.git
cd gfx906-strata-wave64
# src 必须是尚不存在的目录。
python3 tools/prepare.py src
# 也可离线使用指定归档，代替上一条命令：
# python3 tools/prepare.py src /path/to/upstream.tgz
export ROCM_PATH=/opt/rocm  # 按实际 SDK 修改
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
JOBS=8 bash tools/build.sh src build
./build/strata --version
bash tools/verify.sh build 0  # 不需要模型。双卡改为 bash tools/verify.sh build 0 1
```

验收时先看 `strata-device` 是否报告 `gfx906` 和 `wave64`，再看每张卡的 `WAVE64_RESULT` 是否为 `comparisons=75 failures=0`，最后确认脚本退出码为 0。推理参数可通过 `./build/strata --help` 查看。

`prepare.py` 校验上游 tar.gz 的 SHA-256 `f24f603368fe218bbf78b1c5e893aa6900817e2e1006e5b5e39c106878941c0e`，应用四份补丁，再复制 `overlay`。归档变化时会拒绝继续。`CONFIG_ONLY=1` 可只生成构建图。设备库或工具路径布局不同可分别设置 `HIP_DEVICE_LIB_PATH`、`LLVM_BIN`、`LIBOMP_PATH`。

`build.sh` 在完成链接后运行 `tools/check-binary.py`，检查 `build/strata` 中的 gfx906 设备代码，而非只看 CMake 开关。工具链须支持 `llvm-objdump --offloading` 提取 HIP 镜像、`llvm-readobj --notes` 和 `llvm-objcopy`。检查结果写入 `build/wave64-proof.txt`。`verify.sh` 在指定物理卡上依次跑自检、新内核对照、路由和指令测试；会清理子进程中的设备可见性过滤变量，请仅在有权使用这些卡的机器上运行。

## 可选 Docker 部署

`Dockerfile` 只负责打包引擎。`RUNTIME` 必须是**自己准备的本地运行时镜像**，默认名称不是公共仓库下载地址。镜像需提供相同 ABI 的 HIP/ROCr、数学库、gfx906 设备包及其依赖，并让动态加载器找到这些库和 `/opt/gfx906/lib`。先用 `docker image inspect` 确认存在。不要把整个源码或模型目录作为 Docker 构建上下文。

```bash
base=gfx906/rocm-hip:10.2.0-hip7.17-release
docker image inspect "$base" >/dev/null || exit 1
bash tools/stage.sh build context
docker build --network=none --pull=false --build-arg RUNTIME="$base" -t local/strata:gfx906-r2 context
# 用本机实际的 render 节点；这里示例只暴露一张卡。
node=/dev/dri/renderD128
docker run --rm --pull=never --network=none --device=/dev/kfd --device="$node" \
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g "$node")" \
  --entrypoint /opt/gfx906/bin/strata-device local/strata:gfx906-r2 --selftest
```

## 运行时选择

在启动新进程、捕获计算图之前设置。默认启用符合条件的路径。Docker 里需要用 `-e` 显式传入环境变量。

- `STRATA_VEGA20_TRACE=1`：每个入口首次选择时打印一次日志，不是每次执行的计数器。
- `STRATA_VEGA20_W64=0`：保留相同二进制，关闭全部新增选择内核，用原 HIP 路径作对照。
- `STRATA_W64_ROUTER=0`、`STRATA_W64_DF2=0`、`STRATA_W64_GREEDY=0`：分别关闭路由、草稿 Top-16、贪心路径。

## 许可

本仓库的适配代码按 MIT 发布，保留 [Strata 许可](LICENSE) 和 [ggml 归属说明](NOTICE)。上游项目及第三方组件的原始声明仍适用。模型、SDK、驱动和其他运行时依赖由使用者另行取得。
