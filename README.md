![Strata Wave64 · gfx906 原生 HIP 引擎，双卡通过 P2P 交接](docs/assets/wave64.svg)

<p align="center">
  <a href="BUILD.md"><strong>构建指南</strong></a> &nbsp;·&nbsp;
  <a href="profiles/iq3_s-256k.json">参数</a> &nbsp;·&nbsp;
  <a href="ENGINE.md">调度</a> &nbsp;·&nbsp;
  <a href="VALIDATION.md">实测</a> &nbsp;·&nbsp;
  <a href="https://github.com/3129025464/gfx906-rocm-hip">运行库 ↗</a>
</p>

**Strata Wave64** 让 AMD Vega 20（`gfx906`）在 Linux 上使用 `strata launch` 运行本地推理。两张卡按层分工，用 P2P 交接数据，主模型逐个验证 MTP 草稿。支持配套的 GPU 视觉组件。

Independent Linux HIP port for AMD Vega 20. Based on [Strata’s regular HIP backend](https://github.com/Niko1221/Strata/tree/eb6613fa60b2cf8ce565bd240950988ff67baf22), not an official Strata build.

## 📊 最高思考档实测

双 Radeon Pro VII（每卡 16 GiB）运行 **Qwen3.8-Flash-Next GSQ-RCO IQ3_S**。单请求、最高思考档，两轮短提示合计 **63.18 tok/s 解码**，计入输入处理和等待后约 **52.0 tok/s**。

<picture>
  <source media="(max-width: 620px)" srcset="docs/assets/high-compact.svg">
  <img src="docs/assets/high.svg" alt="High 四轮短提示对照：调整前、只改短文本阈值、发布配置和长输入后复测。发布首轮解码 64.425、端到端 52.87 tok/s，首个引擎 token 平均等待 566 ms。">
</picture>

**最明显的变化是等待时间。** 这组提示套用模板后有 71–84 个 token。把短文本阈值从 64 提到 128 后，首个引擎 token 的平均等待从 2,109 ms 降到 569 ms。再把草稿阈值调到 0.90，端到端速度达到 52.87 tok/s，较调整前提升约 53%。

- **测速**：每轮 6 条提示，每条生成 160 个 token，含思考过程。两轮共 12 条，8 条解码超过 60 tok/s；合计按总 token 数除以总耗时计算。最后一行是长输入后重跑短提示，**不是 256K 满上下文速度**。
- **完整答题**：另给每题 1,024 个 token。显式 High 和服务默认档各通过 **32/32**，均无截断。结果仅覆盖这组题。
- **长输入和视觉**：从 261,047 个输入 token 中找回中间编号，红、蓝两张 PNG 识别正确。[查看原始数值和限制](VALIDATION.md) · [复测命令](BUILD.md#最高档复测)

## 🚀 从哪里开始

**已安装匹配的本地组件和模型**：运行 `strata launch`，选择已有的 `IQ3_S 256K` 预设，网页思考档选「高」。此模板将 `reasoning_effort: high` 映射为 `xhigh`。组件自带 [HIP / ROCm 运行库](https://github.com/3129025464/gfx906-rocm-hip)，不需要再开 Docker。仓库里的 [JSON](profiles/iq3_s-256k.json) 分为预设和服务配置两部分，只作参数参考，不要整份覆盖现有配置。

**第一次从源码构建**：本仓库提供 17 份引擎补丁、4 份 Terminal 补丁、内核与验证工具，不含模型、驱动或预编译安装包。先准备 Linux x86-64、Python 3.12+、Git、CMake、Ninja、C++20 和支持 gfx906 的完整 HIP SDK。

```bash
git clone https://github.com/3129025464/gfx906-strata-wave64.git
cd gfx906-strata-wave64
python3 tools/prepare.py src
export ROCM_PATH=/opt/rocm   # 改为本机 SDK 路径
VEGA20_PACKED_IQ=ON bash tools/build.sh src build
```

这一步生成 `build/strata`，**不会自动安装 Terminal**。[无模型验卡](BUILD.md#从源码构建) · [应用 Terminal 补丁](BUILD.md#terminal-补丁) · [打包宿主机组件](BUILD.md#linux-宿主机组件与扩展验证)（需已有匹配的基础组件）

## 🔬 哪些计算适合 Wave64？

以 Q8 矩阵向量乘为例，**56 种形状中有 31 种在两张卡上都快了 5% 以上**。因此在 `STRATA_TSUM=1` 的精确模式下，引擎默认只对选中的形状启用专用内核，其余仍用通用 HIP。这里测的是单个算子，没有把 IQ3_S 模型重新量化成 Q8。

<picture>
  <source media="(max-width: 620px)" srcset="docs/assets/q8-compact.svg">
  <img src="docs/assets/q8.svg" alt="Q8 加速比热力图：横轴是输出列数 1 到 8，纵轴为 K 与行数。两卡中较低的加速比从 0.722 到 1.412。">
</picture>

横轴为输出列数。每格取两卡中较小的 `通用 HIP 耗时 ÷ Wave64 耗时`，小于 1 表示至少一张卡更慢。[112 条测量数据](vega20-q8.csv) · [实际调度表](overlay/engine/src/kernels/cuda/vega20_mmvq.hip) · [路由与采样微基准](benchmarks.csv)

## 🧭 按问题找源码

| 想确认什么 | 从这里看 |
| --- | --- |
| 两张卡为什么不同时满载？ | [按层切分与双窗口 MTP](patches/17-vega20-pipeline.patch) 允许相邻窗口重叠，不是张量并行。看日志里的 `entering two-window MTP decode`。 |
| P2P 真的在用吗？ | [双卡交接与日志](ENGINE.md#双卡交接与日志)：检查双向授权、`P2P VRAM` 和实际请求；`host fallback` 表示主机中转。 |
| 换模型要重编吗？ | [模型与量化边界](ENGINE.md#换模型与复用引擎)：受支持的结构和布局通常复用引擎。其他模型通过启动计划不代表已完成推理。 |
| 哪些算子使用了原生 64 路？ | [路由、Top-16 与贪心采样](overlay/engine/src/kernels/cuda/vega20_native.hip) · [Q8 MMVQ](overlay/engine/src/kernels/cuda/vega20_mmvq.hip) · [跨卡行复制](overlay/engine/src/kernels/cuda/vega20_taps.hip) · [对照测试](overlay/engine/tests/hip) |

[MIT 许可](LICENSE) · [第三方声明](NOTICE) · [图表生成脚本](tools/render-charts.py)（`python3 tools/render-charts.py --check`）
