![Strata Wave64 · AMD gfx906 原生 HIP 与双卡推理](docs/assets/wave64.svg)

<p align="center">
  <a href="BUILD.md"><strong>构建指南</strong></a> &nbsp;·&nbsp;
  <a href="profiles/q3_k_m-256k.json">参数</a> &nbsp;·&nbsp;
  <a href="ENGINE.md">调度</a> &nbsp;·&nbsp;
  <a href="VALIDATION.md">实测</a> &nbsp;·&nbsp;
  <a href="https://github.com/3129025464/gfx906-rocm-hip">运行库 ↗</a>
</p>

**Strata Wave64** 让 AMD Vega 20（`gfx906`）在 Linux 上使用 `strata launch` 运行本地推理。两张卡按层分工，用 P2P 交接数据；末卡优先调度主模型验证，并使用经过 A/B 的 MTP 草稿预算。支持 GPU 视觉。

Independent Linux HIP port for AMD Vega 20. Based on [Strata’s regular HIP backend](https://github.com/Niko1221/Strata/tree/eb6613fa60b2cf8ce565bd240950988ff67baf22), not an official Strata build.

## 📊 Qwen3.8-Flash-Next Q3_K_M · High 三轮实测

同一组三分片权重、同一模板和 256K 配置。双 Radeon Pro VII（每卡 16 GiB）按 A/B/C 独立加载旧版与新版引擎，各做三轮交替测试；每次 6 条 High 提示、每条恰好 160 token。

<picture>
  <source media="(max-width: 620px)" srcset="docs/assets/dual-compact.svg">
  <img src="docs/assets/dual.svg" alt="Q3_K_M High 三组实测：旧版 A、末卡优先 B、再加草稿预算 C，按总耗时加权显示解码和端到端速度。">
</picture>

- **A 原引擎**：57.781 decode / 47.411 端到端 tok/s。
- **B 末卡优先 + 热专家表 + MTP 工作线程 + 有界起草链**：59.079 / 48.273 tok/s。
- **C 在 B 上将 MTP 置信门限设为 0.70**：59.564 / 48.554 tok/s。比 A 快 **3.09% / 2.41%**；36 组配对中 27 组解码更快。完整数据见[实测记录](VALIDATION.md)。
- **诚实的速度边界**：只有 15/36 条 C 样本超过 60 tok/s，最低 52.12。**这不是稳定 60，也没有达到 70–80 tok/s。**
- **答题与长上下文**：六次固定原题均 19/20（第 18 题仍错），迁移题均 12/12，无截断；未发现新增错题。261,047-token 检索、红蓝图片通过。没有修改模型、模板、题目或判分。

## 🚀 从哪里开始

**已配置好的主机**：运行 `strata launch` 并选择 `Q3_K_M 256K`，网页思考档为「高」（模板映射到 `xhigh`）。组件带 HIP/ROCm 运行库，无需 Docker。参数 JSON 只是参考，不要整份覆盖含访问凭据的私有配置。

**源码构建**：提供 23 份引擎补丁、5 份 Terminal 补丁、内核与验证工具，不含模型、驱动或预编译安装包。需要 Linux x86-64 及支持 gfx906 的完整 HIP SDK。

```bash
git clone https://github.com/3129025464/gfx906-strata-wave64.git
cd gfx906-strata-wave64
python3 tools/prepare.py src
export ROCM_PATH=/opt/rocm   # 改为本机 SDK 路径
VEGA20_PACKED_IQ=ON VEGA20_PACKED_K=ON bash tools/build.sh src build
```

这一步生成 `build/strata`，**不会自动安装 Terminal**。[无模型验卡](BUILD.md#从源码构建) · [应用 Terminal 补丁](BUILD.md#terminal-补丁) · [打包宿主机组件](BUILD.md#linux-宿主机组件与扩展验证)（需已有匹配的基础组件）

## 🔬 哪些计算适合 Wave64？

以 Q8 矩阵向量乘为例，**56 种形状中有 31 种在两张卡上都快了 5% 以上**。因此在 `STRATA_TSUM=1` 的精确模式下，引擎默认只对选中的形状启用专用内核，其余仍用通用 HIP。这里测的是单个算子，不代表整模 Q3_K_M 的端到端速度。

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
