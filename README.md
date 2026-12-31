<div align="center">

![PolarStereo-Micro AI Banner](docs/assets/cover_banner.png)

# PolarStereo-Micro AI

**面向液晶偏振单光路 3D 显微系统的多任务立体感知、智能质检与 PRISM FROST 毛玻璃桌面工作台**

![Python](https://img.shields.io/badge/Python-3.12-0F2942?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-AMP_FP16-0D9488?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-opset_17-7C3AED)
![PyQt5](https://img.shields.io/badge/Desktop_UI-PRISM_FROST_PyQt5-F472B6)
![Zero Leakage](https://img.shields.io/badge/Eval-12%2F3_Family_Split-10B981)
![Anonymous](https://img.shields.io/badge/Repo-Anonymous_Public-334155)

</div>

---

## 核心亮点一览

| 维度 | 核心成果（全部源自真实运行日志） |
|---|---|
| **严格防泄漏评估** | 修复 Middlebury `.pfm` `scale=-1/255` 缩放陷阱；归并 3 对同场景变体，执行 **12 组开发集（10 训 + 2 验）/ 3 组独立场景测试集**零泄漏划分 |
| **实时高精度立体重建** | **`M4 PolarStereo-MicroNet`**（`0.776M` 参数）：独立测试集 **EPE `4.859 px`**、`nocc` **`4.269 px`**、**100% 稠密无空洞**、`384×512` 延迟仅 **`27.85 ms`（`35.9 pairs/s`）**，较传统 `SGBM-Default` 提速 **`5.6×`** |
| **8 模型智能质检门** | 在 `StereoQuality-Real`（225 对真实像素级图像、12 物理场景族）上 5 折 `StratifiedGroupKFold × 3 种子`：**最优 `LogisticRegression` ROC-AUC `0.9958`**（现行 `validRatio<10%` 规则仅 `0.5833`）；**7 类病因细粒度诊断 `94.2%`** |
| **真实显微根因发现** | 在旧版实拍羽毛图上零样本发现左右图平均绝对差仅 **`0.44`**（`dx=0 px`），核查确认旧采集配置 `control.enabled=false` 未向液晶驱动板下发 L/R 切换指令；质检门 **100% 拦截**全暗异常帧与未切换异常帧 |
| **工程与视觉闭环** | 原生离线 **PRISM FROST 毛玻璃 PyQt5 桌面工作台**（含 60 FPS 纯 NumPy 交互式 3D 点云与剖面仪、退化压力实验室）、ONNX 导出（`3.12 MB`，误差 `0.00002 px`）与兼容 `SingleCamPro/StereoMatcher.h` 的 C++ 桥接接口 |

---

## PRISM FROST 毛玻璃原生桌面工作台实景

<p align="center">
  <img src="docs/assets/ui_tab1_middlebury.png" width="49%" alt="Tab 1 独立测试集实时推理与 7 类诊断光谱">
  <img src="docs/assets/ui_tab2_3d_cloud.png" width="49%" alt="Tab 2 交互式 3D 点云与相对高度剖面仪">
</p>
<p align="center">
  <img src="docs/assets/ui_tab3_stress_lab.png" width="49%" alt="Tab 3 光学退化压力实验室">
  <img src="docs/assets/ui_dark_frame_alert.png" width="49%" alt="真实全暗异常帧自动拦截告警">
</p>
<p align="center">
  <img src="docs/assets/studio_3d_demo.gif" width="60%" alt="交互式 3D 相对高度点云旋转演示">
  <br><sub>纯 PyQt5 + NumPy 60 FPS 交互式 3D 相对高度点云（支持鼠标拖拽旋转、滚轮缩放与置信度阈值实时滤噪）</sub>
</p>

---

## 系统总体架构与数据审计

<p align="center">
  <img src="docs/assets/figures/fig01_system_architecture.png" width="96%" alt="系统总体架构图">
</p>

<p align="center">
  <img src="docs/assets/figures/fig02_data_split_audit.png" width="96%" alt="12/3 物理场景族零泄漏划分审计">
</p>

---

## E1–E6 完整定量实验汇总

### E1 · 独立测试集跨范式精度—速度帕累托对比（`Adirondack / Pipes / Recycle`）

| 模型 / 引擎 | 参数量 | EPE (all) | EPE (nocc) | Bad-3 | 覆盖率 | 延迟 (384×512) | 吞吐 (pairs/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| StereoBM | — | `1.892` | `1.265` | `8.09%` | `61.6%` | `13.16 ms` | `76.0` |
| StereoSGBM-Default | — | `1.519` | `0.960` | `7.54%` | `75.2%` | `155.51 ms` | `6.4` |
| StereoSGBM-Filtered | — | `0.994` | `0.714` | `5.02%` | `58.8%` | `79.64 ms` | `12.6` |
| M1 Corr3D-Stereo | 0.454M | `3.304` | `2.441` | `22.12%` | `100.0%` | `16.78 ms` | `59.6` |
| M2 Polar2D-UncNet | 1.039M | `4.418` | `3.746` | `33.81%` | `100.0%` | `22.44 ms` | `44.6` |
| M3 Polar2D-GRU | 1.130M | `4.343` | `3.755` | `32.39%` | `100.0%` | `33.64 ms` | `29.7` |
| **M4 PolarStereo-MicroNet** | 0.776M | `4.859` | `4.269` | `38.95%` | `100.0%` | `27.85 ms` | `35.9` |
| M4 ONNX (CPU) | 0.776M | `4.859` | `4.269` | `38.95%` | `100.0%` | `111.89 ms` | `8.9` |

<p align="center">
  <img src="docs/assets/figures/fig03_e1_pareto_frontier.png" width="94%" alt="E1 精度延迟帕累托前沿">
</p>

### E2 · 核心组件消融、ConvGRU 迭代收敛与不确定度校准

| 变体 | 参数量 | EPE (all) | EPE (nocc) | Bad-3 | AUSE (↓) |
|---|---:|---:|---:|---:|---:|
| M2-L1 (无不确定度头) | `1.038M` | `5.384` | `4.899` | `46.01%` | `0.3074` |
| M2-NoFocus (无聚焦支路) | `1.023M` | `4.052` | `3.333` | `28.61%` | `0.2330` |
| M2-Full (聚焦+异方差NLL) | `1.039M` | `4.418` | `3.746` | `33.81%` | `0.4089` |
| M3-GRU (4步循环细化) | `1.130M` | `4.343` | `3.755` | `32.39%` | `0.2198` |
| M4-NoKD (无教师蒸馏) | `0.776M` | `4.844` | `4.207` | `36.96%` | `0.7477` |
| M4-NoPhoto (无光度自监督) | `0.776M` | `4.466` | `3.852` | `35.60%` | `0.4728` |
| M4-Full (蒸馏+光度+2步GRU) | `0.776M` | `4.859` | `4.269` | `38.95%` | `0.5518` |

<p align="center">
  <img src="docs/assets/figures/fig04_e2_ablation_gru_ause.png" width="96%" alt="E2 消融与 ConvGRU/AUSE">
</p>

<p align="center">
  <img src="docs/assets/figures/fig05_e2_training_curves.png" width="90%" alt="M1-M4 训练与验证收敛曲线">
</p>

### E3 · 显微光学特有退化鲁棒性压力测试

<p align="center">
  <img src="docs/assets/figures/fig06_e3_optical_stress.png" width="92%" alt="E3 光学退化压力测试曲线">
</p>

### E4 · A/B 帧智能质检 8 模型 5 折分组 CV（`StereoQuality-Real`）

| 模型 | ROC-AUC (均值±标准差) | PR-AUC | Macro-F1 | Accuracy |
|---|---:|---:|---:|---:|
| LogisticRegression | `0.9958 ± 0.0000` | `0.9945` | `0.9722` | `97.3%` |
| RBF-SVM | `0.9910 ± 0.0004` | `0.9882` | `0.8747` | `87.6%` |
| MLPClassifier | `0.9905 ± 0.0017` | `0.9877` | `0.9274` | `92.9%` |
| HistGradientBoosting | `0.9856 ± 0.0000` | `0.9754` | `0.9495` | `95.1%` |
| RandomForest | `0.9682 ± 0.0022` | `0.9492` | `0.7954` | `79.6%` |
| IsolationForest | `0.9295 ± 0.0016` | `0.9261` | `0.7805` | `78.2%` |
| Quality-CNN | `0.8560 ± 0.0065` | `0.8468` | `0.7614` | `77.0%` |
| RuleBaseline | `0.5833 ± 0.0000` | `0.5000` | `0.5342` | `66.7%` |

<p align="center">
  <img src="docs/assets/figures/fig07_e4_quality_benchmark.png" width="92%" alt="E4 智能质检基准对比">
</p>

<p align="center">
  <img src="docs/assets/figures/fig08_e4_interpretability.png" width="96%" alt="E4 特征归因、t-SNE 与 Grad-CAM">
</p>

### E5 & E6 · 未见场景重建、泛化与真实 LCPG 显微迁移

### ETH3D Two-View 跨数据集零样本泛化（12 场景）

| 模型 | EPE (all) | Bad-3 |
|---|---:|---:|
| StereoSGBM-Default | `1.828 px` | `2.60%` |
| M3 Polar2D-GRU | `16.582 px` | `81.22%` |
| M4 PolarStereo-MicroNet | `11.363 px` | `75.85%` |

<p align="center">
  <img src="docs/assets/figures/fig09_e5_stratified_and_middlebury.png" width="94%" alt="E5 独立测试集对比与分层误差">
</p>

<p align="center">
  <img src="docs/assets/figures/fig10_e6_real_micro_transfer.png" width="94%" alt="E6 真实显微实拍迁移与吞吐压测">
</p>

> **诚实口径声明**：课题组实拍显微对暂无结构光/干涉仪真值，E6 仅汇报无监督自洽指标（光度重投影 SSIM、`LRC@1.5px`、低纹理背景方差）与质检拦截概率，不虚报绝对微米测量精度。

---

## 目录结构与快速复现

```text
├── 00_规划/      # v2.0 融合方案与深度技术设计文档
├── 01_资料/      # 评分标准对照表与开源文献索引
├── 02_代码/      # 全量源码、权重/ONNX、日志指标、cpp_bridge、pytest 测试与启动脚本
├── 03_报告/      # 五章 LaTeX 源码与编译输出 PDF
├── 04_PPT/       # 16 页 Porcelain Prism 光学杂志风汇报 PPT 与完整句式讲稿
├── 05_视频/      # 1080p 30fps ≤3 分钟汇报视频与字幕文件
├── 06_截图/      # 原生毛玻璃桌面端 6 张实机截图
└── docs/assets/  # README 封面横幅、GIF 与全部 300 dpi 图表
```

```bash
git clone https://github.com/Tangseng525/polarstereo-micro-ai.git
cd polarstereo-micro-ai/02_代码
pip install -r requirements.txt

# 1. 运行单元测试（含 PFM 防缩放、12/3 零泄漏、stride-4、ONNX 一致性与 UI 冒烟）
pytest tests -v

# 2. 一键启动 PRISM FROST 原生毛玻璃桌面工作台（无需浏览器）
python src/desktop_app.py
```

---

## 团队角色分工（匿名展示）

- **角色 A · 数据工程与智能质检组**：Middlebury/ETH3D 审计与 12/3 物理场景族零泄漏划分、传统 BM/SGBM 基线、`StereoQuality-Real` 8 模型对比与可解释性分析。
- **角色 B · 深度立体模型与评测组**：M1–M4 网络设计、`stride=4` 修正、4 步 ConvGRU、教师蒸馏与光度自监督、ONNX 导出及 E1–E6 全量评测图表。
- **角色 C · 桌面软件与交付整合组**：`PRISM FROST` 原生毛玻璃工作台、`SingleCamPro` C++ ONNX 桥接接口、LaTeX 五章报告、16 页 PPT 与 ≤3 分钟汇报视频。
