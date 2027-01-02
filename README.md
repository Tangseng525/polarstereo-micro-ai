<div align="center">

![PolarStereo-Micro Banner](docs/assets/cover_banner.png)

# PolarStereo-Micro

**SGBM 双目立体匹配与最小 CNN 帧质量分类联合门控系统**

![Python](https://img.shields.io/badge/Python-3.12-0F2942?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/MinimalCNN-24%2C305_Params-6D28D9)
![SGBM](https://img.shields.io/badge/StereoSGBM-HH4_%2B_LRC-0D9488)
![CV](https://img.shields.io/badge/5--Fold_GroupCV_AUC-0.9754-10B981)
![Release](https://img.shields.io/badge/Release-v2.0.0_Win64-2563EB)

</div>

---

## 快速下载软件（Windows 免安装离线版）

无需配置 Python、PyTorch 或 CUDA，下载解压即可在 Windows 10/11 64 位电脑上离线运行 `MinimalQualityCNN`（Conv+BN 融合 NumPy 推理后端）与 `StereoSGBM` 联合质量门控：

- **一键直链下载**：[PolarStereo-Micro-v2.0.0-win64.zip](https://github.com/Tangseng525/polarstereo-micro-ai/releases/download/v2.0.0/PolarStereo-Micro-v2.0.0-win64.zip)（**119.64 MB**）
- **发布页地址**：[GitHub Releases · Latest (v2.0.0)](https://github.com/Tangseng525/polarstereo-micro-ai/releases/latest)
- **SHA-256 校验码**：`3e14901a358c885267e65f7326e9370f194b254cd315ee671c979cdd674471b8`

| 项 | 说明 |
|---|---|
| **运行环境** | Windows 10 / 11 (x64)，免安装、免联网、零 Python/PyTorch 依赖 |
| **内置模型** | `minimal_quality_cnn_weights.npz`（Conv+BN 融合 NumPy 权重）+ `StereoSGBM HH4/LRC` |
| **内置样例与图表** | Middlebury 独立测试场景（`Adirondack / Pipes / Recycle`）、3 组真实显微实拍预览图与全部 6 张科研图表 |
| **快速上手（3 步）** | 1. 点击直链下载 `.zip` 压缩包 → 2. 解压至普通目录 → 3. 双击 `PolarStereo-Micro\PolarStereo-Micro.exe` 启动 |

> 完整源码与复现命令请见下方 [目录结构与快速复现](#目录结构与快速复现)。

---

## 项目背景与简化架构

在生物微结构观测、微纳光栅检测与材料表面形貌测量中，液晶偏振光栅（LCPG）单光路 3D 显微系统利用单物镜与正交圆偏振分光，由单台相机分时交替拍摄左图（A 帧）与右图（B 帧），通过水平像素视差恢复相对三维形貌。

为形成职责解耦、可解释、便于复现的最小闭环方案，本项目仅保留两个核心模块，并通过三态联合质量门控串联：

1. **模块一 · 最小 CNN 帧质量分类（`MinimalQualityCNN`）**：将左右 RGB 图像缩放至 `128×128` 并沿通道维拼接为 6 通道输入，经 3 层 `Conv2d-BN-ReLU` + `AdaptiveAvgPool2d(1)` + `Dropout(0.2)` + `Linear(64,1)` 输出异常概率（共 **24,305 个参数**）。
2. **模块二 · SGBM 双目立体匹配（`StereoSGBM`）**：接收左右灰度图，按 `HH4` 默认配置（`blockSize=5, P1=200, P2=800, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2`）计算像素视差与有效掩膜，并支持可选左右一致性检查（LRC）与 `3×3` 中值滤波。
3. **三态联合质量门控**：
   - `cnn_probability > quality_threshold (0.50)` → **“CNN 判定为异常，建议重新采集”**（不输出深度）；
   - `sgbm_valid_ratio < min_valid_ratio (0.25)` → **“视差有效区域过少，结果不可信”**（不输出深度）；
   - 否则 → **“允许进行视差或深度分析”**（输出视差图、有效率与可选针孔近似深度）。

<p align="center">
  <img src="docs/assets/figures/fig01_pipeline_architecture.png" width="95%" alt="双模块串联架构与三态质量门控">
</p>

---

## 核心实验结果

### 1. 数据准备与 6 类人工合成退化

修正 Middlebury v3 官方 `.pfm` 头字段 `scale=-1/255` 的字节序解析问题（不用于缩放像素视差），将 15 个场景中的 3 对变体（`Motorcycle/E`、`Piano/L`、`Playtable/P`）归并为 **12 个独立物理场景族**，并由程序构造 **450 对合成质量标签**（270 正常 / 180 异常，覆盖欠曝、过曝、高斯模糊、图像错帧、曝光失衡与偏振串扰+混合退化）。

> **说明**：450 对标签属于程序生成的合成标签，仅用于验证对应人工扰动的识别能力；真实显微故障识别仍需实际采集与人工复核标注。

<p align="center">
  <img src="docs/assets/figures/fig02_data_and_degradations.png" width="94%" alt="12 场景族划分与 6 类合成退化样例">
</p>

### 2. SGBM 参数与后处理对比（Middlebury v3 `trainingQ` 15 场景）

| 配置 | 全 15 景 EPE (px) ↓ | 非遮挡 EPE (px) ↓ | Bad-3 (%) ↓ | 有效率 (%) ↑ | 耗时 (ms) ↓ | 独立 3 测 EPE (px) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `SGBM-HH4 (bs=5, 默认)` | `1.764` | `1.313` | `9.49%` | `75.3%` | `158.5` | `1.271` |
| `SGBM-HH4 (bs=7)` | `1.952` | `1.451` | `10.43%` | `75.9%` | `160.0` | `1.422` |
| `SGBM-Filtered (HH4+LRC+中值)` | **`1.348`** | **`1.023`** | **`7.03%`** | `63.5%` | `353.0` | **`0.995`** |

<p align="center">
  <img src="docs/assets/figures/fig03_sgbm_benchmark.png" width="94%" alt="SGBM 基准评测">
</p>

### 3. 最小 CNN 5 折分组交叉验证与消融（`StratifiedGroupKFold × 3 种子`）

| 方法 | 参数量 | ROC-AUC (均值±标准差) | PR-AUC | 准确率 | 异常召回率 | F1 |
|---|---:|---:|---:|---:|---:|---:|
| **`MinimalQualityCNN (6通道双目)`** | `24,305` | **`0.9754 ± 0.0067`** | **`0.9767`** | **`94.6%`** | **`92.0%`** | **`0.9316`** |
| `MinimalQualityCNN-LeftOnly (3通道单目)` | `23,873` | `0.8718 ± 0.0108` | `0.8789` | `78.9%` | `80.0%` | `0.7526` |
| `RuleBaseline (valid_ratio < 0.10)` | — | `0.6917` | `0.6300` | `60.4%` | `1.1%` | `0.0220` |

- 相比 3 通道单目消融，6 通道拼接在**图像错帧**（`73.3%` vs `20.0%`）与**曝光失衡**（`100.0%` vs `80.0%`）上优势显著；
- 经数学等价融合导出的 NumPy 权重（`minimal_quality_cnn_weights.npz`）与 PyTorch 原模型最大概率差仅 **`6.78e-08`**。

<p align="center">
  <img src="docs/assets/figures/fig04_cnn_evaluation.png" width="92%" alt="最小 CNN 5 折交叉验证结果">
</p>

### 4. 联合门控验证与真实显微实拍定性检查

- **独立测试集（`Adirondack / Pipes / Recycle`）**：正常帧放行 **`3/3`**，合成异常帧拦截 **`17/18`**（唯一漏检为 `Recycle` 模糊帧，`p = 0.4838 < 0.50`）。
- **真实显微实拍（无深度真值，仅作定性检查）**：从真实显微演示双视图中提取 3 组核心样品（经极线行对齐与正视差方向统一，未修改亮度/色彩/对比度）；第二道门控在可匹配重叠区 `x >= numDisparities` 统计有效率以消除左边界不可匹配死区偏差：
  - `aspergillus_p16`（透射曲霉菌丝）：`CNN = 0.3585`，重叠有效率 `92.2%`（全图 `80.1%`），平均视差 `27.7 px` → **合格放行**；
  - `paramecium_3d_p18`（透射草履虫 · 明场单细胞）：`CNN = 0.1982`，重叠有效率 `30.5%`（全图 `24.8%`），平均视差 `42.8 px` → **合格放行**；
  - `iron_pit_p17`（反射铁板凹坑 · 暗场）：重叠有效率 `94.9%`（全图 `79.5%`），但暗场亮度触发室内明场训练 CNN 域偏移告警（`CNN = 0.9695`）→ **CNN 拦截告警**。

<p align="center">
  <img src="docs/assets/figures/fig05_normal_vs_abnormal_gate.png" width="94%" alt="正常帧与异常帧视差对比及门控拦截">
</p>

<p align="center">
  <img src="docs/assets/figures/fig06_real_micro_demo.png" width="88%" alt="真实显微双视图定性检查">
</p>

### 5. 离线桌面端工作台（LCPG Optical Bench）

<p align="center">
  <img src="docs/assets/ui_real_micro_accepted.png" width="49%" alt="真实显微透射曲霉放行">
  <img src="docs/assets/ui_real_micro_alert.png" width="49%" alt="真实显微反射暗场告警">
</p>
<p align="center">
  <img src="docs/assets/ui_real_micro_3d.png" width="49%" alt="3D 相对形貌点云与剖面仪">
  <img src="docs/assets/ui_degradation_compare.png" width="49%" alt="异常退化对抗控制台">
</p>

---

## 目录结构与快速复现

```text
├── 02_代码/      # 双模块源码、模型权重（.pt/.npz）、JSON/CSV 指标、6 张图表、桌面端与单元测试
├── 03_报告/      # 14 页五章 LaTeX 源码与编译 PDF
├── 04_PPT/       # 20 页汇报 PPT（按评分标准 5 章节编排，CNN 先于 SGBM）与完整句式讲稿
├── 05_视频/      # 1080p 30fps（169.7 s）汇报视频与 SRT 字幕
├── 06_截图/      # 离线桌面端运行与异常拦截截图
└── docs/assets/  # README 封面横幅与 300 dpi 图表
```

```bash
git clone https://github.com/Tangseng525/polarstereo-micro-ai.git
cd polarstereo-micro-ai/02_代码
pip install -r requirements.txt

python src/stereo_matching_demo.py --benchmark
python src/minimal_quality_cnn.py --train
python src/joint_pipeline.py --eval
python src/make_figures.py
pytest tests -v
python src/desktop_app.py
```

---

## 项目分工

- **角色 A · 数据与 SGBM**：PFM 解析修正、12 场景族划分、6 类合成退化构造、SGBM 参数评测与 LRC 后处理。
- **角色 B · CNN 与门控**：`MinimalQualityCNN` 训练、5 折分组交叉验证、单目消融、阈值选择、三态门控与融合 NumPy 导出。
- **角色 C · 集成与交付**：离线桌面端、6 张图表、14 页 LaTeX 报告、12 页 PPT、汇报视频、打包与隐私审计。
