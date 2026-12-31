# -*- coding: utf-8 -*-
"""动态生成严格匿名的 GitHub 主页 README.md（纯技术/方法/原理向 + Windows 免安装快速下载版块）。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MET = ROOT / "02_代码" / "outputs" / "metrics"
REL_ZIP = ROOT / "02_代码" / "outputs" / "_build_release" / "PolarStereo-Micro-Studio-v1.0.0-win64.zip"
RELEASE_TAG = "v1.0.0"
REPO_SLUG = "Tangseng525/polarstereo-micro-ai"
DIRECT_DOWNLOAD_URL = (
    f"https://github.com/{REPO_SLUG}/releases/download/{RELEASE_TAG}/"
    "PolarStereo-Micro-Studio-v1.0.0-win64.zip"
)
RELEASES_LATEST_URL = f"https://github.com/{REPO_SLUG}/releases/latest"


def _zip_meta() -> tuple[str, str]:
    if not REL_ZIP.exists():
        return "待构建", "待计算"
    mb = REL_ZIP.stat().st_size / (1024 * 1024)
    h = hashlib.sha256()
    with REL_ZIP.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return f"{mb:.1f} MB", h.hexdigest()


def main() -> None:
    e1 = json.loads((MET / "e1_stereo_pareto.json").read_text(encoding="utf-8"))
    e2 = json.loads((MET / "e2_ablation_and_gru.json").read_text(encoding="utf-8"))
    e4 = json.loads((MET / "e4_quality_cv.json").read_text(encoding="utf-8"))
    e5 = json.loads((MET / "e5_generalization_stratified.json").read_text(encoding="utf-8"))

    t1 = {r["model"]: r for r in e1["table"]}
    sg = t1["StereoSGBM-Default"]
    m1 = t1["M1 Corr3D-Stereo"]
    m2 = t1["M2 Polar2D-UncNet"]
    m3 = t1["M3 Polar2D-GRU"]
    m4 = t1["M4 PolarStereo-MicroNet"]
    onnx_i = e1["onnx_export"]
    best_q = e4["summary_table"][0]
    rule_q = next(r for r in e4["summary_table"] if r["model"] == "RuleBaseline")
    mc = e4["multiclass_7way"]
    speedup = sg["latency_ms"] / max(m4["latency_ms"], 0.1)
    zip_size, zip_sha = _zip_meta()

    e1_md_rows = []
    for r in e1["table"]:
        pm = f"{r['params_m']:.3f}M" if r["params_m"] > 0 else "—"
        nm = f"**{r['model']}**" if r["model"] == "M4 PolarStereo-MicroNet" else r["model"]
        e1_md_rows.append(
            f"| {nm} | {pm} | `{r['epe_all']:.3f}` | `{r['epe_nocc']:.3f}` | `{r['bad3_all']:.2f}%` | `{r['coverage_pct']:.1f}%` | `{r['latency_ms']:.2f} ms` | `{r['fps_pairs']:.1f}` |"
        )

    e4_md_rows = []
    for r in e4["summary_table"]:
        e4_md_rows.append(
            f"| {r['model']} | `{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f}` | `{r['pr_auc_mean']:.4f}` | `{r['macro_f1_mean']:.4f}` | `{r['accuracy_mean']*100:.1f}%` |"
        )

    e2_md_rows = []
    for r in e2["ablation_table"]:
        e2_md_rows.append(
            f"| {r['variant']} | `{r['params_m']:.3f}M` | `{r['epe_all']:.3f}` | `{r['epe_nocc']:.3f}` | `{r['bad3_all']:.2f}%` | `{r['ause']:.4f}` |"
        )

    eth = e5["eth3d_zero_shot"]
    eth_note = ""
    if eth.get("available"):
        eth_lines = [f"| {r['model']} | `{r['epe_all']:.3f} px` | `{r['bad3_all']:.2f}%` |" for r in eth["table"]]
        eth_note = (
            f"\n### ETH3D Two-View 跨数据集零样本泛化（{eth['n_scenes']} 场景）\n\n"
            "| 模型 | EPE (all) | Bad-3 |\n|---|---:|---:|\n" + "\n".join(eth_lines) + "\n"
        )

    md = f"""<div align="center">

![PolarStereo-Micro AI Banner](docs/assets/cover_banner.png)

# PolarStereo-Micro AI

**面向液晶偏振单光路 3D 显微系统的多任务立体感知、智能质检与 ONNX/C++ 部署框架**

![Python](https://img.shields.io/badge/Python-3.12-0F2942?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-AMP_FP16-0D9488?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-opset_17-7C3AED)
![Throughput](https://img.shields.io/badge/M4_Throughput-{m4['fps_pairs']:.1f}_FPS-0284C7)
![Zero Leakage](https://img.shields.io/badge/Eval-12%2F3_Family_Split-10B981)
![Release](https://img.shields.io/badge/Release-{RELEASE_TAG}_Win64-2563EB)

</div>

---

## 快速下载软件（Windows 免安装离线版）

无需配置 Python、CUDA 或 PyTorch，直接下载解压即可在 Windows 10/11 64 位电脑上离线运行 `M4 ONNX` 立体视差推理与 8 模型智能质检门：

- **一键直链下载**：[PolarStereo-Micro-Studio-{RELEASE_TAG}-win64.zip]({DIRECT_DOWNLOAD_URL})（**{zip_size}**）
- **发布页地址**：[GitHub Releases · Latest ({RELEASE_TAG})]({RELEASES_LATEST_URL})
- **SHA-256 校验码**：`{zip_sha}`

| 项 | 说明 |
|---|---|
| **运行环境** | Windows 10 / 11 (x64)，免安装、免联网、零 Python 依赖 |
| **内置模型** | `polarstereo_micro.onnx`（`{onnx_i['onnx_size_mb']:.2f} MB`，opset 17）+ `quality_gate.joblib`（8 模型质检包）+ `BM/SGBM` 传统基线 |
| **内置样例与结果** | Middlebury 独立测试场景（`Adirondack / Pipes / Recycle`）、课题组实拍显微预览图与全部 E1–E6 评测图表 |
| **快速上手（3 步）** | 1. 点击上方直链下载 `.zip` 压缩包 → 2. 解压至不含特殊权限限制的目录 → 3. 双击 `PolarStereo-Micro-Studio.exe` 即可运行 |

> 完整训练脚本、权重与复现流程请见下方 [目录结构与快速复现](#目录结构与快速复现)。

---

## 项目背景：解决什么场景下的什么问题

**应用场景与成像方式**：在生物微结构观测、微纳光栅检测与材料表面形貌测量等场景中，普通二维显微镜无法获取深度信息，而逐层扫描式三维仪器难以兼顾实时动态观测。课题组研制的液晶偏振光栅（LCPG）单光路 3D 显微系统无需双物镜双相机：白光通过样品与单物镜后，LCPG 将正交圆偏振光衍射至 `+1/-1` 级形成双视角，经电控液晶开关交替拍出左图（A 帧）与右图（B 帧），通过两帧的水平像素位移（视差）恢复三维相对形貌。

**待解决的三个实际问题**：当采集速率由 `5 pairs/s` 提高至 `≥30 pairs/s` 时，（1）高速切换易产生暗帧、过曝、离焦、错帧和偏振串扰，而现有 `validRatio < 10%` 单阈值规则无法判断具体故障原因；（2）传统 `StereoSGBM` 在显微无纹理背景与离焦区空洞多、延迟约 `155 ms`，离线 `IGEV-Stereo` 仅约 `5 fps`，均难以实时运行；（3）浅景深离焦区易生假高度飞点，缺少逐像素可靠度估计。

**对应 AI 解决方法**：系统按“先质检诊断、再实时重建、同步估计置信度”的流程设计——用 **16 维物理特征 + 8 模型分类器**拦截异常并诊断 7 类故障；用 **聚焦梯度先验 + 2D 沙漏聚合 + ConvGRU + 教师蒸馏**训练轻量网络 `M4 PolarStereo-MicroNet` 实现 100% 稠密实时重建；用 **异方差 Laplace NLL** 输出像素级置信度滤除飞点，并通过 **ONNX / C++ 接口**对接上位机。

---

## 核心结果一览

| 维度 | 主要结果 |
|---|---|
| **分组评估协议** | 修正 Middlebury `.pfm` `scale=-1/255` 字节序解析；归并 3 对同场景变体，划分 **12 组开发集（10 训 + 2 验）与 3 组独立测试集** |
| **实时稠密立体重建** | **`M4 PolarStereo-MicroNet`**（`{m4['params_m']:.3f}M` 参数）：独立测试集 **EPE `{m4['epe_all']:.3f} px`**、`nocc` **`{m4['epe_nocc']:.3f} px`**、**100% 稠密输出**、`384×512` 延迟 **`{m4['latency_ms']:.2f} ms`（`{m4['fps_pairs']:.1f} pairs/s`）**，较 `SGBM-Default` 提速 **`{speedup:.1f}×`** |
| **8 模型帧质量检测** | 在 `StereoQuality-Real`（225 对样本、12 个物理场景族）上 5 折 `StratifiedGroupKFold × 3 种子`：**最优 `{best_q['model']}` ROC-AUC `{best_q['roc_auc_mean']:.4f}`**（单阈值 `validRatio<10%` 规则为 `{rule_q['roc_auc_mean']:.4f}`）；**7 类故障诊断准确率 `{mc['accuracy']*100:.1f}%`** |
| **实拍异常排查** | 旧版实拍羽毛图左右像素平均绝对差仅 **`0.44`**（`dx=0 px`），核查旧采集配置 `control.enabled=false` 未向液晶驱动板下发 L/R 切换指令；质检模型成功拦截全暗帧与未切换帧 |
| **跨平台部署** | ONNX opset-17 导出（`{onnx_i['onnx_size_mb']:.2f} MB`，最大绝对误差 `{onnx_i['max_abs_diff_disp']:.5f} px`）、兼容 `SingleCamPro/StereoMatcher.h` 的 C++ 桥接类（`OnnxStereoMatcher`）与免安装离线推理客户端 |

---

## 核心技术原理与方法设计

### 1. LCPG 单光路偏振分光成像机理与退化建模
液晶偏振光栅（LCPG）单光路 3D 显微系统利用单物镜与正交圆偏振衍射分光（+1/-1 级），经四分之一波片与快速液晶相位延迟器分时选通采集左/右视差图像对（PG1 周期 `72.6 μm` / `±0.84°`，PG2 周期 `56.9 μm` / `±1.07°`，前期样机 LCG `110 μm`，横向分辨率 `0.691–0.870 μm`）。针对高速分时采集引入的典型物理退化，系统建立了四维可控压测算子：
- **液晶偏振串扰**：$I'_L = (1-\\epsilon)I_L + \\epsilon I_R$，$I'_R = (1-\\epsilon)I_R + \\epsilon I_L$（模拟相位延迟不足导致的双像鬼影）；
- **浅景深离焦模糊**：各向同性高斯核（标准差 $\\sigma \\in [0, 6]$ px）退化；
- **温漂曝光失衡**：左右通道非对称增益（$1.0\\times$–$1.85\\times$）；
- **A/B 错帧失步**：极线垂直方向像素平移 $\\Delta y$ 与低纹理明场灰块遮挡。

### 2. 数据解析修正与场景族划分
- **`.pfm` 比例因子解析**：Middlebury 官方浮点视差头字段 `scale=-0.003922`（`-1/255`）仅指示小端字节序，存储值本身即为像素视差。错误乘以 $|scale|$ 会把 `9–67 px` 视差缩小至 `0.04–0.26 px`。本仓库 `io_utils.py` 直接读取原始浮点字节流，并以布尔掩码隔离 `inf / nan / ≤0` 无效值。
- **物理场景族归并**：将 Middlebury v3 15 组训练场景中的 3 对同场景变体（`Motorcycle/E`、`Piano/L`、`Playtable/P`）通过 `split_scenes_by_family` 归并为 **12 个独立物理场景族**：划分 **10 训 + 2 验（`Shelves, Teddy`）** 与 **3 组独立测试场景（`Adirondack, Pipes, Recycle`）**。

### 3. 四代立体匹配网络演进原理（`stride=4` 修正 + 聚焦先验 + 异方差不确定度）
统一在网络编码器与上采样头内强制断言 `feature_stride = 4`（修复参考代码 `stride=8` 误按 `4` 还原导致的尺度翻倍缺陷），配合边缘复制填充至 16 的倍数后精确裁剪回原生 `(H, W)`。四代模型递进如下：

| 模型 | 参数量 | 核心结构与关键原理 |
|---|---:|---|
| `M1 Corr3D-Stereo` | `{m1['params_m']:.3f}M` | 修正 `stride=4` 后的基础 3D 相关代价体 CNN + 3D 沙漏聚合 + Smooth L1 |
| `M2 Polar2D-UncNet` | `{m2['params_m']:.3f}M` | 以 LightStereo 风格 2D 沙漏替代高耗 3D 卷积；新增 **Sobel/Laplacian 聚焦梯度感知支路**与**异方差 Laplace NLL 不确定度头** |
| `M3 Polar2D-GRU` | `{m3['params_m']:.3f}M` | 引入局部 5 点相关采样与 **4 步 ConvGRU 循环细化**，迭代锐化遮挡边界与弱纹理一致性 |
| **`M4 PolarStereo-MicroNet`** | **`{m4['params_m']:.3f}M`** | 压缩通道的 2 步高速学生网，联合 **M3 教师高置信软标签蒸馏**与 **`0.85·DSSIM + 0.15·L1` 光度重投影自监督**，兼顾 100% 稠密输出与 `35.9 FPS` 实时吞吐 |

联合训练目标为：
$$
\\mathcal{{L}}_{{\\text{{total}}}} = \\sum_{{k=1}}^{{K}} \\gamma^{{K-k}}\\mathcal{{L}}_{{k}}(\\hat{{d}}_k, d) + \\lambda_{{\\text{{kd}}}}\\mathcal{{L}}_{{\\text{{KD}}}} + \\lambda_{{\\text{{photo}}}}\\mathcal{{L}}_{{\\text{{photo}}}} + \\lambda_{{\\text{{s}}}}\\mathcal{{L}}_{{\\text{{smooth}}}}
$$
其中异方差 Laplace NLL 在困难像素自动输出更大尺度 $\\hat{{b}}_i$，抑制离焦与弱纹理区梯度拉偏主干，并通过 $c(x,y)=\\exp(-\\alpha\\hat{{b}}(x,y))$ 生成像素级置信度掩码用于滤除三维点云飞点；教师蒸馏权重按 $w_i=\\exp(-0.35\\hat{{b}}_i^T)$ 自适应加权。

### 4. 16 维物理特征 + 8 模型智能质检门与可解释归因
- 构建基于真实像素底图的 **`StereoQuality-Real`** 基准（225 对样本、12 个物理场景族），涵盖正常帧（含合法微扰）及 6 类物理退化异常（暗帧/欠曝、过曝饱和、严重离焦、A/B 错帧、偏振串扰、曝光失衡）。
- 实时提取 16 维统计与几何特征（亮度/标准差/左右亮度比、Laplacian/Tenengrad 清晰度、对比度、死黑/过曝占比、ORB 匹配与内点率、极线 $Y$ 残差、SGBM 有效率、视差均值/标准差、快速 LRC 通过率），并与端到端双视图 `Quality-CNN` 统一按 `family_id` 执行 5 折 `StratifiedGroupKFold × 3 种子` 对比。
- 通过 **Top-10 置换特征重要性、PCA/t-SNE 嵌入聚类与 `Quality-CNN` Grad-CAM 热图** 验证物理判别依据；所有插补与标准化均严格封装于 `Pipeline` 内逐折拟合。

### 5. ONNX 跨平台导出与 `SingleCamPro` C++ 桥接接口
- 将 `M4 PolarStereo-MicroNet` 连同不确定度输出头导出为动态尺寸 `polarstereo_micro.onnx`（opset 17，`{onnx_i['onnx_size_mb']:.2f} MB`），数值校验最大视差误差仅 `{onnx_i['max_abs_diff_disp']:.5f} px`。
- 在 `02_代码/cpp_bridge/` 中提供与课题组上位机 `SingleCamPro/StereoMatcher.h` 严格签名兼容的 `OnnxStereoMatcher` 类：支持 `configure(const DepthConfig&)` 与零侵入替换 `compute(left, right, depthColor, disp, validRatio)`，并扩展 `computeWithConfidence(...)` 输出像素级置信度图与 `QualityAlertCode` 异常告警码（待实验室 Qt/Pylon 环境编译联调）。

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
{chr(10).join(e1_md_rows)}

<p align="center">
  <img src="docs/assets/figures/fig03_e1_pareto_frontier.png" width="94%" alt="E1 精度延迟帕累托前沿">
</p>

### E2 · 核心组件消融、ConvGRU 迭代收敛与不确定度校准

| 变体 | 参数量 | EPE (all) | EPE (nocc) | Bad-3 | AUSE (↓) |
|---|---:|---:|---:|---:|---:|
{chr(10).join(e2_md_rows)}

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
{chr(10).join(e4_md_rows)}

<p align="center">
  <img src="docs/assets/figures/fig07_e4_quality_benchmark.png" width="92%" alt="E4 智能质检基准对比">
</p>

<p align="center">
  <img src="docs/assets/figures/fig08_e4_interpretability.png" width="96%" alt="E4 特征归因、t-SNE 与 Grad-CAM">
</p>

### E5 & E6 · 未见场景重建、泛化与真实 LCPG 显微迁移
{eth_note}
<p align="center">
  <img src="docs/assets/figures/fig09_e5_stratified_and_middlebury.png" width="94%" alt="E5 独立测试集对比与分层误差">
</p>

<p align="center">
  <img src="docs/assets/figures/fig10_e6_real_micro_transfer.png" width="94%" alt="E6 真实显微实拍迁移与吞吐压测">
</p>

> **说明**：课题组实拍显微对暂无结构光/干涉仪真值，E6 汇报无监督自洽指标（光度重投影 SSIM、`LRC@1.5px`、低纹理背景方差）与异常帧检测概率。

---

## 目录结构与快速复现

```text
├── 00_规划/      # 技术方案设计与调研文档
├── 01_资料/      # 评分标准对照表与开源文献索引
├── 02_代码/      # 全量源码、权重/ONNX、日志指标、cpp_bridge、pytest 测试与启动脚本
├── 03_报告/      # 五章 LaTeX 源码与编译输出 PDF
├── 04_PPT/       # 16 页技术与方法汇报 PPT 与完整句式讲稿
├── 05_视频/      # 1080p 30fps ≤3 分钟汇报视频与字幕文件
└── docs/assets/  # README 封面横幅与全部 300 dpi 科研图表
```

```bash
git clone https://github.com/{REPO_SLUG}.git
cd polarstereo-micro-ai/02_代码
pip install -r requirements.txt

# 1. 运行单元测试（含 PFM 防缩放、12/3 零泄漏、stride-4、ONNX 一致性与客户端冒烟）
pytest tests -v

# 2. 从源码启动离线桌面推理客户端
python src/desktop_app.py
```

---

## 项目分工

- **角色 A · 数据与质检组**：场景族划分、传统 BM/SGBM 基线、`StereoQuality-Real` 8 模型对比与特征归因。
- **角色 B · 立体模型与评测组**：M1–M4 网络设计、4 步 ConvGRU、教师蒸馏、ONNX 导出及 E1–E6 评测实验。
- **角色 C · 部署与报告整合组**：`SingleCamPro` C++ 桥接接口、Windows 离线推理客户端、LaTeX 报告、PPT 与汇报视频。
"""
    (ROOT / "README.md").write_text(md, encoding="utf-8")
    print(f"[README 完成] 根目录 README.md 已动态生成（包体积={zip_size}, SHA256={zip_sha[:12]}...）")


if __name__ == "__main__":
    main()
