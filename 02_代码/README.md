# PolarStereo-Micro AI 核心代码与复现指南

## 目录结构

```text
02_代码/
├── src/
│   ├── io_utils.py              # PFM 无损解码（修复 scale=-1/255 陷阱）、12/3 物理场景族零泄漏划分
│   ├── sgbm_baseline.py         # StereoBM / StereoSGBM-Default / StereoSGBM-Filtered 基线
│   ├── frame_quality.py         # StereoQuality-Real 225 对构建、16 维特征、8 模型质检 + Grad-CAM + PCA/t-SNE
│   ├── stereo_models.py         # M1 Corr3D / M2 Polar2D-UncNet / M3 Polar2D-GRU / M4 PolarStereo-MicroNet
│   ├── train_stereo.py          # AMP FP16 训练、随机 Patch 光学增强、教师蒸馏、光度 SSIM 自监督
│   ├── eval_suite.py            # E1–E6 全量评测、ONNX opset-17 导出与数值/吞吐验证
│   ├── make_figures.py          # 10 张 300 dpi 杂志级科研图表动态生成
│   ├── studio_theme.py          # PRISM FROST 光学毛玻璃 UI 组件库与纯 NumPy 60 FPS 3D 点云视窗
│   ├── desktop_app.py           # 原生 PyQt5 桌面工作台（4 大交互页）
│   ├── capture_ui_shots.py      # 实机 UI 截图与 3D 旋转 GIF 自动采集
│   ├── report_template.tex      # 五章 LaTeX 学术报告模板
│   ├── build_report_latex.py    # 动态填数并双遍 xelatex 编译 PDF
│   ├── make_ppt_assets.py       # Porcelain Prism 6 套艺术背景与 README 横幅
│   ├── build_ppt.py             # 16 页高品位汇报 PPT 动态生成
│   ├── build_video.py           # 1080p 30fps ≤3 分钟汇报视频合成（edge-tts + 硬字幕）
│   └── audit_and_package.py     # 隐私安全阻断扫描与提交四件套打包
├── cpp_bridge/                  # 兼容 SingleCamPro/StereoMatcher.h 签名的 C++ ONNX 桥接接口
├── data/sample_preview/         # 轻量化示例实拍显微预览图（612×512）
├── outputs/                     # 模型权重/ONNX、真实 JSON/CSV 指标、训练日志与 10 张图表
├── tests/                       # pytest 自动化单元测试
├── requirements.txt
└── 启动工作台.bat                # Windows 一键启动原生桌面端
```

## 快速复现命令

```bash
# 1. 安装依赖（推荐 D 盘独立环境）
pip install -r requirements.txt

# 2. 传统基线（需提前放置 Middlebury v3 MiddEval3 至 data/middlebury_v3/）
python src/sgbm_baseline.py --root data/middlebury_v3/MiddEval3 --subset trainingQ --split test --save-depth

# 3. 智能质检 8 模型 5 折分组交叉验证（含 demo CSV 兼容入口）
python src/frame_quality.py --rebuild
python src/frame_quality.py --make-demo

# 4. 四代深度视差网络训练（RTX 5070 AMP FP16）
python src/train_stereo.py --model m1_corr3d --epochs 50 --seed 42
python src/train_stereo.py --model m2_unc2d --epochs 50 --seed 42
python src/train_stereo.py --model m3_gru --epochs 60 --seed 42
python src/train_stereo.py --model m4_micro --epochs 60 --teacher outputs/models/m3_gru_s42.pt --seed 42

# 5. 全量 E1–E6 评测、ONNX 导出与图表渲染
python src/eval_suite.py
python src/make_figures.py

# 6. 单元测试与原生毛玻璃桌面工作台
pytest tests -v
python src/desktop_app.py
```

## 随机种子与复现说明

- 主对比实验固定随机种子 `42`，稳定性与交叉验证复跑种子 `42 / 2025 / 2026`。
- 公开基准数据集请自 [Middlebury Stereo](https://vision.middlebury.edu/stereo/data/) 与 [ETH3D](https://www.eth3d.net/datasets) 官方入口下载并置于 `data/`。
