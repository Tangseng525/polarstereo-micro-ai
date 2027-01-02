# PolarStereo-Micro 核心代码与复现指南

精简双模块方案：**最小 CNN 帧质量分类（`MinimalQualityCNN`） + SGBM 双目立体匹配 + 三态联合质量门控**。

## 目录结构

```text
02_代码/
├── src/
│   ├── io_utils.py              # PFM 无损解码（修复 scale=-1/255）、12 物理场景族零泄漏划分、评估与可视化
│   ├── stereo_matching_demo.py  # SGBM HH4 默认配置、可选 LRC+3×3 中值滤波、针孔深度换算与 15 景评测
│   ├── minimal_quality_cnn.py   # MinimalQualityCNN（24,305 参数）、5 折分组 CV、融合 NumPy 权重导出
│   ├── joint_pipeline.py        # 三态联合质量门控管道串联与端到端评估
│   ├── make_figures.py          # 动态生成 6 张 300 dpi 科研图表并同步至 docs/assets/figures/
│   ├── studio_theme.py          # 离线桌面端界面组件
│   ├── desktop_app.py           # 3 页离线桌面端（支持免 PyTorch 融合 NumPy 后端）
│   ├── capture_ui_shots.py      # 自动采集桌面端运行与告警截图
│   ├── report_template.tex      # 五章精简 LaTeX 学术报告模板
│   ├── build_report_latex.py    # 动态填数并双遍 xelatex 编译 PDF
│   ├── make_ppt_assets.py       # 汇报背景与 README 封面横幅生成
│   ├── build_ppt.py             # 12 页精简技术汇报 PPT 动态生成
│   ├── build_video.py           # 1080p 30fps ≤3 分钟汇报视频合成（edge-tts + 硬字幕）
│   └── audit_and_package.py     # 代码 zip 打包与全仓库隐私零泄露阻断扫描
├── data/
│   ├── sample_preview/real_micro/          # 内置轻量化实拍显微样例（612×512）
│   └── middlebury_v3/MiddEval3/trainingQ/  # 需自行放置公开数据集（im0.png, im1.png, disp0GT.pfm, mask0nocc.png, calib.txt）
├── outputs/
│   ├── logs/experiment_run_log.json        # 复现环境、随机种子、指标汇总与单测日志
│   ├── metrics/                            # SGBM、CNN、联合门控 JSON/CSV 指标
│   ├── models/                             # .pt 训练权重与 .npz Conv+BN 融合 NumPy 权重
│   └── figures/                            # 6 张 300 dpi 科研图表
├── tests/                                  # pytest 自动化单元测试（6 项）
├── requirements.txt
└── 启动工作台.bat                # Windows 一键启动离线桌面端
```

## 快速复现命令

```bash
# 1. 安装依赖（推荐 D 盘独立环境）
pip install -r requirements.txt

# 2. 模块一：SGBM 基准评测（15 景 Middlebury v3）与单对推理
python src/stereo_matching_demo.py --benchmark
python src/stereo_matching_demo.py --left im0.png --right im1.png --calib calib.txt --lrc

# 3. 模块二：MinimalQualityCNN 5 折分组 CV 训练与融合 NumPy 导出
python src/minimal_quality_cnn.py --train
python src/minimal_quality_cnn.py --left im0.png --right im1.png

# 4. 联合质量门控端到端评估与图表生成
python src/joint_pipeline.py --eval
python src/make_figures.py

# 5. 单元测试与离线桌面端
pytest tests -v
python src/desktop_app.py
```

## 说明

- 主实验固定随机种子 `42`，交叉验证复跑种子 `42 / 2025 / 2026`。
- 公开数据集 Middlebury v3 请从官方站点 [Middlebury Stereo](https://vision.middlebury.edu/stereo/data/) 下载并放置于 `data/middlebury_v3/`。
