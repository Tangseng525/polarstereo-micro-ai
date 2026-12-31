# -*- coding: utf-8 -*-
"""统一杂志级科研图表生成器（300 dpi，零文字重叠，全动态读取真实 JSON/CSV）。

配色系统（PRISM OPTICS）：
- 深海普鲁士蓝 #0F2942（主结构 / 标题）
- 光学青       #0D9488（M4 PolarStereo-MicroNet / 正向主推）
- 偏振紫       #7C3AED（M3 Polar2D-GRU）
- 蔚蓝         #2563EB（M2 Polar2D-UncNet）
- 折射琥珀     #D97706（M1 Corr3D / 警告阈）
- 珊瑚玫瑰     #E11D48（异常 / SGBM 退化红线）
- 石墨灰       #64748B（传统基线 / 辅助参考）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from io_utils import colorize_disparity, imread_unicode, parse_calibration, read_disparity_gt

# 全局美观样式
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#F8FAFC"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.85
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["grid.linewidth"] = 0.7
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

C_NAVY = "#0F2942"
C_TEAL = "#0D9488"
C_VIOLET = "#7C3AED"
C_BLUE = "#2563EB"
C_AMBER = "#D97706"
C_ROSE = "#E11D48"
C_SLATE = "#64748B"
C_LIGHT_BG = "#F1F5F9"
C_EMERALD = "#10B981"


def _save(fig: plt.Figure, out_dir: Path, doc_dir: Path, filename: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / filename, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(doc_dir / filename, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"  [图] 已生成 {filename}")


# ----------------------------------------------------------------------------- Fig 01: 系统架构图
def make_fig01_architecture(out_dir: Path, doc_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=220)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(7.0, 5.62, "PolarStereo-Micro AI 多任务立体感知与智能质检系统架构",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color=C_NAVY)
    ax.text(7.0, 5.26, "双分支物理先验编码 · 2D 通道增强代价体 · ConvGRU 循环细化 · 异方差不确定度 · 教师蒸馏与 ONNX 实时部署",
            ha="center", va="center", fontsize=9.2, color=C_SLATE)

    def box(x, y, w, h, title, sub, fc, ec, tc="#FFFFFF", sc="#E2E8F0", lw=1.4):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
                fontsize=9.3, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center",
                fontsize=7.3, color=sc, zorder=4)

    def arrow(x1, y1, x2, y2, color=C_NAVY, lw=1.5, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",
                                    color=color, lw=lw, linestyle=ls), zorder=2)

    # 输入
    box(0.25, 2.55, 1.55, 1.85, "双视图输入", "LCPG 分时 A/B 帧\nI_L, I_R (3×H×W)\n自动 Pad×16", "#EFF6FF", C_BLUE, C_NAVY, C_SLATE)

    # 下支路：模块1智能质检门
    box(2.35, 0.45, 2.65, 1.15, "模块 1：16 维物理/统计特征", "亮度/清晰度/ORB极线/SGBM/LRC", "#FFF7ED", C_AMBER, C_NAVY, C_SLATE)
    box(5.65, 0.45, 2.75, 1.15, "智能质检门 + 7 类故障诊断", "正常 / 暗帧 / 过曝 / 离焦 / 错帧\n偏振串扰 / 曝光失衡 (Quality-CNN)", "#FEF3C7", C_AMBER, C_NAVY, "#78350F")
    box(9.05, 0.45, 2.15, 1.15, "实时质检决策", "复核概率 p ∈ [0,1]\nGrad-CAM 可解释定位", "#ECFDF5", C_EMERALD, C_NAVY, "#065F46")
    arrow(1.02, 2.55, 2.35, 1.02, C_AMBER)
    arrow(5.00, 1.02, 5.65, 1.02, C_AMBER)
    arrow(8.40, 1.02, 9.05, 1.02, C_EMERALD)

    # 上主路：立体匹配网络
    box(2.35, 3.35, 2.15, 1.35, "共享多尺度编码器", "stride=4 严格断言\n输出 (48×H/4×W/4)", C_NAVY, C_NAVY)
    box(2.35, 1.90, 2.15, 1.10, "聚焦梯度感知支路", "Sobel + Laplacian 高频\n(16×H/4×W/4)", "#F3E8FF", C_VIOLET, C_NAVY, C_SLATE)
    box(5.05, 2.75, 2.10, 1.65, "2D 相关代价体\n+ 沙漏通道聚合", "D4 = 32 (max 128px)\nLightStereo 启发型\nSoft-Argmin 回归", "#E0F2FE", C_BLUE, C_NAVY, C_SLATE)
    box(7.70, 3.20, 2.10, 1.45, "ConvGRU 循环细化", "局部 5 点相关性查找\nM3: 4 步 / M4: 2 步\n指数衰减多步监督", C_VIOLET, C_VIOLET)
    box(7.70, 1.90, 2.10, 1.05, "异方差不确定度头", "Laplace NLL 损失\nb_hat → c = exp(-b)", "#FCE7F3", C_ROSE, C_NAVY, "#831843")
    box(10.35, 2.55, 1.85, 1.75, "聚焦引导边缘细化\n×4 精确还原", "亚像素视差 d_hat\n置信度掩码 c\n(全分辨率 H×W)", C_TEAL, C_TEAL)
    box(12.55, 2.05, 1.25, 2.75, "工程落地\n与桌面端", "ONNX\nRuntime\n\nPyQt5\n3D 点云\n\nC++ 桥接\n接口", "#0F2942", C_TEAL)

    arrow(1.80, 3.80, 2.35, 4.02, C_NAVY)
    arrow(1.80, 3.10, 2.35, 2.45, C_VIOLET)
    arrow(4.50, 4.02, 5.05, 3.72, C_NAVY)
    arrow(4.50, 2.45, 5.05, 3.20, C_VIOLET)
    arrow(7.15, 3.75, 7.70, 3.92, C_BLUE)
    arrow(7.15, 3.20, 7.70, 2.45, C_ROSE)
    arrow(9.80, 3.92, 10.35, 3.60, C_VIOLET)
    arrow(9.80, 2.45, 10.35, 3.10, C_ROSE)
    arrow(12.20, 3.42, 12.55, 3.42, C_TEAL, lw=2.0)
    arrow(11.20, 1.02, 12.55, 2.35, C_EMERALD, ls="--")

    # 底部虚线：教师蒸馏与自监督
    ax.text(9.10, 4.88, "离线教师 M3 → M4 置信度加权蒸馏 (L_KD) + 光度 SSIM 自监督 (L_photo) + 边缘平滑 (L_smooth)",
            ha="center", va="center", fontsize=8.0, color=C_TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=C_TEAL, lw=0.9))

    _save(fig, out_dir, doc_dir, "fig01_system_architecture.png")


# ----------------------------------------------------------------------------- Fig 02: 数据集划分与审计
def make_fig02_data_audit(metrics_dir: Path, out_dir: Path, doc_dir: Path) -> None:
    audit = json.loads((metrics_dir / "dataset_split_audit.json").read_text(encoding="utf-8"))
    q_df = pd.read_csv(metrics_dir / "quality_features.csv")
    scenes = audit["scenes_trainingQ"]

    fig = plt.figure(figsize=(13.5, 4.8), dpi=220)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.45, 1.0, 1.0], wspace=0.28)

    # 左：15 场景视差范围与 12/3 物理场景族划分
    ax1 = fig.add_subplot(gs[0])
    s_sorted = sorted(scenes, key=lambda x: ({"train": 0, "val": 1, "test": 2}[x["split"]], x["family_id"], x["scene_id"]))
    colors = {"train": C_BLUE, "val": C_AMBER, "test": C_TEAL}
    y_pos = np.arange(len(s_sorted))
    for i, s in enumerate(s_sorted):
        c = colors[s["split"]]
        ax1.plot([s["disp_min"], s["disp_max"]], [i, i], color=c, lw=3.0, solid_capstyle="round", alpha=0.85)
        ax1.scatter(s["disp_median"], i, color=c, s=36, edgecolor="#FFFFFF", linewidth=0.7, zorder=4)
        ax1.scatter(s["disp_p95"], i, color=c, s=22, marker="|", lw=2.0, zorder=4)
    ax1.axvline(128, color=C_ROSE, ls="--", lw=1.2, alpha=0.85)
    ax1.text(130.5, 13.0, "D_max\n128 px", color=C_ROSE, fontsize=7.5, fontweight="bold", va="center")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{s['scene_id']}" for s in s_sorted], fontsize=7.8)
    ax1.set_xlabel("视差真值范围 (px)  [圆点=中位数, 线=min~max]", fontsize=8.8, color=C_NAVY)
    ax1.set_title("(a) 12/3 物理场景族零泄漏划分与视差分布", fontsize=10.2, fontweight="bold", color=C_NAVY, pad=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.8)
    handles = [
        mpatches.Patch(color=C_BLUE, label="内层训练 (10 场景 / 7 族)"),
        mpatches.Patch(color=C_AMBER, label="内层验证 (2 场景 / 2 族)"),
        mpatches.Patch(color=C_TEAL, label="独立测试 (3 场景 / 3 族)"),
    ]
    ax1.legend(handles=handles, fontsize=7.2, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # 中：GT 有效像素率与非遮挡占比
    ax2 = fig.add_subplot(gs[1])
    x_idx = np.arange(len(s_sorted))
    gt_vals = [s["valid_gt_pct"] for s in s_sorted]
    nocc_vals = [s["nocc_pct"] for s in s_sorted]
    ax2.barh(x_idx - 0.18, gt_vals, height=0.35, color=C_NAVY, alpha=0.85, label="GT 有效区 (all)")
    ax2.barh(x_idx + 0.18, nocc_vals, height=0.35, color=C_TEAL, alpha=0.85, label="非遮挡区 (nocc)")
    ax2.set_yticks(x_idx)
    ax2.set_yticklabels([""] * len(s_sorted))
    ax2.set_xlim(55, 105)
    ax2.set_xlabel("像素占比 (%)", fontsize=8.8, color=C_NAVY)
    ax2.set_title("(b) 有效真值与非遮挡掩码比例", fontsize=10.2, fontweight="bold", color=C_NAVY, pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.8)
    ax2.legend(fontsize=7.6, loc="lower left", frameon=True, facecolor="#FFFFFF")

    # 右：StereoQuality-Real 7 类样本分布
    ax3 = fig.add_subplot(gs[2])
    cn_map = {
        "Normal": "正常可用",
        "Dark_Underexposed": "暗帧欠曝",
        "Overexposed": "过曝饱和",
        "Severe_Defocus": "严重离焦",
        "AB_Misaligned": "A/B 错帧",
        "Polar_Crosstalk": "偏振串扰",
        "Exposure_Imbalance": "曝光失衡",
    }
    vc = q_df["class_name"].value_counts()
    labels_c = [cn_map[k] for k in vc.index]
    vals_c = vc.values
    bar_cols = [C_TEAL if k == "Normal" else C_AMBER for k in vc.index]
    bars = ax3.barh(np.arange(len(labels_c)), vals_c, color=bar_cols, alpha=0.90, edgecolor="#FFFFFF", height=0.62)
    ax3.invert_yaxis()
    ax3.set_yticks(np.arange(len(labels_c)))
    ax3.set_yticklabels(labels_c, fontsize=8.5)
    for b, v in zip(bars, vals_c):
        ax3.text(v + 2.5, b.get_y() + b.get_height() / 2, f"{v} ({v/len(q_df)*100:.0f}%)",
                 va="center", fontsize=7.8, color=C_NAVY, fontweight="bold")
    ax3.set_xlim(0, max(vals_c) * 1.32)
    ax3.set_xlabel("图像对数量 (总计 225 对)", fontsize=8.8, color=C_NAVY)
    ax3.set_title("(c) StereoQuality-Real 类别分布", fontsize=10.2, fontweight="bold", color=C_NAVY, pad=8)
    ax3.grid(axis="x", linestyle=":", alpha=0.8)

    _save(fig, out_dir, doc_dir, "fig02_data_split_audit.png")


# ----------------------------------------------------------------------------- Fig 03: E1 帕累托前沿
def make_fig03_e1_pareto(metrics_dir: Path, out_dir: Path, doc_dir: Path) -> None:
    e1 = json.loads((metrics_dir / "e1_stereo_pareto.json").read_text(encoding="utf-8"))
    rows = e1["table"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # 左：精度–延迟帕累托散点图
    ax1.axvline(33.3, color=C_AMBER, ls="--", lw=1.4, zorder=1)
    ax1.text(35.0, ax1.get_ylim()[1] if ax1.get_ylim()[1] > 1 else 2.0, "30 pairs/s\n目标红线 (33.3 ms)",
             color=C_AMBER, fontsize=7.8, fontweight="bold", va="top")
    ax1.axvline(16.7, color=C_TEAL, ls=":", lw=1.4, zorder=1)
    ax1.text(17.5, 2.0, "60 pairs/s\n(16.7 ms)", color=C_TEAL, fontsize=7.5, fontweight="bold", va="top")

    fam_style = {
        "Traditional": (C_SLATE, "s", 110),
        "Deep Stereo": (C_VIOLET, "o", 150),
        "ONNX Runtime": (C_TEAL, "D", 140),
    }
    max_epe = max(r["epe_all"] for r in rows)
    ax1.set_ylim(0, max_epe * 1.32)
    ax1.set_xlim(0, max(r["latency_ms"] for r in rows) * 1.18)
    for txt in list(ax1.texts):
        txt.remove()
    ax1.text(35.0, max_epe * 1.27, "30 pairs/s\n(33.3 ms)", color=C_AMBER, fontsize=7.5, fontweight="bold", va="top")
    ax1.text(3.0, max_epe * 1.27, "60 pairs/s\n(16.7 ms)", color=C_TEAL, fontsize=7.3, fontweight="bold", va="top")

    ax1.axvspan(0, 33.3, color="#ECFDF5", alpha=0.45, zorder=0)

    offsets = {
        "StereoBM": (8, -18),
        "StereoSGBM-Default": (-82, 16),
        "StereoSGBM-Filtered": (-30, -28),
        "M1 Corr3D-Stereo": (18, -16),
        "M2 Polar2D-UncNet": (30, -40),
        "M3 Polar2D-GRU": (30, -6),
        "M4 PolarStereo-MicroNet": (30, 26),
    }
    for r in rows:
        fc, mk, sz = fam_style.get(r["family"], (C_BLUE, "o", 120))
        if "M4 PolarStereo" in r["model"]:
            fc, sz = C_TEAL, 200
        ax1.scatter(r["latency_ms"], r["epe_all"], c=fc, marker=mk, s=sz,
                    edgecolor="#FFFFFF", linewidth=1.2, zorder=5)
        ox, oy = offsets.get(r["model"], (10, 6))
        short_lbl = r["model"].replace("PolarStereo-MicroNet", "MicroNet").replace("StereoSGBM-", "SGBM-")
        if r["model"].startswith("M4 ONNX"):
            ox, oy = (-42, -32)
            short_lbl = "M4 ONNX (CPU)" if "CPU" in r["model"] else "M4 ONNX"
        ax1.annotate(
            f"{short_lbl}\n({r['epe_all']:.2f} px, {r['latency_ms']:.1f} ms)",
            (r["latency_ms"], r["epe_all"]),
            xytext=(ox, oy), textcoords="offset points",
            fontsize=7.1, fontweight="bold" if "M4" in r["model"] or "M3" in r["model"] else "normal",
            color=C_NAVY,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=0, shrinkB=4),
        )

    ax1.set_xlabel("单对推理延迟 (ms, 越低越快 · 显微典型分辨率 384×512)", fontsize=9.0, color=C_NAVY)
    ax1.set_ylabel("独立测试集 EPE (all, px, 越低越准)", fontsize=9.0, color=C_NAVY)
    ax1.set_title("(a) 跨范式精度–延迟帕累托前沿", fontsize=10.8, fontweight="bold", color=C_NAVY, pad=9)
    ax1.grid(True, linestyle=":", alpha=0.8)

    # 右：EPE(all) / EPE(nocc) / 覆盖率分组柱状对比
    disp_rows = [r for r in rows if not r["model"].startswith("M4 ONNX")]
    labels = [r["model"].replace("StereoSGBM-", "SGBM-").replace("PolarStereo-", "").replace("Polar2D-", "") for r in disp_rows]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, [r["epe_all"] for r in disp_rows], width=w, color=C_NAVY, alpha=0.90, label="EPE (all)")
    b2 = ax2.bar(x + w / 2, [r["epe_nocc"] for r in disp_rows], width=w, color=C_TEAL, alpha=0.90, label="EPE (nocc)")
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.2f}",
                 ha="center", fontsize=6.9, color=C_NAVY, fontweight="bold")
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.2f}",
                 ha="center", fontsize=6.9, color=C_TEAL, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=7.6)
    ax2.set_ylabel("平均端点误差 EPE (px)", fontsize=9.0, color=C_NAVY)
    ax2.set_title("(b) 独立测试集全区与非遮挡区误差对比", fontsize=10.8, fontweight="bold", color=C_NAVY, pad=9)
    ax2.set_ylim(0, max(r["epe_all"] for r in disp_rows) * 1.24)
    ax2.grid(axis="y", linestyle=":", alpha=0.8)
    ax2.legend(fontsize=8.2, loc="upper right", frameon=True, facecolor="#FFFFFF")

    _save(fig, out_dir, doc_dir, "fig03_e1_pareto_frontier.png")


# ----------------------------------------------------------------------------- Fig 04: E2 消融 + GRU + AUSE
def make_fig04_e2_ablation(metrics_dir: Path, out_dir: Path, doc_dir: Path) -> None:
    e2 = json.loads((metrics_dir / "e2_ablation_and_gru.json").read_text(encoding="utf-8"))
    ab = e2["ablation_table"]
    gru = e2["gru_iterations"]
    ause_map = e2["ause_curves_adirondack"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=220)

    # (a) 组件消融
    ax = axes[0]
    lbls = [r["variant"].split(" (")[0] for r in ab]
    vals = [r["epe_all"] for r in ab]
    cols = [C_TEAL if "Full" in r["variant"] else C_VIOLET if "M3" in r["variant"] else C_SLATE for r in ab]
    bars = ax.barh(np.arange(len(lbls)), vals, color=cols, alpha=0.90, height=0.62)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(lbls)))
    ax.set_yticklabels(lbls, fontsize=8.2)
    for b, v in zip(bars, vals):
        ax.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=7.6, color=C_NAVY, fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_xlabel("独立测试集 EPE (all, px)", fontsize=8.8, color=C_NAVY)
    ax.set_title("(a) 核心组件消融实验", fontsize=10.2, fontweight="bold", color=C_NAVY, pad=8)
    ax.grid(axis="x", linestyle=":", alpha=0.8)

    # (b) ConvGRU 1->4 步迭代收敛
    ax = axes[1]
    if gru:
        its = [g["iter"] for g in gru]
        epes = [g["mean_epe_all"] for g in gru]
        ax.plot(its, epes, marker="o", ms=8, lw=2.6, color=C_VIOLET, markerfacecolor="#FFFFFF", markeredgewidth=2.2)
        ax.fill_between(its, epes, min(epes) * 0.92, color=C_VIOLET, alpha=0.12)
        for xi, yi in zip(its, epes):
            ax.text(xi, yi + (max(epes) - min(epes)) * 0.08 + 0.005, f"{yi:.3f}", ha="center", fontsize=8.2, color=C_NAVY, fontweight="bold")
        ax.set_xticks(its)
        ax.set_xticklabels([f"Iter {k}" for k in its], fontsize=8.6)
        ax.set_ylim(min(epes) * 0.90, max(epes) * 1.12)
    ax.set_ylabel("平均端点误差 EPE (px)", fontsize=8.8, color=C_NAVY)
    ax.set_title("(b) ConvGRU 循环细化迭代收敛", fontsize=10.2, fontweight="bold", color=C_NAVY, pad=8)
    ax.grid(True, linestyle=":", alpha=0.8)

    # (c) AUSE 不确定度稀疏化曲线
    ax = axes[2]
    pal = [C_AMBER, C_BLUE, C_VIOLET, C_TEAL]
    for i, (m_lbl, curve) in enumerate(ause_map.items()):
        xs = [c["removed_frac"] * 100 for c in curve]
        ys = [c["est_norm_epe"] for c in curve]
        short = m_lbl.split(" ")[0] + " " + m_lbl.split(" ")[1].replace("PolarStereo-", "").replace("Polar2D-", "")
        ax.plot(xs, ys, lw=2.0, color=pal[i % len(pal)], label=short)
        if i == len(ause_map) - 1:
            ax.plot(xs, [c["oracle_norm_epe"] for c in curve], lw=1.6, ls="--", color=C_NAVY, label="Oracle 上界")
    ax.set_xlabel("按不确定度剔除像素比例 (%)", fontsize=8.8, color=C_NAVY)
    ax.set_ylabel("归一化 EPE (相对未剔除)", fontsize=8.8, color=C_NAVY)
    ax.set_title("(c) 置信度稀疏化误差曲线 (AUSE)", fontsize=10.2, fontweight="bold", color=C_NAVY, pad=8)
    ax.legend(fontsize=7.3, frameon=True, facecolor="#FFFFFF")
    ax.grid(True, linestyle=":", alpha=0.8)

    plt.tight_layout()
    _save(fig, out_dir, doc_dir, "fig04_e2_ablation_gru_ause.png")


# ----------------------------------------------------------------------------- Fig 05: 训练学习曲线
def make_fig05_training_curves(logs_dir: Path, out_dir: Path, doc_dir: Path) -> None:
    specs = [
        ("m1_corr3d_s42", "M1 Corr3D-Stereo", C_AMBER),
        ("m2_unc2d_s42", "M2 Polar2D-UncNet", C_BLUE),
        ("m3_gru_s42", "M3 Polar2D-GRU", C_VIOLET),
        ("m4_micro_s42", "M4 PolarStereo-MicroNet", C_TEAL),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.3), dpi=220)
    for tag, lbl, col in specs:
        lp = logs_dir / f"{tag}_log.json"
        if not lp.exists():
            continue
        hist = json.loads(lp.read_text(encoding="utf-8"))["history"]
        eps = [h["epoch"] for h in hist]
        loss = [h["train_loss"] for h in hist]
        vepe = [h["val_epe_all"] for h in hist]
        ax1.plot(eps, loss, lw=2.0, color=col, label=lbl)
        ax2.plot(eps, vepe, lw=2.0, color=col, label=lbl)

    ax1.set_xlabel("Epoch", fontsize=9.0, color=C_NAVY)
    ax1.set_ylabel("训练损失 (按各模型目标函数)", fontsize=9.0, color=C_NAVY)
    ax1.set_title("(a) 训练损失收敛过程", fontsize=10.5, fontweight="bold", color=C_NAVY, pad=8)
    ax1.grid(True, linestyle=":", alpha=0.8)
    ax1.legend(fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    ax2.set_xlabel("Epoch", fontsize=9.0, color=C_NAVY)
    ax2.set_ylabel("验证集整图 EPE (all, px)", fontsize=9.0, color=C_NAVY)
    ax2.set_title("(b) 内层验证集 (Shelves/Teddy) 收敛曲线", fontsize=10.5, fontweight="bold", color=C_NAVY, pad=8)
    ax2.set_ylim(0, min(6.0, ax2.get_ylim()[1]))
    ax2.grid(True, linestyle=":", alpha=0.8)
    ax2.legend(fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    plt.tight_layout()
    _save(fig, out_dir, doc_dir, "fig05_e2_training_curves.png")


# ----------------------------------------------------------------------------- Fig 06: E3 光学退化压力曲线
def make_fig06_optical_stress(metrics_dir: Path, out_dir: Path, doc_dir: Path) -> None:
    st = json.loads((metrics_dir / "e3_degradation_stress.json").read_text(encoding="utf-8"))
    panels = [
        ("crosstalk", "epsilon", "偏振串扰系数 ε", "(a) 液晶偏振串扰压力"),
        ("defocus", "sigma", "高斯离焦核 σ (px)", "(b) 浅景深离焦模糊压力"),
        ("exposure_ratio", "ratio", "右/左图曝光增益比", "(c) 左右温漂曝光失衡压力"),
        ("low_texture_patch", "area_ratio", "无纹理灰块面积占比", "(d) 均匀明场无纹理压力"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), dpi=220)
    for ax, (key, xk, xl, title) in zip(axes.flat, panels):
        rows = st[key]
        xs = [r[xk] for r in rows]
        ax.plot(xs, [r["SGBM-Default_epe"] for r in rows], marker="s", lw=2.2, color=C_ROSE, ls="--", label="SGBM-Default")
        if "M3_epe" in rows[0]:
            ax.plot(xs, [r["M3_epe"] for r in rows], marker="o", lw=2.3, color=C_VIOLET, label="M3 Polar2D-GRU")
        if "M4_epe" in rows[0]:
            ax.plot(xs, [r["M4_epe"] for r in rows], marker="^", lw=2.3, color=C_TEAL, label="M4 MicroNet")
        ax.set_xlabel(xl, fontsize=9.0, color=C_NAVY)
        ax.set_ylabel("独立测试集 EPE (px)", fontsize=9.0, color=C_NAVY)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=C_NAVY, pad=7)
        ax.grid(True, linestyle=":", alpha=0.8)
        ax.legend(fontsize=8.0, frameon=True, facecolor="#FFFFFF", loc="upper left")
    fig.suptitle("E3 显微光学特有退化鲁棒性压力测试（独立测试集）", fontsize=13.0, fontweight="bold", color=C_NAVY, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, out_dir, doc_dir, "fig06_e3_optical_stress.png")


# ----------------------------------------------------------------------------- Fig 07: E4 智能质检基准
def make_fig07_quality_benchmark(metrics_dir: Path, out_dir: Path, doc_dir: Path) -> None:
    e4 = json.loads((metrics_dir / "e4_quality_cv.json").read_text(encoding="utf-8"))
    tbl = pd.DataFrame(e4["summary_table"])
    cm = np.array(e4["binary_confusion_matrix"])
    roc_m = e4["roc_curves"]
    thr = e4["threshold_sweep"]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.0), dpi=220)

    # (a) 8 模型 ROC-AUC & Macro-F1
    ax = axes[0, 0]
    y_pos = np.arange(len(tbl))
    ax.barh(y_pos - 0.18, tbl["roc_auc_mean"], height=0.35, color=C_NAVY, alpha=0.9, label="ROC-AUC")
    ax.barh(y_pos + 0.18, tbl["macro_f1_mean"], height=0.35, color=C_TEAL, alpha=0.9, label="Macro-F1")
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tbl["model"], fontsize=8.3)
    for i, r in tbl.iterrows():
        ax.text(r["roc_auc_mean"] + 0.01, i - 0.18, f"{r['roc_auc_mean']:.3f}", va="center", fontsize=7.0, color=C_NAVY, fontweight="bold")
    ax.set_xlim(0.3, 1.13)
    ax.set_xlabel("5 折分组交叉验证得分（×3 种子均值）", fontsize=8.8, color=C_NAVY)
    ax.set_title("(a) 8 组质检模型综合性能对比", fontsize=10.4, fontweight="bold", color=C_NAVY, pad=8)
    ax.legend(fontsize=7.8, loc="lower right", frameon=True, facecolor="#FFFFFF")
    ax.grid(axis="x", linestyle=":", alpha=0.8)

    # (b) ROC 曲线
    ax = axes[0, 1]
    pal = [C_TEAL, C_VIOLET, C_BLUE, C_AMBER, C_EMERALD, C_NAVY, C_SLATE, C_ROSE]
    for i, m in enumerate(tbl["model"]):
        rc = roc_m[m]
        auc_v = float(tbl.loc[tbl["model"] == m, "roc_auc_mean"].iloc[0])
        ax.plot(rc["fpr"], rc["tpr"], lw=2.0 if i < 3 else 1.3, color=pal[i % len(pal)],
                ls="-" if i < 5 else "--", label=f"{m} ({auc_v:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="#94A3B8", lw=1.2)
    ax.set_xlabel("假阳性率 FPR", fontsize=8.8, color=C_NAVY)
    ax.set_ylabel("真阳性率 TPR", fontsize=8.8, color=C_NAVY)
    ax.set_title("(b) 二分类 ROC 曲线对比", fontsize=10.4, fontweight="bold", color=C_NAVY, pad=8)
    ax.legend(fontsize=7.1, loc="lower right", frameon=True, facecolor="#FFFFFF")
    ax.grid(True, linestyle=":", alpha=0.8)

    # (c) 混淆矩阵（最优表格质检门）
    ax = axes[1, 0]
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    lbls_cm = ["正常可用 (0)", "建议复核 (1)"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(lbls_cm, fontsize=9.0)
    ax.set_yticks([0, 1]); ax.set_yticklabels(lbls_cm, fontsize=9.0)
    ax.set_xlabel("模型预测", fontsize=9.0, color=C_NAVY)
    ax.set_ylabel("真实类别", fontsize=9.0, color=C_NAVY)
    tags = [["TN (正确放行)", "FP (误报复核)"], ["FN (危险漏判)", "TP (成功拦截)"]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            tc = "#FFFFFF" if val > cm.max() * 0.52 else C_NAVY
            ax.text(j, i, f"{val}\n{tags[i][j]}", ha="center", va="center", fontsize=10.0, fontweight="bold", color=tc)
    ax.set_title(f"(c) {e4['best_tabular_model']} 混淆矩阵 (n={e4['n_samples']})", fontsize=10.4, fontweight="bold", color=C_NAVY, pad=8)

    # (d) 阈值 vs 漏检率 / 人工复核工作量
    ax = axes[1, 1]
    ts = [t["threshold"] for t in thr]
    fnr = [t["miss_rate_fnr"] * 100 for t in thr]
    wk = [t["review_workload"] * 100 for t in thr]
    ax.plot(ts, fnr, marker="o", lw=2.3, color=C_ROSE, label="异常漏判率 FNR (%)")
    ax.plot(ts, wk, marker="s", lw=2.3, color=C_TEAL, label="人工复核工作量占比 (%)")
    ax.axvline(0.50, color=C_NAVY, ls="--", lw=1.2)
    ax.text(0.515, max(max(fnr), max(wk)) * 0.88, "默认阈值\n0.50", fontsize=7.6, color=C_NAVY, fontweight="bold", va="top")
    ax.set_xlabel("复核触发概率阈值", fontsize=8.8, color=C_NAVY)
    ax.set_ylabel("比例 (%)", fontsize=8.8, color=C_NAVY)
    ax.set_title("(d) 阈值—漏检率—复核工作量权衡", fontsize=10.4, fontweight="bold", color=C_NAVY, pad=8)
    ax.legend(fontsize=8.0, frameon=True, facecolor="#FFFFFF")
    ax.grid(True, linestyle=":", alpha=0.8)

    fig.suptitle("E4 A/B 帧智能质检 5 折物理场景族交叉验证（StereoQuality-Real）", fontsize=13.0, fontweight="bold", color=C_NAVY, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, out_dir, doc_dir, "fig07_e4_quality_benchmark.png")


# ----------------------------------------------------------------------------- Fig 08: 可解释性分析
def make_fig08_interpretability(metrics_dir: Path, out_dir: Path, doc_dir: Path) -> None:
    e4 = json.loads((metrics_dir / "e4_quality_cv.json").read_text(encoding="utf-8"))
    fi = e4["feature_importance"][:10]
    emb = e4["embeddings"]
    labels = np.array(emb["labels"])
    pca_xy = np.array(emb["pca"])
    tsne_xy = np.array(emb["tsne"])
    thumbs = np.load(metrics_dir / "quality_thumbs_6x128x160.npy")
    cams = e4.get("gradcam_samples", [])

    cn_names = ["正常", "暗帧", "过曝", "离焦", "错帧", "串扰", "失衡"]
    pal = [C_TEAL, "#1E293B", C_AMBER, C_VIOLET, C_ROSE, C_BLUE, "#EC4899"]

    fig = plt.figure(figsize=(14.0, 7.2), dpi=220)
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.15, 0.95], hspace=0.34, wspace=0.26)

    # Top-left: Permutation Importance Top-10
    ax = fig.add_subplot(gs[0, 0])
    f_lbls = [r["feature"] for r in fi]
    f_vals = [r["importance_mean"] for r in fi]
    bars = ax.barh(np.arange(len(f_lbls)), f_vals, color=C_TEAL, alpha=0.88, height=0.62)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(f_lbls)))
    ax.set_yticklabels(f_lbls, fontsize=8.0)
    ax.set_xlabel("ROC-AUC 置换重要性下降", fontsize=8.4, color=C_NAVY)
    ax.set_title("(a) Top-10 物理特征置换重要性", fontsize=10.0, fontweight="bold", color=C_NAVY, pad=7)
    ax.grid(axis="x", linestyle=":", alpha=0.8)

    # Top-mid: PCA
    ax = fig.add_subplot(gs[0, 1])
    for cid in range(7):
        m = labels == cid
        ax.scatter(pca_xy[m, 0], pca_xy[m, 1], s=26, color=pal[cid], alpha=0.82, label=cn_names[cid], edgecolor="#FFFFFF", lw=0.4)
    ax.set_xlabel("PC1", fontsize=8.5, color=C_NAVY)
    ax.set_ylabel("PC2", fontsize=8.5, color=C_NAVY)
    ax.set_title("(b) 16 维特征空间 PCA 投影", fontsize=10.0, fontweight="bold", color=C_NAVY, pad=7)
    ax.grid(True, linestyle=":", alpha=0.7)

    # Top-right: t-SNE
    ax = fig.add_subplot(gs[0, 2])
    for cid in range(7):
        m = labels == cid
        ax.scatter(tsne_xy[m, 0], tsne_xy[m, 1], s=26, color=pal[cid], alpha=0.82, label=cn_names[cid], edgecolor="#FFFFFF", lw=0.4)
    ax.set_xlabel("t-SNE 1", fontsize=8.5, color=C_NAVY)
    ax.set_ylabel("t-SNE 2", fontsize=8.5, color=C_NAVY)
    ax.set_title("(c) 16 维特征空间 t-SNE 聚类", fontsize=10.0, fontweight="bold", color=C_NAVY, pad=7)
    ax.legend(fontsize=7.3, ncol=2, loc="best", frameon=True, facecolor="#FFFFFF")
    ax.grid(True, linestyle=":", alpha=0.7)

    # Bottom row: 3 Grad-CAM heatmaps from Quality-CNN
    for k in range(3):
        ax = fig.add_subplot(gs[1, k])
        if k < len(cams):
            cm_meta = cams[k]
            gi = cm_meta["global_idx"]
            rgb = np.clip(thumbs[gi, :3].transpose(1, 2, 0), 0.0, 1.0)
            cam = np.load(metrics_dir / f"gradcam_sample_{k}.npy")
            heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            overlay = np.clip(0.55 * rgb + 0.45 * heat, 0.0, 1.0)
            ax.imshow(overlay)
            ax.set_title(f"(d{k+1}) Quality-CNN Grad-CAM：{cm_meta['class_name_cn']} (p={cm_meta['pred_prob']:.2f})",
                         fontsize=9.3, fontweight="bold", color=C_NAVY, pad=6)
        ax.axis("off")

    fig.suptitle("特征归因、降维聚类与端到端 Quality-CNN Grad-CAM 可解释性分析", fontsize=12.8, fontweight="bold", color=C_NAVY, y=0.99)
    _save(fig, out_dir, doc_dir, "fig08_e4_interpretability.png")


# ----------------------------------------------------------------------------- Fig 09: 独立测试集对比与分层误差
def make_fig09_middlebury_and_strat(mb_root: Path, preds_dir: Path, metrics_dir: Path, out_dir: Path, doc_dir: Path) -> None:
    e5 = json.loads((metrics_dir / "e5_generalization_stratified.json").read_text(encoding="utf-8"))
    strat = e5["stratified_test_q"]
    scenes = ["Adirondack", "Pipes", "Recycle"]

    fig = plt.figure(figsize=(14.2, 8.6), dpi=220)
    gs = gridspec.GridSpec(4, 5, height_ratios=[1, 1, 1, 1.05], hspace=0.22, wspace=0.06)
    col_titles = ["左图输入", "真值视差 (GT .pfm)", "SGBM-Default", "M3 Polar2D-GRU", "M4 MicroNet + 置信度"]

    for ri, sid in enumerate(scenes):
        sc_dir = mb_root / "trainingQ" / sid
        l_bgr = imread_unicode(sc_dir / "im0.png")
        calib = parse_calibration(sc_dir / "calib.txt")
        gt, gt_v = read_disparity_gt(sc_dir / "disp0GT.pfm", calib=calib)
        vmax = float(np.percentile(gt[gt_v], 99))
        vmin = float(np.percentile(gt[gt_v], 1))
        d_sgbm = np.load(preds_dir / f"{sid}_StereoSGBM-Default.npy")
        d_m3 = np.load(preds_dir / f"{sid}_m3_gru_disp.npy")
        d_m4 = np.load(preds_dir / f"{sid}_m4_micro_disp.npy")
        u_m4 = np.load(preds_dir / f"{sid}_m4_micro_unc.npy")
        conf = np.exp(-np.clip(u_m4 * 0.45, 0.0, 5.0))

        imgs = [
            cv2.cvtColor(l_bgr, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(colorize_disparity(gt, gt_v, vmax=vmax, vmin=vmin), cv2.COLOR_BGR2RGB),
            cv2.cvtColor(colorize_disparity(d_sgbm, np.isfinite(d_sgbm), vmax=vmax, vmin=vmin), cv2.COLOR_BGR2RGB),
            cv2.cvtColor(colorize_disparity(d_m3, np.isfinite(d_m3), vmax=vmax, vmin=vmin), cv2.COLOR_BGR2RGB),
            cv2.cvtColor(colorize_disparity(conf, np.ones_like(conf, bool), vmin=0.1, vmax=0.95, cmap=cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB),
        ]
        for ci, im_arr in enumerate(imgs):
            ax = fig.add_subplot(gs[ri, ci])
            ax.imshow(im_arr)
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=9.8, fontweight="bold", color=C_NAVY, pad=6)
            if ci == 0:
                ax.set_ylabel(sid, fontsize=10.2, fontweight="bold", color=C_NAVY, rotation=90, labelpad=6)
                ax.set_xticks([]); ax.set_yticks([])
            else:
                ax.axis("off")

    # 底部左半：分层误差柱状图
    ax_s = fig.add_subplot(gs[3, :3])
    cats = ["all", "non_occluded", "occluded", "edge_top15", "low_texture_bot30"]
    cat_lbls = ["全有效区", "非遮挡区", "遮挡边界", "强边缘 (Top15%)", "低纹理 (Bot30%)"]
    x = np.arange(len(cats))
    w = 0.26
    pal_s = [C_ROSE, C_VIOLET, C_TEAL]
    for i, r in enumerate(strat):
        vals = [r[c] if r[c] is not None else 0.0 for c in cats]
        ax_s.bar(x + (i - 1) * w, vals, width=w, color=pal_s[i], alpha=0.90, label=r["model"])
    ax_s.set_xticks(x); ax_s.set_xticklabels(cat_lbls, fontsize=8.6)
    ax_s.set_ylabel("EPE (px)", fontsize=8.8, color=C_NAVY)
    ax_s.set_title("E5 独立测试集分层误差剖析（对比 SGBM vs M3 vs M4）", fontsize=10.2, fontweight="bold", color=C_NAVY, pad=7)
    ax_s.legend(fontsize=8.0, frameon=True, facecolor="#FFFFFF", loc="upper left")
    ax_s.grid(axis="y", linestyle=":", alpha=0.8)

    # 底部右半：跨尺度（Middlebury H 半分辨率）泛化
    ax_h = fig.add_subplot(gs[3, 3:])
    hc = e5["middlebury_h_cross_scale"]
    hlbls = [r["model"].replace("StereoSGBM-", "SGBM-").replace("PolarStereo-", "").replace("Polar2D-", "") for r in hc]
    hvals = [r["epe_all"] for r in hc]
    bars = ax_h.bar(np.arange(len(hlbls)), hvals, color=[C_ROSE, C_VIOLET, C_TEAL], width=0.52, alpha=0.90)
    for b, v in zip(bars, hvals):
        ax_h.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f} px", ha="center", fontsize=8.6, fontweight="bold", color=C_NAVY)
    ax_h.set_xticks(np.arange(len(hlbls))); ax_h.set_xticklabels(hlbls, fontsize=8.2)
    ax_h.set_ylabel("EPE (all, px)", fontsize=8.8, color=C_NAVY)
    ax_h.set_ylim(0, max(hvals) * 1.28)
    ax_h.set_title("Middlebury H 跨尺度泛化 (未见场景)", fontsize=10.2, fontweight="bold", color=C_NAVY, pad=7)
    ax_h.grid(axis="y", linestyle=":", alpha=0.8)

    fig.suptitle("独立测试集（Adirondack / Pipes / Recycle）多模型视觉重建与分层泛化评估", fontsize=13.2, fontweight="bold", color=C_NAVY, y=0.985)
    _save(fig, out_dir, doc_dir, "fig09_e5_stratified_and_middlebury.png")


# ----------------------------------------------------------------------------- Fig 10: 真实 LCPG 显微迁移 + ONNX 吞吐
def make_fig10_real_micro(real_micro_dir: Path, preds_dir: Path, metrics_dir: Path, out_dir: Path, doc_dir: Path) -> None:
    e6 = json.loads((metrics_dir / "e6_real_micro_transfer.json").read_text(encoding="utf-8"))
    e4 = json.loads((metrics_dir / "e4_quality_cv.json").read_text(encoding="utf-8"))
    e1 = json.loads((metrics_dir / "e1_stereo_pareto.json").read_text(encoding="utf-8"))
    q_preds = {r["pair_name"]: r for r in e4["real_micro_predictions"]}

    names = ["feather_01", "feather_02", "dark_abnormal_01"]
    titles_cn = ["羽毛实拍 01（正常明场透射）", "羽毛实拍 02（浅景深+灰尘环）", "全暗异常帧 01（真实采集反例）"]
    cols = ["左图原图 (612×512)", "SGBM-Default", "M3 Polar2D-GRU", "M4 MicroNet", "M4 置信度掩码"]

    fig = plt.figure(figsize=(14.4, 8.2), dpi=220)
    gs = gridspec.GridSpec(4, 5, height_ratios=[1, 1, 1, 0.92], hspace=0.25, wspace=0.06)

    for ri, nm in enumerate(names):
        l_bgr = imread_unicode(real_micro_dir / nm / "im0.png")
        d_sgbm = np.load(preds_dir / f"real_{nm}_sgbm.npy")
        d_m3 = np.load(preds_dir / f"real_{nm}_m3_gru_disp.npy")
        d_m4 = np.load(preds_dir / f"real_{nm}_m4_micro_disp.npy")
        u_m4 = np.load(preds_dir / f"real_{nm}_m4_micro_unc.npy")
        conf = np.exp(-np.clip(u_m4 * 0.45, 0.0, 5.0))
        vmax = max(12.0, float(np.percentile(d_m4, 98)))

        imgs = [
            cv2.cvtColor(l_bgr, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(colorize_disparity(d_sgbm, np.isfinite(d_sgbm), vmin=0, vmax=vmax), cv2.COLOR_BGR2RGB),
            cv2.cvtColor(colorize_disparity(d_m3, np.isfinite(d_m3), vmin=0, vmax=vmax), cv2.COLOR_BGR2RGB),
            cv2.cvtColor(colorize_disparity(d_m4, np.isfinite(d_m4), vmin=0, vmax=vmax), cv2.COLOR_BGR2RGB),
            cv2.cvtColor(colorize_disparity(conf, np.ones_like(conf, bool), vmin=0.1, vmax=0.95, cmap=cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB),
        ]
        qp = q_preds.get(nm, {})
        for ci, im_arr in enumerate(imgs):
            ax = fig.add_subplot(gs[ri, ci])
            ax.imshow(im_arr)
            if ri == 0:
                ax.set_title(cols[ci], fontsize=9.6, fontweight="bold", color=C_NAVY, pad=6)
            if ci == 0:
                tag = f"{nm}\n质检:{qp.get('decision','')} ({qp.get('review_prob',0):.2f})"
                ax.set_ylabel(tag, fontsize=8.4, fontweight="bold",
                              color=C_ROSE if qp.get("decision") == "建议复核" else C_TEAL, labelpad=6)
                ax.set_xticks([]); ax.set_yticks([])
            else:
                ax.axis("off")

    # 底部行单独使用更宽松的间距，杜绝右侧 y 轴标签碰触左侧图例
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[3, :], width_ratios=[1.55, 1.0], wspace=0.22)
    ax_fps = fig.add_subplot(gs_bot[0])
    fps_items = [(r["model"].replace("StereoSGBM-", "SGBM-").replace("PolarStereo-", "").replace("Polar2D-", ""), r["fps_pairs"]) for r in e1["table"]]
    lbls_f = [x[0] for x in fps_items]
    vals_f = [x[1] for x in fps_items]
    bar_c = [C_TEAL if v >= 30.0 else C_SLATE for v in vals_f]
    bars = ax_fps.bar(np.arange(len(lbls_f)), vals_f, color=bar_c, alpha=0.90, width=0.58)
    ax_fps.axhline(30.0, color=C_AMBER, ls="--", lw=1.4, label="30 pairs/s 升级目标")
    ax_fps.axhline(60.0, color=C_TEAL, ls=":", lw=1.4, label="60 pairs/s 远期目标")
    for b, v in zip(bars, vals_f):
        ax_fps.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=7.6, fontweight="bold", color=C_NAVY)
    ax_fps.set_xticks(np.arange(len(lbls_f))); ax_fps.set_xticklabels(lbls_f, rotation=14, ha="right", fontsize=7.5)
    ax_fps.set_ylabel("吞吐率 (pairs/s)", fontsize=8.8, color=C_NAVY)
    ax_fps.set_ylim(0, max(vals_f) * 1.28)
    ax_fps.set_title("各引擎推理吞吐率对比（384×512 · 绿=达标 ≥30 pairs/s）", fontsize=10.0, fontweight="bold", color=C_NAVY, pad=6)
    ax_fps.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="#FFFFFF")
    ax_fps.grid(axis="y", linestyle=":", alpha=0.8)

    ax_ssim = fig.add_subplot(gs_bot[1])
    f1_m = e6["pairs"][0]["models"]
    m_keys = [k for k in ("StereoSGBM-Default", "M3 Polar2D-GRU", "M4 PolarStereo-MicroNet") if k in f1_m]
    m_short = [k.replace("StereoSGBM-", "SGBM-").replace("PolarStereo-", "").replace("Polar2D-", "") for k in m_keys]
    s_vals = [f1_m[k]["reproj_ssim"] for k in m_keys]
    bs = ax_ssim.bar(np.arange(len(m_keys)), s_vals, color=[C_ROSE, C_VIOLET, C_TEAL], width=0.48, alpha=0.90)
    for b, v in zip(bs, s_vals):
        ax_ssim.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.4, fontweight="bold", color=C_NAVY)
    ax_ssim.set_xticks(np.arange(len(m_keys))); ax_ssim.set_xticklabels(m_short, fontsize=8.0)
    ax_ssim.set_ylim(0, 1.05)
    ax_ssim.set_ylabel("重投影 SSIM", fontsize=8.8, color=C_NAVY)
    ax_ssim.set_title("feather_01 无监督重投影自洽性", fontsize=10.0, fontweight="bold", color=C_NAVY, pad=6)
    ax_ssim.grid(axis="y", linestyle=":", alpha=0.8)

    fig.suptitle("E6 真实 LCPG 显微实拍对零样本迁移与实时吞吐压测（无真值诚实口径）", fontsize=13.0, fontweight="bold", color=C_NAVY, y=0.985)
    _save(fig, out_dir, doc_dir, "fig10_e6_real_micro_transfer.png")


def main() -> None:
    root = Path(r"D:\大二上课程\人工智能导论\大作业（新）")
    code = root / "02_代码"
    metrics_dir = code / "outputs" / "metrics"
    logs_dir = code / "outputs" / "logs"
    preds_dir = code / "outputs" / "predictions"
    out_dir = code / "outputs" / "figures"
    doc_dir = root / "docs" / "assets" / "figures"
    mb_root = code / "data" / "middlebury_v3" / "MiddEval3"
    real_micro_dir = code / "data" / "sample_preview" / "real_micro"

    print("=== 生成 10 张杂志级科研图表 ===")
    make_fig01_architecture(out_dir, doc_dir)
    make_fig02_data_audit(metrics_dir, out_dir, doc_dir)
    make_fig03_e1_pareto(metrics_dir, out_dir, doc_dir)
    make_fig04_e2_ablation(metrics_dir, out_dir, doc_dir)
    make_fig05_training_curves(logs_dir, out_dir, doc_dir)
    make_fig06_optical_stress(metrics_dir, out_dir, doc_dir)
    make_fig07_quality_benchmark(metrics_dir, out_dir, doc_dir)
    make_fig08_interpretability(metrics_dir, out_dir, doc_dir)
    make_fig09_middlebury_and_strat(mb_root, preds_dir, metrics_dir, out_dir, doc_dir)
    make_fig10_real_micro(real_micro_dir, preds_dir, metrics_dir, out_dir, doc_dir)
    print("=== 图表生成完成！ ===")


if __name__ == "__main__":
    main()
