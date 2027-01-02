# -*- coding: utf-8 -*-
"""生成精简双模块方案的 6 张 300 dpi 高清科研图表（全部动态读取实测 JSON）。

输出至 02_代码/outputs/figures/ 并同步复制至 docs/assets/figures/：
1. fig01_pipeline_architecture.png   ：总体流程与双模块联合决策架构图（对照文档 §1 & §4）
2. fig02_data_and_degradations.png   ：12 场景族零泄漏划分与正常/6 类合成退化样例
3. fig03_sgbm_benchmark.png          ：SGBM 3 组配置精度/覆盖/耗时对比与测试场景视差彩图
4. fig04_cnn_evaluation.png          ：最小 CNN 训练损失、ROC/PR 曲线、混淆矩阵与阈值权衡
5. fig05_normal_vs_abnormal_gate.png ：正常帧 vs 异常帧 SGBM 视差退化与联合门控告警对比
6. fig06_real_micro_demo.png         ：真实显微图像（羽毛/暗帧）定性检测与告警截图
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from io_utils import (
    colorize_disparity,
    find_stereo_pairs,
    imread_unicode,
    parse_calibration,
    read_disparity_gt,
    setup_matplotlib_chinese,
    split_scenes_by_family,
)
from joint_pipeline import JointQualityGatePipeline
from minimal_quality_cnn import DEGRADATION_CN, DEGRADATION_TYPES, apply_synthetic_degradation
from stereo_matching_demo import SGBMConfig, compute_sgbm_disparity, round_num_disparities

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
MET_DIR = CODE_ROOT / "outputs" / "metrics"
MODEL_DIR = CODE_ROOT / "outputs" / "models"
FIG_DIR = CODE_ROOT / "outputs" / "figures"
DOC_FIG_DIR = REPO_ROOT / "docs" / "assets" / "figures"
MB_ROOT = CODE_ROOT / "data" / "middlebury_v3" / "MiddEval3"
REAL_MICRO = CODE_ROOT / "data" / "sample_preview" / "real_micro"

NAVY = "#0F2942"
TEAL = "#0D9488"
TEAL_LT = "#CCFBF1"
VIOLET = "#6D28D9"
VIOLET_LT = "#EDE9FE"
AMBER = "#D97706"
AMBER_LT = "#FEF3C7"
ROSE = "#BE123C"
ROSE_LT = "#FFE4E6"
SLATE = "#475569"
BG_SOFT = "#F8FAFC"


def _box(ax, x, y, w, h, title, body, fc, ec, title_c=NAVY, fs_t=10.5, fs_b=8.6):
    p = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.025",
        linewidth=1.6, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center",
            fontsize=fs_t, fontweight="bold", color=title_c, zorder=3)
    ax.text(x + w / 2, y + h * 0.31, body, ha="center", va="center",
            fontsize=fs_b, color="#1E293B", linespacing=1.35, zorder=3)


def _arrow(ax, x0, y0, x1, y1, color=NAVY, lw=1.8, label="", lx=0, ly=0):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=color, lw=lw),
        zorder=4,
    )
    if label:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=8.3,
                fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=color, lw=0.8), zorder=5)


def make_fig01_architecture() -> None:
    setup_matplotlib_chinese()
    fig, ax = plt.subplots(figsize=(12.2, 5.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.5, 0.94, "总体流程：最小 CNN 质量分类与 SGBM 双目立体匹配串联架构",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.885, "仅保留两个独立可运行、可解释的核心模块，通过三态质量门控输出可信视差与近似深度",
            ha="center", va="center", fontsize=9.8, color=SLATE)

    # 输入与预处理
    _box(ax, 0.025, 0.44, 0.145, 0.25, "左/右图像输入",
         "A/B 帧双视图\n尺寸/通道检查\n必要时等比缩放", "#EFF6FF", NAVY, NAVY)

    # 上分支：最小 CNN
    _box(ax, 0.23, 0.56, 0.215, 0.22, "模块一：MinimalQualityCNN",
         "左右 RGB 拼接 6×128×128\n3×(Conv-BN-ReLU)+GAP\n参数量 24,305 → 异常概率 p",
         VIOLET_LT, VIOLET, VIOLET)

    # 下分支：SGBM
    _box(ax, 0.23, 0.20, 0.215, 0.22, "模块二：SGBM 立体匹配",
         "左右灰度图 · HH4 模式\nbs=5, P1=200, P2=800\n视差图 + valid_mask + 有效率",
         TEAL_LT, TEAL, "#0F766E")

    # 决策门
    _box(ax, 0.515, 0.37, 0.195, 0.28, "三态联合质量门控",
         "1) p > quality_threshold ?\n2) valid_ratio < min_valid_ratio ?\n3) 否则通过质量检查",
         AMBER_LT, AMBER, "#92400E")

    # 三个输出状态
    _box(ax, 0.77, 0.63, 0.205, 0.16, "状态 A：CNN 拦截",
         "“判定异常，建议重新采集”\n不输出绝对深度", ROSE_LT, ROSE, ROSE, fs_t=9.8, fs_b=8.2)
    _box(ax, 0.77, 0.40, 0.205, 0.16, "状态 B：有效视差过少",
         "“有效区域过少，结果不可信”\n不输出绝对深度", "#FFF7ED", AMBER, "#B45309", fs_t=9.8, fs_b=8.2)
    _box(ax, 0.77, 0.17, 0.205, 0.16, "状态 C：合格放行",
         "输出视差图、有效率与误差\n可选 z = f·b / (d + doffs)", "#ECFDF5", "#059669", "#047857", fs_t=9.8, fs_b=8.2)

    # 箭头
    _arrow(ax, 0.17, 0.60, 0.23, 0.67, VIOLET)
    _arrow(ax, 0.17, 0.52, 0.23, 0.31, TEAL)
    _arrow(ax, 0.445, 0.67, 0.515, 0.56, VIOLET, label="异常概率 p", lx=0.478, ly=0.67)
    _arrow(ax, 0.445, 0.31, 0.515, 0.46, TEAL, label="有效率 r", lx=0.478, ly=0.33)
    _arrow(ax, 0.71, 0.58, 0.77, 0.71, ROSE, label="异常", lx=0.736, ly=0.69)
    _arrow(ax, 0.71, 0.50, 0.77, 0.48, AMBER, label="偏低", lx=0.74, ly=0.52)
    _arrow(ax, 0.71, 0.42, 0.77, 0.25, "#059669", label="合格", lx=0.736, ly=0.30)

    # 底部说明条
    p_bot = patches.FancyBboxPatch(
        (0.025, 0.035), 0.95, 0.085, boxstyle="round,pad=0.01,rounding_size=0.018",
        linewidth=1.0, edgecolor="#CBD5E1", facecolor=BG_SOFT,
    )
    ax.add_patch(p_bot)
    ax.text(0.5, 0.077,
            "职责解耦：CNN 不预测深度，仅拦截退化图像；SGBM 不做故障解释，仅计算像素视差与匹配统计。"
            " 推理端默认 p > q_thr 时可跳过 SGBM 计算以降低开销。",
            ha="center", va="center", fontsize=9.2, color=NAVY, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_pipeline_architecture.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig02_data_and_degradations() -> None:
    setup_matplotlib_chinese()
    pairs = find_stereo_pairs(MB_ROOT, require_gt=True, subset_hint="trainingQ")
    splits = split_scenes_by_family(pairs)
    sample_item = next(p for p in splits["test"] if p["scene_id"] == "Adirondack")
    left = imread_unicode(sample_item["left_path"])
    right = imread_unicode(sample_item["right_path"])
    rng = np.random.default_rng(7)

    fig = plt.figure(figsize=(13.2, 6.2), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1], height_ratios=[1, 1], hspace=0.34, wspace=0.14)

    # 左上：12 物理场景族划分示意
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor(BG_SOFT)
    cats = ["训练集\n(8 族 / 10 景)", "验证集\n(2 族 / 2 景)", "测试集\n(3 族 / 3 景)"]
    # 实际：15场景归并12族 -> train=7族10景, val=2族2景, test=3族3景
    cats = ["训练 (10 景\n7 个场景族)", "验证 (2 景\n2 个场景族)", "独立测试 (3 景\n3 个场景族)"]
    vals = [10, 2, 3]
    bars = ax0.bar(cats, vals, color=[NAVY, TEAL, VIOLET], width=0.58)
    for b, v in zip(bars, vals):
        ax0.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v}", ha="center", va="bottom",
                 fontsize=10.5, fontweight="bold", color=NAVY)
    ax0.set_ylim(0, 12.5)
    ax0.set_ylabel("场景数量", fontsize=9.5, fontweight="bold")
    ax0.set_title("Middlebury v3 场景族归并\n(变体同组防泄漏，共 450 对)", fontsize=10, fontweight="bold", color=NAVY)
    ax0.tick_params(axis="x", labelsize=8.2)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # 其余 7 格：正常帧 + 6 类合成退化左图
    items = [("normal", left, right)]
    for kind in DEGRADATION_TYPES[1:]:
        la, ra = apply_synthetic_degradation(left, right, kind, rng)
        items.append((kind, la, ra))

    positions = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)]
    for (r, c), (kind, l_im, r_im) in zip(positions, items):
        ax = fig.add_subplot(gs[r, c])
        if kind in ("misaligned", "exposure_imbalance"):
            # 并排拼贴左右图以直观呈现错帧或曝光失衡
            h, w = l_im.shape[:2]
            cw = w // 2
            vis = np.hstack([l_im[:, :cw], r_im[:, w - cw :]])
            vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            ax.imshow(vis_rgb)
            ax.axvline(cw, color="#FACC15", lw=1.6, ls="--")
            sub = "（左|右拼接）"
        else:
            ax.imshow(cv2.cvtColor(l_im, cv2.COLOR_BGR2RGB))
            sub = ""
        title_c = "#059669" if kind == "normal" else ROSE
        ax.set_title(f"{DEGRADATION_CN[kind]} {sub}", fontsize=9.8, fontweight="bold", color=title_c)
        ax.axis("off")

    fig.suptitle("数据集划分与 6 类人工合成退化样例（程序生成合成标签 · 底图：Adirondack）",
                 fontsize=13.5, fontweight="bold", color=NAVY, y=1.03)
    fig.savefig(FIG_DIR / "fig02_data_and_degradations.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig03_sgbm_benchmark() -> None:
    setup_matplotlib_chinese()
    data = json.loads((MET_DIR / "sgbm_benchmark.json").read_text(encoding="utf-8"))
    rows = data["summary_table"]

    fig = plt.figure(figsize=(13.2, 7.0), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.26)

    labels = ["HH4 (bs=5)\n默认配置", "HH4 (bs=7)\n较大窗口", "HH4+LRC\n+中值滤波"]
    colors = [NAVY, "#64748B", TEAL]

    # 上排 4 张量化柱状图（全 15 场景均值）
    metrics_spec = [
        ("all15_epe", "all15_epe_nocc", "平均视差误差 EPE (px) ↓", "全有效 vs 非遮挡"),
        ("all15_bad3", None, "Bad-3 坏点比例 (%) ↓", "误差 > 3 px 占比"),
        ("all15_valid_pct", None, "有效视差像素比例 (%) ↑", "过滤后有效覆盖"),
        ("all15_ms", None, "单对平均耗时 (ms) ↓", "CPU 实测均值"),
    ]
    for idx, (k1, k2, title, sub) in enumerate(metrics_spec):
        ax = fig.add_subplot(gs[0, idx])
        ax.set_facecolor(BG_SOFT)
        v1 = [r[k1] for r in rows]
        x = np.arange(len(labels))
        if k2:
            v2 = [r[k2] for r in rows]
            b1 = ax.bar(x - 0.19, v1, width=0.36, color=NAVY, label="全有效区")
            b2 = ax.bar(x + 0.19, v2, width=0.36, color=TEAL, label="非遮挡区")
            for b, val in zip(b1, v1):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.04, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
            for b, val in zip(b2, v2):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.04, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
            ax.legend(fontsize=7.6, frameon=False, loc="upper right")
            ax.set_ylim(0, max(v1) * 1.32)
        else:
            bs = ax.bar(x, v1, width=0.55, color=colors)
            for b, val in zip(bs, v1):
                fmt = f"{val:.1f}%" if "pct" in k1 or "bad" in k1 else f"{val:.0f}"
                ax.text(b.get_x() + b.get_width() / 2, val + max(v1) * 0.025, fmt, ha="center", va="bottom", fontsize=8.4, fontweight="bold")
            ax.set_ylim(0, max(v1) * 1.28)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.0)
        ax.set_title(f"{title}\n{sub}", fontsize=9.8, fontweight="bold", color=NAVY)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # 下排：独立测试场景 Adirondack 视觉对比
    pairs = find_stereo_pairs(MB_ROOT, require_gt=True, subset_hint="trainingQ")
    sc = next(p for p in pairs if p["scene_id"] == "Adirondack")
    left = imread_unicode(sc["left_path"])
    right = imread_unicode(sc["right_path"])
    calib = parse_calibration(sc["calib_path"])
    gt, gt_valid = read_disparity_gt(sc["gt_path"], calib=calib)
    ndisp = round_num_disparities(float(calib["ndisp"]), image_width=left.shape[1])
    vmax = float(np.percentile(gt[gt_valid], 99))

    d_def = compute_sgbm_disparity(left, right, SGBMConfig(num_disparities=ndisp, block_size=5))
    d_flt = compute_sgbm_disparity(left, right, SGBMConfig(num_disparities=ndisp, block_size=5, use_lrc_median=True))

    panels = [
        ("左图 (Adirondack)", cv2.cvtColor(left, cv2.COLOR_BGR2RGB)),
        ("真值视差 (GT .pfm)", cv2.cvtColor(colorize_disparity(gt, gt_valid, vmax=vmax), cv2.COLOR_BGR2RGB)),
        (f"SGBM-HH4 bs=5\n有效率 {d_def['valid_ratio']*100:.1f}%",
         cv2.cvtColor(colorize_disparity(d_def["disparity"], d_def["valid_mask"], vmax=vmax), cv2.COLOR_BGR2RGB)),
        (f"SGBM-Filtered (LRC+中值)\n有效率 {d_flt['valid_ratio']*100:.1f}%",
         cv2.cvtColor(colorize_disparity(d_flt["disparity"], d_flt["valid_mask"], vmax=vmax), cv2.COLOR_BGR2RGB)),
    ]
    for i, (ttl, im) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(im)
        ax.set_title(ttl, fontsize=9.8, fontweight="bold", color=NAVY)
        ax.axis("off")

    fig.suptitle("SGBM 双目立体匹配基线评测（Middlebury v3 trainingQ，15 场景均值与测试样例对比）",
                 fontsize=13.5, fontweight="bold", color=NAVY, y=0.98)
    fig.savefig(FIG_DIR / "fig03_sgbm_benchmark.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig04_cnn_evaluation() -> None:
    setup_matplotlib_chinese()
    d = json.loads((MET_DIR / "cnn_quality_cv.json").read_text(encoding="utf-8"))
    rows = {r["model"]: r for r in d["summary_table"]}

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=300, facecolor="white")
    plt.subplots_adjust(hspace=0.34, wspace=0.26)

    # (0,0) 训练/验证损失曲线
    ax = axes[0, 0]
    ax.set_facecolor(BG_SOFT)
    ep = np.arange(1, len(d["loss_curves"]["train_loss_mean"]) + 1)
    ax.plot(ep, d["loss_curves"]["train_loss_mean"], color=NAVY, lw=2.2, label="训练损失 (带权 BCE)")
    ax.plot(ep, d["loss_curves"]["val_loss_mean"], color=TEAL, lw=2.2, ls="--", label="验证损失 (5 折均值)")
    ax.set_xlabel("训练轮次 (Epoch)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("BCEWithLogitsLoss", fontsize=9.8, fontweight="bold")
    ax.set_title("(a) 最小 CNN 5 折平均训练/验证损失曲线", fontsize=11, fontweight="bold", color=NAVY)
    ax.legend(fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(alpha=0.35, ls=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (0,1) ROC 曲线对比
    ax = axes[0, 1]
    ax.set_facecolor(BG_SOFT)
    c6 = d["curves"]["cnn6"]
    c3 = d["curves"]["cnn3"]
    cr = d["curves"]["rule"]
    a6 = rows["MinimalQualityCNN (6通道双目)"]["roc_auc_mean"]
    a3 = rows["MinimalQualityCNN-LeftOnly (3通道单目)"]["roc_auc_mean"]
    ar = rows["RuleBaseline (valid_ratio < 0.10)"]["roc_auc_mean"]
    ax.plot(c6["fpr"], c6["tpr"], color=VIOLET, lw=2.4, label=f"6 通道双目 CNN (AUC={a6:.4f})")
    ax.plot(c3["fpr"], c3["tpr"], color=AMBER, lw=2.0, ls="-.", label=f"3 通道单目消融 (AUC={a3:.4f})")
    ax.plot(cr["fpr"], cr["tpr"], color="#64748B", lw=1.8, ls=":", label=f"SGBM 有效率规则 (AUC={ar:.4f})")
    ax.plot([0, 1], [0, 1], color="#CBD5E1", lw=1.0, ls="--")
    ax.set_xlabel("假阳性率 (FPR)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("真阳性率 / 异常召回率 (TPR)", fontsize=9.8, fontweight="bold")
    ax.set_title("(b) 5 折分组交叉验证 ROC 曲线对比", fontsize=11, fontweight="bold", color=NAVY)
    ax.legend(fontsize=8.4, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(alpha=0.35, ls=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (1,0) 混淆矩阵（基于 OOF 概率与选定阈值）
    ax = axes[1, 0]
    cm = np.array(d["confusion_matrix_opt"], dtype=int)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
    tick_lbl = ["预测: 正常", "预测: 异常"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(tick_lbl, fontsize=9.5, fontweight="bold")
    ax.set_yticklabels(["真实: 正常", "真实: 异常"], fontsize=9.5, fontweight="bold")
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            pct = val / max(cm[r].sum(), 1) * 100.0
            tc = "white" if val > cm.max() * 0.5 else NAVY
            ax.text(c, r, f"{val}\n({pct:.1f}%)", ha="center", va="center",
                    fontsize=12, fontweight="bold", color=tc)
    m_opt = d["metrics_at_selected_thr"]
    ax.set_title(f"(c) OOF 混淆矩阵 (阈值={d['selected_threshold']:.2f} · 召回={m_opt['recall']*100:.1f}%)",
                 fontsize=11, fontweight="bold", color=NAVY)

    # (1,1) 各类退化召回率：6 通道 vs 3 通道单目消融
    ax = axes[1, 1]
    ax.set_facecolor(BG_SOFT)
    pd_map = d["per_degradation_recall"]
    keys = list(pd_map.keys())
    names = [pd_map[k]["name_cn"] for k in keys]
    r6 = [pd_map[k]["cnn6_recall_opt"] * 100.0 for k in keys]
    r3 = [pd_map[k]["cnn3_recall_05"] * 100.0 for k in keys]
    y_pos = np.arange(len(keys))
    ax.barh(y_pos + 0.19, r6, height=0.36, color=VIOLET, label="6 通道双目 CNN")
    ax.barh(y_pos - 0.19, r3, height=0.36, color=AMBER, alpha=0.88, label="3 通道单目消融")
    for yi, v6, v3 in zip(y_pos, r6, r3):
        ax.text(v6 + 1.2, yi + 0.19, f"{v6:.0f}%", va="center", fontsize=8.0, fontweight="bold", color=VIOLET)
        ax.text(v3 + 1.2, yi - 0.19, f"{v3:.0f}%", va="center", fontsize=8.0, fontweight="bold", color="#B45309")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.0, fontweight="bold")
    ax.set_xlim(0, 114)
    ax.set_xlabel("异常召回率 (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("(d) 6 类合成退化召回率（双目 vs 单目）", fontsize=11, fontweight="bold", color=NAVY)
    ax.legend(fontsize=8.3, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(axis="x", alpha=0.35, ls=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("最小 CNN 帧质量分类器 5 折分组交叉验证结果（450 对合成标签 · 24,305 参数）",
                 fontsize=13.5, fontweight="bold", color=NAVY, y=0.97)
    fig.savefig(FIG_DIR / "fig04_cnn_evaluation.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig05_normal_vs_abnormal_gate() -> None:
    setup_matplotlib_chinese()
    pipe = JointQualityGatePipeline(models_dir=MODEL_DIR)
    pairs = find_stereo_pairs(MB_ROOT, require_gt=True, subset_hint="trainingQ")
    sc = next(p for p in pairs if p["scene_id"] == "Pipes")
    left = imread_unicode(sc["left_path"])
    right = imread_unicode(sc["right_path"])
    calib = parse_calibration(sc["calib_path"])
    ndisp = round_num_disparities(float(calib["ndisp"]), image_width=left.shape[1])
    cfg = SGBMConfig(num_disparities=ndisp, block_size=5)
    rng = np.random.default_rng(2026)

    cases = [
        ("正常帧 (Pipes)", "normal", left, right),
        ("欠曝/暗帧", "underexposed", *apply_synthetic_degradation(left, right, "underexposed", rng)),
        ("高斯模糊", "gaussian_blur", *apply_synthetic_degradation(left, right, "gaussian_blur", rng)),
        ("A/B 错帧平移", "misaligned", *apply_synthetic_degradation(left, right, "misaligned", rng)),
        ("偏振串扰+混合", "mixed_crosstalk", *apply_synthetic_degradation(left, right, "mixed_crosstalk", rng)),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(14.5, 5.2), dpi=300, facecolor="white")
    plt.subplots_adjust(hspace=0.14, wspace=0.10)

    for col, (lbl, kind, l_im, r_im) in enumerate(cases):
        res = pipe.run(l_im, r_im, sgbm_config=cfg, calib=calib, diagnostic_sgbm=True)
        # 上行：左图
        ax_t = axes[0, col]
        ax_t.imshow(cv2.cvtColor(l_im, cv2.COLOR_BGR2RGB))
        c_title = "#059669" if res["accepted"] else ROSE
        gate_tag = "放行输出" if res["accepted"] else "拦截重采"
        ax_t.set_title(f"{lbl}\nCNN 异常概率={res['cnn_probability']:.3f}", fontsize=9.5, fontweight="bold", color=c_title)
        ax_t.axis("off")

        # 下行：SGBM 视差彩图（异常帧仅作对比诊断）
        ax_b = axes[1, col]
        disp_col = colorize_disparity(res["disparity"], res["valid_mask"], vmax=float(ndisp) * 0.85)
        ax_b.imshow(cv2.cvtColor(disp_col, cv2.COLOR_BGR2RGB))
        ax_b.set_title(f"SGBM 有效率 {(res['sgbm_valid_ratio'] or 0)*100:.1f}%\n[{gate_tag}]",
                       fontsize=9.2, fontweight="bold", color=c_title)
        ax_b.axis("off")
        for sp in ax_b.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(c_title)
            sp.set_linewidth(2.0)

    fig.suptitle("正常帧与异常帧的 SGBM 视差对比及联合质量门控拦截效果（阈值=0.50）",
                 fontsize=13.5, fontweight="bold", color=NAVY, y=0.98)
    fig.savefig(FIG_DIR / "fig05_normal_vs_abnormal_gate.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig06_real_micro_demo() -> None:
    setup_matplotlib_chinese()
    pipe = JointQualityGatePipeline(models_dir=MODEL_DIR)
    cases = [
        ("aspergillus_p16", "曲霉菌丝（透射明场 · 小视差）"),
        ("paramecium_3d_p18", "草履虫（透射明场 · 生物单细胞）"),
        ("iron_pit_p17", "铁板凹坑（反射暗场 · 金属微缺陷）"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12.2, 9.6), dpi=300, facecolor="white")
    plt.subplots_adjust(hspace=0.38, wspace=0.22, top=0.90, bottom=0.05, left=0.03, right=0.95)

    for r, (cid, desc) in enumerate(cases):
        d = REAL_MICRO / cid
        left = imread_unicode(d / "im0.png")
        right = imread_unicode(d / "im1.png")
        diff_map = np.mean(np.abs(left.astype(np.float32) - right.astype(np.float32)), axis=2)
        mean_diff = float(np.mean(diff_map))
        diff_vmax = max(25.0, float(np.percentile(diff_map, 98)))
        res = pipe.run(left, right, sgbm_config=SGBMConfig(num_disparities=64, block_size=5, max_width=640), diagnostic_sgbm=True)

        disp = res["disparity"]
        mask = res["valid_mask"]
        valid_vals = disp[mask] if (disp is not None and mask is not None and np.any(mask)) else np.array([0.0, 1.0], dtype=np.float32)
        d_lo = float(np.percentile(valid_vals, 2))
        d_hi = float(np.percentile(valid_vals, 98))
        if d_hi - d_lo < 1.0:
            d_hi = d_lo + 1.0
        d_mean = float(np.mean(valid_vals)) if valid_vals.size > 0 else 0.0

        dc = str(res["decision_code"])
        if dc == "accepted":
            state_c = "#059669"
            state_tag = "合格放行 · 可作视差分析"
        elif dc == "sgbm_low_valid":
            state_c = AMBER
            state_tag = "有效区域过少 · 拦截输出"
        else:
            state_c = ROSE
            state_tag = "CNN 拦截 · 暗场域偏移" if cid == "iron_pit_p17" else str(res["status"])

        # 第 1 列：左图
        ax0 = axes[r, 0]
        ax0.imshow(cv2.cvtColor(left, cv2.COLOR_BGR2RGB))
        ax0.set_title(f"{desc}\n左图 ({left.shape[1]}×{left.shape[0]})", fontsize=11.6, fontweight="bold", color=NAVY, pad=7)
        ax0.set_xticks([])
        ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.2)

        # 第 2 列：左右帧像素绝对差图
        ax1 = axes[r, 1]
        im_d = ax1.imshow(diff_map, cmap="inferno", vmin=0, vmax=diff_vmax)
        ax1.set_title(f"左右帧绝对差热图\n均值 = {mean_diff:.2f} / 255", fontsize=11.6, fontweight="bold", color=AMBER, pad=7)
        ax1.set_xticks([])
        ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#FCD34D")
            sp.set_linewidth(1.3)
        cb1 = fig.colorbar(im_d, ax=ax1, fraction=0.044, pad=0.03)
        cb1.ax.tick_params(labelsize=9.2)
        for t in cb1.ax.get_yticklabels():
            t.set_fontweight("bold")

        # 第 3 列：自适应范围 SGBM 视差伪彩图 + Turbo 色标
        ax2 = axes[r, 2]
        disp_col = colorize_disparity(disp, mask, vmin=d_lo, vmax=d_hi)
        ax2.imshow(cv2.cvtColor(disp_col, cv2.COLOR_BGR2RGB))
        ax2.set_title(
            f"CNN={res['cnn_probability']:.4f} | 重叠有效={(res['sgbm_valid_ratio'] or 0)*100:.1f}% | 均值={d_mean:.1f} px\n"
            f"[{state_tag}]",
            fontsize=10.5, fontweight="bold", color=state_c, pad=7,
        )
        ax2.set_xticks([])
        ax2.set_yticks([])
        for sp in ax2.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(state_c)
            sp.set_linewidth(2.4)

        sm = plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(vmin=d_lo, vmax=d_hi))
        sm.set_array([])
        cb2 = fig.colorbar(sm, ax=ax2, fraction=0.044, pad=0.03)
        cb2.set_label("px", fontsize=9.2, fontweight="bold", color=NAVY)
        cb2.ax.tick_params(labelsize=9.2)
        for t in cb2.ax.get_yticklabels():
            t.set_fontweight("bold")

    fig.suptitle("真实显微双视图定性检查（经极线行对齐与正视差方向统一 · 无微米深度真值）",
                 fontsize=14.6, fontweight="bold", color=NAVY, y=0.97)
    fig.savefig(FIG_DIR / "fig06_real_micro_demo.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DOC_FIG_DIR.mkdir(parents=True, exist_ok=True)

    for fn in (
        make_fig01_architecture,
        make_fig02_data_and_degradations,
        make_fig03_sgbm_benchmark,
        make_fig04_cnn_evaluation,
        make_fig05_normal_vs_abnormal_gate,
        make_fig06_real_micro_demo,
    ):
        fn()
        print(f"[图表完成] {fn.__name__}")

    for p in FIG_DIR.glob("*.png"):
        shutil.copy2(p, DOC_FIG_DIR / p.name)
    print(f"[同步完成] {len(list(FIG_DIR.glob('*.png')))} 张图表已同步至 {DOC_FIG_DIR}")


if __name__ == "__main__":
    main()
