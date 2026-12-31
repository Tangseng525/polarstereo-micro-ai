# -*- coding: utf-8 -*-
"""模块 2：传统立体匹配基线（StereoBM / StereoSGBM-Default / StereoSGBM-Filtered）。

功能特性：
1. 完整支持 Middlebury `.pfm` 真值（disp0GT.pfm）与非遮挡掩码（mask0nocc.png）读取。
2. 对比 3 种经典基线：
   - StereoBM（极速块匹配参照）
   - StereoSGBM-Default（与大创 SingleCamPro 现行参数同口径）
   - StereoSGBM-Filtered（SGBM_3WAY + 严格左右一致性检查 LRC + 中值滤波后处理）
3. 支持批量评估（可选 --split test/val/train/all）及单对真实显微图推理（--left/--right）。
4. 输出视差彩图、真值彩图、绝对误差热力图、可选针孔深度图、metrics.json 与对比拼图。
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from io_utils import (
    colorize_disparity,
    compute_depth_pinhole,
    evaluate_disparity,
    find_stereo_pairs,
    imread_unicode,
    imwrite_unicode,
    parse_calibration,
    read_disparity_gt,
    read_nocc_mask,
    save_json,
    setup_matplotlib_chinese,
    split_scenes_by_family,
    split_scenes_strict,
)


def _round_num_disp(ndisp: float) -> int:
    val = int(math.ceil(max(ndisp, 16.0) / 16.0) * 16)
    return max(16, min(val, 256))


def compute_bm(gray_l: np.ndarray, gray_r: np.ndarray, num_disp: int, block_size: int = 15) -> np.ndarray:
    """StereoBM 块匹配基线。"""
    bs = block_size if block_size % 2 == 1 else block_size + 1
    bs = max(5, bs)
    bm = cv2.StereoBM_create(numDisparities=num_disp, blockSize=bs)
    raw = bm.compute(gray_l, gray_r).astype(np.float32) / 16.0
    raw[raw <= 0.0] = np.nan
    return raw


def compute_sgbm_default(
    gray_l: np.ndarray,
    gray_r: np.ndarray,
    num_disp: int,
    block_size: int = 5,
) -> np.ndarray:
    """与课题组 SingleCamPro 现行默认参数同口径的 StereoSGBM 基线。"""
    bs = block_size if block_size % 2 == 1 else block_size + 1
    bs = max(5, bs)
    p1 = 8 * 1 * bs * bs
    p2 = 32 * 1 * bs * bs
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=bs,
        P1=p1,
        P2=p2,
        disp12MaxDiff=1,
        preFilterCap=31,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM,
    )
    raw = sgbm.compute(gray_l, gray_r).astype(np.float32) / 16.0
    raw[raw <= 0.0] = np.nan
    return raw


def compute_sgbm_filtered(
    gray_l: np.ndarray,
    gray_r: np.ndarray,
    num_disp: int,
    block_size: int = 5,
    lrc_thresh: float = 1.5,
) -> Tuple[np.ndarray, float]:
    """增强型 SGBM_3WAY + 左右一致性检查（LRC）+ 中值滤波。

    返回 (filtered_disparity, lrc_pass_ratio)。
    """
    bs = block_size if block_size % 2 == 1 else block_size + 1
    bs = max(5, bs)
    p1 = 8 * 1 * bs * bs
    p2 = 32 * 1 * bs * bs
    mode = getattr(cv2, "STEREO_SGBM_MODE_SGBM_3WAY", cv2.STEREO_SGBM_MODE_SGBM)
    left_matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=bs,
        P1=p1,
        P2=p2,
        disp12MaxDiff=1,
        preFilterCap=31,
        uniquenessRatio=12,
        speckleWindowSize=100,
        speckleRange=2,
        mode=mode,
    )
    # 右图匹配器：反转水平坐标并用负视差区间计算右→左视差
    gray_l_flip = np.ascontiguousarray(gray_l[:, ::-1])
    gray_r_flip = np.ascontiguousarray(gray_r[:, ::-1])

    disp_l = left_matcher.compute(gray_l, gray_r).astype(np.float32) / 16.0
    disp_r_flip = left_matcher.compute(gray_r_flip, gray_l_flip).astype(np.float32) / 16.0
    disp_r = disp_r_flip[:, ::-1]

    # 左右一致性检查：d_L(x, y) 与 d_R(x - d_L, y) 差值 <= lrc_thresh
    h, w = disp_l.shape
    xs = np.arange(w, dtype=np.float32)[None, :]
    target_x = np.rint(xs - np.nan_to_num(disp_l, nan=0.0)).astype(np.int32)
    valid_l = disp_l > 0.0
    in_bounds = (target_x >= 0) & (target_x < w)
    ys = np.arange(h, dtype=np.int32)[:, None]
    safe_x = np.clip(target_x, 0, w - 1)
    sampled_r = disp_r[ys, safe_x]
    lrc_ok = valid_l & in_bounds & (sampled_r > 0.0) & (np.abs(disp_l - sampled_r) <= lrc_thresh)

    n_valid_l = int(np.sum(valid_l))
    lrc_pass_ratio = float(np.sum(lrc_ok) / n_valid_l) if n_valid_l > 0 else 0.0

    # 对通过一致性的视差做 3x3 轻度中值去噪（仅保留有效像素）
    disp_clean = np.where(lrc_ok, disp_l, 0.0).astype(np.float32)
    disp_med = cv2.medianBlur(disp_clean, 3)
    out = np.where(lrc_ok & (disp_med > 0.0), disp_med, np.nan).astype(np.float32)
    return out, lrc_pass_ratio


def _save_scene_panel(
    out_path: Path,
    left_rgb: np.ndarray,
    gt_disp: Optional[np.ndarray],
    pred_map: Dict[str, np.ndarray],
    title: str,
) -> None:
    setup_matplotlib_chinese()
    n_cols = 5 if gt_disp is not None else 4
    fig, axes = plt.subplots(1, n_cols, figsize=(4.0 * n_cols, 3.6), dpi=160)
    fig.suptitle(title, fontsize=12, fontweight="bold")

    vmax = None
    if gt_disp is not None and np.any(np.isfinite(gt_disp)):
        vmax = float(np.percentile(gt_disp[np.isfinite(gt_disp)], 99))
    else:
        d_ref = pred_map.get("StereoSGBM-Default")
        if d_ref is not None and np.any(np.isfinite(d_ref)):
            vmax = float(np.percentile(d_ref[np.isfinite(d_ref)], 99))

    idx = 0
    axes[idx].imshow(left_rgb)
    axes[idx].set_title("左图 (im0)")
    axes[idx].axis("off")
    idx += 1

    if gt_disp is not None:
        gt_col = colorize_disparity(gt_disp, np.isfinite(gt_disp), vmax=vmax)
        axes[idx].imshow(cv2.cvtColor(gt_col, cv2.COLOR_BGR2RGB))
        axes[idx].set_title("真值视差 (GT .pfm)")
        axes[idx].axis("off")
        idx += 1

    for name in ("StereoBM", "StereoSGBM-Default", "StereoSGBM-Filtered"):
        d = pred_map[name]
        col = colorize_disparity(d, np.isfinite(d), vmax=vmax)
        axes[idx].imshow(cv2.cvtColor(col, cv2.COLOR_BGR2RGB))
        axes[idx].set_title(name)
        axes[idx].axis("off")
        idx += 1

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_sgbm_benchmark(
    pairs: List[Dict[str, Optional[str]]],
    output_dir: Path,
    num_disparities_override: Optional[int] = None,
    block_size: int = 5,
    save_depth: bool = False,
    fx_override: Optional[float] = None,
    baseline_override: Optional[float] = None,
    gt_scale: Optional[float] = None,
    save_panels: bool = True,
) -> Dict[str, object]:
    """在给定的立体图像对集合上运行三种传统基线并输出指标与可视化。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = ("StereoBM", "StereoSGBM-Default", "StereoSGBM-Filtered")
    per_method_records: Dict[str, List[Dict[str, object]]] = {m: [] for m in methods}

    for idx, item in enumerate(pairs):
        scene = str(item["scene_id"])
        left_bgr = imread_unicode(item["left_path"], cv2.IMREAD_COLOR)
        right_bgr = imread_unicode(item["right_path"], cv2.IMREAD_COLOR)
        if left_bgr is None or right_bgr is None:
            print(f"[警告] 跳过无法读取的场景：{scene}")
            continue

        gray_l = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

        calib = parse_calibration(item["calib_path"]) if item.get("calib_path") else {}
        if num_disparities_override is not None:
            num_disp = _round_num_disp(num_disparities_override)
        elif "ndisp" in calib:
            num_disp = _round_num_disp(float(calib["ndisp"]))
        else:
            num_disp = 64

        # 防止视差搜索窗口超出图像宽度
        max_safe = max(16, ((gray_l.shape[1] - 32) // 16) * 16)
        num_disp = min(num_disp, max_safe)

        fx = fx_override
        if fx is None and isinstance(calib.get("cam0"), np.ndarray):
            fx = float(calib["cam0"][0, 0])
        baseline = baseline_override
        if baseline is None and isinstance(calib.get("baseline"), (int, float)):
            baseline = float(calib["baseline"])
        doffs = float(calib.get("doffs", 0.0)) if isinstance(calib.get("doffs"), (int, float)) else 0.0

        gt_disp: Optional[np.ndarray] = None
        gt_valid: Optional[np.ndarray] = None
        if item.get("gt_path"):
            gt_disp, gt_valid = read_disparity_gt(item["gt_path"], calib=calib, gt_scale=gt_scale)
        nocc_mask = read_nocc_mask(item["nocc_path"]) if item.get("nocc_path") else None

        scene_dir = output_dir / f"{idx:02d}_{scene}"
        scene_dir.mkdir(parents=True, exist_ok=True)
        imwrite_unicode(scene_dir / "left.png", left_bgr)
        if gt_disp is not None and gt_valid is not None:
            gt_vmax = float(np.percentile(gt_disp[gt_valid], 99)) if np.any(gt_valid) else 64.0
            imwrite_unicode(scene_dir / "gt_disparity_color.png", colorize_disparity(gt_disp, gt_valid, vmax=gt_vmax))
        else:
            gt_vmax = None

        pred_maps: Dict[str, np.ndarray] = {}
        scene_metrics: Dict[str, object] = {
            "scene_id": scene,
            "resolution": [int(gray_l.shape[0]), int(gray_l.shape[1])],
            "num_disparities": int(num_disp),
            "has_gt": gt_disp is not None,
            "fx_px": fx,
            "baseline": baseline,
            "doffs": doffs,
            "methods": {},
        }

        for m in methods:
            t0 = time.perf_counter()
            lrc_ratio = None
            if m == "StereoBM":
                disp = compute_bm(gray_l, gray_r, num_disp=num_disp, block_size=15)
            elif m == "StereoSGBM-Default":
                disp = compute_sgbm_default(gray_l, gray_r, num_disp=num_disp, block_size=block_size)
            else:
                disp, lrc_ratio = compute_sgbm_filtered(gray_l, gray_r, num_disp=num_disp, block_size=block_size)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pred_maps[m] = disp

            np.save(scene_dir / f"{m}_disparity.npy", disp)
            imwrite_unicode(
                scene_dir / f"{m}_disparity_color.png",
                colorize_disparity(disp, np.isfinite(disp), vmax=gt_vmax),
            )

            m_rec: Dict[str, object] = {
                "scene_id": scene,
                "latency_ms": float(elapsed_ms),
                "fps_pairs": float(1000.0 / max(elapsed_ms, 1e-6)),
                "pred_valid_ratio_pct": float(np.mean(np.isfinite(disp)) * 100.0),
            }
            if lrc_ratio is not None:
                m_rec["lrc_pass_ratio_pct"] = float(lrc_ratio * 100.0)

            if gt_disp is not None and gt_valid is not None:
                ev = evaluate_disparity(disp, gt_disp, nocc_mask=nocc_mask)
                m_rec.update(ev)
                err_mask = gt_valid & np.isfinite(disp)
                err_map = np.zeros_like(disp)
                err_map[err_mask] = np.abs(disp[err_mask] - gt_disp[err_mask])
                imwrite_unicode(
                    scene_dir / f"{m}_error_map.png",
                    colorize_disparity(err_map, err_mask, vmin=0.0, vmax=10.0),
                )

            if save_depth and fx is not None and baseline is not None:
                depth = compute_depth_pinhole(disp, fx, baseline, doffs)
                np.save(scene_dir / f"{m}_depth.npy", depth)
                imwrite_unicode(
                    scene_dir / f"{m}_depth_color.png",
                    colorize_disparity(depth, np.isfinite(depth) & (depth > 0.0)),
                )
                m_rec["depth_note"] = "针孔近似 z=f*b/(d+doffs)，显微远心系统须独立高度标定"

            scene_metrics["methods"][m] = m_rec
            per_method_records[m].append(m_rec)

        save_json(scene_dir / "metrics.json", scene_metrics)
        if save_panels:
            _save_scene_panel(
                scene_dir / "comparison_panel.png",
                cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB),
                gt_disp,
                pred_maps,
                title=f"传统立体匹配基线对比：{scene} ({gray_l.shape[1]}×{gray_l.shape[0]}, ndisp={num_disp})",
            )

        sgbm_rec = scene_metrics["methods"]["StereoSGBM-Default"]
        if "all" in sgbm_rec:
            nocc_epe = sgbm_rec.get("nocc", {}).get("epe_px", float("nan"))
            print(
                f"[{scene}] SGBM-Default: EPE(all)={sgbm_rec['all']['epe_px']:.3f}px, "
                f"EPE(nocc)={nocc_epe:.3f}px, Bad3(all)={sgbm_rec['all']['bad3_pct']:.2f}%, "
                f"覆盖={sgbm_rec['coverage_pct']:.1f}%, 耗时={sgbm_rec['latency_ms']:.1f}ms"
            )
        else:
            print(
                f"[{scene}] 无真值模式: SGBM-Default 有效视差占比={sgbm_rec['pred_valid_ratio_pct']:.1f}%, "
                f"耗时={sgbm_rec['latency_ms']:.1f}ms"
            )

    summary_methods: Dict[str, Dict[str, object]] = {}
    for m in methods:
        recs = per_method_records[m]
        if not recs:
            continue
        item_sum: Dict[str, object] = {
            "scene_count": len(recs),
            "mean_latency_ms": float(np.mean([r["latency_ms"] for r in recs])),
            "mean_fps_pairs": float(np.mean([r["fps_pairs"] for r in recs])),
            "mean_pred_valid_ratio_pct": float(np.mean([r["pred_valid_ratio_pct"] for r in recs])),
        }
        gt_recs = [r for r in recs if "all" in r]
        if gt_recs:
            for reg in ("all", "nocc"):
                reg_recs = [r[reg] for r in gt_recs if reg in r and r[reg]["valid_pixels"] > 0]
                if reg_recs:
                    item_sum[reg] = {
                        k: float(np.mean([x[k] for x in reg_recs]))
                        for k in ("epe_px", "bad1_pct", "bad2_pct", "bad3_pct", "kitti_d1_pct")
                    }
            item_sum["mean_coverage_pct"] = float(np.mean([r["coverage_pct"] for r in gt_recs]))
        summary_methods[m] = item_sum

    summary = {
        "scene_count": len(pairs),
        "methods": summary_methods,
        "depth_assumption_note": "仅在提供标定参数时按针孔近似 z=f*b/(d+doffs) 计算相对/示例深度；显微远心光学须独立台阶标定。",
    }
    save_json(output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="模块 2：传统 SGBM 双目立体匹配基线（支持 PFM 真值与非遮挡掩码）")
    parser.add_argument("--root", type=str, default=None, help="立体数据集根目录（如 data/middlebury_v3/trainingQ）")
    parser.add_argument("--subset", type=str, default=None, help="可选路径过滤关键词，如 trainingQ")
    parser.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--left", type=str, default=None, help="单张左图路径")
    parser.add_argument("--right", type=str, default=None, help="单张右图路径")
    parser.add_argument("--gt", type=str, default=None, help="可选单张真值路径（支持 .pfm / .png）")
    parser.add_argument("--nocc", type=str, default=None, help="可选单张非遮挡掩码路径")
    parser.add_argument("--num-disparities", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--gt-scale", type=float, default=None)
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--baseline", type=float, default=None)
    parser.add_argument("--save-depth", action="store_true")
    parser.add_argument("--output", type=str, default="outputs/sgbm_baseline")
    args = parser.parse_args()

    if args.left and args.right:
        pairs = [
            {
                "scene_id": Path(args.left).parent.name,
                "left_path": args.left,
                "right_path": args.right,
                "gt_path": args.gt,
                "nocc_path": args.nocc,
                "calib_path": str(Path(args.left).parent / "calib.txt")
                if (Path(args.left).parent / "calib.txt").exists()
                else None,
            }
        ]
    else:
        if not args.root:
            raise SystemExit("请通过 --root 指定数据集目录，或通过 --left/--right 指定单对图像。")
        all_pairs = find_stereo_pairs(args.root, require_gt=False, subset_hint=args.subset)
        if not all_pairs:
            raise SystemExit(f"在 {args.root} 下未找到成对的 im0.png / im1.png。")
        if args.split == "all":
            pairs = all_pairs
        else:
            gt_pairs = [p for p in all_pairs if p.get("gt_path")]
            sids = {str(p["scene_id"]) for p in gt_pairs}
            if len(sids) == 15:
                splits = split_scenes_by_family(gt_pairs)
            else:
                splits = split_scenes_strict(gt_pairs, train_count=10, val_count=2, seed=args.seed)
            pairs = splits[args.split]

    summary = run_sgbm_benchmark(
        pairs=pairs,
        output_dir=Path(args.output),
        num_disparities_override=args.num_disparities,
        block_size=args.block_size,
        save_depth=args.save_depth,
        fx_override=args.fx,
        baseline_override=args.baseline,
        gt_scale=args.gt_scale,
    )
    print("\n=== SGBM 基线汇总 ===")
    for name, stats in summary["methods"].items():
        if "all" in stats:
            print(
                f"{name:22s} | EPE(all)={stats['all']['epe_px']:.3f}px | "
                f"EPE(nocc)={stats.get('nocc', {}).get('epe_px', float('nan')):.3f}px | "
                f"Bad3={stats['all']['bad3_pct']:.2f}% | "
                f"D1={stats['all']['kitti_d1_pct']:.2f}% | "
                f"覆盖={stats['mean_coverage_pct']:.1f}% | "
                f"耗时={stats['mean_latency_ms']:.1f}ms ({stats['mean_fps_pairs']:.1f} pairs/s)"
            )
        else:
            print(
                f"{name:22s} | 有效占比={stats['mean_pred_valid_ratio_pct']:.1f}% | "
                f"耗时={stats['mean_latency_ms']:.1f}ms"
            )


if __name__ == "__main__":
    main()
