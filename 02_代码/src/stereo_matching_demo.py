# -*- coding: utf-8 -*-
"""模块 1：SGBM 双目立体匹配基线、有效掩膜、深度估算与基准评测。

严格遵循方案文档《SGBM 与最小 CNN 质量分类方案介绍》§2：
1. 输入左右图，检查尺寸、通道与完整性，必要时等比例缩放并转为灰度图。
2. 默认配置：blockSize=5, P1=8*blockSize^2 (200), P2=32*blockSize^2 (800),
   disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
   mode=cv2.STEREO_SGBM_MODE_HH4。
3. 可选开启左右一致性检查（LRC）与 3×3 中值滤波。
4. 严格构造有效掩膜：finite & (d > 0) & (d < numDisparities)，无效处填 np.nan。
5. 标定参数完备时按针孔模型近似换算 z = f * b / (d + doffs)。
6. CLI 支持 --benchmark（Middlebury v3 批量评测）与 --left/--right（单对推理）。
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]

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
    split_scenes_by_family,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MB_ROOT = CODE_ROOT / "data" / "middlebury_v3" / "MiddEval3"
DEFAULT_OUT_METRICS = CODE_ROOT / "outputs" / "metrics"


@dataclass
class SGBMConfig:
    """SGBM 关键参数配置（与方案文档 §2.3 & §2.5 一一对应）。"""

    min_disparity: int = 0
    num_disparities: int = 128
    block_size: int = 5
    disp12_max_diff: int = 1
    pre_filter_cap: int = 31
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 2
    mode: int = cv2.STEREO_SGBM_MODE_HH4
    use_lrc_median: bool = False
    lrc_thresh: float = 1.5
    max_width: Optional[int] = None


def round_num_disparities(ndisp: float, image_width: Optional[int] = None) -> int:
    """向上取整为 16 的倍数（≥16），并限制不超过安全图像宽度。"""
    val = int(math.ceil(max(float(ndisp), 16.0) / 16.0) * 16)
    val = max(16, min(val, 256))
    if image_width is not None:
        max_safe = max(16, ((int(image_width) - 16) // 16) * 16)
        val = min(val, max_safe)
    return val


def normalize_block_size(block_size: int) -> int:
    """确保匹配窗口大小为 ≥3 的奇数。"""
    bs = max(3, int(block_size))
    return bs if bs % 2 == 1 else bs + 1


def validate_and_prepare_pair(
    left_img: np.ndarray,
    right_img: np.ndarray,
    max_width: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """检查左右图尺寸、通道与完整性，必要时等比例缩放。

    返回 (left_bgr, right_bgr, scale_factor)。
    """
    if left_img is None or right_img is None or left_img.size == 0 or right_img.size == 0:
        raise ValueError("输入左右图像为空或读取失败。")

    def _to_bgr(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.ndim == 3 and img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if img.ndim == 3 and img.shape[2] == 3:
            return img
        raise ValueError(f"不支持的图像通道形状：{img.shape}")

    l_bgr = _to_bgr(left_img)
    r_bgr = _to_bgr(right_img)
    if l_bgr.shape[:2] != r_bgr.shape[:2]:
        raise ValueError(f"左右图像尺寸不一致：{l_bgr.shape[:2]} vs {r_bgr.shape[:2]}")

    scale = 1.0
    if max_width is not None and l_bgr.shape[1] > max_width:
        scale = float(max_width) / float(l_bgr.shape[1])
        new_w = max(32, int(round(l_bgr.shape[1] * scale)))
        new_h = max(32, int(round(l_bgr.shape[0] * scale)))
        l_bgr = cv2.resize(l_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        r_bgr = cv2.resize(r_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return l_bgr, r_bgr, scale


def _create_sgbm(cfg: SGBMConfig, num_disp: int, block_size: int) -> cv2.StereoSGBM:
    p1 = 8 * 1 * block_size * block_size
    p2 = 32 * 1 * block_size * block_size
    return cv2.StereoSGBM_create(
        minDisparity=int(cfg.min_disparity),
        numDisparities=num_disp,
        blockSize=block_size,
        P1=p1,
        P2=p2,
        disp12MaxDiff=int(cfg.disp12_max_diff),
        preFilterCap=int(cfg.pre_filter_cap),
        uniquenessRatio=int(cfg.uniqueness_ratio),
        speckleWindowSize=int(cfg.speckle_window_size),
        speckleRange=int(cfg.speckle_range),
        mode=int(cfg.mode),
    )


def compute_sgbm_disparity(
    left_img: np.ndarray,
    right_img: np.ndarray,
    config: Optional[SGBMConfig] = None,
) -> Dict[str, object]:
    """计算 SGBM 像素视差、有效掩膜与基础统计。"""
    cfg = config or SGBMConfig()
    l_bgr, r_bgr, scale = validate_and_prepare_pair(left_img, right_img, max_width=cfg.max_width)
    gray_l = cv2.cvtColor(l_bgr, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(r_bgr, cv2.COLOR_BGR2GRAY)

    bs = normalize_block_size(cfg.block_size)
    num_disp = round_num_disparities(cfg.num_disparities, image_width=gray_l.shape[1])

    t0 = time.perf_counter()
    matcher = _create_sgbm(cfg, num_disp=num_disp, block_size=bs)
    raw_disp = matcher.compute(gray_l, gray_r)
    disparity = raw_disp.astype(np.float32) / 16.0

    valid_mask = (
        np.isfinite(disparity)
        & (disparity > 0.0)
        & (disparity < float(num_disp))
    )

    lrc_pass_ratio: Optional[float] = None
    if cfg.use_lrc_median:
        gray_l_flip = np.ascontiguousarray(gray_l[:, ::-1])
        gray_r_flip = np.ascontiguousarray(gray_r[:, ::-1])
        disp_r_flip = matcher.compute(gray_r_flip, gray_l_flip).astype(np.float32) / 16.0
        disp_r = disp_r_flip[:, ::-1]

        h, w = disparity.shape
        xs = np.arange(w, dtype=np.float32)[None, :]
        ys = np.arange(h, dtype=np.int32)[:, None]
        tx = np.clip(np.rint(xs - np.nan_to_num(disparity, nan=0.0)).astype(np.int32), 0, w - 1)
        sampled_r = disp_r[ys, tx]
        in_bounds = (xs - np.nan_to_num(disparity, nan=0.0) >= 0) & (xs - np.nan_to_num(disparity, nan=0.0) < w)
        lrc_ok = (
            valid_mask
            & in_bounds
            & np.isfinite(sampled_r)
            & (sampled_r > 0.0)
            & (np.abs(disparity - sampled_r) <= float(cfg.lrc_thresh))
        )
        n_before = int(np.sum(valid_mask))
        lrc_pass_ratio = float(np.sum(lrc_ok) / n_before) if n_before > 0 else 0.0

        disp_clean = np.where(lrc_ok, disparity, 0.0).astype(np.float32)
        disp_med = cv2.medianBlur(disp_clean, 3)
        valid_mask = lrc_ok & np.isfinite(disp_med) & (disp_med > 0.0) & (disp_med < float(num_disp))
        disparity = disp_med

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    disparity = np.where(valid_mask, disparity, np.nan).astype(np.float32)
    valid_vals = disparity[valid_mask]
    overlap_mask = valid_mask[:, num_disp:] if valid_mask.shape[1] > num_disp else valid_mask
    overlap_valid_ratio = float(np.mean(overlap_mask))

    return {
        "disparity": disparity,
        "valid_mask": valid_mask,
        "valid_ratio": float(np.mean(valid_mask)),
        "overlap_valid_ratio": overlap_valid_ratio,
        "num_disparities": int(num_disp),
        "block_size": int(bs),
        "scale_factor": float(scale),
        "runtime_ms": float(runtime_ms),
        "disp_mean": float(np.mean(valid_vals)) if valid_vals.size > 0 else 0.0,
        "disp_std": float(np.std(valid_vals)) if valid_vals.size > 0 else 0.0,
        "disp_median": float(np.median(valid_vals)) if valid_vals.size > 0 else 0.0,
        "lrc_pass_ratio": lrc_pass_ratio,
        "left_bgr": l_bgr,
        "right_bgr": r_bgr,
    }


def estimate_pinhole_depth(
    disparity: np.ndarray,
    calib: Optional[Dict[str, object]],
    scale_factor: float = 1.0,
) -> Tuple[Optional[np.ndarray], str]:
    """根据针孔相机模型 z = f * b / (d + doffs) 近似估算深度。"""
    if not calib or not isinstance(calib.get("cam0"), np.ndarray):
        return None, "缺少可靠标定参数（fx / baseline），仅输出像素视差图。"
    baseline = calib.get("baseline")
    if not isinstance(baseline, (int, float)) or baseline <= 0:
        return None, "缺少有效基线 baseline，仅输出像素视差图。"

    fx = float(calib["cam0"][0, 0]) * float(scale_factor)
    doffs = float(calib.get("doffs", 0.0)) * float(scale_factor)
    depth = compute_depth_pinhole(disparity, focal_length_px=fx, baseline=float(baseline), doffs=doffs)
    note = "已按针孔模型近似换算相对/标定深度；若用于远心显微绝对微米高度，须经标准台阶单独标定。"
    return depth, note


def run_middlebury_benchmark(
    mb_root: Path = DEFAULT_MB_ROOT,
    out_metrics_dir: Path = DEFAULT_OUT_METRICS,
) -> Dict[str, object]:
    """在 Middlebury v3 trainingQ 15 场景上对比 3 组精简 SGBM 配置。"""
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    pairs = find_stereo_pairs(mb_root, require_gt=True, subset_hint="trainingQ")
    if not pairs:
        raise FileNotFoundError(f"未找到 Middlebury v3 trainingQ 数据：{mb_root}")

    splits = split_scenes_by_family(pairs)
    test_sids = {str(p["scene_id"]) for p in splits["test"]}

    configs: List[Tuple[str, SGBMConfig, str]] = [
        (
            "SGBM-HH4 (bs=5, 默认)",
            SGBMConfig(block_size=5, mode=cv2.STEREO_SGBM_MODE_HH4, use_lrc_median=False),
            "文档 §2.5 基础配置",
        ),
        (
            "SGBM-HH4 (bs=7)",
            SGBMConfig(block_size=7, mode=cv2.STEREO_SGBM_MODE_HH4, use_lrc_median=False),
            "增大窗口对比（边缘变粗）",
        ),
        (
            "SGBM-Filtered (HH4+LRC+中值)",
            SGBMConfig(block_size=5, mode=cv2.STEREO_SGBM_MODE_HH4, use_lrc_median=True, lrc_thresh=1.5),
            "文档 §2.2 一致性检查与中值去噪",
        ),
    ]

    summary_rows: List[Dict[str, object]] = []
    per_scene_records: Dict[str, List[Dict[str, object]]] = {}

    for name, base_cfg, desc in configs:
        recs: List[Dict[str, object]] = []
        for item in pairs:
            sid = str(item["scene_id"])
            left = imread_unicode(item["left_path"])
            right = imread_unicode(item["right_path"])
            calib = parse_calibration(item["calib_path"]) if item.get("calib_path") else {}
            gt, _ = read_disparity_gt(item["gt_path"], calib=calib)
            nocc = read_nocc_mask(item["nocc_path"]) if item.get("nocc_path") else None

            ndisp = round_num_disparities(float(calib.get("ndisp", 128.0)), image_width=left.shape[1])
            cfg = SGBMConfig(
                min_disparity=base_cfg.min_disparity,
                num_disparities=ndisp,
                block_size=base_cfg.block_size,
                disp12_max_diff=base_cfg.disp12_max_diff,
                uniqueness_ratio=base_cfg.uniqueness_ratio,
                speckle_window_size=base_cfg.speckle_window_size,
                speckle_range=base_cfg.speckle_range,
                mode=base_cfg.mode,
                use_lrc_median=base_cfg.use_lrc_median,
                lrc_thresh=base_cfg.lrc_thresh,
            )
            res = compute_sgbm_disparity(left, right, cfg)
            ev = evaluate_disparity(res["disparity"], gt, nocc_mask=nocc)
            recs.append({
                "scene_id": sid,
                "split": "test" if sid in test_sids else ("val" if sid in ("Shelves", "Teddy") else "train"),
                "num_disparities": int(res["num_disparities"]),
                "epe_all": float(ev["all"]["epe_px"]),
                "epe_nocc": float(ev["nocc"]["epe_px"]) if "nocc" in ev else float("nan"),
                "bad3_all": float(ev["all"]["bad3_pct"]),
                "valid_ratio_pct": float(res["valid_ratio"] * 100.0),
                "gt_coverage_pct": float(ev["coverage_pct"]),
                "runtime_ms": float(res["runtime_ms"]),
            })
        per_scene_records[name] = recs

        def _agg(sub: List[Dict[str, object]]) -> Dict[str, float]:
            return {
                "epe_all": float(np.nanmean([r["epe_all"] for r in sub])),
                "epe_nocc": float(np.nanmean([r["epe_nocc"] for r in sub])),
                "bad3_all": float(np.nanmean([r["bad3_all"] for r in sub])),
                "valid_ratio_pct": float(np.mean([r["valid_ratio_pct"] for r in sub])),
                "gt_coverage_pct": float(np.mean([r["gt_coverage_pct"] for r in sub])),
                "runtime_ms": float(np.mean([r["runtime_ms"] for r in sub])),
            }

        test_sub = [r for r in recs if r["split"] == "test"]
        agg_all = _agg(recs)
        agg_test = _agg(test_sub)
        summary_rows.append({
            "method": name,
            "description": desc,
            "block_size": base_cfg.block_size,
            "use_lrc_median": base_cfg.use_lrc_median,
            "all15_epe": agg_all["epe_all"],
            "all15_epe_nocc": agg_all["epe_nocc"],
            "all15_bad3": agg_all["bad3_all"],
            "all15_valid_pct": agg_all["valid_ratio_pct"],
            "all15_coverage_pct": agg_all["gt_coverage_pct"],
            "all15_ms": agg_all["runtime_ms"],
            "test3_epe": agg_test["epe_all"],
            "test3_epe_nocc": agg_test["epe_nocc"],
            "test3_bad3": agg_test["bad3_all"],
            "test3_valid_pct": agg_test["valid_ratio_pct"],
            "test3_coverage_pct": agg_test["gt_coverage_pct"],
            "test3_ms": agg_test["runtime_ms"],
        })
        print(
            f"[SGBM] {name:<30s} | 全15均值 EPE={agg_all['epe_all']:.3f}px nocc={agg_all['epe_nocc']:.3f}px "
            f"Bad3={agg_all['bad3_all']:.2f}% 有效={agg_all['valid_ratio_pct']:.1f}% {agg_all['runtime_ms']:.1f}ms"
            f" | 独立3测 EPE={agg_test['epe_all']:.3f}px"
        )

    payload = {
        "dataset": "Middlebury v3 trainingQ (15 scenes, 12 physical families)",
        "test3_scenes": sorted(test_sids),
        "default_params": {
            "minDisparity": 0,
            "blockSize": 5,
            "P1": 200,
            "P2": 800,
            "disp12MaxDiff": 1,
            "uniquenessRatio": 10,
            "speckleWindowSize": 100,
            "speckleRange": 2,
            "mode": "STEREO_SGBM_MODE_HH4",
        },
        "summary_table": summary_rows,
        "per_scene": per_scene_records,
    }
    save_json(out_metrics_dir / "sgbm_benchmark.json", payload)
    pd.DataFrame(summary_rows).to_csv(out_metrics_dir / "sgbm_benchmark.csv", index=False, encoding="utf-8-sig")
    return payload


def _cli_single_pair(args: argparse.Namespace) -> None:
    left = imread_unicode(args.left)
    right = imread_unicode(args.right)
    if left is None or right is None:
        raise FileNotFoundError("无法读取指定的左右图像。")
    calib = parse_calibration(args.calib) if args.calib else None
    ndisp = args.num_disparities
    if ndisp is None and calib and "ndisp" in calib:
        ndisp = round_num_disparities(float(calib["ndisp"]), image_width=left.shape[1])
    cfg = SGBMConfig(
        num_disparities=ndisp or 128,
        block_size=args.block_size,
        use_lrc_median=args.lrc,
        max_width=args.max_width,
    )
    res = compute_sgbm_disparity(left, right, cfg)
    depth, note = estimate_pinhole_depth(res["disparity"], calib, scale_factor=res["scale_factor"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    col = colorize_disparity(res["disparity"], res["valid_mask"])
    imwrite_unicode(out_dir / "disparity_color.png", col)
    imwrite_unicode(out_dir / "valid_mask.png", (res["valid_mask"].astype(np.uint8) * 255))
    if depth is not None:
        d_col = colorize_disparity(depth, np.isfinite(depth))
        imwrite_unicode(out_dir / "depth_approx_color.png", d_col)
    print(
        f"[完成] 有效率={res['valid_ratio']*100:.2f}% | 视差均值={res['disp_mean']:.2f} px "
        f"| 耗时={res['runtime_ms']:.1f} ms | numDisparities={res['num_disparities']}"
    )
    print(f"[说明] {note}")
    print(f"[输出] {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SGBM 双目立体匹配基线与评测脚本")
    parser.add_argument("--benchmark", action="store_true", help="在 Middlebury v3 trainingQ 上运行 3 组配置评测")
    parser.add_argument("--mb-root", type=Path, default=DEFAULT_MB_ROOT)
    parser.add_argument("--out-metrics", type=Path, default=DEFAULT_OUT_METRICS)
    parser.add_argument("--left", type=str, help="单对推理左图路径")
    parser.add_argument("--right", type=str, help="单对推理右图路径")
    parser.add_argument("--calib", type=str, default=None, help="可选 calib.txt 标定文件")
    parser.add_argument("--num-disparities", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--lrc", action="store_true", help="开启左右一致性检查与 3×3 中值滤波")
    parser.add_argument("--max-width", type=int, default=None)
    parser.add_argument("--out", type=str, default=str(CODE_ROOT / "outputs" / "sgbm_single"))
    args = parser.parse_args()

    if args.benchmark or (not args.left and not args.right):
        run_middlebury_benchmark(args.mb_root, args.out_metrics)
    else:
        if not (args.left and args.right):
            parser.error("单对推理需要同时指定 --left 和 --right")
        _cli_single_pair(args)


if __name__ == "__main__":
    main()
