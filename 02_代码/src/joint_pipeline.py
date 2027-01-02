# -*- coding: utf-8 -*-
"""联合质量门控管道（严格遵循方案文档 §1 & §4）。

流程：
1. 输入左右图，做尺寸、通道与完整性检查（必要时等比例缩放）。
2. 拼接 6×128×128 张量送入 MinimalQualityCNN 输出异常概率 cnn_probability。
3. 三态联合决策：
   - 若 cnn_probability > quality_threshold -> "CNN 判定为异常，建议重新采集"（不输出深度）
   - 否则计算 SGBM 视差与 valid_mask：
     - 若 sgbm_valid_ratio < min_valid_ratio -> "视差有效区域过少，结果不可信"（不输出深度）
     - 否则 -> "允许进行视差或深度分析"（输出视差图、统计指标及可选针孔近似深度）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from io_utils import (
    imread_unicode,
    parse_calibration,
    save_json,
    split_scenes_by_family,
    find_stereo_pairs,
)
from minimal_quality_cnn import (
    DEGRADATION_CN,
    DEGRADATION_TYPES,
    MinimalQualityCNN,
    MinimalQualityCNNNumpy,
    apply_synthetic_degradation,
    pair_to_6ch_tensor,
)
from stereo_matching_demo import (
    SGBMConfig,
    compute_sgbm_disparity,
    estimate_pinhole_depth,
    round_num_disparities,
    validate_and_prepare_pair,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = CODE_ROOT / "outputs" / "models"
DEFAULT_METRICS = CODE_ROOT / "outputs" / "metrics"
DEFAULT_MB_ROOT = CODE_ROOT / "data" / "middlebury_v3" / "MiddEval3"
DEFAULT_REAL_MICRO = CODE_ROOT / "data" / "sample_preview" / "real_micro"


class JointQualityGatePipeline:
    """串联 MinimalQualityCNN 与 SGBM 的联合质量门控管道。"""

    def __init__(
        self,
        models_dir: Path = DEFAULT_MODELS,
        quality_threshold: Optional[float] = None,
        min_valid_ratio: Optional[float] = None,
        prefer_numpy: bool = False,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.pt_model = None
        self.np_model: Optional[MinimalQualityCNNNumpy] = None
        self.backend_name = "unavailable"
        self.quality_threshold = 0.50
        self.min_valid_ratio = 0.25
        self._load_cnn(prefer_numpy=prefer_numpy)
        if quality_threshold is not None:
            self.quality_threshold = float(quality_threshold)
        if min_valid_ratio is not None:
            self.min_valid_ratio = float(min_valid_ratio)

    def _load_cnn(self, prefer_numpy: bool = False) -> None:
        pt_path = self.models_dir / "minimal_quality_cnn.pt"
        npz_path = self.models_dir / "minimal_quality_cnn_weights.npz"
        if not prefer_numpy and torch is not None and pt_path.exists():
            ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
            net = MinimalQualityCNN(in_channels=int(ckpt.get("in_channels", 6)))
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.pt_model = net
            self.quality_threshold = float(ckpt.get("quality_threshold", 0.50))
            self.min_valid_ratio = float(ckpt.get("min_valid_ratio", 0.25))
            self.backend_name = "PyTorch (MinimalQualityCNN)"
        elif npz_path.exists():
            self.np_model = MinimalQualityCNNNumpy(npz_path)
            self.quality_threshold = self.np_model.quality_threshold
            self.min_valid_ratio = self.np_model.min_valid_ratio
            self.backend_name = "NumPy (Fused Conv-BN)"

    def predict_cnn_probability(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> float:
        x = pair_to_6ch_tensor(left_bgr, right_bgr)
        if self.pt_model is not None and torch is not None:
            with torch.no_grad():
                return float(torch.sigmoid(self.pt_model(torch.from_numpy(x)[None])).item())
        if self.np_model is not None:
            return self.np_model.predict_proba(x)
        raise RuntimeError("MinimalQualityCNN 模型权重尚未加载。")

    def run(
        self,
        left_img: np.ndarray,
        right_img: np.ndarray,
        sgbm_config: Optional[SGBMConfig] = None,
        calib: Optional[Dict[str, object]] = None,
        quality_threshold: Optional[float] = None,
        min_valid_ratio: Optional[float] = None,
        diagnostic_sgbm: bool = False,
    ) -> Dict[str, object]:
        """执行方案文档 §4 联合门控决策。"""
        q_thr = float(self.quality_threshold if quality_threshold is None else quality_threshold)
        v_thr = float(self.min_valid_ratio if min_valid_ratio is None else min_valid_ratio)

        l_bgr, r_bgr, scale = validate_and_prepare_pair(
            left_img, right_img, max_width=(sgbm_config.max_width if sgbm_config else None)
        )
        cnn_prob = self.predict_cnn_probability(l_bgr, r_bgr)

        if cnn_prob > q_thr:
            sgbm_res = compute_sgbm_disparity(l_bgr, r_bgr, sgbm_config) if diagnostic_sgbm else None
            return {
                "accepted": False,
                "decision_code": "cnn_reject",
                "status": "CNN 判定为异常，建议重新采集",
                "cnn_probability": cnn_prob,
                "quality_threshold": q_thr,
                "sgbm_valid_ratio": float(sgbm_res["overlap_valid_ratio"]) if sgbm_res is not None else None,
                "sgbm_full_valid_ratio": float(sgbm_res["valid_ratio"]) if sgbm_res is not None else None,
                "min_valid_ratio": v_thr,
                "disparity": sgbm_res["disparity"] if sgbm_res is not None else None,
                "valid_mask": sgbm_res["valid_mask"] if sgbm_res is not None else None,
                "depth": None,
                "depth_note": "CNN 判定当前图像对异常，已拦截深度输出。",
                "runtime_ms": float(sgbm_res["runtime_ms"]) if sgbm_res is not None else 0.0,
                "left_bgr": l_bgr,
                "right_bgr": r_bgr,
            }

        sgbm_res = compute_sgbm_disparity(l_bgr, r_bgr, sgbm_config)
        valid_ratio = float(sgbm_res["overlap_valid_ratio"])
        full_valid_ratio = float(sgbm_res["valid_ratio"])
        if valid_ratio < v_thr:
            return {
                "accepted": False,
                "decision_code": "sgbm_low_valid",
                "status": "视差有效区域过少，结果不可信",
                "cnn_probability": cnn_prob,
                "quality_threshold": q_thr,
                "sgbm_valid_ratio": valid_ratio,
                "sgbm_full_valid_ratio": full_valid_ratio,
                "min_valid_ratio": v_thr,
                "disparity": sgbm_res["disparity"],
                "valid_mask": sgbm_res["valid_mask"],
                "depth": None,
                "depth_note": "有效视差比例低于门控阈值，已拦截深度输出。",
                "runtime_ms": float(sgbm_res["runtime_ms"]),
                "disp_mean": float(sgbm_res["disp_mean"]),
                "disp_std": float(sgbm_res["disp_std"]),
                "left_bgr": l_bgr,
                "right_bgr": r_bgr,
            }

        depth, note = estimate_pinhole_depth(sgbm_res["disparity"], calib, scale_factor=scale)
        return {
            "accepted": True,
            "decision_code": "accepted",
            "status": "允许进行视差或深度分析",
            "cnn_probability": cnn_prob,
            "quality_threshold": q_thr,
            "sgbm_valid_ratio": valid_ratio,
            "sgbm_full_valid_ratio": full_valid_ratio,
            "min_valid_ratio": v_thr,
            "disparity": sgbm_res["disparity"],
            "valid_mask": sgbm_res["valid_mask"],
            "depth": depth,
            "depth_note": note,
            "runtime_ms": float(sgbm_res["runtime_ms"]),
            "disp_mean": float(sgbm_res["disp_mean"]),
            "disp_std": float(sgbm_res["disp_std"]),
            "left_bgr": l_bgr,
            "right_bgr": r_bgr,
        }


def run_joint_gate_evaluation(
    mb_root: Path = DEFAULT_MB_ROOT,
    real_micro_dir: Path = DEFAULT_REAL_MICRO,
    models_dir: Path = DEFAULT_MODELS,
    out_metrics_dir: Path = DEFAULT_METRICS,
) -> Dict[str, object]:
    """在 3 组独立测试场景（正常 + 6 类异常）与 3 组真实显微图上验证联合门控。"""
    pipe = JointQualityGatePipeline(models_dir=models_dir)
    pairs = find_stereo_pairs(mb_root, require_gt=True, subset_hint="trainingQ")
    test_pairs = split_scenes_by_family(pairs)["test"]

    rng = np.random.default_rng(2026)
    test_records: List[Dict[str, object]] = []
    for item in test_pairs:
        sid = str(item["scene_id"])
        left = imread_unicode(item["left_path"])
        right = imread_unicode(item["right_path"])
        calib = parse_calibration(item["calib_path"]) if item.get("calib_path") else None
        ndisp = round_num_disparities(float(calib.get("ndisp", 128.0)), image_width=left.shape[1]) if calib else 128
        cfg = SGBMConfig(num_disparities=ndisp, block_size=5)

        res_n = pipe.run(left, right, sgbm_config=cfg, calib=calib, diagnostic_sgbm=True)
        test_records.append({
            "scene_id": sid,
            "condition": "normal",
            "condition_cn": "正常可用",
            "cnn_probability": round(res_n["cnn_probability"], 4),
            "sgbm_valid_ratio_pct": round((res_n["sgbm_valid_ratio"] or 0.0) * 100.0, 2),
            "decision_code": res_n["decision_code"],
            "status": res_n["status"],
            "accepted": bool(res_n["accepted"]),
        })

        for kind in DEGRADATION_TYPES[1:]:
            la, ra = apply_synthetic_degradation(left, right, kind, rng)
            res_a = pipe.run(la, ra, sgbm_config=cfg, calib=calib, diagnostic_sgbm=True)
            test_records.append({
                "scene_id": sid,
                "condition": kind,
                "condition_cn": DEGRADATION_CN[kind],
                "cnn_probability": round(res_a["cnn_probability"], 4),
                "sgbm_valid_ratio_pct": round((res_a["sgbm_valid_ratio"] or 0.0) * 100.0, 2),
                "decision_code": res_a["decision_code"],
                "status": res_a["status"],
                "accepted": bool(res_a["accepted"]),
            })

    real_records: List[Dict[str, object]] = []
    real_cases = [
        ("aspergillus_p16", "曲霉菌丝（透射明场 · 小视差）"),
        ("paramecium_3d_p18", "草履虫（透射明场 · 生物单细胞）"),
        ("iron_pit_p17", "铁板凹坑（反射暗场 · 金属微缺陷）"),
    ]
    for folder, desc in real_cases:
        d = real_micro_dir / folder
        if not (d / "im0.png").exists():
            continue
        left = imread_unicode(d / "im0.png")
        right = imread_unicode(d / "im1.png")
        cfg = SGBMConfig(num_disparities=64, block_size=5, max_width=640)
        res = pipe.run(left, right, sgbm_config=cfg, calib=None, diagnostic_sgbm=True)
        # 计算左右图平均像素差，辅助说明实拍视差强度
        abs_diff = float(np.mean(np.abs(left.astype(np.float32) - right.astype(np.float32))))
        real_records.append({
            "case_id": folder,
            "description": desc,
            "image_size": f"{left.shape[1]}x{left.shape[0]}",
            "lr_mean_abs_diff": round(abs_diff, 3),
            "cnn_probability": round(res["cnn_probability"], 4),
            "sgbm_valid_ratio_pct": round((res["sgbm_valid_ratio"] or 0.0) * 100.0, 2),
            "sgbm_full_valid_ratio_pct": round((res["sgbm_full_valid_ratio"] or 0.0) * 100.0, 2),
            "disp_mean_px": round(float(np.nanmean(res["disparity"])), 2) if res["disparity"] is not None and np.any(np.isfinite(res["disparity"])) else None,
            "decision_code": res["decision_code"],
            "status": res["status"],
            "accepted": bool(res["accepted"]),
        })
        print(
            f"[真实显微] {folder:<18s} | 左右均差={abs_diff:5.2f} | CNN异常概率={res['cnn_probability']:.4f} "
            f"| 重叠有效={res['sgbm_valid_ratio']*100:5.1f}% (全图={res['sgbm_full_valid_ratio']*100:5.1f}%) | 判定={res['status']}"
        )

    n_norm_ok = sum(1 for r in test_records if r["condition"] == "normal" and r["accepted"])
    n_norm_tot = sum(1 for r in test_records if r["condition"] == "normal")
    n_abn_rej = sum(1 for r in test_records if r["condition"] != "normal" and not r["accepted"])
    n_abn_tot = sum(1 for r in test_records if r["condition"] != "normal")
    print(f"[联合门控] 独立测试集：正常放行 {n_norm_ok}/{n_norm_tot} | 异常拦截 {n_abn_rej}/{n_abn_tot}")

    payload = {
        "backend": pipe.backend_name,
        "quality_threshold": pipe.quality_threshold,
        "min_valid_ratio": pipe.min_valid_ratio,
        "threshold_note": "quality_threshold 来自合成数据集 5 折分组验证集，min_valid_ratio 为课程演示经验初值；均非真实显微标定最优值。",
        "real_micro_note": "3 组实拍显微双视图（透射曲霉菌丝、透射草履虫、反射铁板凹坑）提取自原始无标注演示图，经等尺寸裁剪、phaseCorrelate 整数行极线对齐与正视差方向统一，未修改亮度/色彩/对比度，且无微米绝对深度真值。第二道门控在可匹配重叠区 x >= numDisparities 统计有效率以消除左边界不可匹配死区偏差。",
        "test_summary": {
            "normal_accepted": n_norm_ok,
            "normal_total": n_norm_tot,
            "abnormal_rejected": n_abn_rej,
            "abnormal_total": n_abn_tot,
        },
        "middlebury_test_cases": test_records,
        "real_micro_cases": real_records,
    }
    save_json(out_metrics_dir / "joint_pipeline_eval.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="联合质量门控管道验证脚本")
    parser.add_argument("--eval", action="store_true", help="在测试场景与真实显微图上运行联合门控评估")
    parser.add_argument("--left", type=str, default=None)
    parser.add_argument("--right", type=str, default=None)
    parser.add_argument("--calib", type=str, default=None)
    parser.add_argument("--q-thr", type=float, default=None)
    parser.add_argument("--v-thr", type=float, default=None)
    args = parser.parse_args()

    if args.eval or (not args.left and not args.right):
        run_joint_gate_evaluation()
    else:
        pipe = JointQualityGatePipeline(quality_threshold=args.q_thr, min_valid_ratio=args.v_thr)
        left = imread_unicode(args.left)
        right = imread_unicode(args.right)
        calib = parse_calibration(args.calib) if args.calib else None
        res = pipe.run(left, right, sgbm_config=SGBMConfig(num_disparities=128, block_size=5), calib=calib)
        print(json.dumps({
            "status": res["status"],
            "accepted": res["accepted"],
            "cnn_probability": round(res["cnn_probability"], 4),
            "quality_threshold": res["quality_threshold"],
            "sgbm_valid_ratio": res["sgbm_valid_ratio"],
            "min_valid_ratio": res["min_valid_ratio"],
            "depth_note": res["depth_note"],
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
