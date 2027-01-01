# -*- coding: utf-8 -*-
"""模块 2：最小 CNN 帧质量分类器（MinimalQualityCNN）。

严格遵循方案文档《SGBM 与最小 CNN 质量分类方案介绍》§3：
1. 网络结构（~24,385 参数）：
   6×128×128 输入（左右 RGB 图沿通道维拼接）
   -> Conv(6,16,3,s=2,p=1)+BN+ReLU   (16×64×64)
   -> Conv(16,32,3,s=2,p=1)+BN+ReLU  (32×32×32)
   -> Conv(32,64,3,s=2,p=1)+BN+ReLU  (64×16×16)
   -> AdaptiveAvgPool2d(1)           (64×1×1)
   -> Flatten -> Dropout(0.2) -> Linear(64, 1)
   输出异常 logit，经 Sigmoid 得到异常概率。
2. 合成退化标签（明确注明为程序生成的合成标签，非真实故障标注）：
   基于 Middlebury v3 15 场景（归并为 12 个唯一物理场景族）构造 450 对样本：
   270 正常（含轻度合法扰动）+ 180 异常（6 类退化各 30 对，1.5:1 类别不平衡）。
3. 严格按 family_id 执行 5 折 StratifiedGroupKFold × 3 随机种子（42, 2025, 2026）。
4. 对比 3 组基线：
   - MinimalQualityCNN (6通道双目)
   - MinimalQualityCNN-LeftOnly (3通道单目消融)
   - RuleBaseline (SGBM valid_ratio < 0.10)
5. 提供 Conv+BN 数学等价融合 NumPy 推理类，供免 PyTorch 离线桌面端调用。
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]

try:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:
    accuracy_score = average_precision_score = confusion_matrix = None  # type: ignore[assignment]
    f1_score = precision_recall_curve = precision_score = None  # type: ignore[assignment]
    recall_score = roc_auc_score = roc_curve = StratifiedGroupKFold = None  # type: ignore[assignment]

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    TensorDataset = None  # type: ignore[assignment]

from io_utils import (
    canonical_scene_family,
    find_stereo_pairs,
    imread_unicode,
    save_json,
)
from stereo_matching_demo import SGBMConfig, compute_sgbm_disparity

CODE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MB_ROOT = CODE_ROOT / "data" / "middlebury_v3" / "MiddEval3"
DEFAULT_OUT_METRICS = CODE_ROOT / "outputs" / "metrics"
DEFAULT_OUT_MODELS = CODE_ROOT / "outputs" / "models"

IMG_SIZE = 128

DEGRADATION_TYPES = [
    "normal",
    "underexposed",
    "overexposed",
    "gaussian_blur",
    "misaligned",
    "exposure_imbalance",
    "mixed_crosstalk",
]

DEGRADATION_CN = {
    "normal": "正常可用",
    "underexposed": "欠曝/暗帧",
    "overexposed": "过曝饱和",
    "gaussian_blur": "高斯模糊",
    "misaligned": "图像错帧",
    "exposure_imbalance": "曝光失衡",
    "mixed_crosstalk": "串扰/混合退化",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ 预处理与网络定义
def pair_to_6ch_tensor(left_bgr: np.ndarray, right_bgr: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """将左右 BGR 图缩放到 size×size RGB 并沿通道维拼接为 (6, H, W) float32 [0,1]。"""
    l_rgb = cv2.cvtColor(cv2.resize(left_bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    r_rgb = cv2.cvtColor(cv2.resize(right_bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    cat = np.concatenate([l_rgb, r_rgb], axis=2).astype(np.float32) / 255.0
    return np.transpose(cat, (2, 0, 1))


if nn is not None:
    class MinimalQualityCNN(nn.Module):
        """方案文档 §3.5 最小 CNN 二分类质量门控网络（约 2.4 万参数）。"""

        def __init__(self, in_channels: int = 6) -> None:
            super().__init__()
            self.in_channels = in_channels
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.2),
                nn.Linear(64, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.features(x)
            return self.classifier(feat).squeeze(-1)


def count_parameters(model: object) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _fuse_conv_bn(conv: "nn.Conv2d", bn: "nn.BatchNorm2d") -> Tuple[np.ndarray, np.ndarray]:
    """将 Conv2d 与 BatchNorm2d 融合为等价权重 (W, b)。"""
    w = conv.weight.detach().cpu().numpy().astype(np.float32)
    b = (
        conv.bias.detach().cpu().numpy().astype(np.float32)
        if conv.bias is not None
        else np.zeros(w.shape[0], dtype=np.float32)
    )
    gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
    beta = bn.bias.detach().cpu().numpy().astype(np.float32)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    var = bn.running_var.detach().cpu().numpy().astype(np.float32)
    eps = float(bn.eps)
    inv_std = gamma / np.sqrt(var + eps)
    w_fused = w * inv_std.reshape(-1, 1, 1, 1)
    b_fused = (b - mean) * inv_std + beta
    return w_fused, b_fused


def export_fused_numpy_weights(
    model: "MinimalQualityCNN",
    out_path: Path,
    quality_threshold: float,
    min_valid_ratio: float,
) -> Path:
    """导出 Conv+BN 融合后的轻量 NumPy 权重包（供无 PyTorch 便携客户端使用）。"""
    model.eval()
    w1, b1 = _fuse_conv_bn(model.features[0], model.features[1])
    w2, b2 = _fuse_conv_bn(model.features[3], model.features[4])
    w3, b3 = _fuse_conv_bn(model.features[6], model.features[7])
    lin = model.classifier[2]
    wl = lin.weight.detach().cpu().numpy().astype(np.float32)
    bl = lin.bias.detach().cpu().numpy().astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3,
        wl=wl, bl=bl,
        quality_threshold=np.array([quality_threshold], dtype=np.float32),
        min_valid_ratio=np.array([min_valid_ratio], dtype=np.float32),
    )
    return out_path


class MinimalQualityCNNNumpy:
    """纯 NumPy 等价前向推理器（stride=2, kernel=3, padding=1, zero-pad）。"""

    def __init__(self, weights_path: Path) -> None:
        data = np.load(weights_path)
        self.w1, self.b1 = data["w1"], data["b1"]
        self.w2, self.b2 = data["w2"], data["b2"]
        self.w3, self.b3 = data["w3"], data["b3"]
        self.wl, self.bl = data["wl"], data["bl"]
        self.quality_threshold = float(data["quality_threshold"][0])
        self.min_valid_ratio = float(data["min_valid_ratio"][0])

    @staticmethod
    def _conv3x3_s2_p1_relu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        # x: (C_in, H, W), w: (C_out, C_in, 3, 3)
        c_in, h, wd = x.shape
        x_pad = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
        oh = (h + 2 - 3) // 2 + 1
        ow = (wd + 2 - 3) // 2 + 1
        # 构建 im2col 矩阵: (C_in*9, oh*ow)
        cols = np.empty((c_in, 3, 3, oh, ow), dtype=np.float32)
        for dy in range(3):
            for dx in range(3):
                cols[:, dy, dx, :, :] = x_pad[:, dy : dy + 2 * oh : 2, dx : dx + 2 * ow : 2]
        cols_2d = cols.reshape(c_in * 9, oh * ow)
        w_2d = w.reshape(w.shape[0], c_in * 9)
        y = (w_2d @ cols_2d + b[:, None]).reshape(w.shape[0], oh, ow)
        return np.maximum(y, 0.0)

    def predict_logit(self, x_6ch: np.ndarray) -> float:
        h = self._conv3x3_s2_p1_relu(x_6ch.astype(np.float32), self.w1, self.b1)
        h = self._conv3x3_s2_p1_relu(h, self.w2, self.b2)
        h = self._conv3x3_s2_p1_relu(h, self.w3, self.b3)
        gap = h.mean(axis=(1, 2))
        return float((self.wl @ gap + self.bl)[0])

    def predict_proba(self, x_6ch: np.ndarray) -> float:
        logit = self.predict_logit(x_6ch)
        if logit >= 0:
            return float(1.0 / (1.0 + np.exp(-logit)))
        ez = float(np.exp(logit))
        return float(ez / (1.0 + ez))

    def predict_pair(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> float:
        return self.predict_proba(pair_to_6ch_tensor(left_bgr, right_bgr))


# ------------------------------------------------------------------ 合成退化样本构造（文档 §3.2）
def apply_normal_perturbation(
    left: np.ndarray,
    right: np.ndarray,
    idx: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """合法轻微采集扰动（不破坏成像可用性）。"""
    if idx == 0:
        return left.copy(), right.copy()
    l = left.astype(np.float32)
    r = right.astype(np.float32)
    h, w = l.shape[:2]
    mode = idx % 4
    if mode == 1:
        gain = float(rng.uniform(0.88, 1.12))
        gamma = float(rng.uniform(0.90, 1.12))
        l = np.clip((l / 255.0) ** gamma * 255.0 * gain, 0, 255)
        r = np.clip((r / 255.0) ** gamma * 255.0 * gain, 0, 255)
    elif mode == 2:
        sigma = float(rng.uniform(1.0, 4.0))
        l = np.clip(l + rng.normal(0.0, sigma, l.shape), 0, 255)
        r = np.clip(r + rng.normal(0.0, sigma, r.shape), 0, 255)
    elif mode == 3:
        frac = float(rng.uniform(0.84, 0.94))
        ch, cw = int(h * frac), int(w * frac)
        y0 = int(rng.integers(0, max(1, h - ch)))
        x0 = int(rng.integers(0, max(1, w - cw)))
        l = cv2.resize(l[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
        r = cv2.resize(r[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bias = float(rng.uniform(-6.0, 6.0))
        gain = float(rng.uniform(0.95, 1.05))
        l = np.clip(l * gain + bias, 0, 255)
        r = np.clip(r * gain + bias, 0, 255)
    return l.astype(np.uint8), r.astype(np.uint8)


def apply_synthetic_degradation(
    left: np.ndarray,
    right: np.ndarray,
    kind: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """按文档 §3.2 构造 6 类人工合成退化样本（缩放至 128×128 后仍保留明确判别特征）。"""
    l = left.astype(np.float32)
    r = right.astype(np.float32)
    h, w = l.shape[:2]

    if kind == "underexposed":
        gain = float(rng.uniform(0.08, 0.30))
        bias = float(rng.uniform(0.0, 10.0))
        l = np.clip(l * gain + bias + rng.normal(0, 1.5, l.shape), 0, 255)
        r = np.clip(r * gain + bias + rng.normal(0, 1.5, r.shape), 0, 255)
    elif kind == "overexposed":
        gain = float(rng.uniform(1.85, 2.75))
        bias = float(rng.uniform(35.0, 75.0))
        l = np.clip(l * gain + bias, 0, 255)
        r = np.clip(r * gain + bias, 0, 255)
    elif kind == "gaussian_blur":
        sigma = float(rng.uniform(0.015, 0.030) * max(h, w))
        sigma = max(sigma, 4.5)
        k = int(max(9, (int(sigma * 3) * 2) + 1))
        l = cv2.GaussianBlur(l, (k, k), sigmaX=sigma, sigmaY=sigma)
        r = cv2.GaussianBlur(r, (k, k), sigmaX=sigma, sigmaY=sigma)
    elif kind == "misaligned":
        dx = int(rng.choice([-1, 1]) * rng.integers(max(18, int(w * 0.08)), max(36, int(w * 0.16))))
        dy = int(rng.choice([-1, 1]) * rng.integers(max(16, int(h * 0.08)), max(32, int(h * 0.16))))
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        r = cv2.warpAffine(r, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    elif kind == "exposure_imbalance":
        hi = float(rng.uniform(1.45, 1.95))
        lo = float(rng.uniform(0.38, 0.65))
        if rng.random() < 0.5:
            l = np.clip(l * hi + 14.0, 0, 255)
            r = np.clip(r * lo, 0, 255)
        else:
            l = np.clip(l * lo, 0, 255)
            r = np.clip(r * hi + 14.0, 0, 255)
    elif kind == "mixed_crosstalk":
        eps = float(rng.uniform(0.28, 0.45))
        ln = (1.0 - eps) * l + eps * r
        rn = (1.0 - eps) * r + eps * l
        sigma = float(rng.uniform(0.008, 0.016) * max(h, w))
        k = int(max(5, (int(sigma * 2.5) * 2) + 1))
        l = np.clip(cv2.GaussianBlur(ln, (k, k), sigma) * float(rng.uniform(0.75, 1.25)), 0, 255)
        r = np.clip(cv2.GaussianBlur(rn, (k, k), sigma) * float(rng.uniform(0.75, 1.25)), 0, 255)
    else:
        raise ValueError(f"未知退化类型：{kind}")

    return l.astype(np.uint8), r.astype(np.uint8)


def build_synthetic_dataset(
    mb_root: Path = DEFAULT_MB_ROOT,
    seed: int = 42,
    compute_sgbm_rule: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """构建 450 对合成质量标签数据集（270 正常 / 180 异常，12 物理场景族）。"""
    pairs = find_stereo_pairs(mb_root, require_gt=True, subset_hint="trainingQ")
    if not pairs:
        raise FileNotFoundError(f"未找到 Middlebury v3 trainingQ 数据：{mb_root}")

    rng = np.random.default_rng(seed)
    tensors: List[np.ndarray] = []
    labels: List[int] = []
    groups: List[str] = []
    rows: List[Dict[str, object]] = []
    abn_kinds = DEGRADATION_TYPES[1:]

    for item in pairs:
        sid = str(item["scene_id"])
        fam = canonical_scene_family(sid)
        left_bgr = imread_unicode(item["left_path"])
        right_bgr = imread_unicode(item["right_path"])
        if left_bgr is None or right_bgr is None:
            continue

        # 18 个正常样本（原图 + 合法微扰）
        for v in range(18):
            ln, rn = apply_normal_perturbation(left_bgr, right_bgr, v, rng)
            tensors.append(pair_to_6ch_tensor(ln, rn))
            labels.append(0)
            groups.append(fam)
            vr = float("nan")
            if compute_sgbm_rule:
                vr = float(compute_sgbm_disparity(ln, rn, SGBMConfig(num_disparities=64, max_width=320))["valid_ratio"])
            rows.append({
                "scene_id": sid, "family_id": fam, "label": 0,
                "degradation": "normal", "sgbm_valid_ratio": vr, "label_source": "synthetic",
            })

        # 12 个异常样本（6 类退化 × 2）
        for kind in abn_kinds:
            for _ in range(2):
                la, ra = apply_synthetic_degradation(left_bgr, right_bgr, kind, rng)
                tensors.append(pair_to_6ch_tensor(la, ra))
                labels.append(1)
                groups.append(fam)
                vr = float("nan")
                if compute_sgbm_rule:
                    vr = float(compute_sgbm_disparity(la, ra, SGBMConfig(num_disparities=64, max_width=320))["valid_ratio"])
                rows.append({
                    "scene_id": sid, "family_id": fam, "label": 1,
                    "degradation": kind, "sgbm_valid_ratio": vr, "label_source": "synthetic",
                })

    X = np.stack(tensors, axis=0).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups, dtype=str)
    meta = pd.DataFrame(rows)
    return X, y, g, meta


# ------------------------------------------------------------------ 训练、分组交叉验证与阈值选择
def _augment_batch(xb: "torch.Tensor", in_channels: int) -> "torch.Tensor":
    """保几何对称增强：同步垂直翻转，或左右图互换 + 同步水平翻转（仅训练期）。"""
    out = xb.clone()
    bsz = out.shape[0]
    for i in range(bsz):
        if random.random() < 0.5:
            out[i] = torch.flip(out[i], dims=[1])
        if in_channels == 6 and random.random() < 0.35:
            # 水平翻转并互换左右图以维持视差几何方向
            l = torch.flip(out[i, :3], dims=[2])
            r = torch.flip(out[i, 3:], dims=[2])
            out[i, :3] = r
            out[i, 3:] = l
    return out


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= thr).astype(int)
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5,
    }


def _select_threshold(y_true: np.ndarray, y_prob: np.ndarray, min_precision: float = 0.85) -> Tuple[float, Dict[str, object]]:
    """在验证集 OOF 概率上选择偏重异常召回率的工作阈值（漏检代价高于误报）。"""
    grid = np.linspace(0.10, 0.85, 76)
    curve = []
    best_thr = 0.50
    best_score = -1.0
    for t in grid:
        yp = (y_prob >= t).astype(int)
        prec = float(precision_score(y_true, yp, zero_division=0))
        rec = float(recall_score(y_true, yp, zero_division=0))
        f1 = float(f1_score(y_true, yp, zero_division=0))
        f2 = float((5 * prec * rec) / max(4 * prec + rec, 1e-8))
        curve.append({"thr": float(t), "precision": prec, "recall": rec, "f1": f1, "f2": f2})
        if prec >= min_precision and (f2 > best_score or (abs(f2 - best_score) < 1e-6 and rec > 0)):
            best_score = f2
            best_thr = float(t)
    if best_score < 0:
        best_item = max(curve, key=lambda d: d["f1"])
        best_thr = float(best_item["thr"])
    return round(best_thr, 3), {"grid": curve, "criterion": f"max F2 subject to precision >= {min_precision:.2f}"}


def _train_single_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    in_channels: int,
    seed: int,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Tuple[np.ndarray, List[float], List[float], Dict[str, "torch.Tensor"]]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MinimalQualityCNN(in_channels=in_channels).to(device)
    n_neg = float(np.sum(y_tr == 0))
    n_pos = float(max(np.sum(y_tr == 1), 1))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    drop_last = (len(X_tr) % batch_size == 1) and (len(X_tr) > batch_size)
    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32)))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=drop_last)

    x_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va.astype(np.float32)).to(device)

    tr_losses: List[float] = []
    va_losses: List[float] = []
    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    best_probs = np.zeros(len(y_va), dtype=np.float32)

    for _ in range(epochs):
        model.train()
        running = 0.0
        n_seen = 0
        for xb, yb in dl_tr:
            xb = _augment_batch(xb, in_channels=in_channels).to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * xb.shape[0]
            n_seen += xb.shape[0]
        scheduler.step()
        tr_losses.append(running / max(n_seen, 1))

        model.eval()
        with torch.no_grad():
            va_logits = model(x_va_t)
            va_loss = float(criterion(va_logits, y_va_t).item())
            va_probs = torch.sigmoid(va_logits).cpu().numpy()
        va_losses.append(va_loss)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_probs = va_probs

    return best_probs, tr_losses, va_losses, best_state


def _train_final_model(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
    epochs: int = 55,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> "MinimalQualityCNN":
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MinimalQualityCNN(in_channels=6).to(device)
    n_neg = float(np.sum(y == 0))
    n_pos = float(max(np.sum(y == 1), 1))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    drop_last = (len(X) % batch_size == 1) and (len(X) > batch_size)
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.float32)))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=drop_last)

    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            xb = _augment_batch(xb, in_channels=6).to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    return model.cpu()


def train_and_evaluate(
    mb_root: Path = DEFAULT_MB_ROOT,
    out_metrics_dir: Path = DEFAULT_OUT_METRICS,
    out_models_dir: Path = DEFAULT_OUT_MODELS,
    seeds: Tuple[int, ...] = (42, 2025, 2026),
    epochs: int = 50,
    min_valid_ratio: float = 0.25,
) -> Dict[str, object]:
    """执行 5 折 StratifiedGroupKFold × 3 种子交叉验证、消融对比、阈值选择与模型导出。"""
    if torch is None:
        raise RuntimeError("训练需要 PyTorch 环境。")
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    out_models_dir.mkdir(parents=True, exist_ok=True)

    print("[最小 CNN] 构建合成退化质量数据集（450 对，12 个物理场景族）...")
    X6, y, groups, meta = build_synthetic_dataset(mb_root, seed=42, compute_sgbm_rule=True)
    X3 = X6[:, :3, :, :].copy()
    n_params_6 = count_parameters(MinimalQualityCNN(in_channels=6))
    n_params_3 = count_parameters(MinimalQualityCNN(in_channels=3))
    print(
        f"[最小 CNN] 样本={len(y)} (正常={int(np.sum(y==0))}, 异常={int(np.sum(y==1))}) "
        f"| 场景族={len(np.unique(groups))} | pos_weight={float(np.sum(y==0)/np.sum(y==1)):.2f} "
        f"| 参数量={n_params_6}"
    )

    # RuleBaseline: SGBM valid_ratio < 0.10
    vr = meta["sgbm_valid_ratio"].fillna(0.0).values.astype(np.float32)
    rule_prob = np.clip((0.35 - vr) / 0.35, 0.0, 1.0)
    rule_bin_pred = (vr < 0.10).astype(int)
    rule_metrics = {
        "threshold": 0.10,
        "accuracy": float(accuracy_score(y, rule_bin_pred)),
        "precision": float(precision_score(y, rule_bin_pred, zero_division=0)),
        "recall": float(recall_score(y, rule_bin_pred, zero_division=0)),
        "f1": float(f1_score(y, rule_bin_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, rule_prob)),
        "pr_auc": float(average_precision_score(y, rule_prob)),
    }

    variants = [
        ("MinimalQualityCNN (6通道双目)", X6, 6, n_params_6),
        ("MinimalQualityCNN-LeftOnly (3通道单目)", X3, 3, n_params_3),
    ]
    summary_table: List[Dict[str, object]] = []
    primary_oof: Optional[np.ndarray] = None
    left_oof: Optional[np.ndarray] = None
    primary_curves: Dict[str, List[float]] = {}

    for name, X_in, in_ch, n_p in variants:
        seed_metrics_05: List[Dict[str, float]] = []
        oof_accum = np.zeros(len(y), dtype=np.float32)
        tr_curve_all: List[List[float]] = []
        va_curve_all: List[List[float]] = []

        for seed in seeds:
            sgkf = StratifiedGroupKFold(n_splits=5)
            oof = np.zeros(len(y), dtype=np.float32)
            for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_in, y, groups)):
                probs, trl, val, _ = _train_single_fold(
                    X_in[tr_idx], y[tr_idx], X_in[va_idx], y[va_idx],
                    in_channels=in_ch, seed=seed + fold * 13, epochs=epochs,
                )
                oof[va_idx] = probs
                if seed == seeds[0]:
                    tr_curve_all.append(trl)
                    va_curve_all.append(val)
            oof_accum += oof / len(seeds)
            seed_metrics_05.append(_compute_metrics(y, oof, thr=0.50))

        def _ms(key: str) -> Tuple[float, float]:
            vals = [m[key] for m in seed_metrics_05]
            return float(np.mean(vals)), float(np.std(vals))

        auc_m, auc_s = _ms("roc_auc")
        pr_m, pr_s = _ms("pr_auc")
        acc_m, acc_s = _ms("accuracy")
        prec_m, _ = _ms("precision")
        rec_m, _ = _ms("recall")
        f1_m, f1_s = _ms("f1")

        summary_table.append({
            "model": name,
            "in_channels": in_ch,
            "params": int(n_p),
            "threshold": 0.50,
            "roc_auc_mean": auc_m,
            "roc_auc_std": auc_s,
            "pr_auc_mean": pr_m,
            "pr_auc_std": pr_s,
            "accuracy_mean": acc_m,
            "accuracy_std": acc_s,
            "precision_mean": prec_m,
            "recall_mean": rec_m,
            "f1_mean": f1_m,
            "f1_std": f1_s,
        })
        print(
            f"[CV] {name:<36s} | AUC={auc_m:.4f}±{auc_s:.4f} | PR-AUC={pr_m:.4f} "
            f"| Acc={acc_m*100:.1f}% | Rec={rec_m*100:.1f}% | F1={f1_m:.4f}"
        )

        if in_ch == 6:
            primary_oof = oof_accum
            primary_curves = {
                "train_loss_mean": np.mean(tr_curve_all, axis=0).tolist(),
                "val_loss_mean": np.mean(va_curve_all, axis=0).tolist(),
            }
        else:
            left_oof = oof_accum

    summary_table.append({
        "model": "RuleBaseline (valid_ratio < 0.10)",
        "in_channels": 0,
        "params": 0,
        "threshold": 0.10,
        "roc_auc_mean": rule_metrics["roc_auc"],
        "roc_auc_std": 0.0,
        "pr_auc_mean": rule_metrics["pr_auc"],
        "pr_auc_std": 0.0,
        "accuracy_mean": rule_metrics["accuracy"],
        "accuracy_std": 0.0,
        "precision_mean": rule_metrics["precision"],
        "recall_mean": rule_metrics["recall"],
        "f1_mean": rule_metrics["f1"],
        "f1_std": 0.0,
    })
    print(
        f"[CV] {'RuleBaseline (valid_ratio < 0.10)':<36s} | AUC={rule_metrics['roc_auc']:.4f} "
        f"| Acc={rule_metrics['accuracy']*100:.1f}% | Rec={rule_metrics['recall']*100:.1f}% | F1={rule_metrics['f1']:.4f}"
    )

    assert primary_oof is not None and left_oof is not None
    opt_thr, thr_info = _select_threshold(y, primary_oof, min_precision=0.88)
    metrics_05 = _compute_metrics(y, primary_oof, thr=0.50)
    metrics_opt = _compute_metrics(y, primary_oof, thr=opt_thr)
    cm_05 = confusion_matrix(y, (primary_oof >= 0.50).astype(int)).tolist()
    cm_opt = confusion_matrix(y, (primary_oof >= opt_thr).astype(int)).tolist()

    # 细分 6 类合成退化的召回率（对比默认 0.50 与选定阈值 opt_thr，及 3 通道单目消融）
    per_deg_recall: Dict[str, Dict[str, float]] = {}
    for deg in DEGRADATION_TYPES[1:]:
        mask = meta["degradation"].values == deg
        per_deg_recall[deg] = {
            "name_cn": DEGRADATION_CN[deg],
            "count": int(np.sum(mask)),
            "cnn6_recall_05": float(np.mean(primary_oof[mask] >= 0.50)),
            "cnn6_recall_opt": float(np.mean(primary_oof[mask] >= opt_thr)),
            "cnn3_recall_05": float(np.mean(left_oof[mask] >= 0.50)),
            "cnn6_prob_mean": float(np.mean(primary_oof[mask])),
            "cnn3_prob_mean": float(np.mean(left_oof[mask])),
        }
        print(
            f"  - {DEGRADATION_CN[deg]:<10s} (n={int(np.sum(mask))}): "
            f"6ch@{opt_thr:.2f}={per_deg_recall[deg]['cnn6_recall_opt']*100:.1f}% "
            f"| 6ch@0.50={per_deg_recall[deg]['cnn6_recall_05']*100:.1f}% "
            f"| 3ch@0.50={per_deg_recall[deg]['cnn3_recall_05']*100:.1f}%"
        )

    # 正常样本误报率
    norm_mask = y == 0
    normal_fp_rate_opt = float(np.mean(primary_oof[norm_mask] >= opt_thr))

    # ROC / PR 曲线数据点
    def _curve_pts(probs: np.ndarray) -> Dict[str, List[float]]:
        fpr, tpr, _ = roc_curve(y, probs)
        prec, rec, _ = precision_recall_curve(y, probs)
        return {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "precision": prec.tolist(),
            "recall": rec.tolist(),
        }

    # 训练并导出最终全量部署模型（+ Conv-BN 融合 NumPy 权重）
    final_model = _train_final_model(X6, y, seed=42, epochs=55)
    pt_path = out_models_dir / "minimal_quality_cnn.pt"
    torch.save({
        "state_dict": final_model.state_dict(),
        "in_channels": 6,
        "img_size": IMG_SIZE,
        "params": n_params_6,
        "quality_threshold": opt_thr,
        "min_valid_ratio": min_valid_ratio,
        "label_source": "synthetic_degradations_on_middlebury_v3",
    }, pt_path)

    npz_path = export_fused_numpy_weights(
        final_model,
        out_models_dir / "minimal_quality_cnn_weights.npz",
        quality_threshold=opt_thr,
        min_valid_ratio=min_valid_ratio,
    )
    # 校验 NumPy 融合权重与 PyTorch 输出一致性
    np_net = MinimalQualityCNNNumpy(npz_path)
    sample_idx = np.linspace(0, len(X6) - 1, 10, dtype=int)
    max_diff = 0.0
    with torch.no_grad():
        for si in sample_idx:
            pt_p = float(torch.sigmoid(final_model(torch.from_numpy(X6[si : si + 1]))).item())
            np_p = np_net.predict_proba(X6[si])
            max_diff = max(max_diff, abs(pt_p - np_p))
    print(f"[导出] {pt_path.name} / {npz_path.name} | PyTorch-NumPy 最大概率差={max_diff:.2e}")

    payload = {
        "model_architecture": "MinimalQualityCNN (3x Conv2d-BN-ReLU + GAP + Dropout(0.2) + Linear(64,1))",
        "params_6ch": int(n_params_6),
        "params_3ch": int(n_params_3),
        "dataset": {
            "source": "Middlebury v3 trainingQ (15 scenes, 12 physical families)",
            "label_source": "program-generated synthetic labels (not real microscope fault labels)",
            "total_samples": int(len(y)),
            "normal_count": int(np.sum(y == 0)),
            "abnormal_count": int(np.sum(y == 1)),
            "pos_weight": round(float(np.sum(y == 0) / np.sum(y == 1)), 4),
            "cv_protocol": "5-fold StratifiedGroupKFold by family_id x 3 seeds (42, 2025, 2026)",
        },
        "training_config": {
            "input_size": f"6x{IMG_SIZE}x{IMG_SIZE}",
            "optimizer": "Adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "epochs": epochs,
            "batch_size": 32,
            "loss": "BCEWithLogitsLoss(pos_weight=n_neg/n_pos)",
            "scheduler": "CosineAnnealingLR",
        },
        "summary_table": summary_table,
        "selected_threshold": float(opt_thr),
        "min_valid_ratio": float(min_valid_ratio),
        "threshold_selection_note": thr_info["criterion"],
        "metrics_at_default_050": metrics_05,
        "metrics_at_selected_thr": metrics_opt,
        "normal_false_positive_rate_opt": normal_fp_rate_opt,
        "confusion_matrix_050": cm_05,
        "confusion_matrix_opt": cm_opt,
        "per_degradation_recall": per_deg_recall,
        "loss_curves": primary_curves,
        "threshold_grid": thr_info["grid"],
        "curves": {
            "cnn6": _curve_pts(primary_oof),
            "cnn3": _curve_pts(left_oof),
            "rule": _curve_pts(rule_prob),
        },
        "numpy_export_max_prob_diff": float(max_diff),
    }
    meta.to_csv(out_metrics_dir / "synthetic_quality_manifest.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary_table).to_csv(out_metrics_dir / "cnn_quality_cv.csv", index=False, encoding="utf-8-sig")
    save_json(out_metrics_dir / "cnn_quality_cv.json", payload)
    return payload


def predict_single_pair(
    left_path: str,
    right_path: str,
    weights_path: Path = DEFAULT_OUT_MODELS / "minimal_quality_cnn.pt",
) -> Dict[str, object]:
    left = imread_unicode(left_path)
    right = imread_unicode(right_path)
    if left is None or right is None:
        raise FileNotFoundError("无法读取左右图像。")
    npz_path = weights_path.with_name("minimal_quality_cnn_weights.npz")
    if torch is not None and weights_path.exists():
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        model = MinimalQualityCNN(in_channels=int(ckpt.get("in_channels", 6)))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        thr = float(ckpt.get("quality_threshold", 0.5))
        xt = torch.from_numpy(pair_to_6ch_tensor(left, right))[None]
        with torch.no_grad():
            prob = float(torch.sigmoid(model(xt)).item())
    elif npz_path.exists():
        np_net = MinimalQualityCNNNumpy(npz_path)
        thr = np_net.quality_threshold
        prob = np_net.predict_pair(left, right)
    else:
        raise FileNotFoundError(f"未找到模型权重：{weights_path} 或 {npz_path}")

    label = "异常（建议重采）" if prob > thr else "正常"
    print(f"[推理] 异常概率={prob:.4f} | 阈值={thr:.3f} | 判定={label}")
    return {"abnormal_prob": prob, "threshold": thr, "is_abnormal": prob > thr, "label": label}


def main() -> None:
    parser = argparse.ArgumentParser(description="最小 CNN 帧质量分类训练与推理脚本")
    parser.add_argument("--train", action="store_true", help="构建合成数据集、执行 5 折分组 CV 并导出模型")
    parser.add_argument("--mb-root", type=Path, default=DEFAULT_MB_ROOT)
    parser.add_argument("--out-metrics", type=Path, default=DEFAULT_OUT_METRICS)
    parser.add_argument("--out-models", type=Path, default=DEFAULT_OUT_MODELS)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--left", type=str, default=None)
    parser.add_argument("--right", type=str, default=None)
    args = parser.parse_args()

    if args.train or (not args.left and not args.right):
        train_and_evaluate(args.mb_root, args.out_metrics, args.out_models, epochs=args.epochs)
    else:
        if not (args.left and args.right):
            parser.error("单图推理需要同时指定 --left 和 --right")
        predict_single_pair(args.left, args.right, args.out_models / "minimal_quality_cnn.pt")


if __name__ == "__main__":
    main()
