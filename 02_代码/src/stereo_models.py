# -*- coding: utf-8 -*-
"""模块 3：四代递进深度立体匹配网络架构（PolarStereo-MicroNet 家族）。

彻底修复参考草稿中 feature_stride=8 误按 4 还原的致命尺度错误：
- 所有模型严格统一 `feature_stride = 4`（仅 2 次 stride=2 下采样，forward 内强制断言尺寸）。
- 推理封装 `infer_padded` 自动 padding 至 16 的倍数并在输出后精确裁剪回原生 `(H, W)`。

四代递进模型：
- M1 `Corr3DStereo`       ：经典 3D 相关代价体 CNN + 3D 沙漏聚合 + Soft-Argmin（Smooth L1）
- M2 `Polar2DUncNet`      ：LightStereo 启发 2D 分组相关代价体 + 聚焦梯度感知支路 + 异方差 Laplace NLL 不确定度头
- M3 `Polar2DGRU`         ：M2 + 4 步 ConvGRU 循环视差细化模块（第 9 章核心亮点），输出完整迭代序列
- M4 `PolarStereoMicroNet`：轻量化高速 2 步学生网络（用于教师蒸馏 + 光度 SSIM 自监督 + ONNX 导出，目标 ≥30–60 pairs/s）
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_act(
    in_ch: int,
    out_ch: int,
    k: int = 3,
    s: int = 1,
    p: int = 1,
    groups: int = 1,
    act: str = "silu",
) -> nn.Sequential:
    act_layer: nn.Module
    if act == "gelu":
        act_layer = nn.GELU()
    elif act == "lrelu":
        act_layer = nn.LeakyReLU(0.1, inplace=True)
    elif act == "relu":
        act_layer = nn.ReLU(inplace=True)
    else:
        act_layer = nn.SiLU(inplace=True)
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, groups=groups, bias=False),
        nn.BatchNorm2d(out_ch),
        act_layer,
    )


class Conv2dResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            conv_bn_act(ch, ch, 3, 1, 1, act="silu"),
            nn.Conv2d(ch, ch, 3, 1, dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class FeatureEncoderS4(nn.Module):
    """严格 1/4 尺度（feature_stride=4）轻量多尺度共享特征编码器。"""

    def __init__(self, out_ch: int = 48):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn_act(3, 24, 3, s=2, p=1),  # 1/2
            conv_bn_act(24, 32, 3, s=1, p=1),
        )
        self.stage2 = nn.Sequential(
            conv_bn_act(32, 48, 3, s=2, p=1),  # 1/4
            Conv2dResBlock(48),
        )
        self.stage3 = nn.Sequential(
            conv_bn_act(48, 64, 3, s=2, p=1),  # 1/8
            Conv2dResBlock(64, dilation=2),
        )
        self.stage4 = nn.Sequential(
            conv_bn_act(64, 80, 3, s=2, p=1),  # 1/16
            Conv2dResBlock(80),
        )
        self.fuse8 = conv_bn_act(80 + 64, 64, 3, 1, 1)
        self.fuse4 = nn.Sequential(
            conv_bn_act(64 + 48, out_ch, 3, 1, 1),
            nn.Conv2d(out_ch, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        s1 = self.stem(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        u3 = F.interpolate(s4, size=s3.shape[-2:], mode="bilinear", align_corners=False)
        f3 = self.fuse8(torch.cat([u3, s3], dim=1))
        u2 = F.interpolate(f3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        f2 = self.fuse4(torch.cat([u2, s2], dim=1))
        assert f2.shape[-2] * 4 == h and f2.shape[-1] * 4 == w, (
            f"Encoder stride 断言失败：输入 {(h, w)}, 输出 {tuple(f2.shape[-2:])}"
        )
        return f2


class FocusCueBranch(nn.Module):
    """聚焦梯度感知支路：固定 Sobel + Laplacian 高频响应提取清晰度/离焦线索。"""

    def __init__(self, out_ch: int = 16):
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0
        sobel_y = sobel_x.t().contiguous()
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) / 4.0
        kernels = torch.stack([sobel_x, sobel_y, lap], dim=0).unsqueeze(1)  # (3,1,3,3)
        self.register_buffer("hp_kernels", kernels)
        self.net = nn.Sequential(
            conv_bn_act(6, 16, 3, s=2, p=1, act="lrelu"),   # 1/2
            conv_bn_act(16, out_ch, 3, s=2, p=1, act="lrelu"),  # 1/4
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        hp = F.conv2d(gray, self.hp_kernels, padding=1)
        mag = torch.abs(hp)
        # 同时拼接原图能量与高频幅值
        inp = torch.cat([hp, mag], dim=1)  # (B, 6, H, W)
        return self.net(inp)


def build_correlation_volume_2d(
    feat_l: torch.Tensor, feat_r: torch.Tensor, max_disp_s4: int
) -> torch.Tensor:
    """构建 ONNX 友好的 2D 相关代价体 (B, max_disp_s4, H/4, W/4)。"""
    b, c, h, w = feat_l.shape
    fl = F.normalize(feat_l, dim=1)
    fr = F.normalize(feat_r, dim=1)
    costs = []
    for d in range(max_disp_s4):
        if d == 0:
            corr = (fl * fr).sum(dim=1, keepdim=True)
        else:
            valid = (fl[:, :, :, d:] * fr[:, :, :, :-d]).sum(dim=1, keepdim=True)
            pad = F.pad(valid, (d, 0, 0, 0), mode="constant", value=0.0)
            corr = pad
        costs.append(corr)
    return torch.cat(costs, dim=1)


def soft_argmin_s4(prob: torch.Tensor, max_disp_s4: int) -> torch.Tensor:
    """在 1/4 尺度概率体上执行亚像素期望回归，返回像素单位的 1/4 尺度视差。"""
    disp_grid = torch.arange(max_disp_s4, dtype=prob.dtype, device=prob.device).view(1, max_disp_s4, 1, 1)
    return torch.sum(prob * disp_grid, dim=1, keepdim=True)


class Hourglass2D(nn.Module):
    """LightStereo 启发式 2D 通道增强沙漏代价聚合模块。"""

    def __init__(self, in_ch: int, base_ch: int = 48):
        super().__init__()
        self.proj = conv_bn_act(in_ch, base_ch, 3, 1, 1)
        self.enc1 = conv_bn_act(base_ch, base_ch * 2, 3, s=2, p=1)
        self.enc2 = conv_bn_act(base_ch * 2, base_ch * 2, 3, s=2, p=1)
        self.mid = Conv2dResBlock(base_ch * 2)
        self.dec1 = conv_bn_act(base_ch * 2 + base_ch * 2, base_ch * 2, 3, 1, 1)
        self.dec0 = conv_bn_act(base_ch * 2 + base_ch, base_ch, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.proj(x)
        h1 = self.enc1(h0)
        h2 = self.mid(self.enc2(h1))
        u1 = F.interpolate(h2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, h1], dim=1))
        u0 = F.interpolate(d1, size=h0.shape[-2:], mode="bilinear", align_corners=False)
        return self.dec0(torch.cat([u0, h0], dim=1))


class EdgeRefineHead(nn.Module):
    """轻量聚焦线索引导的残差边缘细化与异方差不确定度上采样头。"""

    def __init__(self, cue_ch: int = 16, mid_ch: int = 24, predict_unc: bool = True):
        super().__init__()
        self.predict_unc = predict_unc
        in_ch = 3 + 1 + (1 if predict_unc else 0) + cue_ch
        self.net = nn.Sequential(
            conv_bn_act(in_ch, mid_ch, 3, 1, 1),
            conv_bn_act(mid_ch, mid_ch, 3, 1, 1),
        )
        self.delta_disp = nn.Conv2d(mid_ch, 1, 3, 1, 1)
        if predict_unc:
            self.unc_head = nn.Conv2d(mid_ch, 1, 3, 1, 1)

    def forward(
        self,
        left_img: torch.Tensor,
        disp_s4: torch.Tensor,
        log_b_s4: Optional[torch.Tensor] = None,
        focus_s4: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        hw = left_img.shape[-2:]
        # 严格 ×4 恢复像素视差尺度（feature_stride=4）
        disp_up = F.interpolate(disp_s4, size=hw, mode="bilinear", align_corners=False) * 4.0
        parts = [left_img, disp_up / 64.0]
        if self.predict_unc:
            b_up = F.interpolate(log_b_s4, size=hw, mode="bilinear", align_corners=False)
            parts.append(b_up)
        if focus_s4 is not None:
            f_up = F.interpolate(focus_s4, size=hw, mode="bilinear", align_corners=False)
            parts.append(f_up)
        h = self.net(torch.cat(parts, dim=1))
        disp_ref = F.relu(disp_up + self.delta_disp(h))
        if self.predict_unc:
            # Softplus 保证尺度参数 b > 0.15，避免 NLL 数值爆炸
            b_ref = F.softplus(b_up + self.unc_head(h)) + 0.15
            return disp_ref, b_ref
        return disp_ref, None


class ConvGRUCell2D(nn.Module):
    """用于迭代视差细化的轻量 ConvGRU 单元。"""

    def __init__(self, hidden_ch: int = 32, input_ch: int = 1 + 16 + 16):
        super().__init__()
        self.convz = nn.Conv2d(hidden_ch + input_ch, hidden_ch, 3, padding=1)
        self.convr = nn.Conv2d(hidden_ch + input_ch, hidden_ch, 3, padding=1)
        self.convq = nn.Conv2d(hidden_ch + input_ch, hidden_ch, 3, padding=1)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.convz(hx))
        r = torch.sigmoid(self.convr(hx))
        q = torch.tanh(self.convq(torch.cat([r * h, x], dim=1)))
        return (1.0 - z) * h + z * q


# ----------------------------------------------------------------------------- M1: Corr3D-Stereo
class Corr3DStereo(nn.Module):
    """M1：修正 stride=4 后的基础 3D 相关代价体立体匹配网络。"""

    def __init__(self, max_disp: int = 128):
        super().__init__()
        assert max_disp % 4 == 0
        self.max_disp = max_disp
        self.max_disp_s4 = max_disp // 4
        self.encoder = FeatureEncoderS4(out_ch=32)
        self.agg3d = nn.Sequential(
            nn.Conv3d(1, 16, 3, 1, 1, bias=False),
            nn.BatchNorm3d(16),
            nn.SiLU(inplace=True),
            nn.Conv3d(16, 16, 3, 1, 1, bias=False),
            nn.BatchNorm3d(16),
            nn.SiLU(inplace=True),
            nn.Conv3d(16, 8, 3, 1, 1, bias=False),
            nn.BatchNorm3d(8),
            nn.SiLU(inplace=True),
            nn.Conv3d(8, 1, 3, 1, 1),
        )

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> Dict[str, object]:
        fl = self.encoder(left)
        fr = self.encoder(right)
        cv = build_correlation_volume_2d(fl, fr, self.max_disp_s4).unsqueeze(1)  # (B,1,D4,H4,W4)
        logits = self.agg3d(cv).squeeze(1)
        prob = F.softmax(logits, dim=1)
        disp_s4 = soft_argmin_s4(prob, self.max_disp_s4)
        disp_full = F.interpolate(disp_s4, size=left.shape[-2:], mode="bilinear", align_corners=False) * 4.0
        # 估计简易香农熵作为参考不确定度
        entropy = -(prob * torch.log(prob.clamp(min=1e-6))).sum(dim=1, keepdim=True)
        unc_full = F.interpolate(entropy, size=left.shape[-2:], mode="bilinear", align_corners=False) + 0.15
        return {"disp": disp_full, "unc": unc_full, "disp_seq": [disp_full]}


# ----------------------------------------------------------------------------- M2: Polar2D-UncNet
class Polar2DUncNet(nn.Module):
    """M2：聚焦梯度感知支路 + 2D 通道增强代价聚合 + 异方差不确定度头。"""

    def __init__(self, max_disp: int = 128, use_focus: bool = True, use_unc: bool = True):
        super().__init__()
        assert max_disp % 4 == 0
        self.max_disp = max_disp
        self.max_disp_s4 = max_disp // 4
        self.use_focus = use_focus
        self.use_unc = use_unc

        self.encoder = FeatureEncoderS4(out_ch=48)
        self.focus = FocusCueBranch(out_ch=16) if use_focus else None
        in_agg = self.max_disp_s4 + (16 if use_focus else 0) + 16
        self.ctx_proj = conv_bn_act(48, 16, 1, 1, 0)
        self.hg = Hourglass2D(in_agg, base_ch=48)
        self.cost_head = nn.Conv2d(48, self.max_disp_s4, 3, 1, 1)
        self.unc_s4_head = nn.Conv2d(48, 1, 3, 1, 1) if use_unc else None
        self.refine = EdgeRefineHead(cue_ch=16 if use_focus else 0, mid_ch=24, predict_unc=use_unc)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> Dict[str, object]:
        fl = self.encoder(left)
        fr = self.encoder(right)
        cv = build_correlation_volume_2d(fl, fr, self.max_disp_s4)
        parts = [cv, self.ctx_proj(fl)]
        focus_l = None
        if self.focus is not None:
            focus_l = self.focus(left)
            parts.append(focus_l)
        feat_agg = self.hg(torch.cat(parts, dim=1))
        prob = F.softmax(self.cost_head(feat_agg), dim=1)
        disp_s4 = soft_argmin_s4(prob, self.max_disp_s4)
        log_b_s4 = self.unc_s4_head(feat_agg) if self.unc_s4_head is not None else None
        disp_full, unc_full = self.refine(left, disp_s4, log_b_s4, focus_l)
        if unc_full is None:
            entropy = -(prob * torch.log(prob.clamp(min=1e-6))).sum(dim=1, keepdim=True)
            unc_full = F.interpolate(entropy, size=left.shape[-2:], mode="bilinear", align_corners=False) + 0.15
        return {"disp": disp_full, "unc": unc_full, "disp_seq": [disp_full]}


# ----------------------------------------------------------------------------- M3 & M4: Polar2D-GRU / PolarStereoMicroNet
class Polar2DGRU(nn.Module):
    """M3/M4：2D 通道增强代价体 + 聚焦线索 + 异方差不确定度 + ConvGRU 循环视差细化。"""

    def __init__(
        self,
        max_disp: int = 128,
        iters: int = 4,
        base_ch: int = 48,
        gru_ch: int = 32,
        use_focus: bool = True,
        use_unc: bool = True,
    ):
        super().__init__()
        assert max_disp % 4 == 0
        self.max_disp = max_disp
        self.max_disp_s4 = max_disp // 4
        self.iters = iters
        self.use_focus = use_focus
        self.use_unc = use_unc

        self.encoder = FeatureEncoderS4(out_ch=base_ch)
        self.focus = FocusCueBranch(out_ch=16) if use_focus else None
        self.ctx_proj = conv_bn_act(base_ch, 16, 1, 1, 0)
        in_agg = self.max_disp_s4 + 16 + (16 if use_focus else 0)
        self.hg = Hourglass2D(in_agg, base_ch=base_ch)
        self.cost_head = nn.Conv2d(base_ch, self.max_disp_s4, 3, 1, 1)
        self.unc_s4_head = nn.Conv2d(base_ch, 1, 3, 1, 1) if use_unc else None

        # GRU 隐藏状态初始化与更新模块
        self.init_h = nn.Sequential(
            conv_bn_act(base_ch, gru_ch, 3, 1, 1),
            nn.Tanh(),
        )
        # 局部相关性采样窗口：围绕当前估计视差偏移 [-2, -1, 0, +1, +2] 共 5 层 + 代价体上下文 11 维
        self.corr_enc = conv_bn_act(5 + 1, 16, 3, 1, 1)
        self.gru = ConvGRUCell2D(hidden_ch=gru_ch, input_ch=16 + 16 + (16 if use_focus else 0))
        self.delta_head = nn.Sequential(
            conv_bn_act(gru_ch, gru_ch, 3, 1, 1),
            nn.Conv2d(gru_ch, 1, 3, 1, 1),
        )
        self.refine = EdgeRefineHead(cue_ch=16 if use_focus else 0, mid_ch=20, predict_unc=use_unc)

    def _lookup_local_corr(self, cv: torch.Tensor, disp_s4: torch.Tensor) -> torch.Tensor:
        """从预计算 1/4 代价体中围绕当前视差提取局部 5 点响应（纯张量运算，ONNX 友好）。"""
        b, dmax, h, w = cv.shape
        d_clamped = disp_s4.clamp(0.0, float(dmax - 1))
        d_idx = torch.round(d_clamped).long()
        samples = []
        for off in (-2, -1, 0, 1, 2):
            idx = (d_idx + off).clamp(0, dmax - 1)
            samples.append(torch.gather(cv, dim=1, index=idx))
        return torch.cat(samples, dim=1)  # (B, 5, H4, W4)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> Dict[str, object]:
        fl = self.encoder(left)
        fr = self.encoder(right)
        cv = build_correlation_volume_2d(fl, fr, self.max_disp_s4)
        ctx = self.ctx_proj(fl)
        parts = [cv, ctx]
        focus_l = None
        if self.focus is not None:
            focus_l = self.focus(left)
            parts.append(focus_l)
        feat_agg = self.hg(torch.cat(parts, dim=1))
        prob = F.softmax(self.cost_head(feat_agg), dim=1)
        disp_s4 = soft_argmin_s4(prob, self.max_disp_s4)
        log_b_s4 = self.unc_s4_head(feat_agg) if self.unc_s4_head is not None else None

        h = self.init_h(feat_agg)
        disp_seq: List[torch.Tensor] = []
        for _ in range(self.iters):
            local_corr = self._lookup_local_corr(cv, disp_s4.detach())
            c_in = self.corr_enc(torch.cat([local_corr, disp_s4.detach() / float(self.max_disp_s4)], dim=1))
            gru_in_parts = [c_in, ctx]
            if focus_l is not None:
                gru_in_parts.append(focus_l)
            h = self.gru(h, torch.cat(gru_in_parts, dim=1))
            delta = self.delta_head(h)
            disp_s4 = (disp_s4 + delta).clamp(0.0, float(self.max_disp_s4 - 1))
            d_up = F.interpolate(disp_s4, size=left.shape[-2:], mode="bilinear", align_corners=False) * 4.0
            disp_seq.append(d_up)

        disp_full, unc_full = self.refine(left, disp_s4, log_b_s4, focus_l)
        disp_seq[-1] = disp_full
        if unc_full is None:
            entropy = -(prob * torch.log(prob.clamp(min=1e-6))).sum(dim=1, keepdim=True)
            unc_full = F.interpolate(entropy, size=left.shape[-2:], mode="bilinear", align_corners=False) + 0.15
        return {"disp": disp_full, "unc": unc_full, "disp_seq": disp_seq}


class PolarStereoMicroONNXWrapper(nn.Module):
    """用于 ONNX 导出的双输出包装器：(left, right) -> (disp, unc)。"""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.core(left, right)
        return out["disp"], out["unc"]


def build_model(model_name: str, max_disp: int = 128) -> nn.Module:
    name = model_name.lower()
    if name == "m1_corr3d":
        return Corr3DStereo(max_disp=max_disp)
    if name == "m2_unc2d":
        return Polar2DUncNet(max_disp=max_disp, use_focus=True, use_unc=True)
    if name == "m2_nofocus":
        return Polar2DUncNet(max_disp=max_disp, use_focus=False, use_unc=True)
    if name == "m2_l1":
        return Polar2DUncNet(max_disp=max_disp, use_focus=True, use_unc=False)
    if name == "m3_gru":
        return Polar2DGRU(max_disp=max_disp, iters=4, base_ch=48, gru_ch=32, use_focus=True, use_unc=True)
    if name == "m4_micro":
        # 轻量化高速学生网络（2 步 ConvGRU，通道压缩以冲击 60+ pairs/s）
        return Polar2DGRU(max_disp=max_disp, iters=2, base_ch=32, gru_ch=24, use_focus=True, use_unc=True)
    raise ValueError(f"未知模型名称: {model_name}")


def infer_padded(
    model: nn.Module, left: torch.Tensor, right: torch.Tensor, pad_multiple: int = 16
) -> Dict[str, object]:
    """自动 padding 到 16 的倍数推理并精准裁剪回原生尺寸。"""
    _, _, h, w = left.shape
    pad_h = (pad_multiple - h % pad_multiple) % pad_multiple
    pad_w = (pad_multiple - w % pad_multiple) % pad_multiple
    if pad_h > 0 or pad_w > 0:
        l_pad = F.pad(left, (0, pad_w, 0, pad_h), mode="replicate")
        r_pad = F.pad(right, (0, pad_w, 0, pad_h), mode="replicate")
    else:
        l_pad, r_pad = left, right
    out = model(l_pad, r_pad)
    disp = out["disp"][..., :h, :w]
    unc = out["unc"][..., :h, :w]
    seq = [s[..., :h, :w] for s in out["disp_seq"]]
    return {"disp": disp, "unc": unc, "disp_seq": seq}


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
