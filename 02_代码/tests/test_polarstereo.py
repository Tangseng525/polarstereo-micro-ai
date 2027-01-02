# -*- coding: utf-8 -*-
"""精简双模块单元测试套件：PFM、防泄漏划分、SGBM、MinimalQualityCNN 与 NumPy 融合一致性、联合门控与桌面端冒烟。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
SRC = CODE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from io_utils import canonical_scene_family, read_pfm, split_scenes_by_family, write_pfm  # noqa: E402
from joint_pipeline import JointQualityGatePipeline  # noqa: E402
from minimal_quality_cnn import (  # noqa: E402
    MinimalQualityCNN,
    MinimalQualityCNNNumpy,
    count_parameters,
    export_fused_numpy_weights,
)
from stereo_matching_demo import SGBMConfig, compute_sgbm_disparity, estimate_pinhole_depth  # noqa: E402


def test_pfm_roundtrip_no_scale_corruption(tmp_path: Path) -> None:
    arr = np.linspace(8.0, 64.0, 64 * 48, dtype=np.float32).reshape(48, 64)
    fp = tmp_path / "disp.pfm"
    write_pfm(fp, arr, scale=1.0 / 255.0)
    loaded = read_pfm(fp)
    assert loaded.shape == arr.shape
    assert np.allclose(loaded, arr, atol=1e-4)


def test_family_merge_and_zero_leakage() -> None:
    assert canonical_scene_family("MotorcycleE") == "Motorcycle"
    assert canonical_scene_family("PianoL") == "Piano"
    assert canonical_scene_family("PlaytableP") == "Playtable"
    all_sids = [
        "Adirondack", "ArtL", "Jadeplant", "Motorcycle", "MotorcycleE",
        "Piano", "PianoL", "Pipes", "Playroom", "Playtable", "PlaytableP",
        "Recycle", "Shelves", "Teddy", "Vintage",
    ]
    pairs = [{"scene_id": s, "left_path": f"{s}/im0.png"} for s in all_sids]
    splits = split_scenes_by_family(pairs)
    assert len(splits["train"]) == 10 and len(splits["val"]) == 2 and len(splits["test"]) == 3
    f_tr = {canonical_scene_family(p["scene_id"]) for p in splits["train"]}
    f_va = {canonical_scene_family(p["scene_id"]) for p in splits["val"]}
    f_te = {canonical_scene_family(p["scene_id"]) for p in splits["test"]}
    assert f_tr.isdisjoint(f_va) and f_tr.isdisjoint(f_te) and f_va.isdisjoint(f_te)


def test_sgbm_mask_and_depth() -> None:
    rng = np.random.default_rng(0)
    left = rng.integers(30, 220, (96, 160, 3), dtype=np.uint8)
    # 右图向左平移 10 px 模拟固定视差
    right = np.roll(left, shift=-10, axis=1)
    res = compute_sgbm_disparity(left, right, SGBMConfig(num_disparities=32, block_size=5))
    mask = res["valid_mask"]
    disp = res["disparity"]
    assert disp.shape == (96, 160)
    assert np.all(np.isfinite(disp[mask]))
    assert np.all(disp[mask] > 0.0) and np.all(disp[mask] < 32.0)
    assert np.all(np.isnan(disp[~mask]))
    calib = {"cam0": np.array([[500.0, 0, 80.0], [0, 500.0, 48.0], [0, 0, 1.0]]), "baseline": 100.0, "doffs": 0.0}
    depth, note = estimate_pinhole_depth(disp, calib)
    assert depth is not None and np.any(np.isfinite(depth)) and "针孔" in note


def test_minimal_cnn_params_and_numpy_equivalence(tmp_path: Path) -> None:
    model = MinimalQualityCNN(in_channels=6).eval()
    assert 20000 <= count_parameters(model) <= 30000
    x = torch.rand(1, 6, 128, 128)
    with torch.no_grad():
        p_pt = float(torch.sigmoid(model(x)).item())
    npz = export_fused_numpy_weights(model, tmp_path / "w.npz", quality_threshold=0.5, min_valid_ratio=0.25)
    np_net = MinimalQualityCNNNumpy(npz)
    p_np = np_net.predict_proba(x[0].numpy())
    assert abs(p_pt - p_np) < 1e-4


def test_joint_gate_three_states() -> None:
    models_dir = CODE_ROOT / "outputs" / "models"
    if not (models_dir / "minimal_quality_cnn.pt").exists():
        pytest.skip("模型权重尚未训练")
    pipe = JointQualityGatePipeline(models_dir=models_dir)
    flat = np.full((96, 160, 3), 120, dtype=np.uint8)
    # 1. CNN 拦截态（强制低阈值）
    r_rej = pipe.run(flat, flat, quality_threshold=0.0, min_valid_ratio=0.25)
    assert r_rej["decision_code"] == "cnn_reject" and r_rej["depth"] is None
    # 2. SGBM 有效视差过少拦截态（强制高 CNN 阈值，使全灰平图穿过第一道门）
    r_low = pipe.run(flat, flat, quality_threshold=1.0, min_valid_ratio=0.50)
    assert r_low["decision_code"] == "sgbm_low_valid" and r_low["depth"] is None
    # 3. 合格放行态
    rng = np.random.default_rng(1)
    tex_l = rng.integers(30, 220, (96, 160, 3), dtype=np.uint8)
    tex_r = np.roll(tex_l, shift=-8, axis=1)
    r_ok = pipe.run(tex_l, tex_r, sgbm_config=SGBMConfig(num_disparities=32), quality_threshold=1.0, min_valid_ratio=0.10)
    assert r_ok["decision_code"] == "accepted" and r_ok["accepted"] is True

    # 4. 真实显微透射生物样本（曲霉菌丝与草履虫）使用重叠区有效率口径后均应正常放行
    from io_utils import imread_unicode
    rm_dir = CODE_ROOT / "data" / "sample_preview" / "real_micro"
    for case_id in ("aspergillus_p16", "paramecium_3d_p18"):
        cd = rm_dir / case_id
        if (cd / "im0.png").exists() and (cd / "im1.png").exists():
            rl = imread_unicode(cd / "im0.png")
            rr = imread_unicode(cd / "im1.png")
            res_m = pipe.run(rl, rr, sgbm_config=SGBMConfig(num_disparities=64, block_size=5, max_width=640))
            assert res_m["decision_code"] == "accepted" and res_m["accepted"] is True, (
                f"{case_id} 应正常放行，实得 {res_m['decision_code']} "
                f"(CNN={res_m['cnn_probability']:.4f}, overlap={res_m['sgbm_valid_ratio']:.3f})"
            )


def test_desktop_app_smoke() -> None:
    from PyQt5.QtWidgets import QApplication, QWidget
    from desktop_app import PolarStereoLiteApp
    app = QApplication.instance() or QApplication([])
    win = PolarStereoLiteApp()
    win.show()

    def _find_overlaps(root_w: QWidget) -> list[str]:
        bad: list[str] = []
        def _walk(container: QWidget) -> None:
            direct = [c for c in container.children() if isinstance(c, QWidget) and c.isVisible()]
            for i in range(len(direct)):
                r1 = direct[i].geometry()
                for j in range(i + 1, len(direct)):
                    r2 = direct[j].geometry()
                    inter = r1.intersected(r2)
                    if inter.width() > 2 and inter.height() > 2:
                        bad.append(
                            f"{type(container).__name__}: {type(direct[i]).__name__}({r1.x()},{r1.y()},{r1.width()}x{r1.height()}) "
                            f"<-> {type(direct[j]).__name__}({r2.x()},{r2.y()},{r2.width()}x{r2.height()})"
                        )
            for c in direct:
                _walk(c)
        _walk(root_w)
        return bad

    for w, h in ((1280, 680), (1560, 940), (1707, 987), (1920, 1017), (2560, 1392)):
        win.resize(w, h)
        for tab in range(3):
            win.nav.set_active(tab)
            app.processEvents()
            hits = _find_overlaps(win)
            assert not hits, f"{w}x{h} Tab{tab+1} 发现控件重叠：{hits[:5]}"
        # 额外检查 Tab 1 的 3D 视图切换
        win.nav.set_active(0)
        win.btn_view_3d.click()
        app.processEvents()
        hits_3d = _find_overlaps(win)
        assert not hits_3d, f"{w}x{h} Tab1-3D 发现控件重叠：{hits_3d[:5]}"
        win.btn_view_2d.click()
        app.processEvents()
    win.close()
