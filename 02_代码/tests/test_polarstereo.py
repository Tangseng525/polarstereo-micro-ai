# -*- coding: utf-8 -*-
"""单元测试套件：IO/防泄漏划分、四代深度模型与 stride-4 断言、质检门与无头 UI 冒烟测试。"""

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

from io_utils import (  # noqa: E402
    canonical_scene_family,
    read_pfm,
    split_scenes_by_family,
    write_pfm,
)
from stereo_models import build_model, infer_padded  # noqa: E402


def test_pfm_roundtrip_no_scale_corruption(tmp_path: Path) -> None:
    arr = np.linspace(10.0, 65.0, 64 * 48, dtype=np.float32).reshape(48, 64)
    fp = tmp_path / "disp.pfm"
    # Middlebury 使用 -1/255 指示小端序，读取时绝不能把数值缩小 255 倍
    write_pfm(fp, arr, scale=1.0 / 255.0)
    loaded = read_pfm(fp)
    assert loaded.shape == arr.shape
    assert np.allclose(loaded, arr, atol=1e-4)


def test_family_merge_and_zero_leakage() -> None:
    assert canonical_scene_family("MotorcycleE") == "Motorcycle"
    assert canonical_scene_family("PianoL") == "Piano"
    assert canonical_scene_family("PlaytableP") == "Playtable"
    assert canonical_scene_family("Adirondack") == "Adirondack"

    all_sids = [
        "Adirondack", "ArtL", "Jadeplant", "Motorcycle", "MotorcycleE",
        "Piano", "PianoL", "Pipes", "Playroom", "Playtable", "PlaytableP",
        "Recycle", "Shelves", "Teddy", "Vintage",
    ]
    pairs = [{"scene_id": s, "left_path": f"{s}/im0.png"} for s in all_sids]
    splits = split_scenes_by_family(pairs)
    assert len(splits["train"]) == 10
    assert len(splits["val"]) == 2
    assert len(splits["test"]) == 3
    f_tr = {canonical_scene_family(p["scene_id"]) for p in splits["train"]}
    f_va = {canonical_scene_family(p["scene_id"]) for p in splits["val"]}
    f_te = {canonical_scene_family(p["scene_id"]) for p in splits["test"]}
    assert f_tr.isdisjoint(f_va)
    assert f_tr.isdisjoint(f_te)
    assert f_va.isdisjoint(f_te)


@pytest.mark.parametrize("model_name,expected_seq", [
    ("m1_corr3d", 1),
    ("m2_unc2d", 1),
    ("m3_gru", 4),
    ("m4_micro", 2),
])
def test_stereo_models_stride4_and_pad_crop(model_name: str, expected_seq: int) -> None:
    model = build_model(model_name, max_disp=64).eval()
    x = torch.rand(1, 3, 134, 198)  # 非 16 倍数
    with torch.no_grad():
        out = infer_padded(model, x, x)
    assert out["disp"].shape == (1, 1, 134, 198)
    assert out["unc"].shape == (1, 1, 134, 198)
    assert len(out["disp_seq"]) == expected_seq
    assert torch.isfinite(out["disp"]).all()


def test_onnx_matches_pytorch_if_exported() -> None:
    onnx_path = CODE_ROOT / "outputs" / "models" / "polarstereo_micro.onnx"
    pt_path = CODE_ROOT / "outputs" / "models" / "m4_micro_s42.pt"
    if not (onnx_path.exists() and pt_path.exists()):
        pytest.skip("ONNX 或权重文件尚未生成")
    import onnxruntime as ort
    model = build_model("m4_micro", max_disp=128).eval()
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    x_l = torch.rand(1, 3, 192, 256)
    x_r = torch.rand(1, 3, 192, 256)
    with torch.no_grad():
        out = model(x_l, x_r)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    disp_o, _ = sess.run(None, {"left": x_l.numpy(), "right": x_r.numpy()})
    assert np.max(np.abs(out["disp"].numpy() - disp_o)) < 1e-2


def test_quality_features_shape() -> None:
    from frame_quality import FEATURE_COLS, extract_pair_features
    l = np.random.randint(80, 180, (120, 160, 3), dtype=np.uint8)
    r = np.roll(l, shift=6, axis=1)
    feats = extract_pair_features(l, r)
    assert set(feats.keys()) == set(FEATURE_COLS)
    assert all(np.isfinite(v) for v in feats.values())


def test_desktop_studio_smoke() -> None:
    from PyQt5.QtWidgets import QApplication
    from desktop_app import PolarStereoStudio
    app = QApplication.instance() or QApplication([])
    win = PolarStereoStudio()
    win.show()
    for idx in range(4):
        win.nav.set_active(idx)
        app.processEvents()
    win.close()
