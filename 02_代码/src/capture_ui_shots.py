# -*- coding: utf-8 -*-
"""自动化实机截取 PolarStereo-Micro Studio 6 张高清毛玻璃 UI 实景图 + 3D 旋转 GIF。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PyQt5.QtWidgets import QApplication

SRC = Path(__file__).resolve().parent
PROJECT_ROOT = SRC.parent.parent
SHOT_DIR = PROJECT_ROOT / "06_截图"
DOC_DIR = PROJECT_ROOT / "docs" / "assets"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from desktop_app import PolarStereoStudio  # noqa: E402
from studio_theme import register_system_fonts  # noqa: E402


def main() -> None:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    DOC_DIR.mkdir(parents=True, exist_ok=True)

    app = QApplication.instance() or QApplication(sys.argv)
    register_system_fonts()
    win = PolarStereoStudio()
    win.resize(1540, 940)
    win.move(-2400, -2400)  # 在真实 Windows 渲染管线下截图且不打扰用户桌面
    win.show()
    app.processEvents()

    def grab(name: str) -> None:
        app.processEvents()
        pm = win.grab()
        pm.save(str(SHOT_DIR / name), "PNG")
        pm.save(str(DOC_DIR / name), "PNG")
        print(f"  [截图] {name} ({pm.width()}×{pm.height()})")

    # 1. Tab 1 - Middlebury 独立测试集 Adirondack
    win.nav.set_active(0)
    win.cb_preset.setCurrentText("[Middlebury 测试集] Adirondack")
    win.load_preset("[Middlebury 测试集] Adirondack")
    grab("ui_tab1_middlebury.png")

    # 2. Tab 1 - 真实显微羽毛图
    win.cb_preset.setCurrentText("[真实显微] 羽毛实拍 01 (透射)")
    win.load_preset("[真实显微] 羽毛实拍 01 (透射)")
    grab("ui_tab1_real_micro.png")

    # 3. Tab 1 - 真实全暗异常帧拦截告警
    win.cb_preset.setCurrentText("[真实显微] 全暗异常帧 01 (反例)")
    win.load_preset("[真实显微] 全暗异常帧 01 (反例)")
    grab("ui_dark_frame_alert.png")

    # 4. Tab 2 - 3D 点云与高度剖面（切换回 Adirondack 立体感更惊艳）
    win.cb_preset.setCurrentText("[Middlebury 测试集] Adirondack")
    win.load_preset("[Middlebury 测试集] Adirondack")
    win.nav.set_active(1)
    win._refresh_3d_and_profile()
    grab("ui_tab2_3d_cloud.png")

    # 生成 3D 旋转 GIF 供 GitHub README 展示
    frames = []
    for ang in np.linspace(-0.75, 0.75, 24):
        win.cloud3d.yaw = float(ang)
        win.cloud3d.pitch = 0.36
        rgb = win.cloud3d.render_frame_rgb(640, 400)
        frames.append(rgb)
    gif_frames = frames + frames[-2:0:-1]
    imageio.mimsave(str(DOC_DIR / "studio_3d_demo.gif"), gif_frames, fps=14, loop=0)
    print("  [GIF] studio_3d_demo.gif")

    # 5. Tab 3 - 光学退化压力实验室
    win.nav.set_active(2)
    win.sl_st_eps.setValue(22)
    win.sl_st_sig.setValue(26)
    win.sl_st_exp.setValue(132)
    win._run_stress_preview()
    grab("ui_tab3_stress_lab.png")

    # 6. Tab 4 - AI 实验全景看板
    win.nav.set_active(3)
    grab("ui_tab4_analytics.png")

    print("[完成] 全部 6 张高清 UI 截图与 3D GIF 已保存！")


if __name__ == "__main__":
    main()
