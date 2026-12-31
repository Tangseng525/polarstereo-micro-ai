# -*- coding: utf-8 -*-
"""动态读取真实 JSON/CSV 指标填充 report_template.tex 并双遍 xelatex 编译高清 PDF。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "02_代码"
MET = CODE / "outputs" / "metrics"
FIGS = CODE / "outputs" / "figures"
REP_DIR = ROOT / "03_报告"
SUBMIT_DIR = ROOT / "提交"
TEMPLATE = Path(__file__).resolve().parent / "report_template.tex"


def _tex_esc(s: str) -> str:
    return (
        str(s)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def main() -> None:
    REP_DIR.mkdir(parents=True, exist_ok=True)
    SUBMIT_DIR.mkdir(parents=True, exist_ok=True)

    e1 = json.loads((MET / "e1_stereo_pareto.json").read_text(encoding="utf-8"))
    e2 = json.loads((MET / "e2_ablation_and_gru.json").read_text(encoding="utf-8"))
    e4 = json.loads((MET / "e4_quality_cv.json").read_text(encoding="utf-8"))
    e5 = json.loads((MET / "e5_generalization_stratified.json").read_text(encoding="utf-8"))

    t1 = {r["model"]: r for r in e1["table"]}
    sg = t1["StereoSGBM-Default"]
    m1 = t1["M1 Corr3D-Stereo"]
    m2 = t1["M2 Polar2D-UncNet"]
    m3 = t1["M3 Polar2D-GRU"]
    m4 = t1["M4 PolarStereo-MicroNet"]
    onnx_i = e1["onnx_export"]

    best_q = e4["summary_table"][0]
    mc = e4["multiclass_7way"]

    # 生成 E1 LaTeX 表格行
    e1_lines = []
    for r in e1["table"]:
        is_m4 = r["model"] == "M4 PolarStereo-MicroNet"
        nm = _tex_esc(r["model"])
        if is_m4:
            nm = f"\\textbf{{{nm}}}"
        pm = f"{r['params_m']:.3f}M" if r["params_m"] > 0 else "--"
        e1_lines.append(
            f"{nm} & {pm} & {r['epe_all']:.3f} & {r['epe_nocc']:.3f} & "
            f"{r['bad3_all']:.2f}\\% & {r['coverage_pct']:.1f}\\% & "
            f"{r['latency_ms']:.2f} & {r['fps_pairs']:.1f} \\\\"
        )

    # E2 消融行
    e2_lines = []
    for r in e2["ablation_table"]:
        e2_lines.append(
            f"{_tex_esc(r['variant'])} & {r['params_m']:.3f} & {r['epe_all']:.3f} & "
            f"{r['epe_nocc']:.3f} & {r['bad3_all']:.2f} & {r['ause']:.4f} \\\\"
        )

    # E4 质检行
    e4_lines = []
    for r in e4["summary_table"]:
        e4_lines.append(
            f"{_tex_esc(r['model'])} & {r['roc_auc_mean']:.4f} & {r['pr_auc_mean']:.4f} & "
            f"{r['macro_f1_mean']:.4f} & {r['precision_mean']:.3f} & {r['recall_mean']:.3f} & "
            f"{r['accuracy_mean']*100:.1f} \\\\"
        )

    # E5 分层 + H + ETH3D
    strat_map = {r["model"]: r for r in e5["stratified_test_q"]}
    h_map = {r["model"]: r for r in e5["middlebury_h_cross_scale"]}
    eth_avail = bool(e5["eth3d_zero_shot"].get("available"))
    eth_map = {r["model"]: r for r in e5["eth3d_zero_shot"].get("table", [])} if eth_avail else {}
    eth_hdr = "ETH3D 零样本" if eth_avail else "泛化备注"
    e5_lines = []
    for lbl in ("StereoSGBM-Default", "M3 Polar2D-GRU", "M4 PolarStereo-MicroNet"):
        sr = strat_map[lbl]
        hr = h_map[lbl]
        ev = f"{eth_map[lbl]['epe_all']:.3f}" if (eth_avail and lbl in eth_map) else "--"
        e5_lines.append(
            f"{_tex_esc(lbl)} & {sr['all']:.3f} & {sr['non_occluded']:.3f} & "
            f"{sr['low_texture_bot30']:.3f} & {hr['epe_all']:.3f} & {ev} \\\\"
        )

    tex = TEMPLATE.read_text(encoding="utf-8")
    repls = {
        "%%FIGPATH%%": FIGS.as_posix(),
        "%%COV_EPE%%": f"{m4['epe_all']:.3f}\\,px",
        "%%COV_FPS%%": f"{m4['fps_pairs']:.1f}\\,FPS",
        "%%COV_AUC%%": f"{best_q['roc_auc_mean']:.3f}",
        "%%QA_AUC%%": f"{best_q['roc_auc_mean']:.4f}",
        "%%QA_F1%%": f"{best_q['macro_f1_mean']:.4f}",
        "%%QM_ACC%%": f"{mc['accuracy']*100:.1f}",
        "%%QM_F1%%": f"{mc['macro_f1']:.4f}",
        "%%M4_EPE%%": f"{m4['epe_all']:.3f}",
        "%%M4_NOCC%%": f"{m4['epe_nocc']:.3f}",
        "%%M4_BAD3%%": f"{m4['bad3_all']:.2f}",
        "%%M4_MS%%": f"{m4['latency_ms']:.2f}",
        "%%M4_FPS%%": f"{m4['fps_pairs']:.1f}",
        "%%M4_PARAMS%%": f"{m4['params_m']:.3f}",
        "%%M1_EPE%%": f"{m1['epe_all']:.3f}",
        "%%SG_EPE%%": f"{sg['epe_all']:.3f}",
        "%%SG_MS%%": f"{sg['latency_ms']:.1f}",
        "%%SG_FPS%%": f"{sg['fps_pairs']:.1f}",
        "%%SG_HOLE%%": f"{100.0 - sg['coverage_pct']:.1f}",
        "%%SPEEDUP%%": f"{sg['latency_ms'] / max(m4['latency_ms'], 0.1):.1f}",
        "%%P_M1%%": f"{m1['params_m']:.3f}\\,M",
        "%%P_M2%%": f"{m2['params_m']:.3f}\\,M",
        "%%P_M3%%": f"{m3['params_m']:.3f}\\,M",
        "%%P_M4%%": f"{m4['params_m']:.3f}\\,M",
        "%%ONNX_MB%%": f"{onnx_i.get('onnx_size_mb', 0):.2f}",
        "%%ONNX_DIFF%%": f"{onnx_i.get('max_abs_diff_disp', 0):.5f}",
        "%%ONNX_CPU_MS%%": f"{onnx_i.get('cpu_384x512_ms', 0):.1f}",
        "%%ETH_COL_HDR%%": eth_hdr,
        "%%TABLE_E1_ROWS%%": "\n".join(e1_lines),
        "%%TABLE_E2_ROWS%%": "\n".join(e2_lines),
        "%%TABLE_E4_ROWS%%": "\n".join(e4_lines),
        "%%TABLE_E5_ROWS%%": "\n".join(e5_lines),
    }
    for k, v in repls.items():
        tex = tex.replace(k, v)

    # 复制 4 张实机 UI 截图到 outputs/ 方便相对路径读取
    shot_dir = ROOT / "06_截图"
    for fn in ("ui_tab1_middlebury.png", "ui_tab2_3d_cloud.png", "ui_tab3_stress_lab.png", "ui_dark_frame_alert.png"):
        src = shot_dir / fn
        if src.exists():
            shutil.copy2(src, CODE / "outputs" / fn)

    out_tex = REP_DIR / "PolarStereo-Micro_最终报告.tex"
    out_tex.write_text(tex, encoding="utf-8")

    # 双遍 xelatex 编译确保目录/交叉引用完整
    for pass_i in (1, 2):
        res = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", out_tex.name],
            cwd=str(REP_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
        if res.returncode != 0:
            print(res.stdout[-2500:])
            raise RuntimeError(f"xelatex 第 {pass_i} 遍编译失败！")

    pdf_out = REP_DIR / "PolarStereo-Micro_最终报告.pdf"
    shutil.copy2(pdf_out, SUBMIT_DIR / "01_最终报告_PolarStereo-Micro.pdf")
    print(f"[报告完成] {pdf_out} ({pdf_out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
