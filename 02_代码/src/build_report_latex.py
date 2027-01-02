# -*- coding: utf-8 -*-
"""动态读取精简双模块实测 JSON 填充 report_template.tex 并双遍 xelatex 编译 PDF。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "02_代码"
MET = CODE / "outputs" / "metrics"
DOC_ASSETS = ROOT / "docs" / "assets"
FIGS = CODE / "outputs" / "figures"
REP_DIR = ROOT / "03_报告"
SUBMIT_DIR = ROOT / "提交"
TEMPLATE = Path(__file__).resolve().parent / "report_template.tex"


def _esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def main() -> None:
    REP_DIR.mkdir(parents=True, exist_ok=True)
    SUBMIT_DIR.mkdir(parents=True, exist_ok=True)

    # 把 2 张桌面端截图复制到 figures 目录便于 LaTeX 统一引用 \figpath
    for fn in ("ui_normal_accepted.png", "ui_real_micro_alert.png"):
        src = ROOT / "06_截图" / fn
        if src.exists():
            shutil.copy2(src, FIGS / fn)

    sg = json.loads((MET / "sgbm_benchmark.json").read_text(encoding="utf-8"))
    cn = json.loads((MET / "cnn_quality_cv.json").read_text(encoding="utf-8"))
    jt = json.loads((MET / "joint_pipeline_eval.json").read_text(encoding="utf-8"))

    sg_rows = []
    for r in sg["summary_table"]:
        sg_rows.append(
            f"{_esc(r['method'])} & {r['all15_epe']:.3f} & {r['all15_epe_nocc']:.3f} & "
            f"{r['all15_bad3']:.2f} & {r['all15_valid_pct']:.1f} & {r['all15_ms']:.1f} & "
            f"{r['test3_epe']:.3f} \\\\"
        )
    s0, s7, sf = sg["summary_table"][0], sg["summary_table"][1], sg["summary_table"][2]

    cn_rows = []
    for r in cn["summary_table"]:
        pm = f"{r['params']:,}" if r["params"] > 0 else "--"
        auc_s = f"{r['roc_auc_mean']:.4f}$\\pm${r['roc_auc_std']:.4f}" if r["roc_auc_std"] > 0 else f"{r['roc_auc_mean']:.4f}"
        cn_rows.append(
            f"{_esc(r['model'])} & {pm} & {auc_s} & {r['pr_auc_mean']:.4f} & "
            f"{r['accuracy_mean']*100:.1f}\\% & {r['recall_mean']*100:.1f}\\% & {r['f1_mean']:.4f} \\\\"
        )
    c6, c3, cr = cn["summary_table"][0], cn["summary_table"][1], cn["summary_table"][2]

    real_rows = []
    for r in jt["real_micro_cases"]:
        real_rows.append(
            f"{_esc(r['case_id'])} & {r['image_size']} & {r['lr_mean_abs_diff']:.2f} & "
            f"{r['cnn_probability']:.4f} & {r['sgbm_valid_ratio_pct']:.1f}\\% & {_esc(r['status'])} \\\\"
        )

    ts = jt["test_summary"]
    rc = jt["real_micro_cases"]
    r0, r1, r2 = rc[0], rc[1], rc[2]
    tex = TEMPLATE.read_text(encoding="utf-8")
    repls = {
        "%%FIGPATH%%": FIGS.as_posix(),
        "%%SG_EPE%%": f"{s0['all15_epe']:.3f}\\,px",
        "%%SG_NOCC%%": f"{s0['all15_epe_nocc']:.3f}\\,px",
        "%%SG_VALID%%": f"{s0['all15_valid_pct']:.1f}\\%",
        "%%SG_MS%%": f"{s0['all15_ms']:.1f}\\,ms",
        "%%SG7_EPE%%": f"{s7['all15_epe']:.3f}\\,px",
        "%%SGF_EPE%%": f"{sf['all15_epe']:.3f}\\,px",
        "%%SGF_BAD3%%": f"{sf['all15_bad3']:.2f}\\%",
        "%%SGF_VALID%%": f"{sf['all15_valid_pct']:.1f}\\%",
        "%%CNN_PARAMS%%": f"{cn['params_6ch']:,}",
        "%%CNN_AUC%%": f"{c6['roc_auc_mean']:.4f}",
        "%%CNN_PR%%": f"{c6['pr_auc_mean']:.4f}",
        "%%CNN_ACC%%": f"{c6['accuracy_mean']*100:.1f}\\%",
        "%%CNN_REC%%": f"{c6['recall_mean']*100:.1f}\\%",
        "%%CNN3_AUC%%": f"{c3['roc_auc_mean']:.4f}",
        "%%CNN3_MIS%%": f"{cn['per_degradation_recall']['misaligned']['cnn3_recall_05']*100:.1f}\\%",
        "%%RULE_AUC%%": f"{cr['roc_auc_mean']:.4f}",
        "%%RULE_REC%%": f"{cr['recall_mean']*100:.1f}\\%",
        "%%Q_THR%%": f"{cn['selected_threshold']:.2f}",
        "%%V_THR%%": f"{cn['min_valid_ratio']:.2f}",
        "%%GATE_OK%%": f"{ts['normal_accepted']}/{ts['normal_total']}",
        "%%GATE_REJ%%": f"{ts['abnormal_rejected']}/{ts['abnormal_total']}",
        "%%NP_DIFF%%": f"{cn['numpy_export_max_prob_diff']:.2e}",
        "%%R0_P%%": f"{r0['cnn_probability']:.4f}",
        "%%R0_V%%": f"{r0['sgbm_valid_ratio_pct']:.1f}\\%",
        "%%R0_D%%": f"{r0['disp_mean_px']:.1f}",
        "%%R1_P%%": f"{r1['cnn_probability']:.4f}",
        "%%R1_V%%": f"{r1['sgbm_valid_ratio_pct']:.1f}\\%",
        "%%R1_D%%": f"{r1['disp_mean_px']:.1f}",
        "%%R2_P%%": f"{r2['cnn_probability']:.4f}",
        "%%R2_V%%": f"{r2['sgbm_valid_ratio_pct']:.1f}\\%",
        "%%R2_D%%": f"{r2['disp_mean_px']:.1f}",
        "%%SGBM_ROWS%%": "\n".join(sg_rows),
        "%%CNN_ROWS%%": "\n".join(cn_rows),
        "%%REAL_ROWS%%": "\n".join(real_rows),
    }
    for k, v in repls.items():
        tex = tex.replace(k, v)

    out_tex = REP_DIR / "PolarStereo-Micro_最终报告.tex"
    out_tex.write_text(tex, encoding="utf-8")

    for pass_idx in (1, 2):
        res = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", out_tex.name],
            cwd=str(REP_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
        if res.returncode != 0:
            print(f"[xelatex 第 {pass_idx} 遍失败]\n" + res.stdout[-2500:])
            raise SystemExit(1)

    pdf = REP_DIR / "PolarStereo-Micro_最终报告.pdf"
    dst = SUBMIT_DIR / "01_最终报告_PolarStereo-Micro.pdf"
    shutil.copy2(pdf, dst)
    print(f"[报告完成] {pdf} ({pdf.stat().st_size / 1024 / 1024:.2f} MB) -> {dst}")


if __name__ == "__main__":
    main()
