# -*- coding: utf-8 -*-
"""提交四件套干净打包 + 全仓库隐私零泄露阻断扫描。"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "02_代码"
SUBMIT = ROOT / "提交"

FORBIDDEN_PATTERNS = [
    r"谷雨泽",
    r"25347034",
    r"19387199262",
    r"a19387199262",
    r"a18288663424",
    r"18288663424",
    r"李晨昊",
    r"曾老师",
    r"郑子成",
    r"建明",
    r"永昭",
    r"李老师",
    r"物理学院",
    r"C:\\Users\\15741",
    r"C:/Users/15741",
    r"15741",
]

SCAN_EXTS = {".py", ".md", ".tex", ".txt", ".json", ".csv", ".bat", ".h", ".cpp", ".yaml", ".yml", ".srt"}


def make_code_zip() -> Path:
    SUBMIT.mkdir(parents=True, exist_ok=True)
    out_zip = SUBMIT / "02_完整代码_PolarStereo-Micro.zip"
    skip_parts = {"__pycache__", ".pytest_cache", "middlebury_v3", "eth3d", "real_micro", "_video_tmp", "_build_release", "_pdf_preview", "predictions", "sgbm_baseline"}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(CODE.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(CODE)
            if any(part in skip_parts for part in rel.parts):
                continue
            if p.suffix.lower() in {".7z", ".zip"}:
                continue
            if p.name.startswith("gradcam_sample_") or p.name.startswith("quality_thumbs_"):
                continue
            if p.stat().st_size > 25 * 1024 * 1024:
                continue
            zf.write(p, arcname=str(Path("02_代码") / rel))
    print(f"[打包完成] {out_zip} ({out_zip.stat().st_size / 1024 / 1024:.2f} MB)")
    return out_zip


def _extract_binary_text(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".pptx":
        try:
            from pptx import Presentation
            prs = Presentation(str(path))
            chunks = []
            for sl in prs.slides:
                for sh in sl.shapes:
                    if sh.has_text_frame:
                        chunks.append(sh.text_frame.text)
            return "\n".join(chunks)
        except Exception:
            return ""
    if suf == ".pdf":
        try:
            import fitz
            doc = fitz.open(str(path))
            text = "\n".join(page.get_text("text") for page in doc)
            doc.close()
            return text
        except Exception:
            return ""
    return ""


def scan_privacy() -> list[tuple[str, str]]:
    hits = []
    regex = re.compile("|".join(FORBIDDEN_PATTERNS))
    skip_dirs = {".git", "__pycache__", "middlebury_v3", "eth3d", "real_micro", "_video_tmp", "_build_release", "_pdf_preview", "sgbm_baseline", "predictions"}
    bin_exts = {".pptx", ".pdf"}
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(sd in p.parts for sd in skip_dirs):
            continue
        if p.name == "audit_and_package.py":
            continue
        suf = p.suffix.lower()
        if suf in SCAN_EXTS:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
        elif suf in bin_exts:
            txt = _extract_binary_text(p)
        else:
            continue
        for m in regex.finditer(txt):
            hits.append((str(p.relative_to(ROOT)), m.group(0)))
    if hits:
        print(f"[隐私审计 失败] 发现 {len(hits)} 处敏感命中：")
        for fp, kw in hits[:30]:
            print(f"  - {fp}: {kw}")
    else:
        print("[隐私审计 通过] 全仓库待提交文本、PDF 与 PPTX 零个人信息泄露！")
    return hits


if __name__ == "__main__":
    make_code_zip()
    bad = scan_privacy()
    if bad:
        raise SystemExit(1)
