# -*- coding: utf-8 -*-
"""生成 12 页精简双模块方案 1080p 30fps 汇报视频（严格 ≤180s，目标 110–135s）。

步骤：PowerPoint COM 导出 12 页 1080p PNG -> edge-tts 旁白 -> Pillow 圆角硬字幕 -> ffmpeg 合成。
同步生成完整句式讲稿 `04_PPT/汇报讲稿.md` 与 `05_视频/PolarStereo-Micro_汇报视频.srt`。
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import edge_tts
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "02_代码"
MET = CODE / "outputs" / "metrics"
PPTX = ROOT / "04_PPT" / "PolarStereo-Micro_汇报PPT.pptx"
TMP = CODE / "outputs" / "_video_tmp"
SLIDE_DIR = TMP / "slides_1080p"
VID_DIR = ROOT / "05_视频"
SUBMIT_DIR = ROOT / "提交"
VOICE = "zh-CN-YunxiNeural"
TARGET_MAX_SEC = 165.0


def _font(px: int) -> ImageFont.FreeTypeFont:
    for c in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if Path(c).exists():
            return ImageFont.truetype(c, px)
    return ImageFont.load_default()


def _export_slides_via_powerpoint(pptx: Path, out_dir: Path, expected: int = 12) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("slide*.png"):
        f.unlink()
    ps = f"""
$ErrorActionPreference = 'Stop'
$ppt = New-Object -ComObject PowerPoint.Application
try {{
    $pres = $ppt.Presentations.Open('{str(pptx)}', $true, $false, $false)
    $i = 1
    foreach ($s in $pres.Slides) {{
        $out = Join-Path '{str(out_dir)}' ('slide{{0:D2}}.png' -f $i)
        $s.Export($out, 'PNG', 1920, 1080)
        $i++
    }}
    $pres.Close()
}} finally {{
    $ppt.Quit()
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($ppt) | Out-Null
}}
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=180)
    slides = sorted(out_dir.glob("slide*.png"))
    if len(slides) < expected:
        raise RuntimeError(f"PowerPoint 导出页数不足：{len(slides)}/{expected}")
    return slides[:expected]


def _build_narration() -> list[tuple[str, str]]:
    sg = json.loads((MET / "sgbm_benchmark.json").read_text(encoding="utf-8"))
    cn = json.loads((MET / "cnn_quality_cv.json").read_text(encoding="utf-8"))
    jt = json.loads((MET / "joint_pipeline_eval.json").read_text(encoding="utf-8"))
    s0, sf = sg["summary_table"][0], sg["summary_table"][2]
    c6, c3 = cn["summary_table"][0], cn["summary_table"][1]
    ts = jt["test_summary"]

    return [
        (
            "欢迎审阅 PolarStereo-Micro 项目汇报。本方案采用 SGBM 双目立体匹配与最小 CNN 质量分类的精简联合门控架构。",
            "PolarStereo-Micro · SGBM 与最小 CNN 帧质量分类联合门控",
        ),
        (
            "在生物微结构与材料表面三维观测中，单光路液晶偏振光栅分时拍出左右两帧，通过水平视差恢复相对高度。",
            "单物镜 + LCPG 分时双视角采集，由水平视差恢复相对高度",
        ),
        (
            "系统仅保留两个职责解耦的模块：最小 CNN 判断图像是否可用，SGBM 计算合格图像对的视差和有效掩膜。",
            "双模块串联：CNN 判可用性 · SGBM 算像素视差与有效掩膜",
        ),
        (
            "数据部分修正了 PFM 字节序解析错误，将变体归并为十二个物理场景族，并构造四百五十对六类合成退化样本。",
            "修正 PFM 解析 · 12 物理场景族 · 450 对合成退化标签",
        ),
        (
            "模块一采用 SGBM HH4 模式与五乘五匹配窗口，过滤无效像素后，标定完备时按针孔公式近似换算深度。",
            "SGBM HH4（bs=5, P1=200, P2=800）· 有效掩膜过滤无效视差",
        ),
        (
            "模块二将左右 RGB 拼接为六通道输入，经三层卷积与全局池化，以两万四千余参数输出异常概率并支持融合 NumPy 推理。",
            f"MinimalQualityCNN（{cn['params_6ch']:,} 参数）· 融合 NumPy 等价导出",
        ),
        (
            "三态联合门控先由 CNN 拦截异常图像，再检查 SGBM 有效视差比例，只有两项均达标才允许输出视差或近似深度。",
            "三态联合决策：CNN 拦截 / 有效视差过少 / 合格放行输出",
        ),
        (
            f"在十五个 Middlebury 场景上，默认配置平均误差为 {s0['all15_epe']:.3f} 像素，加入左右一致性检查和中值滤波后降至 {sf['all15_epe']:.3f} 像素。",
            f"实验一：SGBM 默认 EPE {s0['all15_epe']:.3f} px · 滤波后 {sf['all15_epe']:.3f} px",
        ),
        (
            f"五折分组交叉验证中，六通道 CNN 的 AUC 达到 {c6['roc_auc_mean']:.4f}，显著优于三通道单目消融的 {c3['roc_auc_mean']:.4f}，错帧召回提升明显。",
            f"实验二：6 通道 AUC {c6['roc_auc_mean']:.4f} vs 3 通道单目 {c3['roc_auc_mean']:.4f}",
        ),
        (
            f"在三组独立测试场景上，门控实现正常全放行、异常拦截 {ts['abnormal_rejected']} 个；三组重合的真实显微暗帧也被全部拦截。",
            f"实验三：测试集放行 {ts['normal_accepted']}/{ts['normal_total']} · 拦截 {ts['abnormal_rejected']}/{ts['abnormal_total']} · 实拍暗帧全拦截",
        ),
        (
            "总结而言，双模块方案轻量且可解释，后续将补充真实故障标注、提升错帧检测分辨率并完成标准台阶微米标定。",
            "结论与展望：真实标注 · 提升分辨率 · 台阶绝对高度标定",
        ),
        (
            "最后是项目角色分工与复现说明，全部实验指标均由同一批运行日志自动生成。感谢审阅。",
            "项目角色分工 · 完整代码与数据日志可一键复现",
        ),
    ]


def _draw_subtitle_frame(slide_png: Path, text: str, out_png: Path) -> None:
    im = Image.open(slide_png).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    font = _font(30)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 34, 14
    bw, bh = tw + 2 * pad_x, th + 2 * pad_y
    bx = (im.width - bw) // 2
    by = im.height - bh - 34
    d.rounded_rectangle((bx, by, bx + bw, by + bh), radius=18, fill=(8, 19, 38, 208), outline=(94, 234, 212, 165), width=2)
    d.text((bx + pad_x, by + pad_y - 3), text, font=font, fill=(248, 250, 255, 255))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(im, ov).convert("RGB").save(out_png, quality=95)


def _audio_duration(mp3: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(mp3)],
        text=True,
    ).strip()
    return float(out)


def _fmt_srt(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


async def _tts_all(scripts: list[tuple[str, str]], out_dir: Path, rate: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp3s = []
    for i, (spoken, _) in enumerate(scripts, 1):
        fp = out_dir / f"nar_{i:02d}.mp3"
        last_err = None
        for attempt in range(4):
            try:
                comm = edge_tts.Communicate(spoken, VOICE, rate=rate)
                await comm.save(str(fp))
                if fp.exists() and fp.stat().st_size > 1024:
                    last_err = None
                    break
            except Exception as e:
                last_err = e
                await asyncio.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            raise last_err
        mp3s.append(fp)
    return mp3s


def main() -> None:
    VID_DIR.mkdir(parents=True, exist_ok=True)
    SUBMIT_DIR.mkdir(parents=True, exist_ok=True)
    if TMP.exists():
        shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True, exist_ok=True)

    print("[1/4] PowerPoint COM 导出 12 页 1080p PNG...")
    slides = _export_slides_via_powerpoint(PPTX, SLIDE_DIR, expected=12)

    scripts = _build_narration()
    draft = ROOT / "04_PPT" / "汇报讲稿.md"
    lines = ["# PolarStereo-Micro 汇报讲稿（12 页精简双模块版）\n"]
    for i, (spoken, _) in enumerate(scripts, 1):
        lines.append(f"## 第 {i:02d} 页\n\n{spoken}\n")
    draft.write_text("\n".join(lines), encoding="utf-8")

    print("[2/4] 合成 edge-tts 中文神经旁白...")
    audio_dir = TMP / "audio"
    mp3s = asyncio.run(_tts_all(scripts, audio_dir, rate="+6%"))
    durs = [_audio_duration(m) for m in mp3s]
    total_dur = sum(durs)
    print(f"    初始总时长：{total_dur:.2f} s")
    if total_dur > TARGET_MAX_SEC:
        mp3s = asyncio.run(_tts_all(scripts, audio_dir, rate="+20%"))
        durs = [_audio_duration(m) for m in mp3s]
        total_dur = sum(durs)
        print(f"    加速后总时长：{total_dur:.2f} s")

    print("[3/4] 合成圆角硬字幕帧与分段 mp4...")
    frame_dir = TMP / "frames"
    seg_dir = TMP / "segs"
    seg_dir.mkdir(parents=True, exist_ok=True)
    segs = []
    srt_lines = []
    cur = 0.0
    for i, (sl_png, mp3, (_, cap), dur) in enumerate(zip(slides, mp3s, scripts, durs), 1):
        fr = frame_dir / f"f{i:02d}.png"
        _draw_subtitle_frame(sl_png, cap, fr)
        seg = seg_dir / f"seg{i:02d}.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-loop", "1", "-framerate", "30", "-i", str(fr),
            "-i", str(mp3),
            "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
            "-preset", "veryfast", "-crf", "21",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
            "-shortest", str(seg),
        ], check=True)
        segs.append(seg)
        srt_lines.append(f"{i}\n{_fmt_srt(cur)} --> {_fmt_srt(cur + dur)}\n{cap}\n")
        cur += dur

    srt_path = VID_DIR / "PolarStereo-Micro_汇报视频.srt"
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    print("[4/4] 拼接最终 1080p MP4...")
    concat_txt = TMP / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in segs), encoding="utf-8")
    out_mp4 = VID_DIR / "PolarStereo-Micro_汇报视频.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c", "copy", "-movflags", "+faststart", str(out_mp4),
    ], check=True)
    dst_mp4 = SUBMIT_DIR / "04_汇报视频_PolarStereo-Micro.mp4"
    shutil.copy2(out_mp4, dst_mp4)
    final_dur = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(out_mp4)],
        text=True,
    ).strip())
    print(f"[视频完成] {out_mp4} ({final_dur:.2f} s, {out_mp4.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
