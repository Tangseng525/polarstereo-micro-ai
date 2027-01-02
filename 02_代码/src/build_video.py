# -*- coding: utf-8 -*-
"""生成 20 页汇报 PPT 对应的 1080p 30fps 视频（严格 ≤180s，目标 150–170s）。

步骤：PowerPoint COM 导出 20 页 1080p PNG -> edge-tts 旁白（含重试）-> Pillow 硬字幕 -> ffmpeg 合成。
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
TARGET_MAX_SEC = 172.0


def _font(px: int) -> ImageFont.FreeTypeFont:
    for c in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if Path(c).exists():
            return ImageFont.truetype(c, px)
    return ImageFont.load_default()


def _export_slides_via_powerpoint(pptx: Path, out_dir: Path, expected: int = 20) -> list[Path]:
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
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=240)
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
        ("欢迎审阅 PolarStereo-Micro 项目汇报。今天介绍我们给液晶 3D 显微系统设计的图像安检员方案。", "给液晶 3D 显微系统配一个“图像安检员”"),
        ("系统的目标是在算高度之前先判断左右图能不能用；不能用就拦住，能用才算视差。", "先判“有没有毛病” · 再算“像素错开多少” · 最后决定“能不能出深度”"),
        ("液晶偏振光栅让单物镜交替拍出左右两帧，但退化时 SGBM 不报错仍会输出错误视差图。", "LCPG 单光路分时成像与 SGBM 静默出错风险"),
        ("像素视差只是原料，必须结合焦距、基线和标定零点偏移才能换算为物理深度。", "针孔模型：z = f · b / (d + doffs)"),
        ("通过建立坐标、写出投影并左右相减，横向位置 X 被消去，深度只由视差决定。", "三步推导：X 在相减时消去，Z = f · b / d"),
        ("忽略装调误差、缩放比例或远心成像前提都会造成偏移，因此本项目定位为可复现算法原型。", "公式成立不等于微米精度已经成立"),
        ("整个流程分为五步：图像检查、CNN 质检、异常拦截、SGBM 匹配和合格输出。", "端到端五步流程：从左右图像到“放行 / 拦截”"),
        ("我们修正了 PFM 字节序解析，按十二个场景族构造了四百五十对程序合成退化样本。", "Middlebury v3 · 12 物理场景族 · 450 对合成标签"),
        ("SGBM 在灰度图上做代价计算与半全局平滑，输出浮点视差与有效掩膜。", "SGBM 作为不依赖训练数据的传统视觉基线"),
        ("第一段代码定义五乘五窗口、搜索视差与平滑惩罚参数，并将范围向上取整为十六的倍数。", "代码讲解 1/4：SGBMConfig 与搜索视差边界"),
        ("第二段代码调用匹配器计算视差，除以十六转成浮点，并用掩膜剔除无效和越界值。", "代码讲解 2/4：匹配计算与有效掩膜 valid_mask"),
        ("第三段代码通过翻转图像计算反向视差，做左右一致性检查和中值滤波去除孤立噪声。", "代码讲解 3/4：LRC 检查（1.5 px）与 3×3 中值滤波"),
        ("第四段代码按缩放比例同步调整焦距和偏移，标定缺失时返回空值而不编造微米深度。", "代码讲解 4/4：针孔近似深度换算与边界保护"),
        (f"在十五个场景上，加入后处理使平均误差从 {s0['all15_epe']:.3f} 降至 {sf['all15_epe']:.3f} 像素，大窗口误差反而回升。", f"SGBM 实测：{s0['all15_epe']:.3f} → {sf['all15_epe']:.3f} px（Bad-3 {sf['all15_bad3']:.2f}%）"),
        ("最小 CNN 把左右 RGB 拼成六通道输入，仅用两万四千余参数就能感知双目关系异常。", f"MinimalQualityCNN：{cn['params_6ch']:,} 参数 · 融合 NumPy 等价导出"),
        (f"六通道 CNN 的 AUC 达到 {c6['roc_auc_mean']:.4f}，显著优于单目 {c3['roc_auc_mean']:.4f}，错帧召回从两成升至七成以上。", f"消融对比：6 通道 AUC {c6['roc_auc_mean']:.4f} vs 3 通道 {c3['roc_auc_mean']:.4f}"),
        ("联合门控采用三态判定：异常概率超零点五直接拦截，有效视差低于零点二五同样不输出深度。", "三态联合门控：p > 0.50 拦截 · r < 0.25 覆盖不足 · 否则放行"),
        (f"独立测试集实现正常全放行、异常拦截 {ts['abnormal_rejected']} 个，仅有一例接近阈值的模糊帧漏检。", f"指标解读：放行 {ts['normal_accepted']}/{ts['normal_total']} · 拦截 {ts['abnormal_rejected']}/{ts['abnormal_total']}"),
        ("三组真实显微样例左右差极小且有效率极低，系统全部建议重采，但不宣称微米级绝对精度。", "真实显微 3 组：CNN >0.989 全拦截（定性告警）"),
        ("最后请记住三句话：算法解耦分工、明确证据边界、诚实说明阈值性质。感谢审阅。", "结论与答辩口径 · 角色分工与参考文献"),
    ]


def _draw_subtitle_frame(slide_png: Path, text: str, out_png: Path) -> None:
    im = Image.open(slide_png).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    font = _font(28)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 32, 12
    bw, bh = tw + 2 * pad_x, th + 2 * pad_y
    bx = (im.width - bw) // 2
    by = im.height - bh - 26
    d.rounded_rectangle((bx, by, bx + bw, by + bh), radius=16, fill=(8, 19, 38, 210), outline=(94, 234, 212, 165), width=2)
    d.text((bx + pad_x, by + pad_y - 3), text, font=font, fill=(248, 250, 255, 255))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(im, ov).convert("RGB").save(out_png, quality=94)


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

    print("[1/4] PowerPoint COM 导出 20 页 1080p PNG...")
    slides = _export_slides_via_powerpoint(PPTX, SLIDE_DIR, expected=20)

    scripts = _build_narration()
    draft = ROOT / "04_PPT" / "汇报讲稿.md"
    lines = ["# PolarStereo-Micro 汇报讲稿（20 页完整草稿版）\n"]
    for i, (spoken, _) in enumerate(scripts, 1):
        lines.append(f"## 第 {i:02d} 页\n\n{spoken}\n")
    draft.write_text("\n".join(lines), encoding="utf-8")

    print("[2/4] 合成 edge-tts 中文神经旁白...")
    audio_dir = TMP / "audio"
    mp3s = asyncio.run(_tts_all(scripts, audio_dir, rate="+10%"))
    durs = [_audio_duration(m) for m in mp3s]
    total_dur = sum(durs)
    print(f"    初始总时长：{total_dur:.2f} s")
    if total_dur > TARGET_MAX_SEC:
        mp3s = asyncio.run(_tts_all(scripts, audio_dir, rate="+22%"))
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
            "-preset", "veryfast", "-crf", "22",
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
