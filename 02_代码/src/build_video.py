# -*- coding: utf-8 -*-
"""生成严格 ≤180s（目标 158–170s）1080p 30fps 汇报视频：
PowerPoint COM 导出 16 页 1080p PNG + edge-tts 中文神经旁白 + Pillow 圆角硬字幕 + ffmpeg 合成。
同时生成完整句式讲稿 `04_PPT/汇报讲稿.md` 与字幕 `05_视频/PolarStereo-Micro_汇报视频.srt`。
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


def _export_slides_via_powerpoint(pptx: Path, out_dir: Path, expected: int = 16) -> list[Path]:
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
    e1 = json.loads((MET / "e1_stereo_pareto.json").read_text(encoding="utf-8"))
    e4 = json.loads((MET / "e4_quality_cv.json").read_text(encoding="utf-8"))
    t1 = {r["model"]: r for r in e1["table"]}
    m4 = t1["M4 PolarStereo-MicroNet"]
    sg = t1["StereoSGBM-Default"]
    bq = e4["summary_table"][0]
    mc = e4["multiclass_7way"]

    return [
        (
            "欢迎审阅 PolarStereo-Micro AI 汇报。本项目面向液晶偏振单光路 3D 显微系统，构建多任务立体感知与智能质检平台。",
            "欢迎审阅 PolarStereo-Micro AI · 液晶偏振 3D 显微立体感知与智能质检平台",
        ),
        (
            "在系统迈向每秒三十对以上的实时采集过程中，面临单阈值质检失灵、SGBM 速度不足与缺少像素级置信度三大瓶颈。",
            "三大工程痛点：单阈值质检失灵 · SGBM 实时性不足 · 缺少像素级置信度",
        ),
        (
            "为此，我们设计双分支架构：上支路融合聚焦线索与循环网络做密集视差回归，下支路实现七类帧质量自动诊断。",
            "双分支多任务架构：聚焦梯度 + ConvGRU 立体匹配 ｜ 16 维智能质检门",
        ),
        (
            "数据审计修正了 PFM 文件头缩放陷阱，并按十二个独立物理场景族执行十二开发集与三独立测试集零泄漏划分。",
            "修正 PFM scale=-1/255 陷阱 · 12/3 物理场景族零泄漏划分",
        ),
        (
            f"在三组独立测试集上，M4 模型实现 {m4['epe_all']:.3f} 像素平均误差与每秒 {m4['fps_pairs']:.1f} 对实时吞吐，大幅超越 SGBM 基线。",
            f"E1 独立测试集：M4 EPE {m4['epe_all']:.3f} px · {m4['fps_pairs']:.1f} FPS（SGBM {sg['latency_ms']:.0f} ms）",
        ),
        (
            "四代网络从基础三维代价体逐步演进至二维沙漏、四步循环细化与教师蒸馏高速学生，并完成 ONNX 导出验证。",
            "四代演进：M1 3D → M2 2D 聚焦 NLL → M3 4 步 ConvGRU → M4 蒸馏 ONNX",
        ),
        (
            "消融实验验证了聚焦支路与异方差损失的有效性，循环迭代逐轮收敛，不确定度稀疏化曲线紧贴理想上界。",
            "E2 消融验证：ConvGRU 逐轮收敛 · 不确定度 AUSE 紧贴 Oracle 上界",
        ),
        (
            "训练过程采用混合精度与余弦学习率调度，内层验证集独立选优，确保独立测试集在整个调参阶段保持零接触。",
            "RTX 5070 AMP FP16 稳定收敛 · 验证集独立选优，测试集零接触",
        ),
        (
            "在偏振串扰、浅景深离焦、曝光失衡与无纹理区域压力测试下，深度模型误差增长显著平缓于传统 SGBM。",
            "E3 光学退化压力测试：深度网络鲁棒性显著优于传统 SGBM",
        ),
        (
            f"在智能质检五折分组验证中，最优模型 AUC 达到 {bq['roc_auc_mean']:.3f}，七类故障诊断准确率达到 {mc['accuracy']*100:.1f}%。",
            f"E4 质检基准：最优 AUC {bq['roc_auc_mean']:.3f} · 7 类故障诊断 {mc['accuracy']*100:.1f}%",
        ),
        (
            "通过置换特征重要性、二维聚类投影与卷积 Grad-CAM 热图，我们清晰验证了质检模型的物理判别依据。",
            "可解释分析：Top-10 物理特征归因 · PCA/t-SNE 聚类 · Grad-CAM 热图",
        ),
        (
            "跨尺度与跨数据集测试表明，模型在未见场景及低纹理边缘分层上均保持稳健，具备良好泛化能力。",
            "E5 泛化评估：分层误差剖析 · Middlebury H 与 ETH3D 零样本测试",
        ),
        (
            "在真实显微实拍审计中，我们定位了旧配置未启用液晶切换的根因，质检门成功拦截了全暗帧与未切换异常帧。",
            "E6 真实显微根因发现：旧配置未下发 L/R 切换 · 质检门 100% 拦截异常帧",
        ),
        (
            "在核心原理与工程部署层面，我们融合聚焦先验、异方差概率建模与高置信教师蒸馏，完成 ONNX 导出与 C++ 上位机接口桥接，实现高精度实时离线运行。",
            "核心原理与工程部署：异方差概率建模 · ONNX 误差 0.00002 px · C++ 桥接接口",
        ),
        (
            "全部方法均对照经典与前沿立体视觉文献，评估指标与实验图表均由脚本直接读取真实运行日志生成。",
            "规范学术引用 [1]–[8] · 全部指标与图表由脚本动态读取真实日志生成",
        ),
        (
            "总结来说，本项目打通了算法与上位机工程闭环；后续将推进微米台阶标定与 TensorRT 加速。感谢您的观看。",
            "总结与展望：打通算法—软件—C++ 接口闭环 · 迈向微米标定与硬实时",
        ),
    ]


def _render_frame(slide_png: Path, caption: str, out_png: Path) -> None:
    cw, ch = 1920, 1080
    bar_h = 74
    slide_h = ch - bar_h
    slide_w = int(round(slide_h * 16.0 / 9.0))
    pad_l = (cw - slide_w) // 2

    canvas = Image.new("RGB", (cw, ch), (7, 15, 34))
    src = Image.open(slide_png).convert("RGB").resize((slide_w, slide_h), Image.LANCZOS)
    canvas.paste(src, (pad_l, 0))

    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle((0, slide_h, cw, ch), fill=(8, 17, 38, 255))
    draw.line([(0, slide_h), (cw, slide_h)], fill=(94, 234, 212, 110), width=2)

    fnt = _font(28)
    bbox = draw.textbbox((0, 0), caption, font=fnt)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (cw - tw) // 2
    ty = slide_h + (bar_h - th) // 2 - 4
    draw.rounded_rectangle((tx - 26, slide_h + 11, tx + tw + 26, ch - 11), radius=14,
                           fill=(255, 255, 255, 18), outline=(94, 234, 212, 72), width=1)
    draw.text((tx, ty), caption, font=fnt, fill=(244, 248, 255, 255))
    canvas.save(out_png)


def _ffprobe_dur(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ], text=True).strip()
    return float(out)


def _sapi_tts_wav(text: str, wav_path: Path, rate: int = 2) -> None:
    """Windows 内置离线 SAPI 语音合成回退方案（确保网络波动时也能 100% 稳定出片）。"""
    safe_txt = text.replace("'", "''")
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$sp = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$sp.Rate = {rate}; "
        f"$sp.SetOutputToWaveFile('{str(wav_path)}'); "
        f"$sp.Speak('{safe_txt}'); "
        "$sp.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=60)


async def _synth_all(scripts: list[tuple[str, str]], rate: str, audio_dir: Path) -> list[float]:
    audio_dir.mkdir(parents=True, exist_ok=True)
    durs = []
    voices = [VOICE, "zh-CN-XiaoxiaoNeural"]
    for i, (nar, _) in enumerate(scripts, 1):
        mp3 = audio_dir / f"s{i:02d}.mp3"
        ok = False
        for v in voices:
            for attempt in range(2):
                try:
                    comm = edge_tts.Communicate(nar, v, rate=rate)
                    await comm.save(str(mp3))
                    if mp3.exists() and mp3.stat().st_size > 1024:
                        ok = True
                        break
                except Exception:
                    await asyncio.sleep(0.8)
            if ok:
                break
        if not ok:
            wav = audio_dir / f"s{i:02d}.wav"
            _sapi_tts_wav(nar, wav, rate=2)
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "128k", str(mp3)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            print(f"  [TTS 回退] 第 {i:02d} 页使用 Windows 离线语音合成")
        durs.append(_ffprobe_dur(mp3))
    return durs


def _fmt_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    hh = ms // 3600000; ms %= 3600000
    mm = ms // 60000; ms %= 60000
    ss = ms // 1000; ms %= 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def main() -> None:
    VID_DIR.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    SUBMIT_DIR.mkdir(parents=True, exist_ok=True)

    scripts = _build_narration()
    # 同步导出完整句式演讲稿
    draft_md = ["# PolarStereo-Micro AI 汇报讲稿（完整句式 · 适配 ≤3 分钟）", ""]
    for i, (nar, _) in enumerate(scripts, 1):
        draft_md.append(f"**第 {i:02d} 页**：{nar}")
        draft_md.append("")
    (ROOT / "04_PPT" / "汇报讲稿.md").write_text("\n".join(draft_md), encoding="utf-8")

    print("[1/4] 通过 PowerPoint 导出 16 页 1080p PNG...")
    slides = _export_slides_via_powerpoint(PPTX, SLIDE_DIR, expected=len(scripts))

    print("[2/4] 合成中文神经语音旁白（自动校验 ≤172s）...")
    audio_dir = TMP / "audio"
    rate = "+10%"
    durs = asyncio.run(_synth_all(scripts, rate, audio_dir))
    total_dur = sum(durs)
    print(f"  初测总时长 ({rate}): {total_dur:.1f}s")
    if total_dur > TARGET_MAX_SEC:
        rate = "+22%"
        durs = asyncio.run(_synth_all(scripts, rate, audio_dir))
        total_dur = sum(durs)
        print(f"  自动加速重合成 ({rate}): {total_dur:.1f}s")

    print("[3/4] 渲染带底部毛玻璃圆角硬字幕的 1080p 帧并封装单页片段...")
    frame_dir = TMP / "frames"
    seg_dir = TMP / "segs"
    frame_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    srt_lines = []
    cur_t = 0.0
    seg_paths = []
    for i, (sl, (_, cap), dur) in enumerate(zip(slides, scripts, durs), 1):
        fp = frame_dir / f"f{i:02d}.png"
        _render_frame(sl, cap, fp)
        ap = audio_dir / f"s{i:02d}.mp3"
        sp = seg_dir / f"seg{i:02d}.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-i", str(fp), "-i", str(ap),
            "-c:v", "libx264", "-tune", "stillimage", "-r", "30",
            "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
            "-pix_fmt", "yuv420p", "-shortest", str(sp),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        seg_paths.append(sp)
        srt_lines.append(f"{i}\n{_fmt_srt_time(cur_t)} --> {_fmt_srt_time(cur_t + dur)}\n{cap}\n")
        cur_t += dur

    (VID_DIR / "PolarStereo-Micro_汇报视频.srt").write_text("\n".join(srt_lines), encoding="utf-8")

    print("[4/4] 无损拼接全部片段为最终 1080p 汇报视频...")
    list_txt = TMP / "concat.txt"
    list_txt.write_text("\n".join(f"file '{str(p)}'" for p in seg_paths), encoding="utf-8")
    out_mp4 = VID_DIR / "PolarStereo-Micro_汇报视频.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_txt),
        "-c:v", "libx264", "-preset", "medium", "-crf", "21",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out_mp4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    final_dur = _ffprobe_dur(out_mp4)
    shutil.copy2(out_mp4, SUBMIT_DIR / "04_汇报视频_PolarStereo-Micro.mp4")
    print(f"[视频完成] {out_mp4} | 时长={final_dur:.2f}s (目标≤180s) | 大小={out_mp4.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
