# -*- coding: utf-8 -*-
"""生成 20 页汇报 PPT 对应的 1080p 30fps 视频（严格 ≤180s，目标 150–170s）。

步骤：PowerPoint COM 导出 20 页 1080p PNG -> edge-tts 旁白（含重试）-> Pillow 硬字幕 -> ffmpeg 合成。
同步生成完整句式讲稿 `04_PPT/汇报讲稿.md` 与 `05_视频/PolarStereo-Micro_汇报视频.srt`。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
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
        ("欢迎审阅 PolarStereo-Micro 项目汇报。本项目面向液晶三维显微系统，构建前置轻量 CNN 质检与后置 SGBM 视差重建的联合门控方案。", "面向液晶 3D 显微成像的双目质检与视差重建系统"),
        ("第一部分是项目目标与需求分析。我们把任务拆解为双目二分类质检和立体匹配，明确了输入输出、量化指标与离线边界约束。", "目标需求：二分类质检 + SGBM 匹配 · 输入输出与约束"),
        ("液晶偏振光栅让单物镜交替拍出左右两帧，但图像退化时 SGBM 不报错仍会输出错误视差图，因此必须前置图像质量检测。", "LCPG 单光路分时成像与 SGBM 静默失效风险"),
        ("像素视差仅反映横向偏移，必须结合焦距、基线和标定零点偏移，方可按针孔模型换算为物理深度。", "物理换算：z = f · b / (d + doffs)"),
        ("通过三角投影相减消去横向坐标 X，深度只由视差决定；但无标准台阶时仅输出相对轮廓，不能虚报微米绝对精度。", "三角推导与远心光路适用前提"),
        ("第二部分是数据预处理。我们基于公开数据集按十二个物理场景族无泄漏划分，并构造了四百五十对合成退化样本。", "数据来源：12 物理场景族 · 450 对合成标签"),
        ("预处理修正了 PFM 字节序，将无效值设为 NaN 并按重叠区统计有效率；输入归一化后用一点五倍权重补偿类别不平衡。", "预处理细节：解码修正 · 缺失处理 · 归一化 · 不平衡补偿"),
        ("第三部分是模型设计与参数设置。系统先由最小 CNN 判断图像是否可用，再把合格图像交给 SGBM 计算视差。", "总体流程：先 CNN 质检拦截，再 SGBM 视差匹配"),
        ("首先介绍模型一：MinimalQualityCNN。它把左右 RGB 拼成六通道输入，经三层卷积和全局平均池化，仅含两万四千三百零五个参数。", f"模型一 CNN：{cn['params_6ch']:,} 参数 · 六通道双目结构"),
        ("CNN 采用加权二元交叉熵、余弦退火 Adam 优化器和五折分组交叉验证，并导出数值等价的融合 NumPy 权重实现离线部署。", "CNN 超参数表、正则化与免 PyTorch 融合导出"),
        ("接着介绍模型二：SGBM 半全局立体匹配。它在灰度图上做代价聚合与平滑，参数直观可解释，无需训练数据。", "模型二 SGBM：半全局原理与超参数依据"),
        ("第一段 SGBM 代码定义五乘五窗口和惩罚参数，调用匹配器计算浮点视差，并在可匹配重叠区统计有效覆盖率。", "SGBM 代码 1/3：参数、匹配计算与重叠有效率"),
        ("第二段代码通过水平翻转计算反向视差，执行左右一致性检查与三乘三中值滤波，有效清除遮挡与孤立噪点。", "SGBM 代码 2/3：LRC 检查（1.5 px）与中值清洗"),
        ("第三段代码在标定完整时按缩放比例换算近似深度；缺乏标定时严格返回空值，避免在缺乏标定时推算微米级高度。", "SGBM 代码 3/3：针孔近似深度换算与边界保护"),
        (f"第四部分是实验结果分析。先看 CNN 消融：六通道 AUC 达 {c6['roc_auc_mean']:.4f}，显著优于单目 {c3['roc_auc_mean']:.4f}，错帧召回升至七成以上。", f"实验一 CNN 消融：6ch AUC {c6['roc_auc_mean']:.4f} vs 3ch {c3['roc_auc_mean']:.4f}"),
        (f"再看 SGBM 基准对比：十五个场景上，加入后处理使平均误差从 {s0['all15_epe']:.3f} 降至 {sf['all15_epe']:.3f} 像素，大窗口误差反而回升。", f"实验二 SGBM 对比：{s0['all15_epe']:.3f} → {sf['all15_epe']:.3f} px（Bad-3 {sf['all15_bad3']:.2f}%）"),
        ("联合门控采用三态判定：CNN 异常概率超零点五直接拦截，重叠区有效率低于零点二五同样阻断深度输出。", "实验三 联合门控：p > 0.50 拦截 · 重叠 r < 0.25 拒算"),
        (f"综合各项核心指标：双目 CNN 异常召回率达百分之九十二，SGBM 经后处理误差降低约百分之二十四，独立测试集正常零误报并拦截 {ts['abnormal_rejected']} 例异常。", f"核心指标汇总：CNN 召回 92.0% · SGBM 误差降 24% · 测试拦截 {ts['abnormal_rejected']}/{ts['abnormal_total']}"),
        ("真实显微三组双视图经极线对齐后，透射曲霉与草履虫均正常放行，反射铁板暗场触发域偏移告警，但不宣称微米绝对误差。", "实验四 真实显微：曲霉与草履虫放行 · 铁板暗场告警"),
        ("第五部分是总结与改进建议。后续将采集真实标注集解决暗场域偏移、提升错帧召回，并完成标准台阶微米级标定。感谢审阅。", "项目总结、局限剖析、三条改进建议与参考文献"),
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


def _sapi_fallback_to_mp3(spoken: str, out_mp3: Path, rate_str: str) -> None:
    """离线兜底：使用 Windows SAPI (Microsoft Huihui Desktop) 合成 WAV 再转 MP3。"""
    txt_p = out_mp3.with_suffix(".txt")
    wav_p = out_mp3.with_suffix(".wav")
    txt_p.write_text(spoken, encoding="utf-8")
    sapi_rate = 2 if "+2" in rate_str else 1
    ps = (
        "$ErrorActionPreference = 'Stop'; "
        "Add-Type -AssemblyName System.Speech; "
        "$sp = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$sp.SelectVoice('Microsoft Huihui Desktop'); "
        f"$sp.Rate = {sapi_rate}; "
        f"$sp.SetOutputToWaveFile('{str(wav_p)}'); "
        f"$t = Get-Content -Raw -Encoding UTF8 '{str(txt_p)}'; "
        "$sp.Speak($t); "
        "$sp.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=60)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(wav_p), "-c:a", "libmp3lame", "-q:a", "4", str(out_mp3)],
        check=True,
    )
    for tmp_f in (txt_p, wav_p):
        if tmp_f.exists():
            tmp_f.unlink()


async def _tts_all(scripts: list[tuple[str, str]], out_dir: Path, rate: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or None
    mp3s = []
    for i, (spoken, _) in enumerate(scripts, 1):
        h = hashlib.md5((spoken + "|" + rate + "|" + VOICE).encode("utf-8")).hexdigest()[:8]
        fp = out_dir / f"nar_{i:02d}_{h}.mp3"
        if fp.exists() and fp.stat().st_size > 2048:
            mp3s.append(fp)
            continue
        last_err = None
        for attempt in range(5):
            # 优先走环境变量代理，偶数次失败后交替尝试直连
            use_proxy = env_proxy if (env_proxy and attempt % 2 == 0) else None
            try:
                comm = edge_tts.Communicate(
                    spoken, VOICE, rate=rate,
                    proxy=use_proxy, connect_timeout=30, receive_timeout=60,
                )
                await comm.save(str(fp))
                if fp.exists() and fp.stat().st_size > 2048:
                    last_err = None
                    break
            except Exception as e:
                last_err = e
                await asyncio.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            print(f"    [告警] 第 {i:02d} 页 edge-tts 5 次失败（{type(last_err).__name__}），切换本机 SAPI 离线语音兜底")
            _sapi_fallback_to_mp3(spoken, fp, rate)
        mp3s.append(fp)
    return mp3s


def main() -> None:
    VID_DIR.mkdir(parents=True, exist_ok=True)
    SUBMIT_DIR.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    frame_dir = TMP / "frames"
    seg_dir = TMP / "segs"
    for d in (frame_dir, seg_dir):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    existing_slides = sorted(SLIDE_DIR.glob("slide*.png")) if SLIDE_DIR.exists() else []
    ppt_mtime = PPTX.stat().st_mtime
    if len(existing_slides) >= 20 and min(s.stat().st_mtime for s in existing_slides[:20]) >= ppt_mtime:
        print("[1/4] 复用已导出的最新 20 页 1080p PNG...")
        slides = existing_slides[:20]
    else:
        print("[1/4] PowerPoint COM 导出 20 页 1080p PNG...")
        slides = _export_slides_via_powerpoint(PPTX, SLIDE_DIR, expected=20)

    scripts = _build_narration()
    draft = ROOT / "04_PPT" / "汇报讲稿.md"
    lines = ["# PolarStereo-Micro 汇报讲稿（20 页完整书面版）\n"]
    for i, (spoken, _) in enumerate(scripts, 1):
        lines.append(f"## 第 {i:02d} 页\n\n{spoken}\n")
    draft.write_text("\n".join(lines), encoding="utf-8")

    print("[2/4] 合成 edge-tts 中文神经旁白（透传代理 + 断点缓存）...")
    audio_dir = TMP / "audio"
    mp3s = asyncio.run(_tts_all(scripts, audio_dir, rate="+10%"))
    durs = [_audio_duration(m) for m in mp3s]
    total_dur = sum(durs)
    print(f"    初始总时长：{total_dur:.2f} s")
    tempo = 1.0
    if total_dur > TARGET_MAX_SEC:
        mp3s = asyncio.run(_tts_all(scripts, audio_dir, rate="+22%"))
        durs = [_audio_duration(m) for m in mp3s]
        total_dur = sum(durs)
        print(f"    加速后总时长：{total_dur:.2f} s")
    if total_dur > TARGET_MAX_SEC:
        tempo = min(1.35, total_dur / 168.0)
        print(f"    应用不变调 atempo={tempo:.4f} 收紧至目标约 {total_dur / tempo:.2f} s")

    print("[3/4] 合成圆角硬字幕帧与分段 mp4...")
    seg_dir.mkdir(parents=True, exist_ok=True)
    segs = []
    srt_lines = []
    cur = 0.0
    for i, (sl_png, mp3, (_, cap), dur) in enumerate(zip(slides, mp3s, scripts, durs), 1):
        fr = frame_dir / f"f{i:02d}.png"
        _draw_subtitle_frame(sl_png, cap, fr)
        seg = seg_dir / f"seg{i:02d}.mp4"
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-loop", "1", "-framerate", "30", "-i", str(fr),
            "-i", str(mp3),
        ]
        if tempo > 1.001:
            cmd += ["-af", f"atempo={tempo:.4f}"]
        cmd += [
            "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
            "-preset", "veryfast", "-crf", "22",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
            "-shortest", str(seg),
        ]
        subprocess.run(cmd, check=True)
        segs.append(seg)
        seg_dur = dur / tempo
        srt_lines.append(f"{i}\n{_fmt_srt(cur)} --> {_fmt_srt(cur + seg_dur)}\n{cap}\n")
        cur += seg_dur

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
