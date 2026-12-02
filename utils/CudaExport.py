"""Full-video NVDEC/CUDA/NVENC export. Static art is prepared once per scene."""
from dataclasses import dataclass, replace
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter

from PIL import Image, ImageEnhance
from utils.PathUtils import resolve_game_video
from utils.TextRenderer import LayoutConfig, TextRenderer, TextStyle
from utils.style_config import resolve_bgm
from utils.theme_artifacts import validate_image_style


RENDERER = Path(__file__).resolve().parents[1] / "native/cuda/windows-x64/render.exe"


def capabilities(renderer):
    try:
        binary = Path(renderer)
        signature = binary.stat()
    except OSError:
        return frozenset()
    return _capabilities(str(binary), signature.st_mtime_ns, signature.st_size)


@lru_cache(maxsize=8)
def _capabilities(renderer, mtime_ns, size):
    try:
        result = subprocess.run([renderer, "--capabilities"], capture_output=True,
                                text=True, timeout=5, check=True)
        return frozenset(result.stdout.splitlines())
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return frozenset()


def supports_av1(renderer):
    return "av1_nvdec=1" in capabilities(renderer)


def available():
    return (sys.platform == "win32" and RENDERER.is_file()
            and (Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/nvcuda.dll").is_file())


class Unsupported(ValueError):
    """The existing renderer handles this input or option."""


@dataclass
class Scene:
    frames: int
    start: float
    info: bool
    video: str
    audio: str
    texture: str
    rect: tuple
    audio_start: float | None = None
    auto_center_align: bool = True
    crop_x: float = 0.
    crop_y: float = 0.


def probe(tool, path):
    return json.loads(subprocess.check_output(
        [tool, "-v", "error", "-show_streams", "-of", "json", path]))["streams"]


def prepare(job, assets, folder, size, fps, ffprobe, profile=None, source_cache=None,
            audio_submit=None):
    style = job["style"]
    if style.get("type") != "maimai" or style["options"].get("content_use_video_bg"):
        raise Unsupported("该模板需要原 GPU 渲染器")
    w, h = size
    paths = style["asset_paths"]
    sources = source_cache if source_cache is not None else {}
    base_layers = {}
    timing = profile if profile is not None else {}
    for key in ("background_s", "card_s", "text_s", "write_s", "probe_s"):
        timing[key] = 0.

    def path(name):
        return str((assets / name).resolve()) if name else ""

    def image(name):
        with Image.open(path(name)) as source:
            return source.convert("RGBA")

    def streams(file):
        if file not in sources:
            begun = perf_counter()
            sources[file] = probe(ffprobe, file) if file else []
            timing["probe_s"] += perf_counter() - begun
        return sources[file]

    def video_stream(file):
        source = next((s for s in streams(file) if s["codec_type"] == "video"), None)
        if not source:
            raise Unsupported(f"素材缺少视频流：{file}")
        if (source.get("codec_name") not in ("h264", "hevc", "vp9", "av1")
                or source.get("pix_fmt") not in ("yuv420p", "yuvj420p", "nv12")):
            raise Unsupported(f"素材需要其他解码格式：{source.get('codec_name')} / {source.get('pix_fmt')}")
        if any(side.get("rotation", 0) for side in source.get("side_data_list", [])):
            raise Unsupported("素材需要旋转显示")
        return source

    audio_style = {"asset_paths": {key: path(paths[key]) for key in ("intro_bgm", "ending_bgm") if key in paths}}
    main_videos = dict.fromkeys(
        path(resolve_game_video(cfg.get("video"), assets))
        for cfg in job.get("main") or [] if cfg.get("video"))
    if main_videos:
        begun = perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for file, result in zip(main_videos, pool.map(lambda file: probe(ffprobe, file), main_videos)):
                sources[file] = result
        timing["probe_s"] += perf_counter() - begun
    tasks = []
    for key in ("intro", "main", "ending"):
        info = key != "main"
        bgm = resolve_bgm(audio_style, key) if info and job.get(key) else None
        for cfg in job.get(key) or []:
            tasks.append((len(tasks), cfg, info, bgm))
    if not tasks:
        return []

    # Workers only read these caches; all media probes and shared layers finish first.
    sources[""] = []
    sources[None] = []
    if any(info for _, _, info, _ in tasks):
        video_stream(path(paths["intro_video_bg"]))
        for _, _, info, bgm in tasks:
            if info and bgm:
                streams(bgm)

    if audio_submit:
        audio_scenes = []
        for _, cfg, info, bgm in tasks:
            frames = int(float(cfg.get("duration", 5 if info else 10)) * fps)
            start = 0 if info else float(cfg.get("start", 0))
            if frames < 1 or not math.isfinite(start) or start < 0:
                raise Unsupported("片段时长或起点无效")
            audio = bgm if info else path(resolve_game_video(cfg.get("video"), assets))
            has_audio = any(s["codec_type"] == "audio" for s in streams(audio))
            audio_scenes.append(Scene(frames, start, info, "", audio if has_audio else "", "",
                                      (0, 0, 0, 0)))
        audio_submit(audio_scenes)

    if any(info for _, _, info, _ in tasks):
        begun = perf_counter()
        base_layers["info"] = image(paths["intro_text_bg"]).resize(size, Image.Resampling.LANCZOS)
        timing["background_s"] += perf_counter() - begun

    def background_name(cfg):
        if not style["options"].get("override_content_default_bg") and cfg.get("bg_image"):
            if Path(path(cfg["bg_image"])).is_file():
                return cfg["bg_image"]
        return paths["content_bg"]

    if any(not info and background_name(cfg) == paths["content_bg"]
           for _, cfg, info, _ in tasks):
        begun = perf_counter()
        background = image(paths["content_bg"]).convert("RGB").resize(size, Image.Resampling.LANCZOS)
        base_layers["default_content"] = ImageEnhance.Brightness(background).enhance(.8).convert("RGBA")
        timing["background_s"] += perf_counter() - begun

    def text_renderer(info):
        ts = style["intro_text_style" if info else "content_text_style"]
        return TextRenderer(
            TextStyle(font_path=path(paths["comment_font"]), font_size=ts["font_size"],
                      color=ts["font_color"], stroke_color=ts.get("stroke_color") if ts["enable_stroke"] else None,
                      stroke_width=ts.get("stroke_width", 0) if ts["enable_stroke"] else 0),
            LayoutConfig(width=max(400, ts["inline_max_chara"] * ts["font_size"]), auto_height=True,
                         padding=(10, 10, 10, 10), line_spacing=ts["interline"] * 1.2,
                         horizontal_align=ts["horizontal_align"], vertical_align="top"))

    if any(cfg.get("text") for _, cfg, _, _ in tasks):
        text_renderer(tasks[0][2])  # Initialize the shared tokenizer before workers start.

    def make_scene(task):
        index, cfg, info, bgm = task
        work = dict(background_s=0., card_s=0., text_s=0., write_s=0.)
        frames = int(float(cfg.get("duration", 5 if info else 10)) * fps)
        start = 0 if info else float(cfg.get("start", 0))
        if frames < 1 or not math.isfinite(start) or start < 0:
            raise Unsupported("片段时长或起点无效")
        if info:
            video = path(paths["intro_video_bg"])
            audio = bgm
            begun = perf_counter()
            layer = base_layers["info"].copy()
            work["background_s"] += perf_counter() - begun
            rect = (0, 0, w, h)
            pos = (int(.16*w), int(.18*h))
        else:
            validate_image_style(path(cfg.get("main_image")), style["type"], style)
            video = path(resolve_game_video(cfg.get("video"), assets))
            audio = video
            bg = background_name(cfg)
            begun = perf_counter()
            if bg == paths["content_bg"]:
                layer = base_layers["default_content"].copy()
            else:
                background = image(bg).convert("RGB").resize(size, Image.Resampling.LANCZOS)
                layer = ImageEnhance.Brightness(background).enhance(.8).convert("RGBA")
            work["background_s"] += perf_counter() - begun
            x, y, side = int(.092*w), int(.328*h), int(.5*h)
            if video:
                source = video_stream(video)
                scaled_width = int(side * source["width"] / source["height"])
                side = min(side, scaled_width)
                layer.paste((0, 0, 0, 0), (x, y, x+side, y+side))
                if float(source.get("duration", math.inf)) + 1e-5 < start + frames/fps:
                    raise Unsupported("游戏片段超出了源视频时长")
            rect = (x, y, side, side)
            if cfg.get("main_image") and Path(path(cfg["main_image"])).is_file():
                begun = perf_counter()
                card = image(cfg["main_image"])
                if card.width != w:
                    card = card.resize((w, int(card.height*w/card.width)), Image.Resampling.LANCZOS)
                layer.alpha_composite(card)
                work["card_s"] += perf_counter() - begun
            pos = (int(.54*w), int(.54*h))
        if cfg.get("text"):
            begun = perf_counter()
            layer.alpha_composite(text_renderer(info).render(cfg["text"]).convert("RGBA"), dest=pos)
            work["text_s"] += perf_counter() - begun
        texture = f"layer-{index}.rgba"
        begun = perf_counter()
        (folder / texture).write_bytes(layer.tobytes())
        work["write_s"] += perf_counter() - begun
        has_audio = any(s["codec_type"] == "audio" for s in streams(audio))
        return (Scene(frames, start, info, video, audio if has_audio else "", texture, rect,
                      auto_center_align=bool(cfg.get("auto_center_align", True))), work)

    scenes = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for scene, work in pool.map(make_scene, tasks):
            scenes.append(scene)
            for key, seconds in work.items():
                timing[key] += seconds
    return scenes


def mux_audio(ffmpeg, scenes, fps, fade, folder):
    started = perf_counter()
    args = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
    graph = []
    levels = {}
    has_signal = False
    first = 0

    def sample(frame):
        return round(frame * 48000 / fps)

    for i, scene in enumerate(scenes):
        length = scene.frames / fps
        gain = 0.
        if scene.audio:
            audio_start = scene.start if scene.audio_start is None else scene.audio_start
            flags = (["-stream_loop", "-1"] if scene.info else []) + ["-ss", str(audio_start), "-t", str(length)]
            args += [*flags, "-i", scene.audio]
            key = (scene.audio, audio_start, scene.frames, scene.info)
            if key not in levels:
                scan = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-nostats", *flags, "-i", scene.audio,
                                       "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"],
                                      capture_output=True, check=True)
                mean = re.search(rb"mean_volume:\s+(-?[\d.]+) dB", scan.stderr)
                peak = re.search(rb"max_volume:\s+(-?[\d.]+) dB", scan.stderr)
                has_signal |= bool(peak and float(peak[1]) > -90)
                levels[key] = max(-20., min(9.5, -20.-float(mean[1]))) if mean else 0.
            gain = levels[key] if abs(levels[key]) > .5 else 0.
        else:
            args += ["-f", "lavfi", "-t", str(length), "-i", "anullsrc=r=48000:cl=stereo"]
        samples = sample(first + scene.frames) - sample(first)
        graph.append(f"[{i}:a:0]aresample=48000,aformat=channel_layouts=stereo,volume={gain}dB,"
                     f"apad,atrim=end_sample={samples},asetpts=PTS-STARTPTS[a{i}]")
        if i:
            overlap = sample(first + fade) - sample(first)
            join = f"acrossfade=ns={overlap}:c1=tri:c2=tri" if overlap else "concat=n=2:v=0:a=1"
            graph.append(f"[{tail}][a{i}]{join}[mix{i}]")
        tail = f"mix{i}" if i else "a0"
        end = first + scene.frames
        first = end - fade
    normalize = has_signal and end >= 3*fps
    graph.append(f"[{tail}]aresample=48000[audio]")
    (folder / "audio.txt").write_text(";".join(graph), encoding="ascii")
    scanned = perf_counter()
    if normalize:
        # Measure the complete mix once, then apply one gain during AAC encoding.
        # Dynamic loudnorm upsamples the entire timeline and dominates this path.
        subprocess.run([*args, "-filter_complex_script", "audio.txt", "-map", "[audio]",
                        "-c:a", "flac", "-ar", "48000", "mixed.flac"], cwd=folder, check=True)
        mixed = perf_counter()
        measure = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-i", "mixed.flac",
                                  "-af", "ebur128=peak=true", "-f", "null", "-"],
                                 cwd=folder, capture_output=True, check=True)
        integrated = re.search(rb"Integrated loudness:\s*I:\s*(-?[\d.]+) LUFS", measure.stderr)
        peak = re.search(rb"True peak:\s*Peak:\s*(-?[\d.]+) dBFS", measure.stderr)
        measured = perf_counter()
        if integrated and peak:
            gain = min(-20. - float(integrated[1]), -2. - float(peak[1]))
            final_filter = f"volume={gain:.3f}dB" if math.isfinite(gain) else "loudnorm=I=-20:TP=-1.5:LRA=11"
        else:
            final_filter = "loudnorm=I=-20:TP=-1.5:LRA=11"
        subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", "mixed.flac",
                        "-af", final_filter, "-c:a", "aac", "-b:a", "192k",
                        "-ar", "48000", "audio.m4a"], cwd=folder, check=True)
        encoded = perf_counter()
    else:
        subprocess.run([*args, "-filter_complex_script", "audio.txt", "-map", "[audio]",
                        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "audio.m4a"],
                       cwd=folder, check=True)
        mixed = encoded = perf_counter()
        measured = mixed
    return dict(scan_s=scanned-started, mix_s=mixed-scanned,
                measure_s=measured-mixed, encode_s=encoded-measured)


def render(job, assets, output, size, fps, fade_seconds, bitrate, ffmpeg, ffprobe, *,
           progress=None, renderer=None, preset="p4"):
    renderer = Path(renderer or os.environ.get("MAIGEN_CUDA_RENDERER", RENDERER)).resolve()
    direct_av1 = supports_av1(renderer)
    direct_wide = "wide_crop=1" in capabilities(renderer)
    if preset not in ("p1", "p4"):
        raise Unsupported(f"未知的 NVENC 预设 {preset}")
    if min(size) < 2 or any(v % 2 for v in size) or int(fps) != fps or fps <= 0:
        raise Unsupported("NV12 输出需要偶数宽高和正整数帧率")
    if fade_seconds < 0 or not math.isfinite(fade_seconds):
        raise Unsupported("无效的转场时间")
    rate = re.fullmatch(r"(\d+)([kKmM]?)", str(bitrate))
    if not rate:
        raise Unsupported(f"无法解析码率 {bitrate}")
    bps = int(rate[1]) * {"": 1, "k": 1000, "m": 1000000}[rate[2].lower()]
    fps = int(fps)
    size = tuple(size)
    fade = round(fade_seconds * fps)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    def report(stage, current, total, name):
        if progress:
            progress(stage, 3, current, total, name)

    start = perf_counter()
    with tempfile.TemporaryDirectory(prefix="cuda-", dir=output.parent) as tmp, \
            ThreadPoolExecutor(max_workers=1) as audio_pool:
        folder = Path(tmp)
        report(0, 0, 1, "准备静态图层")
        layer_work = {}
        source_cache = {}
        audio_futures = []
        scenes = prepare(job, Path(assets), folder, size, fps, ffprobe,
                         profile=layer_work, source_cache=source_cache,
                         audio_submit=lambda audio_scenes: audio_futures.append(
                             audio_pool.submit(mux_audio, ffmpeg, audio_scenes, fps, fade, folder)))
        static_layers_s = perf_counter() - start
        if not scenes:
            raise Unsupported("没有视频片段")
        audio_future = (audio_futures[0] if audio_futures else
                        audio_pool.submit(mux_audio, ffmpeg, [replace(scene) for scene in scenes],
                                          fps, fade, folder))
        transcode_start = perf_counter()
        preprocessing_work = dict(probe_s=0., center_s=0., encode_s=0., verify_s=0., gpu_count=0)
        def prepare_video(item):
            i, scene = item
            if not scene.video:
                return None
            task_start = perf_counter()
            streams = source_cache.get(scene.video)
            if streams is None:
                streams = probe(ffprobe, scene.video)
            source = next(s for s in streams if s["codec_type"] == "video")
            probe_s = perf_counter() - task_start
            sw, sh = int(source["width"]), int(source["height"])
            wide = not scene.info and sw > sh + 2 and scene.auto_center_align
            av1_needs_conversion = source.get("codec_name") == "av1" and not direct_av1
            if not av1_needs_conversion and not wide:
                return None
            if scene.info:
                raise Unsupported("AV1 片头背景需要原 GPU 渲染器")
            filters = []
            center_s = 0.
            crop_x = crop_y = 0.
            if wide:
                center_start = perf_counter()
                import numpy as np
                from utils.VisionUtils import find_circle_center
                midpoint = scene.start + scene.frames / (2 * fps)
                raw = subprocess.check_output([
                    ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-ss", str(midpoint), "-i", scene.video, "-frames:v", "1",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
                ])
                if len(raw) != sw * sh * 3:
                    raise Unsupported("无法读取宽幅素材的圆心检测帧")
                center = find_circle_center(np.frombuffer(raw, dtype=np.uint8).reshape(sh, sw, 3))
                if sw > sh:
                    offset = max(0, min(sw - sh, round((center[0] if center else sw / 2) - sh / 2)))
                    crop_left = 2 * (offset // 2)
                    filters.append(f"crop={sh}:{sh}:{crop_left}:0")
                    crop_x = crop_left - (sw - sh) / 2
                else:
                    offset = max(0, min(sh - sw, round((center[1] if center else sh / 2) - sw / 2)))
                    crop_top = 2 * (offset // 2)
                    filters.append(f"crop={sw}:{sw}:0:{crop_top}")
                    crop_y = crop_top - (sh - sw) / 2
                center_s = perf_counter() - center_start
                if direct_wide:
                    return i, None, crop_x, crop_y, dict(probe_s=probe_s, center_s=center_s,
                                                         encode_s=0., verify_s=0., gpu_count=0)
            converted = folder / f"prepared-{i}.mp4"
            encode_start = perf_counter()
            cpu_command = [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", str(scene.start), "-i", scene.video,
                "-t", str(scene.frames / fps), "-an", "-vf", ",".join([*filters, f"fps={fps}", "format=yuv420p"]),
                "-c:v", "h264_nvenc", "-preset", "p1", "-cq", "16", "-b:v", "0",
                "-bf", "0", str(converted),
            ]
            gpu_used = False
            if av1_needs_conversion and not wide:
                gpu_command = [
                    ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                    "-ss", str(scene.start), "-i", scene.video,
                    "-t", str(scene.frames / fps), "-an", "-r", str(fps),
                    "-frames:v", str(scene.frames), "-c:v", "h264_nvenc",
                    "-preset", "p1", "-cq", "16", "-b:v", "0", "-bf", "0", str(converted),
                ]
                try:
                    subprocess.run(gpu_command, check=True, capture_output=True)
                    gpu_used = True
                except subprocess.CalledProcessError:
                    converted.unlink(missing_ok=True)
            if not gpu_used:
                subprocess.run(cpu_command, check=True)
            encode_s = perf_counter() - encode_start
            verify_start = perf_counter()
            converted_video = next(s for s in probe(ffprobe, converted) if s["codec_type"] == "video")
            if int(converted_video.get("nb_frames", 0)) < scene.frames:
                raise Unsupported("AV1 临时转码帧数不足")
            return i, str(converted), 0., 0., dict(probe_s=probe_s, center_s=center_s,
                                                   encode_s=encode_s, verify_s=perf_counter()-verify_start,
                                                   gpu_count=int(gpu_used))

        with ThreadPoolExecutor(max_workers=3) as pool:
            for result in pool.map(prepare_video, enumerate(scenes)):
                if result is not None:
                    i, converted, crop_x, crop_y, timing = result
                    for key, seconds in timing.items():
                        preprocessing_work[key] += seconds
                    if converted:
                        scenes[i].audio_start = scenes[i].start
                        scenes[i].video = converted
                        scenes[i].start = 0
                    scenes[i].crop_x = crop_x
                    scenes[i].crop_y = crop_y
        prep_finished = perf_counter()
        transcode_s = prep_finished - transcode_start
        if len(scenes) > 1 and fade and (fade <= 1 or any(s.frames / 2 - 1 < fade for s in scenes)):
            raise Unsupported("短片段需要逐段调整转场长度")
        frames = sum(s.frames for s in scenes) - (len(scenes)-1)*fade
        rows = [f"{size[0]} {size[1]} {fps} {fade} {bps} {preset} {len(scenes)}"]
        for s in scenes:
            video = Path(s.video).as_posix() if s.video else ""
            rect = " ".join(map(str, s.rect))
            crop = f"{s.crop_x} {s.crop_y} " if direct_wide else ""
            rows.append(f'{s.frames} {s.start} {int(s.info)} {rect} {0.75 if s.info else 1} '
                        f'{crop}"{video}" "{s.texture}"')
        (folder / "plan.txt").write_text("\n".join(rows)+"\n", encoding="utf-8")
        prepared = perf_counter()
        plan_s = prepared - prep_finished
        # ASCII relative arguments also work when the user's output directory contains Unicode.
        features = capabilities(renderer)
        pipeline = (os.environ.get("MAIGEN_CUDA_PIPELINE") == "1" and
                    "full_pipeline=1" in features)
        prefetch = (os.environ.get("MAIGEN_CUDA_PREFETCH") == "1" and
                    "decoder_prefetch=1" in features)
        mode = "--pipeline" if pipeline else "--prefetch" if prefetch else None
        command = [renderer, *([mode] if mode else []), "plan.txt", "video.mp4"]
        report(1, 0, frames, "CUDA 视频合成")
        native_work = {}
        with (folder / "native.log").open("w+b") as log:
            with subprocess.Popen(command, cwd=folder, stdout=subprocess.PIPE, stderr=log) as child:
                for line in child.stdout:
                    if line.startswith(b"progress "):
                        _, current, total = line.split()
                        report(1, int(current), int(total), "CUDA 视频合成")
                    elif line.startswith(b"profile "):
                        native_work = {key.decode(): float(value) for key, value in
                                       (field.split(b"=", 1) for field in line.split()[1:])}
                if child.wait():
                    log.seek(0)
                    raise RuntimeError(log.read().decode("utf-8", errors="replace")[-1500:] or
                                       f"CUDA 合成器退出码 {child.returncode:#x}")
        rendered = perf_counter()
        report(2, 0, 1, "音频处理与封装")
        audio_work = audio_future.result()
        subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-i", "video.mp4", "-i", "audio.m4a", "-map", "0:v:0", "-map", "1:a:0",
                        "-c", "copy", "muxed.mp4"], cwd=folder, check=True)
        streams = probe(ffprobe, folder / "muxed.mp4")
        video = next(s for s in streams if s["codec_type"] == "video")
        audio = next(s for s in streams if s["codec_type"] == "audio")
        if int(video["nb_frames"]) != frames or abs(float(audio["duration"]) - frames/fps) > .05:
            raise RuntimeError("成片帧数或音轨时长与时间线不一致")
        os.replace(folder / "muxed.mp4", output)
    report(2, 1, 1, "已完成")
    end = perf_counter()
    return dict(frames=frames, fps=fps, preset=preset, prepare_s=prepared-start,
                static_layers_s=static_layers_s, transcode_s=transcode_s,
                plan_s=plan_s, layer_work=layer_work, preprocessing_work=preprocessing_work,
                native_s=rendered-prepared,
                native_work=native_work,
                audio_scan_s=audio_work["scan_s"],
                audio_mux_s=sum(audio_work[key] for key in ("mix_s", "measure_s", "encode_s")),
                audio_work=audio_work,
                audio_mux_verify_s=end-rendered, elapsed_s=end-start, native_fps=frames/(rendered-prepared),
                export_fps=frames/(end-start))
