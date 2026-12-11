"""Input ingest: YouTube URL / video file / audio file -> work folder with
  song.wav (model input, 44.1 kHz stereo PCM), bgm.ogg (BMS BGM), bga.mp4 (muted H.264 BGA, if video),
  stage.png (640x480 STAGEFILE), banner.png (300x80), thumb.jpg (UI preview) + metadata (title, artist, duration).
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

AUDIO_EXT = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus", ".aiff", ".aif", ".wma"}
VIDEO_EXT = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg"}
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"


def is_url(s):
    return bool(re.match(r"^https?://", str(s).strip()))


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {p.stderr[-800:]}")
    return p.stdout


def probe(path):
    out = json.loads(run([FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]))
    v = [s for s in out["streams"] if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") != 1]
    pic = [s for s in out["streams"] if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") == 1]
    a = [s for s in out["streams"] if s.get("codec_type") == "audio"]
    tags = {k.lower(): v_ for k, v_ in (out.get("format", {}).get("tags") or {}).items()}
    return dict(duration=float(out.get("format", {}).get("duration") or 0), has_video=bool(v), has_cover=bool(pic),
                has_audio=bool(a), title=tags.get("title", ""), artist=tags.get("artist", ""),
                width=int(v[0].get("width", 0)) if v else 0, height=int(v[0].get("height", 0)) if v else 0)


def youtube_info(url):
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True}) as y:
        info = y.extract_info(url, download=False)
    # YouTube sometimes lists thumbnails that do not exist (404), the "best" one included: keep every candidate,
    # best first, plus the plain hqdefault that every video has
    ths = [t["url"] for t in sorted(info.get("thumbnails") or [], key=lambda t: (t.get("preference") or 0), reverse=True)
           if t.get("url")]
    if info.get("thumbnail"):
        ths.insert(0, info["thumbnail"])
    if info.get("id"):
        ths.append(f"https://i.ytimg.com/vi/{info['id']}/hqdefault.jpg")
    ths = list(dict.fromkeys(ths))
    return dict(title=info.get("title", ""), artist=info.get("artist") or info.get("uploader", ""),
                duration=float(info.get("duration") or 0), thumbnail=info.get("thumbnail", ""), thumbnails=ths,
                id=info.get("id", ""))


def youtube_download(url, work, progress=None):
    import yt_dlp

    def hook(d):
        if progress and d.get("status") == "downloading":
            tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if tot:
                progress(min(.99, d.get("downloaded_bytes", 0) / tot))
    # noprogress: yt-dlp's own progress text would land on stdout, which carries the engine's JSON events
    opts = {"quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True,
            "outtmpl": str(work / "source.%(ext)s"),
            "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b",
            "merge_output_format": "mp4", "writethumbnail": True, "progress_hooks": [hook],
            "postprocessors": [{"key": "FFmpegThumbnailsConvertor", "format": "jpg"}],
            "ffmpeg_location": str(Path(FFMPEG).parent)}
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(url, download=True)
    src = next((p for p in work.glob("source.*") if p.suffix.lower() in VIDEO_EXT | AUDIO_EXT), None)
    thumb = next((p for p in work.glob("source*.jpg")), None)
    meta = dict(title=info.get("title", ""), artist=info.get("artist") or info.get("uploader", ""),
                duration=float(info.get("duration") or 0))
    return src, thumb, meta


def _image(src, dst, w, h, seek=None):
    cmd = [FFMPEG, "-y", "-v", "error"]
    if seek is not None:
        cmd += ["-ss", f"{seek:.2f}"]
    cmd += ["-i", str(src), "-frames:v", "1", "-vf",
            f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}", str(dst)]
    run(cmd)


def ingest(source, work, want_bga=True, progress=None):
    """-> dict(song, bgm, bga, stage, banner, thumb, title, artist, duration)."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    say = (lambda s, f: progress(s, f)) if progress else (lambda s, f: None)
    thumb = None
    meta = {}
    if is_url(source):
        say("download", 0.)
        src, thumb, meta = youtube_download(source, work, lambda f: say("download", f))
        if src is None:
            raise RuntimeError("download produced no media file")
    else:
        src = Path(source).expanduser()
        if not src.exists():
            raise FileNotFoundError(src)
    say("media", 0.)
    pr = probe(src)
    if not pr["has_audio"]:
        raise RuntimeError("input has no audio track")
    meta.setdefault("title", pr["title"] or src.stem)
    if not meta.get("title"):
        meta["title"] = pr["title"] or src.stem
    meta.setdefault("artist", pr["artist"])
    meta["duration"] = pr["duration"] or meta.get("duration", 0)
    out = dict(meta, source=str(src), has_video=pr["has_video"])
    # The models read the source with soundfile (native rate / channels, float).
    # Formats libsndfile cannot open (AAC / mp4 / webm ...) are decoded once, losslessly, to float WAV at the native rate.
    try:
        import soundfile as sf
        sf.info(str(src))
        audio = src
    except Exception:
        audio = work / "audio_f32.wav"
        run([FFMPEG, "-y", "-v", "error", "-i", str(src), "-vn", "-map", "0:a:0", "-c:a", "pcm_f32le", str(audio)])
    out["audio"] = str(audio)
    song = work / "song.wav"
    run([FFMPEG, "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(song)])
    bgm = work / "bgm.ogg"
    run([FFMPEG, "-y", "-v", "error", "-i", str(song), "-c:a", "libvorbis", "-q:a", "6", str(bgm)])
    out.update(song=str(song), bgm=str(bgm))
    say("media", .4)
    if pr["has_video"] and want_bga:
        bga = work / "bga.mp4"
        h = min(720, pr["height"] or 720)
        run([FFMPEG, "-y", "-v", "error", "-i", str(src), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
             "-vf", f"scale=-2:{h - h % 2}", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(bga)])
        out["bga"] = str(bga)
    say("media", .8)
    # pictures: YouTube thumbnail > embedded cover > a video frame at 30 %
    pic_src, seek = None, None
    if thumb is not None:
        pic_src = thumb
    elif pr["has_cover"]:
        cov = work / "cover.png"
        try:
            run([FFMPEG, "-y", "-v", "error", "-i", str(src), "-an", "-map", "0:v", "-map", "-0:V", "-frames:v", "1", str(cov)])
            pic_src = cov
        except RuntimeError:
            pic_src = None
    if pic_src is None and pr["has_video"]:
        pic_src, seek = src, max(0., pr["duration"] * .3)
    if pic_src is not None:
        stage, banner, th = work / "stage.png", work / "banner.png", work / "thumb.jpg"
        _image(pic_src, stage, 640, 480, seek)
        _image(pic_src, banner, 300, 80, seek)
        _image(pic_src, th, 480, 270, seek)
        out.update(stage=str(stage), banner=str(banner), thumb=str(th))
    say("media", 1.)
    return out
