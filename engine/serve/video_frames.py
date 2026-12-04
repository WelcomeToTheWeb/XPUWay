# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""A chat's video, read as pictures: the frames Qwen3.8-Flash-Next reads with their times.

The picture reader (xestrata-vision) encodes one picture at a time (Qwen3-VL's two temporal kernels summed: a picture is
its own second frame), so a video is sampled into frames here and each frame goes in as a picture after its time, the
way Qwen3-VL's processor writes "<t seconds>" before each of a video's frames:

    [video: 12.0 s, 12 frames]<0.5 seconds><picture><1.5 seconds><picture>...

The config turns it on: its vision section's "video" block,

    "vision": {..., "video": {"enabled": true, "fps": 1.0, "max_frames": 16, "frame_tokens": 256}}

fps: frames a second of video; max_frames: the most one video becomes (a longer one is sampled evenly over its whole
length); frame_tokens: a frame is scaled down to about this many image tokens (32 x 32 pixels each, the patch times
the merge), never up.  ffmpeg and ffprobe read the video.  Without the block (or with "enabled" not true) a video
part is left out of the prompt exactly as before (frontend.VIDEO_ON stays False).
"""
from __future__ import annotations

import base64
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

VIDEO_MAX = 256 << 20          # a video a request sends (a data: URL, a URL's file, a local file): 256 MiB at most
FFMPEG_S = 180.0               # one video's probe and frames, at most
TOKEN_PX = 32                  # an image token's side in pixels: the patch (16) times the merge (2)
DEFAULTS = {"fps": 1.0, "max_frames": 16, "frame_tokens": 256}
LIMITS = {"fps": (0.05, 8.0), "max_frames": (1, 128), "frame_tokens": (32, 2048)}


def config(cfg: dict) -> dict | None:
    """The config's video settings ({"fps", "max_frames", "frame_tokens"}, each clamped to its limits), or None when
    video is off: no vision section, no "video" block, or its "enabled" not true."""
    vision = cfg.get("vision")
    video = vision.get("video") if isinstance(vision, dict) else None
    if not isinstance(video, dict) or video.get("enabled") is not True:
        return None
    out = {}
    for k, d in DEFAULTS.items():
        lo, hi = LIMITS[k]
        try:
            v = float(video.get(k, d))
        except (TypeError, ValueError):
            v = d
        if not math.isfinite(v):
            v = d
        v = min(hi, max(lo, v))
        out[k] = int(v) if isinstance(d, int) else v
    return out


def tools() -> tuple[str, str]:
    """ffmpeg and ffprobe, or a ValueError that says how to get them."""
    ff, fp = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ff or not fp:
        raise ValueError("reading a video needs ffmpeg and ffprobe on the server (e.g. sudo apt install ffmpeg)")
    return ff, fp


def decode_data_url(source: str) -> bytes:
    """A data: URL's (or bare base64's) bytes."""
    body = source.split(",", 1)[1] if source.startswith("data:") and "," in source else source
    if len(body) > VIDEO_MAX * 4 // 3 + 8:
        raise ValueError(f"the video is over {VIDEO_MAX >> 20} MiB")
    try:
        return base64.b64decode(body, validate=False)
    except ValueError as e:
        raise ValueError(f"the video's data: URL could not be read ({e})") from None


def probe(ffprobe: str, path: Path) -> dict:
    """The video's duration in seconds (None when the file does not say), and its first video stream's size."""
    try:
        r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height,duration:format=duration", "-of", "json", str(path)],
                           capture_output=True, text=True, timeout=FFMPEG_S)
    except subprocess.TimeoutExpired:
        raise ValueError("the video could not be read: ffprobe took too long") from None
    if r.returncode != 0:
        why = ((r.stderr or "").strip().splitlines() or ["ffprobe failed"])[-1]
        raise ValueError(f"the video could not be read: {why}")
    try:
        info = json.loads(r.stdout or "{}")
    except ValueError:
        info = {}
    streams = info.get("streams") or []
    if not streams:
        raise ValueError("the file has no video stream")
    s = streams[0]
    dur = None
    for v in (s.get("duration"), (info.get("format") or {}).get("duration")):
        try:
            if v is not None and float(v) > 0:
                dur = float(v)
                break
        except (TypeError, ValueError):
            continue
    return {"duration": dur, "width": int(s.get("width") or 0), "height": int(s.get("height") or 0)}


def plan(duration: float | None, fps: float, max_frames: int) -> tuple[int, float]:
    """-> (frames, the sampling rate): fps over the whole video, fewer frames when it would be more than max_frames
    (then spread evenly over its length).  Without a duration: fps, up to max_frames from the start."""
    if not duration:
        return max_frames, fps
    n = max(1, min(max_frames, int(math.floor(duration * fps + 1e-6)) or 1))
    return n, n / duration


def scale_of(width: int, height: int, frame_tokens: int) -> float:
    """The factor that brings a frame to about frame_tokens image tokens (never above 1: no frame is made larger)."""
    if width <= 0 or height <= 0:
        return 1.0
    return min(1.0, math.sqrt(frame_tokens * TOKEN_PX * TOKEN_PX / (width * height)))


def frames(data: bytes, settings: dict, workdir: str | None = None) -> list[dict]:
    """A video's bytes -> the content items it becomes: a text item that says what it is, then for each frame a text
    item with its time and an image item (a JPEG data: URL) - what Service.prompt_ids reads as pictures."""
    if len(data) > VIDEO_MAX:
        raise ValueError(f"the video is over {VIDEO_MAX >> 20} MiB")
    if not data:
        raise ValueError("the video is empty")
    ffmpeg, ffprobe = tools()
    with tempfile.TemporaryDirectory(prefix="xestrata-video-", dir=workdir) as tmp:
        src = Path(tmp) / "source"
        src.write_bytes(data)
        info = probe(ffprobe, src)
        n, rate = plan(info["duration"], settings["fps"], settings["max_frames"])
        s = scale_of(info["width"], info["height"], settings["frame_tokens"])
        # the scale on the frame as it is shown (ffmpeg turns a phone's video upright first); the area is what counts
        vf = f"fps={rate:.6f}:start_time=0:round=near,scale=trunc(iw*{s:.6f}/2)*2:trunc(ih*{s:.6f}/2)*2:flags=bicubic"
        try:
            r = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", str(src), "-an", "-sn", "-vf", vf,
                                "-frames:v", str(n), "-q:v", "3", str(Path(tmp) / "f%04d.jpg")],
                               capture_output=True, text=True, timeout=FFMPEG_S)
        except subprocess.TimeoutExpired:
            raise ValueError("the video could not be read: ffmpeg took too long") from None
        got = sorted(Path(tmp).glob("f*.jpg"))
        if r.returncode != 0 or not got:
            why = ((r.stderr or "").strip().splitlines() or ["no frame came out"])[-1]
            raise ValueError(f"the video could not be read: {why}")
        items: list[dict] = []
        dur = info["duration"]
        head = f"[video: {dur:.1f} s, {len(got)} frames]" if dur else f"[video: {len(got)} frames]"
        items.append({"type": "text", "text": head})
        for i, f in enumerate(got):
            t = (i + 0.5) / rate if dur else i / rate      # fps=...:round=near takes each frame near its slot's middle
            if dur:
                t = min(t, dur)
            items.append({"type": "text", "text": f"<{t:.1f} seconds>"})
            items.append({"type": "image",
                          "source": "data:image/jpeg;base64," + base64.b64encode(f.read_bytes()).decode("ascii")})
        return items


def read_local(path: str) -> bytes:
    """A local video file's bytes (the caller checked it is not a network path)."""
    if not os.path.isfile(path):
        raise ValueError("a video must be a data: URL, an http(s) URL or a local file path")
    if os.path.getsize(path) > VIDEO_MAX:
        raise ValueError(f"the video file is over {VIDEO_MAX >> 20} MiB")
    return Path(path).read_bytes()
