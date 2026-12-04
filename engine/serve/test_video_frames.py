# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""A chat's video read as timestamped frames (serve/video_frames.py), the frontend's video parts, and
Service.expand_videos.

    python -m unittest serve.test_video_frames
"""
from __future__ import annotations

import base64
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import frontend, video_frames  # noqa: E402

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def clip(seconds: float, size: str = "1280x720", rate: int = 10) -> bytes:
    """A small test video made by ffmpeg (its test pattern)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "c.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        f"testsrc=size={size}:rate={rate}:duration={seconds}", "-pix_fmt", "yuv420p", str(out)],
                       check=True, timeout=60)
        return out.read_bytes()


class Settings(unittest.TestCase):
    def test_off_without_the_block_or_enabled(self):
        self.assertIsNone(video_frames.config({}))
        self.assertIsNone(video_frames.config({"vision": {"mmproj": "m"}}))
        self.assertIsNone(video_frames.config({"vision": {"video": {"enabled": False}}}))
        self.assertIsNone(video_frames.config({"vision": {"video": {"enabled": "yes"}}}))

    def test_defaults_and_clamps(self):
        self.assertEqual(video_frames.config({"vision": {"video": {"enabled": True}}}),
                         {"fps": 1.0, "max_frames": 16, "frame_tokens": 256})
        got = video_frames.config({"vision": {"video": {"enabled": True, "fps": 100, "max_frames": 0,
                                                         "frame_tokens": "x"}}})
        self.assertEqual(got, {"fps": 8.0, "max_frames": 1, "frame_tokens": 256})

    def test_plan(self):
        self.assertEqual(video_frames.plan(10.0, 1.0, 16), (10, 1.0))
        n, rate = video_frames.plan(100.0, 1.0, 16)        # a long video: 16 frames over its whole length
        self.assertEqual(n, 16)
        self.assertAlmostEqual(rate, 0.16)
        self.assertEqual(video_frames.plan(0.3, 1.0, 16)[0], 1)   # a short one still gives a frame
        self.assertEqual(video_frames.plan(None, 2.0, 8), (8, 2.0))

    def test_scale_never_up(self):
        self.assertEqual(video_frames.scale_of(320, 240, 1024), 1.0)
        s = video_frames.scale_of(1280, 720, 256)
        self.assertAlmostEqual(1280 * 720 * s * s / (32 * 32), 256, delta=1)


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg and ffprobe are not installed")
class Frames(unittest.TestCase):
    def test_frames_with_times(self):
        items = video_frames.frames(clip(4.0), {"fps": 1.0, "max_frames": 16, "frame_tokens": 256})
        self.assertEqual(items[0], {"type": "text", "text": "[video: 4.0 s, 4 frames]"})
        times = [x["text"] for x in items[1::2]]
        self.assertEqual(times, ["<0.5 seconds>", "<1.5 seconds>", "<2.5 seconds>", "<3.5 seconds>"])
        pics = items[2::2]
        self.assertTrue(all(p["type"] == "image" and p["source"].startswith("data:image/jpeg;base64,") for p in pics))
        jpeg = base64.b64decode(pics[0]["source"].split(",", 1)[1])
        self.assertEqual(jpeg[:3], b"\xff\xd8\xff")
        from PIL import Image
        import io
        w, h = Image.open(io.BytesIO(jpeg)).size
        self.assertLessEqual(w * h, 256 * 32 * 32 * 1.05)      # about frame_tokens image tokens
        self.assertAlmostEqual(w / h, 16 / 9, delta=0.05)

    def test_long_video_is_capped(self):
        items = video_frames.frames(clip(12.0, "320x240"), {"fps": 2.0, "max_frames": 6, "frame_tokens": 256})
        self.assertEqual(len(items), 1 + 2 * 6)
        self.assertEqual(items[1]["text"], "<1.0 seconds>")        # 6 frames over 12 s: one every 2 s, mid-slot

    def test_not_a_video(self):
        with self.assertRaises(ValueError):
            video_frames.frames(b"not a video at all", dict(video_frames.DEFAULTS))
        with self.assertRaises(ValueError):
            video_frames.frames(b"", dict(video_frames.DEFAULTS))


class Frontend(unittest.TestCase):
    def tearDown(self):
        frontend.VIDEO_ON = False

    PART = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}

    def test_off_leaves_the_part_out_as_before(self):
        frontend.VIDEO_ON = False
        self.assertEqual(frontend._parts_of([{"type": "text", "text": "what happens?"}, self.PART]), "what happens?")

    def test_on_keeps_a_video_item(self):
        frontend.VIDEO_ON = True
        got = frontend._parts_of([{"type": "text", "text": "what happens?"}, self.PART,
                                  {"type": "video", "video": "/tmp/x.mp4"},
                                  {"type": "input_video", "video_url": "https://example.com/v.mp4"}])
        self.assertEqual(got, [{"type": "text", "text": "what happens?"},
                               {"type": "video", "source": "data:video/mp4;base64,AAAA"},
                               {"type": "video", "source": "/tmp/x.mp4"},
                               {"type": "video", "source": "https://example.com/v.mp4"}])
        self.assertEqual(frontend.videos_of([{"role": "user", "content": got}]),
                         ["data:video/mp4;base64,AAAA", "/tmp/x.mp4", "https://example.com/v.mp4"])

    def test_on_needs_a_source(self):
        frontend.VIDEO_ON = True
        with self.assertRaises(ValueError):
            frontend._parts_of([{"type": "video_url", "video_url": {}}])


class Expand(unittest.TestCase):
    """Service.expand_videos on a bare object: the method needs only video, public_urls and its cache."""

    def service(self, video):
        from serve import server
        svc = server.Service.__new__(server.Service)
        svc.video = video
        svc.public_urls = True
        return svc

    def test_off_refuses_a_video_item(self):
        msgs = [{"role": "user", "content": [{"type": "video", "source": "data:video/mp4;base64,AAAA"}]}]
        with self.assertRaises(ValueError):
            self.service(None).expand_videos(msgs)

    def test_no_video_passes_through(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertIs(self.service(None).expand_videos(msgs), msgs)

    def test_network_path_refused(self):
        with self.assertRaises(ValueError):
            self.service(dict(video_frames.DEFAULTS)).video_bytes("//host/share/v.mp4")

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg and ffprobe are not installed")
    def test_frames_replace_the_item_and_are_cached(self):
        data = clip(2.0, "320x240")
        src = "data:video/mp4;base64," + base64.b64encode(data).decode()
        svc = self.service({"fps": 1.0, "max_frames": 8, "frame_tokens": 128})
        msgs = [{"role": "user", "content": [{"type": "text", "text": "describe"}, {"type": "video", "source": src}]}]
        out = svc.expand_videos(msgs)
        content = out[0]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "describe"})
        self.assertEqual(content[1]["text"], "[video: 2.0 s, 2 frames]")
        self.assertEqual([x["type"] for x in content[2:]], ["text", "image", "text", "image"])
        self.assertEqual(frontend.images_of(out), [content[3]["source"], content[5]["source"]])
        self.assertEqual(len(svc.video_cache), 1)
        svc.expand_videos(msgs)
        self.assertEqual(len(svc.video_cache), 1)


if __name__ == "__main__":
    unittest.main()
