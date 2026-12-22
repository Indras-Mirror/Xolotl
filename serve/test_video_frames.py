"""q4-video-frames: for a Qwen M-RoPE model a video part becomes ordinary pictures, one per second, each preceded
by "<t seconds>" - the layout that describes a video correctly (native <|video_pad|> chunks have no temporal M-RoPE
position and hallucinate).  ffmpeg frames come from ~/.quetza-data/qwen4/vision (test1.mp4 is 6 s, test2.mp4 20 s);
XOLOTL_VIDEO_TEST_DIR overrides the directory, and the tests are skipped when the assets are not there.

    CUDA_VISIBLE_DEVICES="" python -m pytest serve/test_video_frames.py -q
"""
import base64
import io
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import serve.frontend as fe
import serve.server as server

VIDEOS = Path(os.environ.get("XOLOTL_VIDEO_TEST_DIR", Path.home() / ".quetza-data/qwen4/vision"))
BUDGET = fe.VIDEO_FRAME_TOKENS * 32 * 32


def url(path: Path) -> str:
    return "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()


def video_part(path: Path) -> dict:
    return {"type": "video_url", "video_url": {"url": url(path)}}


def convert(*content: dict) -> list:
    """The template content of one user message through the OpenAI chat path."""
    req = {"messages": [{"role": "user", "content": list(content)}]}
    return fe.openai_to_messages(req)[0][0]["content"]


class Frames(unittest.TestCase):
    def setUp(self):
        self.saved = (fe.IMAGE_PARTS, fe.VIDEO_FRAMES, fe.VIDEO_NATIVE, fe.VIDEO_LOAD)
        fe.IMAGE_PARTS = fe.IMAGE_PARTS + fe.VIDEO_PARTS
        fe.VIDEO_NATIVE = None
        fe.VIDEO_FRAMES = {"video_fps": 1.0, "video_max_frames": 32}
        fe.VIDEO_LOAD = server.Vision.load
        fe._frame_cache.clear()
        if not (VIDEOS / "test1.mp4").exists() or not (VIDEOS / "test2.mp4").exists():
            self.skipTest(f"video assets not found in {VIDEOS}")

    def tearDown(self):
        fe.IMAGE_PARTS, fe.VIDEO_FRAMES, fe.VIDEO_NATIVE, fe.VIDEO_LOAD = self.saved
        fe._frame_cache.clear()

    def frame_items(self, path: Path, *more: dict, fps=1.0, max_frames=32) -> list:
        fe.VIDEO_FRAMES = {"video_fps": fps, "video_max_frames": max_frames}
        return convert(video_part(path), *more)

    @staticmethod
    def labels_and_pictures(content):
        labels = [p["text"] for p in content if p.get("type") == "text" and p["text"].startswith("<")]
        images = [p for p in content if p.get("type") == "image"]
        return labels, images

    def test_six_second_video_is_six_labelled_pictures(self):
        prompt = {"type": "text", "text": "Describe this video."}
        content = self.frame_items(VIDEOS / "test1.mp4", prompt)
        labels, images = self.labels_and_pictures(content)
        self.assertEqual(len(images), 6)
        self.assertEqual(labels, [f"<{t}.0 seconds>" for t in range(6)])
        for image in images:                       # exactly what the image part becomes, one per frame
            self.assertEqual(list(image), ["type", "source"])
            self.assertEqual(image["type"], "image")
            self.assertTrue(image["source"].startswith("data:image/png;base64,"))
        # text, picture, text, picture, ..., then the prompt; images_of sees the six pictures (the encoder's order)
        self.assertEqual([p.get("type") for p in content[:-1]], ["text", "image"] * 6)
        self.assertEqual(content[-1], prompt)
        messages = fe.openai_to_messages({"messages": [{"role": "user", "content": [video_part(VIDEOS / "test1.mp4")]}]})[0]
        self.assertEqual(len(fe.images_of(messages)), 6)

    def test_more_than_a_second_of_playback_per_picture_when_fps_is_lower(self):
        labels, images = self.labels_and_pictures(self.frame_items(VIDEOS / "test1.mp4", fps=0.5))
        self.assertEqual(len(images), 3)
        self.assertEqual(labels, ["<0.0 seconds>", "<2.0 seconds>", "<4.0 seconds>"])

    def test_frames_are_spread_evenly_when_the_cap_bites(self):
        labels, images = self.labels_and_pictures(self.frame_items(VIDEOS / "test2.mp4", max_frames=4))
        self.assertEqual(len(images), 4)
        self.assertEqual(labels, [f"<{t}.0 seconds>" for t in (0, 5, 10, 15)])

    def test_each_picture_stays_under_the_token_budget(self):
        from PIL import Image
        _, images = self.labels_and_pictures(self.frame_items(VIDEOS / "test1.mp4"))
        for image in images:
            raw = base64.b64decode(image["source"].split(",", 1)[1])
            with Image.open(io.BytesIO(raw)) as im:
                self.assertLessEqual(im.width * im.height, BUDGET)
                self.assertLessEqual(max(im.width, im.height), fe.VIDEO_FRAME_LONG_SIDE)
                self.assertLessEqual(im.width * im.height // (32 * 32), fe.VIDEO_FRAME_TOKENS)

    def test_an_image_only_request_is_unchanged(self):
        picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        content = fe._parts_of([picture, {"type": "text", "text": "What is this?"}])
        self.assertEqual(content, [{"type": "image", "source": "data:image/png;base64,AAAA"},
                                   {"type": "text", "text": "What is this?"}])

    def test_a_missing_ffmpeg_is_a_clear_error(self):
        fe.VIDEO_FRAMES = {"video_fps": 1.0, "video_max_frames": 7}       # a fresh cache key, so ffprobe really runs
        with mock.patch("subprocess.run", side_effect=FileNotFoundError("ffmpeg")):
            with self.assertRaises(ValueError) as caught:
                fe._frame_items(url(VIDEOS / "test1.mp4"))
        self.assertIn("ffmpeg", str(caught.exception))

    def test_a_non_qwen_model_keeps_the_native_path(self):
        fe.VIDEO_FRAMES = None
        fe.VIDEO_NATIVE = {"video_fps": 1.0, "video_max_frames": 8, "frame_max_pixels": BUDGET}
        content = convert(video_part(VIDEOS / "test1.mp4"))
        # 6 frames at 1 fps -> 3 two-frame chunks, each a video item (never an image item)
        self.assertEqual(len([p for p in content if p.get("type") == "video"]), 3)
        self.assertEqual([p for p in content if p.get("type") == "image"], [])
        self.assertTrue(content[0]["text"].startswith("<"))


class Rotation(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg and ffprobe")
    def test_portrait_pixels_in_frames_and_native_video(self):
        with tempfile.TemporaryDirectory() as td:
            src, clip = Path(td) / "source.mp4", Path(td) / "portrait.mp4"
            ffmpeg = ["ffmpeg", "-v", "error"]
            if " libx264 " not in subprocess.check_output([*ffmpeg, "-encoders"], text=True):
                self.skipTest("native video needs libx264")
            subprocess.run([*ffmpeg, "-f", "lavfi", "-i", "color=size=160x96:rate=4:duration=1", "-c:v", "libx264", src],
                           check=True)
            result = subprocess.run([*ffmpeg, "-display_rotation", "90", "-i", src, "-c", "copy", clip],
                                    capture_output=True, text=True)
            if "Unrecognized option 'display_rotation'" in result.stderr:
                self.skipTest("needs ffmpeg with -display_rotation")
            result.check_returncode()
            with mock.patch.multiple(fe, VIDEO_LOAD=server.Vision.load, VIDEO_NATIVE=None):
                source = url(clip)
                frames = fe._frame_items(source)
                chunks = fe._video_items(source)
            for item, name in ((frames[1], "frame.png"), (chunks[1], "native.mp4")):
                with self.subTest(output=name):
                    out = Path(td) / name
                    out.write_bytes(base64.b64decode(item["source"].split(",", 1)[1]))
                    self.assertEqual(fe._ffprobe(str(out), "stream=width,height")[:2], ["96", "160"])


class Mode(unittest.TestCase):
    def test_qwen4_defaults_to_native_other_qwen_mrope_to_frames(self):
        # 6 Dec (Mal): Qwen4 reads video natively by default (the reference layout); frames stay the fallback / option
        self.assertEqual(server.video_mode({"arch": "qwen4exp", "vision": {}}), "native")
        self.assertEqual(server.video_mode({"vision": {}}), "native")      # no arch: served as qwen4exp
        self.assertEqual(server.video_mode({"arch": "qwen35moe", "vision": {}}), "frames")

    def test_an_omni_encoder_keeps_its_av_path(self):
        self.assertEqual(server.video_mode({"arch": "lfm3", "vision": {"av": True, "video_mode": "frames"}}), "av")

    def test_other_families_keep_what_their_config_asked_for(self):
        self.assertEqual(server.video_mode({"arch": "ernie5_5", "vision": {"video": "native"}}), "native")
        self.assertIsNone(server.video_mode({"arch": "ernie5_5", "vision": {}}))
        self.assertIsNone(server.video_mode({"arch": "ernie5_5"}))

    def test_the_explicit_knob_wins_both_ways(self):
        self.assertEqual(server.video_mode({"arch": "qwen4exp", "vision": {"video_mode": "native"}}), "native")
        self.assertEqual(server.video_mode({"arch": "ernie5_5", "vision": {"video_mode": "frames"}}), "frames")
        # the older "video": "native" is an explicit request too, and still forces the old path for Qwen
        self.assertEqual(server.video_mode({"arch": "qwen4exp", "vision": {"video": "native"}}), "native")

    def test_an_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            server.video_mode({"arch": "qwen4exp", "vision": {"video_mode": "chunks"}})


class GlimmerVideo(unittest.TestCase):
    """Muse Glimmer 1.5's layout: one <|video|> marker per 2-frame chunk with its first frame's time, expanded to <|patch|> tokens."""
    def setUp(self):
        self.saved = (fe.IMAGE_PARTS, fe.VIDEO_FRAMES, fe.VIDEO_NATIVE, fe.VIDEO_LOAD)
        fe.IMAGE_PARTS = fe.IMAGE_PARTS + fe.VIDEO_PARTS
        fe.VIDEO_FRAMES, fe.VIDEO_LOAD = None, server.Vision.load
        fe.VIDEO_NATIVE = {"layout": "glimmer", "frame_max_pixels": 1024 * 32 * 32}
        fe._video_cache.clear()

    def tearDown(self):
        fe.IMAGE_PARTS, fe.VIDEO_FRAMES, fe.VIDEO_NATIVE, fe.VIDEO_LOAD = self.saved
        fe._video_cache.clear()

    def test_chunks_carry_their_time_and_no_text_items(self):
        if not (VIDEOS / "test1.mp4").exists():
            self.skipTest(f"video assets not found in {VIDEOS}")
        got = convert(video_part(VIDEOS / "test1.mp4"), {"type": "text", "text": "What?"})
        chunks = [p for p in got if p["type"] == "video"]
        self.assertEqual([p["time"] for p in chunks], ["0.0", "1.0", "2.0", "3.0", "4.0", "5.0"])
        self.assertEqual([p["chunk"] for p in chunks], list(range(6)))
        self.assertTrue(chunks[0]["source"] and not any(p["source"] for p in chunks[1:]))
        self.assertEqual([p for p in got if p["type"] == "text"], [{"type": "text", "text": "What?"}])

    def test_markers_become_picture_tokens(self):
        ids = {"<|patch|>": [9], "<|image_start|>": [7], "<|video|>": [8]}
        svc = server.Service.__new__(server.Service)
        svc.tok = mock.Mock(encode=lambda t, parse_special=False: ids[t] if parse_special else [1, 2])
        with mock.patch.multiple(server, IMAGE_PAD="<|patch|>", VISION_START="<|image_start|>", VIDEO_PAD="<|video|>"), \
                mock.patch.object(server, "sve_record_rows", return_value=[2, 3]):
            # a picture (4 rows), then a video of two chunks (2 and 3 rows), each after its "Time" text (5)
            out = svc.expand_image_tokens([7, 9, 5, 8, 5, 8], [("p", 4), ("v", 5)])
        self.assertEqual(out, [7] + [9] * 4 + [5] + [9] * 2 + [5] + [9] * 3)


if __name__ == "__main__":
    unittest.main()


class NativeFallback(unittest.TestCase):
    """With native video on, a video the native path cannot prepare is read as timestamped frames instead."""
    def setUp(self):
        self.saved = (fe.IMAGE_PARTS, fe.VIDEO_FRAMES, fe.VIDEO_NATIVE, fe.VIDEO_FRAMES_FALLBACK)
        fe.IMAGE_PARTS = fe.IMAGE_PARTS + fe.VIDEO_PARTS
        fe.VIDEO_FRAMES, fe.VIDEO_NATIVE, fe.VIDEO_FRAMES_FALLBACK = None, {}, {"video_fps": 0.5}

    def tearDown(self):
        fe.IMAGE_PARTS, fe.VIDEO_FRAMES, fe.VIDEO_NATIVE, fe.VIDEO_FRAMES_FALLBACK = self.saved

    def test_a_native_failure_falls_back_to_frames(self):
        frames = [{"type": "text", "text": "<0.0 seconds>"}, {"type": "image", "source": "data:image/png;base64,AA=="}]
        with mock.patch.object(fe, "_video_items", side_effect=ValueError("re-encode failed")), \
             mock.patch.object(fe, "_frame_items", return_value=frames) as fr:
            content = convert({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}})
        self.assertEqual(fr.call_args[0][1], {"video_fps": 0.5})
        self.assertEqual([p.get("type") for p in content if p.get("type") in ("image", "video")], ["image"])

    def test_an_unreadable_video_is_still_refused(self):
        with mock.patch.object(fe, "_video_items", side_effect=ValueError("the video could not be read")), \
             mock.patch.object(fe, "_frame_items") as fr:
            with self.assertRaises(ValueError):
                convert({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}})
        fr.assert_not_called()
