import json
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import torch

from video_frame_processing import video_stream


class StreamingVideoTests(unittest.TestCase):
    def test_prores_alpha_survives_audio_mux_and_preview(self):
        try:
            ffmpeg = video_stream._find_executable("ffmpeg")
            ffprobe = video_stream._find_executable("ffprobe")
        except RuntimeError as error:
            self.skipTest(str(error))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio.wav"
            subprocess.run([
                ffmpeg, "-v", "error", "-f", "lavfi",
                "-i", "sine=sample_rate=48000:duration=0.1", str(audio),
            ], check=True, timeout=15)
            path = root / "result.mov"
            preview = root / "preview.mp4"
            frames = torch.zeros((1, 49, 65, 4))
            frames[..., 0] = 1
            frames[:, :, 22:44, 3] = 0.5
            frames[:, :, 44:, 3] = 1
            encoder = video_stream.VideoEncoder(path, Fraction(8), 19, audio, with_alpha=True)

            def check_interrupt():
                pass

            with encoder.open(frames, check_interrupt) as pipe:
                for _ in range(3):
                    encoder.write(pipe, frames)
            video_stream.render_alpha_preview(path, preview, encoder.size, encoder.fps, check_interrupt)
            self.assertFalse(path.with_suffix(".nut").exists())

            def inspect(file):
                result = subprocess.check_output([
                    ffprobe, "-v", "error", "-count_frames", "-show_entries",
                    "stream=codec_name,profile,pix_fmt,nb_read_frames,width,height,avg_frame_rate",
                    "-of", "json", str(file),
                ], timeout=15)
                return json.loads(result)["streams"]

            streams = inspect(path)
            self.assertEqual(streams[0]["codec_name"], "prores")
            self.assertEqual(streams[0]["profile"], "4444")
            self.assertTrue(streams[0]["pix_fmt"].startswith("yuva"))
            self.assertEqual((streams[0]["width"], streams[0]["height"]), (65, 49))
            self.assertEqual(streams[0]["nb_read_frames"], "3")
            self.assertEqual(streams[0]["avg_frame_rate"], "8/1")
            self.assertEqual(streams[1]["codec_name"], "aac")
            pixels = subprocess.check_output([
                ffmpeg, "-v", "error", "-i", str(path), "-frames:v", "1",
                "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1",
            ], timeout=15)
            for x, expected in ((10, 0), (33, 128), (55, 255)):
                self.assertAlmostEqual(pixels[(24 * 65 + x) * 4 + 3], expected, delta=2)

            streams = inspect(preview)
            self.assertEqual(streams[0]["codec_name"], "h264")
            self.assertEqual(streams[0]["nb_read_frames"], "3")
            self.assertEqual(streams[0]["avg_frame_rate"], "8/1")
            self.assertEqual(streams[1]["codec_name"], "aac")
            pixels = subprocess.check_output([
                ffmpeg, "-v", "error", "-i", str(preview), "-frames:v", "1",
                "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
            ], timeout=15)
            stride = streams[0]["width"] * 3
            light = pixels[24 * stride + 10 * 3]
            dark = pixels[8 * stride + 10 * 3]
            self.assertGreater(light - dark, 20)
            self.assertGreater(pixels[24 * stride + 55 * 3], 200)

    def test_selected_frames_and_short_source_audio_preserve_video_timing(self):
        try:
            ffmpeg = video_stream._find_executable("ffmpeg")
            ffprobe = video_stream._find_executable("ffprobe")
        except RuntimeError as error:
            self.skipTest(str(error))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / "source.mp4"
            subprocess.run([
                ffmpeg, "-v", "error", "-f", "lavfi",
                "-i", "testsrc2=size=64x48:rate=20:duration=2",
                "-f", "lavfi", "-i", "sine=sample_rate=48000:duration=0.45",
                "-c:v", "libx264", "-c:a", "aac", str(clip),
            ], check=True)

            def check_interrupt():
                pass

            with patch.object(video_stream, "_input_directory", return_value=root):
                source = video_stream.VideoSource(clip.name, 20, 65, 47, 12, 4, 2)
                self.assertTrue(source.has_audio)
                self.assertEqual(source.audio_start, Fraction(1, 5))
                path = root / "result.mp4"
                encoder = video_stream.VideoEncoder(path, source.fps, 19, source.path, source.audio_start)
                with source.frames() as frames:
                    first = next(frames).float().div_(255)[None]
                    with encoder.open(first, check_interrupt) as pipe:
                        encoder.write(pipe, first)
                        for frame in frames:
                            encoder.write(pipe, frame.float().div_(255)[None])

            result = subprocess.check_output([
                ffprobe, "-v", "error", "-count_frames", "-show_entries",
                "stream=codec_type,avg_frame_rate,nb_read_frames,duration,width,height", "-of", "json", str(path),
            ])
            video, audio = json.loads(result)["streams"]
            self.assertEqual(video["nb_read_frames"], "12")
            self.assertEqual(video["avg_frame_rate"], "10/1")
            self.assertEqual((video["width"], video["height"]), (66, 48))
            self.assertEqual(audio["codec_type"], "audio")
            self.assertAlmostEqual(float(audio["duration"]), 1.2, delta=0.05)
            self.assertFalse(path.with_suffix(".nut").exists())
