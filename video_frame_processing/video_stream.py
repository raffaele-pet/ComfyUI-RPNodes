import math
import os
import re
import subprocess
import tempfile
import wave
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import torch

from .video_files import VIDEO_EXTENSIONS, _find_executable, _input_directory, _probe_video


MAX_PIXELS = 8192 * 8192
VIDEO_MEDIA_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime"}
UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
MP4_OPTIONS = [
    # Keep muxing metadata bounded by the fragment size.
    "-movflags", "+frag_keyframe+delay_moov+default_base_moof+skip_trailer",
    "-flush_packets", "1", "-f", "mp4",
]
MOV_OPTIONS = [
    "-movflags", "+delay_moov+default_base_moof+skip_trailer",
    "-frag_duration", "1000000", "-flush_packets", "1", "-f", "mov",
]


def input_video(value):
    root = _input_directory()
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Select or upload a video from ComfyUI/input: {value}")
    return path


@contextmanager
def ffmpeg(arguments, operation, check_interrupt=None, **pipes):
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            [_find_executable("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error",
             "-filter_threads", "1", *arguments],
            stderr=errors,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            **pipes,
        )
        try:
            yield process
        except BrokenPipeError:
            process.wait()
            raise ffmpeg_error(errors, operation) from None
        else:
            while True:
                try:
                    returncode = process.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    if check_interrupt is not None:
                        check_interrupt()
            if returncode:
                raise ffmpeg_error(errors, operation)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            for pipe in (process.stdin, process.stdout):
                if pipe is not None and not pipe.closed:
                    try:
                        pipe.close()
                    except BrokenPipeError:
                        pass


def ffmpeg_error(errors, operation):
    errors.seek(max(0, errors.seek(0, os.SEEK_END) - 4000))
    return RuntimeError(f"FFmpeg failed while {operation}.\n{errors.read().decode(errors='replace').strip()}")


class VideoSource:
    def __init__(self, video, force_rate, custom_width, custom_height, frame_load_cap,
                 skip_first_frames, select_every_nth):
        self.path = input_video(video)
        info = _probe_video(self.path)
        rate = Fraction(force_rate or info["fps"]).limit_denominator(100_000)
        self.fps = rate / select_every_nth
        self.has_audio = info["has_audio"]
        self.audio_start = Fraction(skip_first_frames, 1) / rate
        self.estimated_frames = max(
            0, math.ceil((info["duration"] * rate - skip_first_frames) / select_every_nth)
        )
        if frame_load_cap:
            self.estimated_frames = min(frame_load_cap, self.estimated_frames)

        filters = [f"fps={rate}", f"trim=start_frame={skip_first_frames}"]
        if select_every_nth > 1:
            filters.append(f"select=not(mod(n\\,{select_every_nth}))")
        if custom_width or custom_height:
            filters.append(f"scale={custom_width or -2}:{custom_height or -2}")
        self.arguments = [
            "-xerror", "-threads:v", "2", "-max_pixels", str(MAX_PIXELS),
            "-i", str(self.path), "-map", "0:v:0",
            "-vf", ",".join(filters), "-fps_mode", "passthrough",
        ]
        if frame_load_cap:
            self.arguments.extend(["-frames:v", str(frame_load_cap)])
        # PPM supplies the actual dimensions after rotation and scaling on each frame.
        self.arguments.extend(["-c:v", "ppm", "-threads:v", "1", "-f", "image2pipe", "pipe:1"])

    @contextmanager
    def frames(self):
        with ffmpeg(self.arguments, "decoding video", stdout=subprocess.PIPE) as process:
            yield self._read_frames(process.stdout)

    @staticmethod
    def _read_frames(pipe):
        while header := pipe.readline(32):
            try:
                width, height = map(int, pipe.readline(64).split())
            except ValueError:
                raise RuntimeError("FFmpeg returned an invalid frame header.") from None
            if header != b"P6\n" or pipe.readline(32) != b"255\n":
                raise RuntimeError("FFmpeg returned an invalid RGB frame header.")
            if min(width, height) < 1 or width * height > MAX_PIXELS:
                raise ValueError(f"Unsupported video frame size: {width} x {height}.")
            pixels = bytearray(width * height * 3)
            if pipe.readinto(pixels) != len(pixels):
                raise RuntimeError("FFmpeg returned an incomplete RGB frame.")
            yield torch.frombuffer(pixels, dtype=torch.uint8).view(height, width, 3)


def write_audio(audio, path, check_interrupt):
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    if waveform.ndim != 3 or waveform.shape[0] != 1 or not 1 <= waveform.shape[1] <= 8:
        raise ValueError("Connect a single AUDIO waveform with up to eight channels.")
    with wave.open(str(path), "wb") as output:
        output.setparams((waveform.shape[1], 2, sample_rate, 0, "NONE", "not compressed"))
        for offset in range(0, waveform.shape[-1], 65536):
            check_interrupt()
            block = waveform[0, :, offset:offset + 65536]
            samples = block.detach().to(device="cpu", dtype=torch.float32)
            samples = samples.mul(32767).round_().clamp_(-32768, 32767)
            output.writeframesraw(samples.T.contiguous().to(torch.int16).numpy().tobytes())


def audio_tempo(ratio):
    filters = []
    while ratio < 0.5:
        filters.append("atempo=0.5")
        ratio *= 2
    while ratio > 2:
        filters.append("atempo=2")
        ratio /= 2
    if abs(ratio - 1) > 1e-9:
        filters.append(f"atempo={ratio:.10g}")
    return filters


class VideoEncoder:
    def __init__(self, path, fps, crf, audio_path=None, audio_start=0, tempo=1, with_alpha=False):
        self.path = Path(path)
        self.fps = fps
        self.crf = crf
        self.audio_path = audio_path
        self.audio_start = audio_start
        self.tempo = tempo
        self.with_alpha = with_alpha
        self.size = None
        self.count = 0

    @contextmanager
    def open(self, images, check_interrupt):
        self.check_channels(images)
        height, width = images.shape[1:3]
        if min(height, width) < 1 or height * width > MAX_PIXELS:
            raise ValueError(f"Unsupported output frame size: {width} x {height}.")
        self.size = (height, width)
        arguments = [
            "-y", "-f", "rawvideo", "-pixel_format", "rgba64le" if self.with_alpha else "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(self.fps), "-i", "pipe:0",
            "-map", "0:v:0",
        ]
        if self.with_alpha:
            arguments.extend([
                "-vf", "setsar=1", "-c:v", "prores_ks", "-profile:v", "4444",
                "-alpha_bits", "16", "-threads:v", "2", "-pix_fmt", "yuva444p10le",
            ])
        else:
            arguments.extend([
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,setsar=1",
                "-c:v", "libx264", "-crf", str(self.crf), "-preset", "fast",
                "-tune", "zerolatency", "-threads:v", "2", "-pix_fmt", "yuv420p",
                "-g", str(max(1, round(self.fps * 2))),
            ])
        mux_options = MOV_OPTIONS if self.with_alpha else MP4_OPTIONS
        if self.audio_path is None:
            intermediate = self.path
            arguments.extend(mux_options)
        else:
            # Keep a compressed, index-free intermediate until the exact audio trim is known.
            intermediate = self.path.with_suffix(".nut")
            arguments.extend(["-strict", "experimental", "-write_index", "0", "-syncpoints", "none", "-f", "nut"])
        arguments.append(str(intermediate))
        with ffmpeg(arguments, "encoding video", check_interrupt, stdin=subprocess.PIPE) as process:
            yield process.stdin
            process.stdin.close()
        if self.audio_path is not None:
            check_interrupt()
            duration = f"{float(self.count / self.fps):.12f}"
            filters = ",".join([*audio_tempo(self.tempo), "apad", f"atrim=duration={duration}"])
            arguments = [
                "-y", "-f", "nut", "-i", "pipe:0",
                "-ss", f"{float(self.audio_start):.12f}", "-vn", "-sn", "-dn",
                "-i", str(self.audio_path), "-map", "0:v:0", "-map", "1:a:0?",
                "-c:v", "copy", "-c:a", "aac", "-af", filters, "-t", duration,
                *mux_options, str(self.path),
            ]
            with intermediate.open("rb") as encoded:
                with ffmpeg(arguments, "adding audio", check_interrupt, stdin=encoded):
                    pass
            intermediate.unlink()

    def check_channels(self, images):
        if self.with_alpha:
            if images.ndim != 4 or images.shape[-1] != 4:
                raise ValueError("ProRes 4444 + Alpha requires RGBA images. Use Join Image with Alpha to add a mask.")
        elif images.ndim != 4 or images.shape[-1] not in (1, 3, 4):
            raise ValueError("Connect a ComfyUI IMAGE with 1, 3 or 4 channels.")

    def write(self, pipe, images):
        self.check_channels(images)
        if tuple(images.shape[1:3]) != self.size:
            raise ValueError("All video frames must have the same width and height.")
        for frame in images:
            if self.with_alpha:
                pixels = frame.detach().to(device="cpu", dtype=torch.float32)
                pixels = pixels.mul(65535).round_().clamp_(0, 65535).to(torch.uint16).contiguous()
                buffer = pixels.numpy().astype("<u2", copy=False)
            else:
                rgb = frame[..., :3].detach().to(device="cpu", dtype=torch.float32)
                if rgb.shape[-1] == 1:
                    rgb = rgb.expand(-1, -1, 3)
                buffer = rgb.mul(255).round_().clamp_(0, 255).to(torch.uint8).contiguous().numpy()
            pipe.write(memoryview(buffer).cast("B"))
            self.count += 1


def render_alpha_preview(source, destination, size, fps, check_interrupt):
    height, width = size
    scale = min(1, 640 / max(height, width))
    width = max(2, round(width * scale / 2) * 2)
    height = max(2, round(height * scale / 2) * 2)
    # Generate one checkerboard and loop it for the duration of the foreground.
    filters = (
        f"[0:v]scale={width}:{height},format=yuva420p[foreground];"
        f"color=s={width}x{height}:r={fps},trim=end_frame=1,"
        "geq=lum='if(mod(floor(X/16)+floor(Y/16),2),144,96)':cb=128:cr=128,"
        "loop=loop=-1:size=1:start=0[checker];"
        "[checker][foreground]overlay=shortest=1:alpha=straight,setsar=1[preview]"
    )
    arguments = [
        "-y", "-threads:v", "2", "-i", str(source), "-filter_complex_threads", "1",
        "-filter_complex", filters, "-map", "[preview]", "-map", "0:a:0?",
        "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
        "-threads:v", "2", "-pix_fmt", "yuv420p", "-g", str(max(1, round(fps * 2))),
        "-c:a", "copy", *MP4_OPTIONS, str(destination),
    ]
    with ffmpeg(arguments, "rendering the alpha preview", check_interrupt):
        pass


@contextmanager
def video_destination(folder_paths, save_video, filename_prefix, size, suffix=".mp4"):
    prefix = filename_prefix.strip().replace("\\", "/") or "RP_Video"
    if save_video:
        root = Path(folder_paths.get_output_directory()).resolve()
        directory, stem, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, str(root), size[1], size[0]
        )
        directory = Path(directory).resolve()
        if not directory.is_relative_to(root):
            raise ValueError("The video must be saved within ComfyUI/output.")
    else:
        directory = Path(folder_paths.get_temp_directory())
        basename = prefix.rsplit("/", 1)[-1] or "RP_Video"
        _, stem, _, subfolder, _ = folder_paths.get_save_image_path(basename, str(directory), size[1], size[0])
        counter = 1
    clean_stem = UNSAFE_FILENAME_CHARS.sub("_", stem).strip(" .")
    if Path(clean_stem).suffix.lower() in VIDEO_MEDIA_TYPES:
        clean_stem = Path(clean_stem).stem
    download_filename = f"{clean_stem or 'RP_Video'}{suffix}"
    if not save_video:
        stem = f"rp_preview_{uuid4().hex}"
    directory.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".rp-video-", dir=directory) as staging:
        temporary = Path(staging) / f"video{suffix}"
        result = {}
        yield temporary, result
        while True:
            path = directory / f"{stem}_{counter:05}{suffix}"
            try:
                with path.open("xb"):
                    pass
                break
            except FileExistsError:
                counter += 1
        try:
            temporary.replace(path)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        result.update(
            path=str(path), filename=path.name, subfolder=subfolder,
            type="output" if save_video else "temp", format=VIDEO_MEDIA_TYPES[suffix],
            download_filename=download_filename,
        )
