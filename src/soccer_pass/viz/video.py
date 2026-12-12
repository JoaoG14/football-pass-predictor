"""Video and GIF export utilities using ffmpeg (H.264 MP4 + optimized GIF)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np


def encode_mp4_from_frames(
    frames_rgb: Iterable[np.ndarray],
    output_path: Path,
    *,
    fps: float = 10.0,
    crf: int = 18,
) -> Path:
    """Encode a stream of RGB uint8 frames directly to H.264 MP4 via ffmpeg."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found in PATH")

    proc: subprocess.Popen | None = None
    count = 0
    try:
        for frame in frames_rgb:
            if proc is None:
                h, w, c = frame.shape
                assert c == 3, f"Expected RGB frame, got shape {frame.shape}"
                cmd = [
                    ffmpeg,
                    "-y",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    str(fps),
                    "-i",
                    "-",
                    "-an",
                    "-vcodec",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    str(crf),
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ]
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            assert proc.stdin is not None
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            count += 1

        if proc is None or count == 0:
            raise ValueError("No frames were provided to encode_mp4_from_frames")

        assert proc.stdin is not None
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}:\n{stderr}")
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()

    return output_path


def mp4_to_gif(
    mp4_path: Path,
    gif_path: Path,
    *,
    fps: float = 10.0,
    width: int = 960,
    max_colors: int = 160,
) -> Path:
    """Convert an MP4 clip into a high-quality palette-optimized GIF via ffmpeg."""
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found in PATH")

    vf = (
        f"fps={fps},scale={width}:-1:flags=lanczos,"
        f"split[s0][s1];[s0]palettegen=max_colors={max_colors}:stats_mode=diff[p];"
        "[s1][p]paletteuse=dither=bayer:bayer_scale=4"
    )
    cmd = [ffmpeg, "-y", "-i", str(mp4_path), "-vf", vf, "-loop", "0", str(gif_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg GIF conversion failed:\n{res.stderr}")
    return gif_path
