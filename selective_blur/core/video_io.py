"""FFmpeg-based video I/O.

Reads and writes video frames via FFmpeg subprocess pipes.
Streams frames one at a time to avoid loading the entire video into memory.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Generator

import numpy as np

from .models import VideoInfo


def probe_video(path: str | Path) -> VideoInfo:
    """Get video metadata using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-select_streams", "v:0",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    stream = info["streams"][0]

    # Parse frame rate (e.g. "30/1" or "30000/1001")
    num, den = map(int, stream["r_frame_rate"].split("/"))
    fps = num / den

    # Total frames: use nb_frames if available, otherwise estimate from duration
    if "nb_frames" in stream and stream["nb_frames"] != "N/A":
        total_frames = int(stream["nb_frames"])
    else:
        duration = float(stream.get("duration", 0))
        total_frames = int(duration * fps)

    return VideoInfo(
        path=str(path),
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=fps,
        total_frames=total_frames,
    )


def read_frames(path: str | Path, video_info: VideoInfo) -> Generator[np.ndarray, None, None]:
    """Yield video frames as numpy arrays (H, W, 3) in BGR format via FFmpeg pipe."""
    cmd = [
        "ffmpeg",
        "-v", "quiet",
        "-i", str(path),
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-",
    ]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    frame_size = video_info.width * video_info.height * 3

    try:
        while True:
            raw = process.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                (video_info.height, video_info.width, 3)
            )
            yield frame
    finally:
        process.stdout.close()
        process.wait()


@dataclass
class VideoWriter:
    """Writes frames to a video file via FFmpeg pipe.

    Copies audio from the source video automatically.
    """

    process: subprocess.Popen
    width: int
    height: int

    @classmethod
    def open(
        cls,
        output_path: str | Path,
        video_info: VideoInfo,
        source_path: str | Path | None = None,
    ) -> VideoWriter:
        """Open a video writer. If source_path is given, copies audio from it."""
        cmd = [
            "ffmpeg",
            "-v", "quiet",
            "-y",  # overwrite output
            # Raw video input from pipe
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{video_info.width}x{video_info.height}",
            "-r", str(video_info.fps),
            "-i", "-",
        ]

        # Copy audio from source if available
        if source_path is not None:
            cmd.extend(["-i", str(source_path), "-map", "0:v", "-map", "1:a?"])

        cmd.extend([
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-c:a", "copy",
            "-pix_fmt", "yuv420p",
            str(output_path),
        ])

        process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return cls(process=process, width=video_info.width, height=video_info.height)

    def write_frame(self, frame: np.ndarray) -> None:
        self.process.stdin.write(frame.tobytes())

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
