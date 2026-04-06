"""Data models for the selective-blur pipeline.

These define the JSON contract between the scan and apply phases.
Any future C++ implementation must produce/consume these same structures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class Detection:
    """A single object detection in one frame."""

    frame: int
    bbox: list[float]  # [x, y, w, h] in pixels
    confidence: float
    mask_rle: Optional[str] = None  # Run-length encoded segmentation mask


@dataclass
class Track:
    """A tracked object across multiple frames."""

    id: int
    label: str
    confidence_avg: float
    frame_start: int
    frame_end: int
    thumbnail_b64: Optional[str] = None  # Base64-encoded JPEG thumbnail
    detections: list[Detection] = field(default_factory=list)


@dataclass
class VideoInfo:
    """Metadata about the source video."""

    path: str
    width: int
    height: int
    fps: float
    total_frames: int


@dataclass
class ObjectMap:
    """The complete scan result — the core contract of the pipeline."""

    video: VideoInfo
    model: str  # e.g. "yolov8n-seg"
    tracks: list[Track] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> ObjectMap:
        with open(path) as f:
            data = json.load(f)

        video = VideoInfo(**data["video"])
        tracks = []
        for t in data["tracks"]:
            detections = [Detection(**d) for d in t.pop("detections")]
            tracks.append(Track(**t, detections=detections))

        return cls(video=video, model=data["model"], tracks=tracks)
