"""Apply selective blur to video frames based on an ObjectMap.

Supports two blur modes:
- BBOX: Gaussian blur on the bounding box rectangle
- MASK: Pixel-accurate blur using the segmentation mask
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import cv2
import numpy as np

from .models import ObjectMap
from .video_io import read_frames, VideoWriter


class BlurMode(Enum):
    BBOX = "bbox"
    MASK = "mask"


def _decode_mask_rle(rle: str, height: int, width: int) -> np.ndarray:
    """Decode a run-length encoded mask string back to a binary mask."""
    mask = np.zeros(height * width, dtype=np.uint8)
    if not rle:
        return mask.reshape((height, width))

    for pair in rle.split(";"):
        start, length = pair.split(",")
        start, length = int(start), int(length)
        mask[start : start + length] = 1

    return mask.reshape((height, width))


def _blur_region_bbox(frame: np.ndarray, bbox: list[float], kernel_size: int) -> None:
    """Apply Gaussian blur to a bounding box region in-place."""
    h, w = frame.shape[:2]
    x, y, bw, bh = [int(v) for v in bbox]

    # Clamp to frame boundaries
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w, x + bw)
    y2 = min(h, y + bh)

    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kernel_size, kernel_size), 0)


def _blur_region_mask(
    frame: np.ndarray, mask: np.ndarray, kernel_size: int
) -> None:
    """Apply Gaussian blur only to masked pixels in-place."""
    blurred = cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)
    mask_3ch = mask[:, :, np.newaxis].astype(bool)
    np.copyto(frame, blurred, where=mask_3ch)


def apply_blur(
    video_path: str | Path,
    output_path: str | Path,
    object_map: ObjectMap,
    blur_track_ids: set[int],
    mode: BlurMode = BlurMode.MASK,
    kernel_size: int = 51,
    progress_callback=None,
) -> None:
    """Apply blur to selected tracks and write the output video.

    Args:
        video_path: Path to the original input video.
        output_path: Path for the blurred output video.
        object_map: The ObjectMap from the scan phase.
        blur_track_ids: Set of track IDs to blur.
        mode: BlurMode.BBOX or BlurMode.MASK.
        kernel_size: Gaussian blur kernel size (must be odd).
        progress_callback: Optional callable(frame_idx, total_frames) for progress.
    """
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1

    video_info = object_map.video

    # Build a frame-indexed lookup: frame_number -> list of (bbox, mask_rle)
    frame_lookup: dict[int, list[tuple[list[float], str | None]]] = {}
    for track in object_map.tracks:
        if track.id not in blur_track_ids:
            continue
        for det in track.detections:
            if det.frame not in frame_lookup:
                frame_lookup[det.frame] = []
            frame_lookup[det.frame].append((det.bbox, det.mask_rle))

    use_mask = mode == BlurMode.MASK

    with VideoWriter.open(output_path, video_info, source_path=video_path) as writer:
        for frame_idx, frame in enumerate(read_frames(video_path, video_info)):
            if frame_idx in frame_lookup:
                # Make frame writable (numpy from buffer is read-only)
                frame = frame.copy()
                for bbox, mask_rle in frame_lookup[frame_idx]:
                    if use_mask and mask_rle:
                        mask = _decode_mask_rle(
                            mask_rle, video_info.height, video_info.width
                        )
                        _blur_region_mask(frame, mask, kernel_size)
                    else:
                        # Fall back to bbox if no mask or bbox mode requested
                        _blur_region_bbox(frame, bbox, kernel_size)

            writer.write_frame(frame)

            if progress_callback:
                progress_callback(frame_idx, video_info.total_frames)
