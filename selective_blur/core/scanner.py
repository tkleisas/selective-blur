"""Object detection and tracking using YOLO.

Scans video frames, detects objects with YOLOv8-seg, and tracks them
across frames using the built-in tracker. Produces an ObjectMap.

Runs on CPU by default — no GPU required.
"""

from __future__ import annotations

import base64
import io
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .models import Detection, ObjectMap, Track, VideoInfo
from .video_io import probe_video, read_frames


def _encode_mask_rle(mask: np.ndarray) -> str:
    """Run-length encode a binary mask to a compact string.

    Format: comma-separated pairs of (start_pixel, run_length).
    Pixels are counted in row-major order.
    """
    flat = mask.flatten()
    if flat.sum() == 0:
        return ""

    # Find runs of True values
    padded = np.concatenate([[0], flat, [0]])
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    lengths = ends - starts

    pairs = []
    for s, l in zip(starts, lengths):
        pairs.append(f"{s},{l}")
    return ";".join(pairs)


def _make_thumbnail(frame: np.ndarray, bbox: list[float], max_size: int = 96) -> str:
    """Crop object from frame and return as base64 JPEG thumbnail."""
    x, y, w, h = [int(v) for v in bbox]
    crop = frame[y : y + h, x : x + w]
    if crop.size == 0:
        return ""

    # Resize to fit within max_size
    scale = min(max_size / max(crop.shape[0], crop.shape[1], 1), 1.0)
    if scale < 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    _, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def scan_video(
    video_path: str | Path,
    model_name: str = "yolov8n-seg",
    confidence: float = 0.3,
    device: str = "cpu",
    progress_callback=None,
) -> ObjectMap:
    """Scan a video and return an ObjectMap with all tracked objects.

    Args:
        video_path: Path to input video file.
        model_name: YOLO model to use (e.g. yolov8n-seg, yolov8s-seg).
        confidence: Minimum detection confidence.
        device: Inference device — "cpu" for CPU-only.
        progress_callback: Optional callable(frame_idx, total_frames) for progress.

    Returns:
        ObjectMap containing all detected and tracked objects.
    """
    video_path = Path(video_path)
    video_info = probe_video(video_path)

    model = YOLO(model_name)

    # Accumulate detections per track ID
    track_detections: dict[int, list[Detection]] = defaultdict(list)
    track_labels: dict[int, list[str]] = defaultdict(list)
    track_confidences: dict[int, list[float]] = defaultdict(list)
    track_thumbnails: dict[int, str] = {}
    track_best_conf: dict[int, float] = defaultdict(float)

    has_masks = "seg" in model_name

    for frame_idx, frame in enumerate(read_frames(video_path, video_info)):
        # Run YOLO with tracking
        results = model.track(
            frame,
            persist=True,
            conf=confidence,
            device=device,
            verbose=False,
            tracker="bytetrack.yaml",
        )

        result = results[0]
        if result.boxes.id is None:
            if progress_callback:
                progress_callback(frame_idx, video_info.total_frames)
            continue

        boxes = result.boxes
        track_ids = boxes.id.int().cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        confs = boxes.conf.cpu().tolist()

        # Convert boxes from xyxy to xywh
        xyxy = boxes.xyxy.cpu().numpy()
        xywh = np.column_stack([
            xyxy[:, 0],
            xyxy[:, 1],
            xyxy[:, 2] - xyxy[:, 0],
            xyxy[:, 3] - xyxy[:, 1],
        ])

        # Get masks if available
        masks = None
        if has_masks and result.masks is not None:
            masks = result.masks.data.cpu().numpy()

        for i, tid in enumerate(track_ids):
            bbox = xywh[i].tolist()
            conf = confs[i]
            label = model.names[classes[i]]

            mask_rle = None
            if masks is not None:
                # Masks from YOLO are at model input resolution; resize to frame size
                mask = masks[i]
                if mask.shape != (video_info.height, video_info.width):
                    mask = cv2.resize(
                        mask,
                        (video_info.width, video_info.height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                mask_rle = _encode_mask_rle(mask > 0.5)

            detection = Detection(
                frame=frame_idx,
                bbox=bbox,
                confidence=conf,
                mask_rle=mask_rle,
            )
            track_detections[tid].append(detection)
            track_labels[tid].append(label)
            track_confidences[tid].append(conf)

            # Keep thumbnail from highest-confidence detection
            if conf > track_best_conf[tid]:
                track_best_conf[tid] = conf
                track_thumbnails[tid] = _make_thumbnail(frame, bbox)

        if progress_callback:
            progress_callback(frame_idx, video_info.total_frames)

    # Build Track objects
    tracks = []
    for tid in sorted(track_detections.keys()):
        dets = track_detections[tid]
        # Most common label wins
        labels = track_labels[tid]
        label = max(set(labels), key=labels.count)

        tracks.append(Track(
            id=tid,
            label=label,
            confidence_avg=round(sum(track_confidences[tid]) / len(track_confidences[tid]), 3),
            frame_start=dets[0].frame,
            frame_end=dets[-1].frame,
            thumbnail_b64=track_thumbnails.get(tid),
            detections=dets,
        ))

    return ObjectMap(video=video_info, model=model_name, tracks=tracks)
