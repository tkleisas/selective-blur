"""CLI interface for selective-blur.

Usage:
    selective-blur scan INPUT_VIDEO -o map.json [--model yolov8n-seg] [--confidence 0.3]
    selective-blur apply INPUT_VIDEO --map map.json --blur-tracks 1,3 -o output.mp4 [--mode mask]
    selective-blur list-tracks map.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import click

from selective_blur.core.models import ObjectMap
from selective_blur.core.scanner import scan_video
from selective_blur.core.blurrer import apply_blur, BlurMode


@click.group()
def main():
    """Selective object blurring for video."""
    pass


@main.command()
@click.argument("video", type=click.Path(exists=True))
@click.option("-o", "--output", required=True, help="Output path for the object map JSON.")
@click.option("--model", default="yolov8n-seg", help="YOLO model name (default: yolov8n-seg).")
@click.option("--confidence", default=0.3, type=float, help="Minimum detection confidence.")
@click.option("--device", default="cpu", help="Inference device (default: cpu).")
def scan(video: str, output: str, model: str, confidence: float, device: str):
    """Scan a video for objects and produce an object map."""

    def on_progress(frame_idx, total):
        pct = (frame_idx + 1) / max(total, 1) * 100
        click.echo(f"\rScanning: frame {frame_idx + 1}/{total} ({pct:.0f}%)", nl=False)

    click.echo(f"Scanning {video} with {model} on {device}...")
    object_map = scan_video(
        video, model_name=model, confidence=confidence, device=device,
        progress_callback=on_progress,
    )
    click.echo()  # newline after progress

    object_map.save(output)

    click.echo(f"Found {len(object_map.tracks)} tracked objects:")
    for track in object_map.tracks:
        n_frames = len(track.detections)
        click.echo(
            f"  Track {track.id}: {track.label} "
            f"(confidence: {track.confidence_avg:.2f}, "
            f"frames: {track.frame_start}-{track.frame_end}, "
            f"detections: {n_frames})"
        )
    click.echo(f"\nObject map saved to {output}")


@main.command("list-tracks")
@click.argument("map_file", type=click.Path(exists=True))
def list_tracks(map_file: str):
    """List all tracked objects in an object map."""
    object_map = ObjectMap.load(map_file)

    click.echo(f"Video: {object_map.video.path}")
    click.echo(f"Model: {object_map.model}")
    click.echo(f"Resolution: {object_map.video.width}x{object_map.video.height}")
    click.echo(f"FPS: {object_map.video.fps}")
    click.echo(f"Total frames: {object_map.video.total_frames}")
    click.echo(f"\nTracks ({len(object_map.tracks)}):")

    for track in object_map.tracks:
        n_frames = len(track.detections)
        has_masks = any(d.mask_rle for d in track.detections)
        click.echo(
            f"  [{track.id}] {track.label:15s} "
            f"conf={track.confidence_avg:.2f}  "
            f"frames={track.frame_start:>5d}-{track.frame_end:<5d}  "
            f"detections={n_frames:<5d}  "
            f"masks={'yes' if has_masks else 'no'}"
        )


@main.command()
@click.argument("video", type=click.Path(exists=True))
@click.option("-o", "--output", required=True, help="Output video path.")
@click.option("--map", "map_file", required=True, type=click.Path(exists=True),
              help="Object map JSON from the scan step.")
@click.option("--blur-tracks", required=True,
              help="Comma-separated track IDs to blur (e.g. 1,3,5).")
@click.option("--mode", type=click.Choice(["bbox", "mask"]), default="mask",
              help="Blur mode: bbox (rectangle) or mask (segmentation). Default: mask.")
@click.option("--kernel-size", default=51, type=int, help="Gaussian blur kernel size (odd number).")
def apply(video: str, output: str, map_file: str, blur_tracks: str, mode: str, kernel_size: int):
    """Apply blur to selected objects and produce the output video."""

    object_map = ObjectMap.load(map_file)

    # Parse track IDs
    try:
        track_ids = set(int(x.strip()) for x in blur_tracks.split(","))
    except ValueError:
        click.echo("Error: --blur-tracks must be comma-separated integers.", err=True)
        sys.exit(1)

    # Validate track IDs exist
    valid_ids = {t.id for t in object_map.tracks}
    invalid = track_ids - valid_ids
    if invalid:
        click.echo(f"Warning: track IDs {invalid} not found in object map, skipping.", err=True)
        track_ids = track_ids & valid_ids

    if not track_ids:
        click.echo("No valid tracks to blur.", err=True)
        sys.exit(1)

    blur_mode = BlurMode(mode)

    def on_progress(frame_idx, total):
        pct = (frame_idx + 1) / max(total, 1) * 100
        click.echo(f"\rApplying blur: frame {frame_idx + 1}/{total} ({pct:.0f}%)", nl=False)

    names = []
    for t in object_map.tracks:
        if t.id in track_ids:
            names.append(f"{t.id}:{t.label}")
    click.echo(f"Blurring tracks: {', '.join(names)} (mode={mode})")

    apply_blur(
        video_path=video,
        output_path=output,
        object_map=object_map,
        blur_track_ids=track_ids,
        mode=blur_mode,
        kernel_size=kernel_size,
        progress_callback=on_progress,
    )
    click.echo()  # newline after progress
    click.echo(f"Output saved to {output}")


if __name__ == "__main__":
    main()
