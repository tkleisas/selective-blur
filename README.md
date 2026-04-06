# selective-blur

Scan a video for objects, review what was found, then selectively blur the ones you choose. Built for privacy protection — blur children, faces, license plates, or any YOLO-detectable object before sharing video on social media.

Supports both **pixel-accurate segmentation masks** and **bounding box** blur modes. Runs entirely on **CPU** — no GPU required.

## How it works

```
Video ──► Scan (YOLO detection + tracking) ──► Object Map (JSON) ──► User picks tracks ──► Apply blur ──► Output video
```

The pipeline is split into two independent phases connected by a **JSON object map**:

1. **Scan** — runs YOLOv8-seg with ByteTrack to detect and track objects across all frames. Produces a JSON file listing every tracked object with bounding boxes, segmentation masks, and a thumbnail.
2. **Apply** — reads the JSON, blurs the selected tracks, and writes the output video. Audio is preserved automatically.

This two-phase design means you scan once, then experiment with different blur selections without re-scanning.

## Installation

### Prerequisites

- **Python 3.10+** — we recommend [uv](https://docs.astral.sh/uv/) for managing Python versions
- **FFmpeg** — must be on your PATH

**Windows (uv + winget):**
```bash
# Install uv (manages Python for you)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Install FFmpeg
winget install Gyan.FFmpeg

# Restart your terminal after installing both
```

**macOS:**
```bash
brew install ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Linux:**
```bash
sudo apt install ffmpeg   # or your distro's package manager
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Install selective-blur

```bash
cd selective-blur
uv venv --python 3.12
uv pip install -e .
```

The first time you run `scan`, the YOLO model weights (~7 MB for yolov8n-seg) will be downloaded automatically.

## Quick start

```bash
# 1. Scan the video — detects and tracks all objects
selective-blur scan input.mp4 -o map.json

# 2. See what was found
selective-blur list-tracks map.json

# 3. Blur selected objects (by track ID) and save
selective-blur apply input.mp4 --map map.json --blur-tracks 1,3,5 --mode mask -o output.mp4
```

## CLI Reference

### `selective-blur scan`

Scan a video for objects and produce an object map.

```
selective-blur scan VIDEO -o OUTPUT [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `-o, --output` | *(required)* | Output path for the object map JSON |
| `--model` | `yolov8n-seg` | YOLO model name (see [Available models](#available-models)) |
| `--confidence` | `0.3` | Minimum detection confidence (0.0 - 1.0) |
| `--device` | `cpu` | Inference device (`cpu` or `cuda`) |

**Example — scan with a larger model for better accuracy:**
```bash
selective-blur scan wedding.mp4 -o wedding_map.json --model yolov8s-seg --confidence 0.25
```

### `selective-blur list-tracks`

List all tracked objects in an object map.

```
selective-blur list-tracks MAP_FILE
```

**Example output:**
```
Video: wedding.mp4
Model: yolov8s-seg
Resolution: 1920x1080
FPS: 30.0
Total frames: 900

Tracks (6):
  [1] person          conf=0.84  frames=    0-899    detections=900    masks=yes
  [2] person          conf=0.87  frames=    0-899    detections=900    masks=yes
  [3] person          conf=0.87  frames=  120-450    detections=331    masks=yes
  [4] car             conf=0.81  frames=    0-200    detections=201    masks=yes
  [5] person          conf=0.35  frames=  300-899    detections=540    masks=yes
  [6] dog             conf=0.72  frames=   50-899    detections=850    masks=yes
```

### `selective-blur apply`

Apply blur to selected objects and produce the output video.

```
selective-blur apply VIDEO -o OUTPUT --map MAP_FILE --blur-tracks IDS [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `-o, --output` | *(required)* | Output video path |
| `--map` | *(required)* | Object map JSON from the scan step |
| `--blur-tracks` | *(required)* | Comma-separated track IDs to blur (e.g. `1,3,5`) |
| `--mode` | `mask` | Blur mode: `mask` (segmentation) or `bbox` (rectangle) |
| `--kernel-size` | `51` | Gaussian blur kernel size (must be odd; higher = more blur) |

**Example — blur children with strong blur:**
```bash
selective-blur apply park.mp4 --map park_map.json --blur-tracks 2,5,7 --mode mask --kernel-size 99 -o park_safe.mp4
```

**Example — quick bbox blur (faster, less precise):**
```bash
selective-blur apply park.mp4 --map park_map.json --blur-tracks 2,5,7 --mode bbox -o park_safe.mp4
```

## Blur modes

### Mask mode (default)

Uses YOLOv8 segmentation masks to blur only the pixels belonging to the object. The blur follows the object's silhouette precisely — background around the object stays sharp.

Best for: people, animals, and irregularly shaped objects where a rectangle would blur too much context.

### Bbox mode

Applies Gaussian blur to the full bounding box rectangle. Faster than mask mode but includes some background in the blurred region.

Best for: quick processing, rectangular objects (license plates, signs), or when segmentation masks aren't available.

If mask mode is selected but a detection has no mask data, it automatically falls back to bbox mode for that detection.

## Available models

Any YOLOv8 segmentation model works. Larger models are more accurate but slower, especially on CPU:

| Model | Size | Speed (CPU) | Accuracy | Use case |
|---|---|---|---|---|
| `yolov8n-seg` | 7 MB | Fast | Good | Quick scans, testing |
| `yolov8s-seg` | 23 MB | Medium | Better | General use |
| `yolov8m-seg` | 50 MB | Slow | High | When accuracy matters |
| `yolov8l-seg` | 84 MB | Very slow | Very high | Maximum accuracy |

Detection models (without `-seg`) also work but only provide bounding boxes, not segmentation masks:

```bash
selective-blur scan input.mp4 -o map.json --model yolov8n   # bbox only, faster
```

## Object Map format

The scan phase produces a JSON file that serves as the contract between scan and apply. This is deliberately language-agnostic — any tool that produces this format can feed into the apply phase.

```json
{
  "video": {
    "path": "input.mp4",
    "width": 1920,
    "height": 1080,
    "fps": 30.0,
    "total_frames": 900
  },
  "model": "yolov8n-seg",
  "tracks": [
    {
      "id": 1,
      "label": "person",
      "confidence_avg": 0.87,
      "frame_start": 0,
      "frame_end": 899,
      "thumbnail_b64": "/9j/4AAQSkZ...",
      "detections": [
        {
          "frame": 0,
          "bbox": [120.5, 200.0, 85.0, 210.5],
          "confidence": 0.91,
          "mask_rle": "25680,42;26490,46;27300,50"
        }
      ]
    }
  ]
}
```

| Field | Description |
|---|---|
| `bbox` | `[x, y, width, height]` in pixels from top-left corner |
| `mask_rle` | Run-length encoded segmentation mask. Format: `start,length` pairs separated by `;`. Pixels counted in row-major order. |
| `thumbnail_b64` | Base64-encoded JPEG thumbnail (96px max) of the best detection, for UI display |

A JSON Schema is provided at [`schemas/object_map.schema.json`](schemas/object_map.schema.json) for validation.

## Architecture

```
selective_blur/
├── cli.py                  # CLI entry point (scan, list-tracks, apply)
├── core/
│   ├── models.py           # Dataclasses + JSON serialization
│   ├── video_io.py         # FFmpeg read/write via subprocess pipes
│   ├── scanner.py          # YOLO detection + ByteTrack tracking
│   └── blurrer.py          # Gaussian blur (mask + bbox modes)
└── interface/              # Future: REST API, SDK wrappers
```

**Design principles:**

- **Streaming I/O** — frames pipe through FFmpeg one at a time. No full video in memory.
- **JSON contract** — scan and apply are decoupled via a well-defined JSON schema. Tools in other languages can produce or consume this format.
- **CPU-first** — everything runs on CPU by default. GPU is optional via `--device cuda`.
- **Audio preservation** — the apply step copies the audio track from the source video.

## Programmatic usage

You can use the core modules directly from Python:

```python
from selective_blur.core.scanner import scan_video
from selective_blur.core.blurrer import apply_blur, BlurMode
from selective_blur.core.models import ObjectMap

# Scan
object_map = scan_video("input.mp4", model_name="yolov8n-seg", device="cpu")
object_map.save("map.json")

# Or load a previously saved map
object_map = ObjectMap.load("map.json")

# Apply blur to specific tracks
apply_blur(
    video_path="input.mp4",
    output_path="output.mp4",
    object_map=object_map,
    blur_track_ids={1, 3, 5},
    mode=BlurMode.MASK,
    kernel_size=51,
)
```

## Detectable objects

The default YOLO models are trained on [COCO](https://cocodataset.org/) and can detect 80 object classes, including:

`person`, `bicycle`, `car`, `motorcycle`, `airplane`, `bus`, `train`, `truck`, `boat`, `traffic light`, `fire hydrant`, `stop sign`, `parking meter`, `bench`, `bird`, `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`, `giraffe`, `backpack`, `umbrella`, `handbag`, `tie`, `suitcase`, `frisbee`, `skis`, `snowboard`, `sports ball`, `kite`, `baseball bat`, `baseball glove`, `skateboard`, `surfboard`, `tennis racket`, `bottle`, `wine glass`, `cup`, `fork`, `knife`, `spoon`, `bowl`, `banana`, `apple`, `sandwich`, `orange`, `broccoli`, `carrot`, `hot dog`, `pizza`, `donut`, `cake`, `chair`, `couch`, `potted plant`, `bed`, `dining table`, `toilet`, `tv`, `laptop`, `mouse`, `remote`, `keyboard`, `cell phone`, `microwave`, `oven`, `toaster`, `sink`, `refrigerator`, `book`, `clock`, `vase`, `scissors`, `teddy bear`, `hair drier`, `toothbrush`

## Future plans

- **C++ migration** — the scanner and blurrer are designed for incremental porting to C++ via ONNX Runtime. The JSON contract stays the same.
- **REST API** — expose scan/apply as HTTP endpoints for integration with web apps.
- **Plugin adapters** — wrappers for video editing software (DaVinci Resolve, Premiere, etc.).
- **Face/age detection** — auto-suggest which persons are children for the privacy use case.
- **Real-time preview** — stream blurred preview before committing to full export.

## License

[MIT](LICENSE)
