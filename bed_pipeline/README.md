# Basketball Event Detection Pipeline

End-to-end pipeline for detecting shooting events in basketball videos using YOLO ball detection + ResNet-LSTM classification.

## Installation

The required packages have been installed. If you need to reinstall:

```bash
python3 -m pip install --user torch torchvision opencv-python ultralytics numpy
```

## Usage

### Basic Command

```bash
python3 /Users/eden/projects/BED/bed_pipeline/pipeline.py \
    --video <path_to_video.mp4> \
    --output-json <output.json> \
    --device mps \
    --window 6 \
    --stride 2 \
    --conf 0.25 \
    --shot-threshold 0.5
```

### Example

```bash
python3 /Users/eden/projects/BED/bed_pipeline/pipeline.py \
    --video /Users/eden/projects/BED/datasets/shot_vs_noshot_clips/shot/1_cropped.mp4 \
    --output-json /Users/eden/projects/BED/bed_pipeline/shots.json \
    --device mps \
    --window 6 \
    --stride 2 \
    --conf 0.25 \
    --shot-threshold 0.5
```

## Parameters

- `--video`: Path to input video file (required)
- `--yolo-model`: Path to YOLO ball detector weights (default: `basketball_detector/train3/weights/best.pt`)
- `--shot-model`: Path to shot detection LSTM model (default: `shot_detection_models/resnet_lstm_20251210_174705/best_model.pt`)
- `--device`: Device to use: `auto`, `cpu`, `cuda`, or `mps` (default: `auto`)
  - On Mac M1/M2/M3, use `mps` for GPU acceleration
  - Use `cpu` if you encounter issues
- `--window`: Window duration in seconds (default: 6.0)
- `--stride`: Stride duration in seconds (default: 2.0)
  - Overlap = window - stride (e.g., 6s window with 2s stride = 4s overlap)
- `--conf`: YOLO confidence threshold for ball detection (default: 0.25)
- `--context`: Context multiplier for ball crop (default: 3.0)
- `--crop-size`: Crop size in pixels (default: 112)
- `--shot-threshold`: Probability threshold for shot classification (default: 0.5)
- `--output-json`: Path to save JSON results (optional)

## Output Format

The pipeline outputs a JSON file with sliding window results:

```json
[
  {
    "start_frame": 0,
    "end_frame": 278,
    "start_time": 0.0,
    "end_time": 4.65,
    "shot_prob": 0.220,
    "is_shot": false
  },
  {
    "start_frame": 120,
    "end_frame": 278,
    "start_time": 2.0,
    "end_time": 4.65,
    "shot_prob": 0.402,
    "is_shot": false
  }
]
```

- `start_frame`/`end_frame`: Frame indices for the window
- `start_time`/`end_time`: Time in seconds
- `shot_prob`: Probability that the window contains a shot (0.0-1.0)
- `is_shot`: Boolean classification based on `--shot-threshold`

## How It Works

1. **Video Loading**: Opens the video and reads frame-by-frame
2. **Ball Detection**: For each frame, YOLO detects the basketball (keeps highest confidence detection)
3. **Crop Extraction**: Crops a region around the detected ball with context
4. **Feature Extraction**: Runs each crop through ResNet-18 to extract 512D embeddings
5. **Sliding Windows**: Creates overlapping windows (6s with 2s stride by default)
6. **Shot Classification**: For each window:
   - Resamples embeddings to 150 frames (model's expected length)
   - Runs through bidirectional LSTM
   - Outputs shot probability

## Tips

- **Window size**: 6 seconds captures most shooting motions
- **Stride**: 2 seconds provides good overlap without too much redundancy
- **Confidence threshold**: Lower values (0.2-0.3) detect more balls but with more false positives
- **Shot threshold**: Adjust based on your needs:
  - 0.3-0.4: More sensitive (catches more shots, more false positives)
  - 0.5: Balanced (default)
  - 0.6-0.7: More conservative (fewer false positives, may miss some shots)
- **Device**: Use `mps` on Mac for ~3-5x speedup on Apple Silicon

## Troubleshooting

### "zsh: command not found: python"
Use `python3` instead of `python` on Mac.

### Slow processing
- Use `--device mps` on Apple Silicon Macs
- Reduce window overlap by increasing stride
- Use a lower confidence threshold to skip empty frames faster

### Memory issues
- Process shorter videos
- Use `--device cpu` which uses less memory
- Close other applications

### Poor detection accuracy
- Check if the ball detector weights are correct
- Try adjusting `--conf` threshold
- Verify that the video quality is sufficient

