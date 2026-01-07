# Ball Detector Training Guide

This guide explains how to train a custom YOLOv8 model for basketball detection.

## Table of Contents
1. [Prerequisites](#prerequisites)
2. [Dataset Preparation](#dataset-preparation)
3. [Training Steps](#training-steps)
4. [Training Parameters Explained](#training-parameters-explained)
5. [Monitoring Training](#monitoring-training)
6. [Using Your Trained Model](#using-your-trained-model)

---

## Prerequisites

### 1. Dataset in YOLO Format

Your dataset must be organized as follows:

```
dataset/
├── data.yaml          # Dataset configuration (see below)
├── images/
│   ├── train/         # Training images
│   │   ├── frame001.jpg
│   │   ├── frame002.jpg
│   │   └── ...
│   └── val/           # Validation images
│       ├── frame101.jpg
│       └── ...
└── labels/
    ├── train/         # Training labels (YOLO format)
    │   ├── frame001.txt
    │   ├── frame002.txt
    │   └── ...
    └── val/           # Validation labels
        ├── frame101.txt
        └── ...
```

### 2. YOLO Label Format

Each label file (`.txt`) should contain one line per ball detection:
```
class_id x_center y_center width height
```

All values are **normalized** (0.0 to 1.0):
- `class_id`: 0 for ball (if single-class model)
- `x_center, y_center`: Center of bounding box (normalized)
- `width, height`: Size of bounding box (normalized)

**Example label file** (`frame001.txt`):
```
0 0.5 0.3 0.1 0.1
```
This means: ball at center (0.5, 0.3) with size 0.1×0.1 of image.

### 3. Dataset YAML File

Create `data.yaml` in your dataset root:

```yaml
path: /path/to/dataset          # Absolute path to dataset root
train: images/train             # Relative to path
val: images/val                # Relative to path

# Number of classes
nc: 1

# Class names
names:
  0: ball
```

**Important:** Use absolute paths in the YAML file for Docker compatibility.

---

## Dataset Preparation

### Option 1: Download from Roboflow (Recommended)

Roboflow has several free basketball detection datasets:

1. **Get Roboflow API Key:**
   - Sign up at https://roboflow.com
   - Go to Account Settings → API
   - Copy your API key

2. **Find a Dataset:**
   - Visit https://universe.roboflow.com
   - Search for "basketball tracking" or "basketball detection"
   - Click on a dataset and note:
     - Workspace name (from URL)
     - Project name
     - Version number

3. **Download Dataset:**

```python
from ball_tracking.ball_detector import prepare_roboflow_dataset

yaml_path = prepare_roboflow_dataset(
    api_key="YOUR_API_KEY",
    workspace="workspace-name",
    project="project-name",
    version=1,
    output_dir="datasets/basketball"
)

print(f"Dataset ready at: {yaml_path}")
```

### Option 2: Use HuggingFace Dataset

```python
from ball_tracking.ball_detector import prepare_huggingface_dataset

yaml_path = prepare_huggingface_dataset(
    dataset_name="TrainingDataPro/basketball_tracking",
    output_dir="datasets/basketball_hf"
)
```

### Option 3: Annotate Your Own Data

1. **Extract frames from your videos:**
```python
import cv2

cap = cv2.VideoCapture("game.mp4")
frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imwrite(f"images/train/frame{frame_count:04d}.jpg", frame)
    frame_count += 1
```

2. **Annotate with a tool:**
   - **CVAT**: https://cvat.org (free, open-source)
   - **Label Studio**: https://labelstud.io (free)
   - **Roboflow Annotate**: https://roboflow.com/annotate (free tier)

3. **Export in YOLO format**

4. **Create dataset YAML:**
```python
from ball_tracking.ball_detector import create_dataset_yaml

yaml_path = create_dataset_yaml(
    train_images="datasets/my_data/images/train",
    val_images="datasets/my_data/images/val",
    output_path="datasets/my_data/data.yaml",
    class_names=["ball"]
)
```

---

## Training Steps

### Method 1: Using Python Script

Create a training script `train_model.py`:

```python
from ball_tracking.ball_detector import BallDetector

# Train the model
best_weights = BallDetector.train(
    data_yaml="datasets/basketball/data.yaml",
    epochs=100,
    imgsz=1280,        # High resolution for small ball
    batch=16,          # Adjust based on GPU memory
    pretrained="yolov8n.pt",  # Start from nano model
    project="basketball_detector",
    name="train_run_1"
)

print(f"Training complete! Best model: {best_weights}")
```

Run it:
```bash
python train_model.py
```

### Method 2: Using Command Line

```bash
python -m ball_tracking.ball_tracker_pipeline \
    --train \
    --data datasets/basketball/data.yaml \
    --epochs 100 \
    --imgsz 1280 \
    --batch 16 \
    --model yolov8n.pt
```

### Method 3: Using Docker (Recommended)

```bash
# Build the Docker image
docker build -t basketball-tracker ./docker

# Run training inside container
docker run --gpus all \
    -v $(pwd)/datasets:/workspace/datasets \
    -v $(pwd)/basketball_detector:/workspace/basketball_detector \
    basketball-tracker \
    python -m ball_tracking.ball_tracker_pipeline \
        --train \
        --data /workspace/datasets/basketball/data.yaml \
        --epochs 100 \
        --imgsz 1280 \
        --batch 16
```

---

## Training Parameters Explained

| Parameter | Default | Description | Recommendation |
|-----------|---------|-------------|----------------|
| `epochs` | 100 | Number of training iterations | Start with 50-100, increase if underfitting |
| `imgsz` | 1280 | Input image size | **1280** for basketball (ball is small) |
| `batch` | 16 | Batch size | 16-32 for GPU, 4-8 for CPU. Reduce if OOM |
| `pretrained` | yolov8n.pt | Starting model | `yolov8n` (fast) or `yolov8s` (better accuracy) |

### Model Size Selection

- **yolov8n.pt** (Nano): Fastest, ~3.2M params, good for real-time
- **yolov8s.pt** (Small): Balanced, ~11M params, recommended
- **yolov8m.pt** (Medium): Better accuracy, ~26M params, slower
- **yolov8l.pt** (Large): High accuracy, ~44M params, slow
- **yolov8x.pt** (XLarge): Best accuracy, ~68M params, very slow

**For basketball tracking:** Start with `yolov8n` or `yolov8s`.

### Batch Size Guidelines

- **GPU with 8GB VRAM**: batch=16-32
- **GPU with 16GB+ VRAM**: batch=32-64
- **CPU only**: batch=4-8

If you get "CUDA out of memory" error, reduce batch size.

---

## Monitoring Training

### Training Output

During training, you'll see:

```
Epoch    GPU_mem   box_loss   obj_loss   cls_loss  Instances       Size
  1/100      2.1G      0.1234     0.0456     0.0123        128       1280
  2/100      2.1G      0.1123     0.0432     0.0112        128       1280
  ...
```

- **box_loss**: Bounding box prediction error (lower is better)
- **obj_loss**: Objectness confidence error
- **cls_loss**: Classification error
- **GPU_mem**: GPU memory usage

### TensorBoard (Optional)

YOLOv8 automatically logs to TensorBoard. View with:

```bash
tensorboard --logdir basketball_detector/train
```

Then open http://localhost:6006 in your browser.

### Checkpoints

Training saves:
- `best.pt`: Best model (lowest validation loss)
- `last.pt`: Latest model (may overfit)
- `results.png`: Training curves
- `confusion_matrix.png`: Detection accuracy

Location: `basketball_detector/train/weights/`

---

## Using Your Trained Model

After training, use your model:

```python
from ball_tracking import BallDetector

# Load your trained model
detector = BallDetector(
    model_path="basketball_detector/train/weights/best.pt",
    confidence_threshold=0.3,
    ball_class_id=0  # Single-class model uses class 0
)
```

Or via command line:

```bash
python -m ball_tracking.ball_tracker_pipeline \
    --input game.mp4 \
    --output tracked.mp4 \
    --model basketball_detector/train/weights/best.pt \
    --ball-class 0
```

---

## Troubleshooting

### Issue: "CUDA out of memory"
**Solution:** Reduce `batch` size or `imgsz`

### Issue: Training loss not decreasing
**Solutions:**
- Check dataset quality (are labels correct?)
- Increase `epochs`
- Try larger model (`yolov8s` instead of `yolov8n`)
- Increase `imgsz` if ball is very small

### Issue: Model detects too many false positives
**Solutions:**
- Train longer (more epochs)
- Add more negative examples (images without ball)
- Increase `confidence_threshold` at inference

### Issue: Model misses balls
**Solutions:**
- Check if ball is too small in images (increase `imgsz`)
- Add more training data with occluded balls
- Lower `confidence_threshold` at inference
- Use larger model (`yolov8s` or `yolov8m`)

---

## Expected Training Time

- **yolov8n** on GPU: ~2-4 hours for 100 epochs (1000 images)
- **yolov8s** on GPU: ~4-8 hours for 100 epochs
- **CPU training**: 10-20x slower (not recommended)

---

## Next Steps

1. **Evaluate on validation set**: Check `confusion_matrix.png`
2. **Test on your videos**: Run inference with trained model
3. **Fine-tune if needed**: Adjust confidence threshold or retrain with more data
4. **Deploy**: Use the trained model in your tracking pipeline

