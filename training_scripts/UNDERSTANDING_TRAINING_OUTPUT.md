# Understanding Training Output

This guide explains what all the numbers mean during training.

## Training Output Breakdown

### Training Phase (Top Line)

```
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
  1/100      2.01G      2.397      4.382      1.213         10        640
```

| Metric | What It Means | Good/Bad |
|--------|---------------|----------|
| **Epoch** | Current epoch / Total epochs | Progress indicator |
| **GPU_mem** | GPU memory usage | Should stay stable (~2-3GB) |
| **box_loss** | Bounding box prediction error | **Lower is better** - should decrease |
| **cls_loss** | Classification error | **Lower is better** - should decrease |
| **dfl_loss** | Distribution Focal Loss (box refinement) | **Lower is better** - should decrease |
| **Instances** | Number of balls detected in batch | Varies (depends on images) |
| **Size** | Image size (640 = 640×640 pixels) | Fixed |

**Progress bar:** `100% ━━━━━━━━━━━━ 88/88 8.3it/s 10.5s`
- `88/88`: Processed 88 batches out of 88 total
- `8.3it/s`: Processing speed (iterations per second)
- `10.5s`: Time taken for this epoch

### Validation Phase (Bottom Section)

```
Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
  all        400        313      0.846      0.578      0.699      0.317
```

| Metric | What It Means | Good/Bad |
|--------|---------------|----------|
| **Class** | Class name ("all" = all classes combined) | - |
| **Images** | Number of validation images tested | 400 images |
| **Instances** | Number of ball objects in validation set | 313 balls |
| **P (Precision)** | Of all detections, how many are correct? | **Higher is better** (0-1) |
| **R (Recall)** | Of all actual balls, how many were found? | **Higher is better** (0-1) |
| **mAP50** | Mean Average Precision at IoU=0.5 | **Higher is better** (0-1) |
| **mAP50-95** | Mean Average Precision averaged over IoU 0.5-0.95 | **Higher is better** (0-1) |

**Progress bar:** `100% ━━━━━━━━━━━━ 13/13 10.0it/s 1.3s`
- `13/13`: Processed 13 validation batches
- `10.0it/s`: Validation speed
- `1.3s`: Time taken for validation

## ✅ Yes, Validation is Used!

**After each epoch**, the model:
1. ✅ Trains on training set (1400 images)
2. ✅ Validates on validation set (400 images)
3. ✅ Shows validation metrics (P, R, mAP50, mAP50-95)
4. ✅ Saves `best.pt` when validation mAP50 improves

## How to Monitor Progress

### 1. Watch Loss Values (Training Phase)

**Good signs:**
- ✅ `box_loss` decreasing: 2.397 → 1.890 (your example shows this!)
- ✅ `cls_loss` decreasing: 4.382 → 1.994 (excellent progress!)
- ✅ `dfl_loss` decreasing: 1.213 → 1.033 (good!)

**Bad signs:**
- ❌ Losses increasing = model diverging (not happening)
- ❌ Losses not changing = model not learning (not happening)

### 2. Watch Validation Metrics (Validation Phase)

**Your progress so far:**

| Epoch | mAP50 | mAP50-95 | Precision | Recall | Status |
|-------|-------|----------|-----------|--------|--------|
| 1 | 0.346 | 0.135 | 0.105 | 0.642 | Starting |
| 2 | 0.445 | 0.179 | 0.494 | 0.466 | Improving ✅ |
| 3 | 0.548 | 0.243 | 0.652 | 0.486 | Improving ✅ |
| 4 | 0.699 | 0.317 | 0.846 | 0.578 | **Best so far!** ✅ |
| 5 | 0.726 | 0.299 | 0.812 | 0.642 | **Even better!** ✅ |
| 6 | 0.619 | 0.227 | 0.672 | 0.578 | Slight dip (normal) |

**What to watch:**
- ✅ **mAP50 increasing** = Model getting better at detection
- ✅ **Precision increasing** = Fewer false positives
- ✅ **Recall increasing** = Finding more actual balls
- ⚠️ **Small dips are normal** - training has ups and downs

### 3. Key Metrics Explained

**mAP50 (Mean Average Precision at IoU=0.5):**
- **0.726** = Model correctly detects 72.6% of balls (at 50% overlap threshold)
- **Target:** >0.7 is good, >0.8 is excellent

**Precision:**
- **0.812** = When model says "ball", it's correct 81.2% of the time
- **High precision** = Few false positives

**Recall:**
- **0.642** = Model finds 64.2% of all actual balls
- **High recall** = Finds most balls (fewer missed)

**mAP50-95:**
- **0.299** = Average precision across different overlap thresholds
- **More strict** than mAP50, harder to achieve high scores

## Visual Progress Monitoring

### Option 1: TensorBoard (Best)

In a **separate terminal**:

```bash
cd docker
./start_tensorboard.sh
# Or:
docker-compose --profile monitoring up tensorboard
```

Then open **http://localhost:6006** in your browser to see:
- Loss curves (should be decreasing)
- mAP curves (should be increasing)
- Learning rate schedule
- Confusion matrices

### Option 2: Check Saved Files

After training, check:
```bash
# Training curves
ls basketball_detector/train2/results.png
xdg-open basketball_detector/train2/results.png

# Confusion matrix
ls basketball_detector/train2/confusion_matrix.png
```

### Option 3: Watch Console Output

Just watch the numbers:
- **Losses decreasing** = ✅ Learning
- **mAP50 increasing** = ✅ Getting better
- **Metrics stabilizing** = Model converged (may be done)

## Your Current Status

Looking at your output:

✅ **Excellent progress!**
- Losses are decreasing steadily
- mAP50 improved from 0.346 → 0.726 (110% improvement!)
- Precision improved from 0.105 → 0.812 (673% improvement!)
- Model is learning well

⚠️ **Epoch 6 shows a dip** - This is **normal**! Training has ups and downs. The model will continue improving overall.

## When is Training Done?

**Stop training when:**
1. ✅ Validation mAP50 stops improving (plateaus)
2. ✅ Losses stop decreasing
3. ✅ You reach your target accuracy
4. ✅ You've trained for enough epochs (100 in your case)

**The best model is automatically saved:**
- `basketball_detector/train2/weights/best.pt` - Best validation mAP50
- `basketball_detector/train2/weights/last.pt` - Latest checkpoint

## Quick Reference

**Good training signs:**
- ✅ Losses decreasing
- ✅ mAP50 increasing
- ✅ Precision/Recall improving
- ✅ Metrics stabilizing (not oscillating wildly)

**Bad training signs:**
- ❌ Losses increasing
- ❌ mAP50 decreasing over many epochs
- ❌ Validation loss >> Training loss (overfitting)

## Summary

**Your training is going great!** 🎉

- Model is learning (losses decreasing)
- Detection improving (mAP50: 0.346 → 0.726)
- Validation is being used (shown after each epoch)
- Best model is being saved automatically

Just let it run! The model will continue improving over 100 epochs.

