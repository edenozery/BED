#!/usr/bin/env python3
"""
Train a 2D ResNet-18 + LSTM model for shot detection using ball-centric crops.

Architecture:
    - ResNet-18 (pretrained on ImageNet) extracts per-frame features
    - Bidirectional LSTM processes the temporal sequence
    - Classifier head predicts shot vs no_shot

Training strategy:
    - Phase 1: Freeze ResNet, train LSTM + classifier
    - Phase 2: Unfreeze ResNet (last layers), fine-tune everything

Usage:
    python train_shot_resnet_lstm.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from pathlib import Path
import json
from datetime import datetime
import matplotlib.pyplot as plt
from tqdm import tqdm


# ============================================================================
# Configuration
# ============================================================================
# Paths work both locally and in Docker container
if Path("/workspace").exists():
    BASE_DIR = Path("/workspace")
else:
    BASE_DIR = Path(__file__).parent

DATASET_DIR = BASE_DIR / "datasets/shot_vs_noshot_clips/ball_crops"
OUTPUT_DIR = BASE_DIR / "shot_detection_models"

# Model hyperparameters
NUM_FRAMES = 150       # All frames per clip
CROP_SIZE = 112        # Input crop size
RESNET_FEATURES = 512  # ResNet-18 output features
LSTM_HIDDEN = 128      # LSTM hidden dimension
LSTM_LAYERS = 1        # Number of LSTM layers
NUM_CLASSES = 2        # shot vs no_shot
DROPOUT = 0.3          # Dropout rate

# Training hyperparameters
BATCH_SIZE = 4                    # Small batch due to memory
GRAD_ACCUMULATION_STEPS = 4       # Effective batch size = 4 * 4 = 16
LEARNING_RATE_LSTM = 1e-3         # LR for LSTM/classifier
LEARNING_RATE_RESNET = 1e-4       # LR for ResNet (fine-tuning)
NUM_EPOCHS_FROZEN = 10            # Epochs with frozen ResNet
NUM_EPOCHS_FINETUNE = 20          # Epochs with unfrozen ResNet
WEIGHT_DECAY = 1e-4               # L2 regularization

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# Dataset
# ============================================================================
class BallCropDataset(Dataset):
    """Dataset for ball-centric crop sequences."""
    
    def __init__(self, npz_path, transform=None):
        """
        Args:
            npz_path: Path to the .npz file
            transform: Optional transform to apply to each frame
        """
        print(f"Loading dataset from {npz_path}...")
        data = np.load(npz_path)
        self.X = data['X']  # (N, T, H, W, 3) uint8
        self.y = data['y'].astype(np.int64)
        self.video_names = data['video_names']
        print(f"Loaded {len(self.y)} samples, shape: {self.X.shape}")
        
        self.transform = transform
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        # Get frames: (T, H, W, 3)
        frames = self.X[idx]
        
        # Convert to tensor and normalize
        # Shape: (T, H, W, 3) -> (T, 3, H, W)
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        
        # Apply ImageNet normalization per frame
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        frames = (frames - mean) / std
        
        return frames, self.y[idx]


# ============================================================================
# Model
# ============================================================================
class ShotDetectorResNetLSTM(nn.Module):
    """
    ResNet-18 + Bidirectional LSTM for shot detection.
    
    Architecture:
        Input: (B, T, 3, H, W) - batch of frame sequences
        ResNet-18: extracts (B*T, 512) features
        Reshape: (B, T, 512)
        Bi-LSTM: processes temporal sequence -> (B, T, 2*hidden)
        Classifier: (B, 2*hidden) -> (B, num_classes)
    """
    
    def __init__(self, hidden_dim=128, num_layers=1, num_classes=2, dropout=0.3, pretrained=True):
        super().__init__()
        
        # Load pretrained ResNet-18
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        
        # Remove the final FC layer, keep up to avgpool
        self.resnet_features = RESNET_FEATURES
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-1])  # Output: (B, 512, 1, 1)
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=self.resnet_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        
        self.hidden_dim = hidden_dim
    
    def forward(self, x):
        """
        Args:
            x: (B, T, 3, H, W) - batch of frame sequences
        
        Returns:
            logits: (B, num_classes)
        """
        B, T, C, H, W = x.shape
        
        # Flatten batch and time: (B*T, 3, H, W)
        x = x.view(B * T, C, H, W)
        
        # Extract features with ResNet: (B*T, 512, 1, 1)
        features = self.resnet(x)
        features = features.view(B * T, -1)  # (B*T, 512)
        
        # Reshape back to sequence: (B, T, 512)
        features = features.view(B, T, -1)
        
        # LSTM: (B, T, 2*hidden_dim)
        lstm_out, _ = self.lstm(features)
        
        # Take last timestep: (B, 2*hidden_dim)
        last_hidden = lstm_out[:, -1, :]
        
        # Classify
        logits = self.classifier(last_hidden)
        
        return logits
    
    def freeze_resnet(self):
        """Freeze all ResNet parameters."""
        for param in self.resnet.parameters():
            param.requires_grad = False
        print("ResNet frozen")
    
    def unfreeze_resnet(self, unfreeze_from_layer=6):
        """
        Unfreeze ResNet from a certain layer onwards.
        ResNet-18 has 10 children (conv1, bn1, relu, maxpool, layer1-4, avgpool).
        unfreeze_from_layer=6 unfreezes layer3, layer4, avgpool.
        """
        children = list(self.resnet.children())
        for i, child in enumerate(children):
            if i >= unfreeze_from_layer:
                for param in child.parameters():
                    param.requires_grad = True
        print(f"ResNet unfrozen from layer {unfreeze_from_layer}")


# ============================================================================
# Training
# ============================================================================
def train_epoch(model, dataloader, criterion, optimizer, device, grad_accum_steps=1):
    """Train for one epoch with gradient accumulation."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    optimizer.zero_grad()
    
    pbar = tqdm(dataloader, desc="Training")
    for batch_idx, (X_batch, y_batch) in enumerate(pbar):
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss = loss / grad_accum_steps  # Normalize for accumulation
        loss.backward()
        
        # Gradient accumulation
        if (batch_idx + 1) % grad_accum_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * grad_accum_steps * X_batch.size(0)
        _, predicted = torch.max(logits, 1)
        correct += (predicted == y_batch).sum().item()
        total += y_batch.size(0)
        
        pbar.set_postfix({'loss': f'{total_loss/total:.4f}', 'acc': f'{correct/total:.4f}'})
    
    # Handle remaining gradients
    if (batch_idx + 1) % grad_accum_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
    
    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    """Evaluate the model."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in tqdm(dataloader, desc="Evaluating"):
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            
            total_loss += loss.item() * X_batch.size(0)
            _, predicted = torch.max(logits, 1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    
    avg_loss = total_loss / total
    accuracy = correct / total
    
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def compute_metrics(preds, labels):
    """Compute precision, recall, F1 score."""
    tp = ((preds == 1) & (labels == 1)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()
    tn = ((preds == 0) & (labels == 0)).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)
    }


def plot_training_history(history, save_path):
    """Plot training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Mark phase transition
    phase1_end = NUM_EPOCHS_FROZEN
    
    # Loss
    axes[0].plot(epochs, history['train_loss'], label='Train')
    axes[0].plot(epochs, history['val_loss'], label='Validation')
    axes[0].axvline(x=phase1_end, color='r', linestyle='--', alpha=0.5, label='Unfreeze ResNet')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(epochs, history['train_acc'], label='Train')
    axes[1].plot(epochs, history['val_acc'], label='Validation')
    axes[1].axvline(x=phase1_end, color='r', linestyle='--', alpha=0.5, label='Unfreeze ResNet')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved training plot to: {save_path}")


def main():
    print("=" * 60)
    print("Training Shot Detection ResNet-18 + LSTM (Ball Crops)")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Dataset: {DATASET_DIR}")
    print(f"Frames per clip: {NUM_FRAMES}")
    print(f"Batch size: {BATCH_SIZE} (effective: {BATCH_SIZE * GRAD_ACCUMULATION_STEPS})")
    print()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / f"resnet_lstm_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {run_dir}")
    
    # Load datasets
    print("\nLoading datasets...")
    train_dataset = BallCropDataset(DATASET_DIR / "ball_crops_train.npz")
    val_dataset = BallCropDataset(DATASET_DIR / "ball_crops_val.npz")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=4,
        pin_memory=True
    )
    
    # Create model
    print("\nCreating model...")
    model = ShotDetectorResNetLSTM(
        hidden_dim=LSTM_HIDDEN,
        num_layers=LSTM_LAYERS,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        pretrained=True
    ).to(DEVICE)
    
    print(f"\nModel architecture:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss with class weights
    train_labels = train_dataset.y
    class_counts = np.bincount(train_labels)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum()
    class_weights = torch.FloatTensor(class_weights).to(DEVICE)
    print(f"Class weights: {class_weights.cpu().numpy()}")
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Training history
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_f1 = 0.0
    best_epoch = 0
    
    total_epochs = NUM_EPOCHS_FROZEN + NUM_EPOCHS_FINETUNE
    
    # ========================================
    # Phase 1: Train with frozen ResNet
    # ========================================
    print("\n" + "=" * 60)
    print(f"Phase 1: Training with FROZEN ResNet ({NUM_EPOCHS_FROZEN} epochs)")
    print("=" * 60)
    
    model.freeze_resnet()
    
    # Only train LSTM and classifier
    optimizer = torch.optim.Adam([
        {'params': model.lstm.parameters()},
        {'params': model.classifier.parameters()}
    ], lr=LEARNING_RATE_LSTM, weight_decay=WEIGHT_DECAY)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    for epoch in range(NUM_EPOCHS_FROZEN):
        print(f"\nEpoch {epoch+1}/{total_epochs} (Phase 1 - Frozen)")
        
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, DEVICE, GRAD_ACCUMULATION_STEPS
        )
        val_loss, val_acc, val_preds, val_labels = evaluate(model, val_loader, criterion, DEVICE)
        val_metrics = compute_metrics(val_preds, val_labels)
        
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_metrics['f1']:.4f}")
        
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'val_f1': val_metrics['f1'],
            }, run_dir / "best_model.pt")
            print(f"  -> New best model saved (F1: {best_val_f1:.4f})")
    
    # ========================================
    # Phase 2: Fine-tune with unfrozen ResNet
    # ========================================
    print("\n" + "=" * 60)
    print(f"Phase 2: Fine-tuning with UNFROZEN ResNet ({NUM_EPOCHS_FINETUNE} epochs)")
    print("=" * 60)
    
    model.unfreeze_resnet(unfreeze_from_layer=6)  # Unfreeze layer3, layer4
    
    # Different learning rates for ResNet and LSTM
    optimizer = torch.optim.Adam([
        {'params': model.resnet.parameters(), 'lr': LEARNING_RATE_RESNET},
        {'params': model.lstm.parameters(), 'lr': LEARNING_RATE_LSTM / 10},
        {'params': model.classifier.parameters(), 'lr': LEARNING_RATE_LSTM / 10}
    ], weight_decay=WEIGHT_DECAY)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    for epoch in range(NUM_EPOCHS_FROZEN, total_epochs):
        print(f"\nEpoch {epoch+1}/{total_epochs} (Phase 2 - Fine-tune)")
        
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, DEVICE, GRAD_ACCUMULATION_STEPS
        )
        val_loss, val_acc, val_preds, val_labels = evaluate(model, val_loader, criterion, DEVICE)
        val_metrics = compute_metrics(val_preds, val_labels)
        
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_metrics['f1']:.4f}")
        
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'val_f1': val_metrics['f1'],
            }, run_dir / "best_model.pt")
            print(f"  -> New best model saved (F1: {best_val_f1:.4f})")
    
    # ========================================
    # Final evaluation
    # ========================================
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation F1: {best_val_f1:.4f}")
    
    # Load best model
    checkpoint = torch.load(run_dir / "best_model.pt", weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    val_loss, val_acc, val_preds, val_labels = evaluate(model, val_loader, criterion, DEVICE)
    val_metrics = compute_metrics(val_preds, val_labels)
    
    print("\n=== Final Validation Results ===")
    print(f"Accuracy: {val_acc:.4f}")
    print(f"Precision: {val_metrics['precision']:.4f}")
    print(f"Recall: {val_metrics['recall']:.4f}")
    print(f"F1 Score: {val_metrics['f1']:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  Predicted:   No-Shot    Shot")
    print(f"  Actual No-Shot:  {val_metrics['tn']:5d}    {val_metrics['fp']:5d}")
    print(f"  Actual Shot:     {val_metrics['fn']:5d}    {val_metrics['tp']:5d}")
    
    # Plot training history
    plot_training_history(history, run_dir / "training_history.png")
    
    # Save results
    results = {
        'best_epoch': best_epoch,
        'best_val_f1': best_val_f1,
        'final_metrics': val_metrics,
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'config': {
            'num_frames': NUM_FRAMES,
            'crop_size': CROP_SIZE,
            'lstm_hidden': LSTM_HIDDEN,
            'lstm_layers': LSTM_LAYERS,
            'dropout': DROPOUT,
            'batch_size': BATCH_SIZE,
            'grad_accum_steps': GRAD_ACCUMULATION_STEPS,
            'epochs_frozen': NUM_EPOCHS_FROZEN,
            'epochs_finetune': NUM_EPOCHS_FINETUNE,
        }
    }
    
    with open(run_dir / "results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {run_dir / 'results.json'}")
    print(f"Model saved to: {run_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()

