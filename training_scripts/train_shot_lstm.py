#!/usr/bin/env python3
"""
Train a simple LSTM model for shot detection using trajectory features only.

This is a baseline model that uses only the hoop-centric trajectory features (5D):
    - dx: (x_ball - x_hoop) / W
    - dy: (y_ball - y_hoop) / H
    - d:  sqrt(dx² + dy²)
    - vx: dx_t - dx_{t-1}
    - vy: dy_t - dy_{t-1}

Usage:
    python train_shot_lstm.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
from datetime import datetime
import matplotlib.pyplot as plt


# ============================================================================
# Configuration
# ============================================================================
# Paths work both locally and in Docker container
# In Docker, /workspace is mounted to the project root
if Path("/workspace").exists():
    BASE_DIR = Path("/workspace")
else:
    BASE_DIR = Path(__file__).parent

DATASET_DIR = BASE_DIR / "datasets/shot_vs_noshot_clips/hoop_centric_features"
OUTPUT_DIR = BASE_DIR / "shot_detection_models"

# Model hyperparameters
INPUT_DIM = 5          # 5D feature vector (dx, dy, d, vx, vy)
HIDDEN_DIM = 64        # LSTM hidden dimension
NUM_LAYERS = 1         # Number of LSTM layers
NUM_CLASSES = 2        # shot vs no_shot
DROPOUT = 0.3          # Dropout rate

# Training hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 50
WEIGHT_DECAY = 1e-4    # L2 regularization

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# Dataset
# ============================================================================
class TrajectoryDataset(Dataset):
    """Dataset for trajectory features."""
    
    def __init__(self, npz_path, normalize=True, stats=None):
        """
        Args:
            npz_path: Path to the .npz file
            normalize: Whether to normalize features (z-score)
            stats: Pre-computed (mean, std) for normalization. If None, compute from data.
        """
        data = np.load(npz_path)
        self.X = data['X'].astype(np.float32)  # (N, T, 5)
        self.y = data['y'].astype(np.int64)    # (N,)
        self.video_names = data['video_names']
        
        self.normalize = normalize
        if normalize:
            if stats is not None:
                self.mean, self.std = stats
            else:
                # Compute stats from this data
                self.mean = self.X.mean(axis=(0, 1))  # (5,)
                self.std = self.X.std(axis=(0, 1))    # (5,)
                self.std[self.std < 1e-6] = 1.0       # Avoid division by zero
            
            # Apply normalization
            self.X = (self.X - self.mean) / self.std
        else:
            self.mean = None
            self.std = None
    
    def get_stats(self):
        """Return normalization stats (mean, std)."""
        return (self.mean, self.std)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), self.y[idx]


# ============================================================================
# Model
# ============================================================================
class ShotResultLSTM(nn.Module):
    """Bidirectional LSTM for shot detection from trajectory features."""
    
    def __init__(self, input_dim=5, hidden_dim=64, num_layers=1, num_classes=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, T, input_dim) - trajectory features
        
        Returns:
            logits: (B, num_classes)
        """
        out, _ = self.lstm(x)          # out: (B, T, 2*hidden_dim)
        last = out[:, -1, :]           # take last timestep: (B, 2*hidden_dim)
        logits = self.classifier(last) # (B, num_classes)
        return logits


# ============================================================================
# Training
# ============================================================================
def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * X_batch.size(0)
        _, predicted = torch.max(logits, 1)
        correct += (predicted == y_batch).sum().item()
        total += y_batch.size(0)
    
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
    all_probs = []
    
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            probs = torch.softmax(logits, dim=1)
            
            total_loss += loss.item() * X_batch.size(0)
            _, predicted = torch.max(logits, 1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of shot
    
    avg_loss = total_loss / total
    accuracy = correct / total
    
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels), np.array(all_probs)


def compute_metrics(preds, labels):
    """Compute precision, recall, F1 score."""
    # For binary classification: 1 = shot (positive), 0 = no_shot (negative)
    tp = ((preds == 1) & (labels == 1)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()
    tn = ((preds == 0) & (labels == 0)).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn)
    }


def plot_training_history(history, save_path):
    """Plot training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'], label='Validation')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(history['train_acc'], label='Train')
    axes[1].plot(history['val_acc'], label='Validation')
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
    print("Training Shot Detection LSTM (Trajectory Only)")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Dataset: {DATASET_DIR}")
    print()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / f"lstm_trajectory_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {run_dir}")
    
    # Load datasets
    print("\nLoading datasets...")
    train_dataset = TrajectoryDataset(DATASET_DIR / "trajectory_features_train.npz", normalize=True)
    train_stats = train_dataset.get_stats()
    val_dataset = TrajectoryDataset(DATASET_DIR / "trajectory_features_val.npz", normalize=True, stats=train_stats)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Feature normalization: mean={train_stats[0]}, std={train_stats[1]}")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    # Create model
    model = ShotResultLSTM(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT
    ).to(DEVICE)
    
    print(f"\nModel architecture:")
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    # Use class weights to handle imbalance
    train_labels = train_dataset.y
    class_counts = np.bincount(train_labels)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum()
    class_weights = torch.FloatTensor(class_weights).to(DEVICE)
    print(f"\nClass weights: {class_weights.cpu().numpy()}")
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training loop
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_epoch = 0
    
    for epoch in range(NUM_EPOCHS):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        
        # Validate
        val_loss, val_acc, val_preds, val_labels, val_probs = evaluate(model, val_loader, criterion, DEVICE)
        val_metrics = compute_metrics(val_preds, val_labels)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print progress
        print(f"Epoch {epoch+1:3d}/{NUM_EPOCHS} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_metrics['f1']:.4f}")
        
        # Save best model
        if val_metrics['f1'] > best_val_f1:
            best_val_acc = val_acc
            best_val_f1 = val_metrics['f1']
            best_epoch = epoch + 1
            
            # Save model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_f1': val_metrics['f1'],
                'train_stats': train_stats,
                'config': {
                    'input_dim': INPUT_DIM,
                    'hidden_dim': HIDDEN_DIM,
                    'num_layers': NUM_LAYERS,
                    'num_classes': NUM_CLASSES,
                    'dropout': DROPOUT
                }
            }, run_dir / "best_model.pt")
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best validation F1: {best_val_f1:.4f}")
    
    # Load best model for final evaluation
    checkpoint = torch.load(run_dir / "best_model.pt", weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final evaluation
    val_loss, val_acc, val_preds, val_labels, val_probs = evaluate(model, val_loader, criterion, DEVICE)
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
    
    # Save final results
    results = {
        'best_epoch': best_epoch,
        'best_val_acc': best_val_acc,
        'best_val_f1': best_val_f1,
        'final_metrics': val_metrics,
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'config': {
            'input_dim': INPUT_DIM,
            'hidden_dim': HIDDEN_DIM,
            'num_layers': NUM_LAYERS,
            'num_classes': NUM_CLASSES,
            'dropout': DROPOUT,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'num_epochs': NUM_EPOCHS,
            'weight_decay': WEIGHT_DECAY
        },
        'train_stats': {
            'mean': train_stats[0].tolist(),
            'std': train_stats[1].tolist()
        }
    }
    
    with open(run_dir / "results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {run_dir / 'results.json'}")
    print(f"Model saved to: {run_dir / 'best_model.pt'}")
    
    return model, history, results


if __name__ == "__main__":
    model, history, results = main()

