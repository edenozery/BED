#!/usr/bin/env python3
"""
Training Script for Basketball Ball Detector
============================================

This script provides a convenient way to train the YOLOv8 model for basketball
detection. It can be run directly or inside Docker.

Usage:
    # Basic training
    python train_model.py --data datasets/basketball/data.yaml
    
    # Custom parameters
    python train_model.py \
        --data datasets/basketball/data.yaml \
        --epochs 150 \
        --imgsz 1280 \
        --batch 16 \
        --model yolov8s.pt
"""

import argparse
import logging
from pathlib import Path
from ball_tracking.ball_detector import BallDetector

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description='Train YOLOv8 model for basketball detection',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to dataset YAML file (e.g., datasets/basketball/data.yaml)'
    )
    
    # Training parameters
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--imgsz',
        type=int,
        default=1280,
        help='Input image size (higher = better for small objects like balls)'
    )
    
    parser.add_argument(
        '--batch',
        type=int,
        default=16,
        help='Batch size (reduce if you get CUDA out of memory errors)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='yolov8n.pt',
        help='Pretrained model to start from (yolov8n.pt, yolov8s.pt, etc.)'
    )
    
    parser.add_argument(
        '--project',
        type=str,
        default='basketball_detector',
        help='Project directory name for saving results'
    )
    
    parser.add_argument(
        '--name',
        type=str,
        default='train',
        help='Run name (subdirectory under project)'
    )
    
    parser.add_argument(
        '--workers',
        type=int,
        default=4,
        help='Number of CPU workers for data loading (lower = less CPU usage but slower)'
    )
    
    parser.add_argument(
        '--cache',
        action='store_true',
        help='Cache images in RAM (reduces CPU work on subsequent epochs, uses more RAM)'
    )
    
    args = parser.parse_args()
    
    # Validate dataset file exists
    data_path = Path(args.data)
    if not data_path.exists():
        logger.error(f"Dataset YAML not found: {args.data}")
        logger.error("Please check the path and ensure the file exists.")
        return 1
    
    logger.info("=" * 60)
    logger.info("Basketball Ball Detector Training")
    logger.info("=" * 60)
    logger.info(f"Dataset: {args.data}")
    logger.info(f"Pretrained model: {args.model}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Image size: {args.imgsz}")
    logger.info(f"Batch size: {args.batch}")
    logger.info(f"Workers: {args.workers}")
    logger.info(f"Cache: {args.cache}")
    logger.info(f"Project: {args.project}/{args.name}")
    logger.info("=" * 60)
    
    try:
        # Start training
        best_weights = BallDetector.train(
            data_yaml=str(data_path.absolute()),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            pretrained=args.model,
            project=args.project,
            name=args.name,
            workers=args.workers,
            cache=args.cache
        )
        
        logger.info("=" * 60)
        logger.info("Training Complete!")
        logger.info(f"Best model saved to: {best_weights}")
        logger.info("=" * 60)
        logger.info("\nNext steps:")
        logger.info(f"1. Test the model: python -m ball_tracking.ball_tracker_pipeline \\")
        logger.info(f"     --input your_video.mp4 \\")
        logger.info(f"     --output tracked.mp4 \\")
        logger.info(f"     --model {best_weights} \\")
        logger.info(f"     --ball-class 0")
        logger.info("\n2. View training results:")
        logger.info(f"   - Training curves: {Path(best_weights).parent.parent}/results.png")
        logger.info(f"   - Confusion matrix: {Path(best_weights).parent.parent}/confusion_matrix.png")
        
        return 0
        
    except KeyboardInterrupt:
        logger.warning("\nTraining interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())

