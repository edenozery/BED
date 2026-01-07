#!/usr/bin/env python3
"""
Train YOLO11 model for basketball ball detection.
=================================================

This script wraps the existing `BallDetector` training helper but defaults
to the YOLO11 nano model on the curated NBA ball dataset.
"""

import argparse
import logging
from pathlib import Path

from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Train YOLO11 ball detector model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--data",
        type=str,
        default="/Users/eden/projects/BED/datasets/ball/big_NBA_Basketball_dataset.v10i.yolov8/data.yaml",
        help="Path to dataset YAML file",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Image size for training",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size",
    )
    parser.add_argument(
        "--model-version",
        choices=["yolo11n", "yolo8n"],
        default="yolo11n",
        help="Select YOLO version; overrides --model",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Custom pretrained model path (overrides --model-version)",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="basketball_detector",
        help="Project directory",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="train_yolo11",
        help="Subdirectory name for this run",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of data loader workers",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Training device (e.g., cpu, mps, cuda:0); defaults to auto",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Enable dataset caching",
    )

    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        logger.error("Dataset YAML not found: %s", args.data)
        return 1

    logger.info("=" * 60)
    logger.info("YOLO11 Basketball Detector Training")
    logger.info("=" * 60)
    logger.info("Dataset: %s", data_path)
    logger.info("Model: %s", args.model)
    logger.info("Epochs: %d", args.epochs)
    logger.info("Image size: %d", args.imgsz)
    logger.info("Batch size: %d", args.batch)
    logger.info("Workers: %d", args.workers)
    logger.info("Cache: %s", args.cache)
    logger.info("Project: %s/%s", args.project, args.name)
    logger.info("=" * 60)

    try:
        model_to_load = args.model
        if model_to_load is None:
            model_to_load = f"{args.model_version}.pt"

        yolo = YOLO(model_to_load)
        results = yolo.train(
            data=str(data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            project=args.project,
            name=args.name,
            cache=args.cache,
        )

        last_weights = None
        if hasattr(results, "best"):
            last_weights = getattr(results, "best")
        elif hasattr(results, "yaml") and isinstance(results.yaml, dict):
            last_weights = results.yaml.get("weights")

        logger.info("=" * 60)
        logger.info("Training complete")
        if last_weights:
            logger.info("Best weights: %s", last_weights)
        logger.info("=" * 60)
        return 0

    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        return 1
    except Exception:
        logger.exception("Training failed")
        return 1


if __name__ == "__main__":
    exit(main())

