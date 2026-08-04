"""Detection/Track data model and interchange formats.

New code writes/reads JSONL (one JSON object per line, self-describing and easy to
extend with new fields like embeddings or track IDs). A compatibility reader still
parses the legacy `frame:class,x1,y1,x2,y2,conf;class,x1,y1,x2,y2,conf;...` text-log
format used throughout the original prototype (predict_video.py, pipeline.py,
pipeline_players.py) so existing cached detection files keep working.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Union

PathLike = Union[str, Path]


@dataclass
class Detection:
    frame: int
    cls: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    track_id: Optional[int] = None
    embedding: Optional[List[float]] = None

    @property
    def bbox(self) -> tuple:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center(self) -> tuple:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


@dataclass
class Track:
    track_id: int
    detections: List[Detection] = field(default_factory=list)

    @property
    def frames(self) -> List[int]:
        return [d.frame for d in self.detections]


def write_jsonl(detections: List[Detection], path: PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for d in detections:
            f.write(json.dumps(asdict(d)) + "\n")


def read_jsonl(path: PathLike) -> List[Detection]:
    detections = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            detections.append(Detection(**json.loads(line)))
    return detections


def read_legacy_text_log(path: PathLike) -> List[Detection]:
    """Parse the legacy `frame:class,x1,y1,x2,y2,conf;...` detection-log format."""
    detections: List[Detection] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            frame_str, rest = line.split(":", 1)
            frame = int(frame_str)
            if not rest:
                continue
            for entry in rest.split(";"):
                entry = entry.strip()
                if not entry:
                    continue
                parts = entry.split(",")
                if len(parts) < 6:
                    continue
                cls, x1, y1, x2, y2, conf = parts[:6]
                detections.append(
                    Detection(
                        frame=frame,
                        cls=int(float(cls)),
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                        conf=float(conf),
                    )
                )
    return detections


def load_detections(path: PathLike) -> List[Detection]:
    """Auto-detect format (JSONL vs. legacy text log) and load."""
    path = Path(path)
    with open(path) as f:
        first_line = f.readline().strip()
    if first_line.startswith("{"):
        return read_jsonl(path)
    return read_legacy_text_log(path)
