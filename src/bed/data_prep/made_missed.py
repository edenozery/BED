"""Derive made/missed labels for caches that were built for the shot/no-shot task.

`data/processed/{crop_clips,vit_features,embeddings,tracks,detections}/shot/` each hold
exactly the 2002 clips of the made/missed pool -- they were produced for shot-vs-no-shot,
where those clips are simply the positive class, so their `labels.csv` says `shot`/`no_shot`
and carries no outcome. The mapping to made/missed is unambiguous: a stem appears in
either `datasets/shot_vs_noshot_clips/shot_made/` or `.../shot_missed/`, never both
(verified: 736 + 1266 = 2002, zero overlap).

Writing a second label file rather than rewriting `labels.csv` keeps the shot/no-shot
caches usable as they are; loaders take a `labels_file` argument to choose.

**These caches are the ball-centered control arm.** Their crops are 560 px squares centred
on the ball, sized for shot/no-shot to keep the shooter in frame. The rim-centered variants
built by `bed.data_prep.rim_clips` are the treatment.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

DEFAULT_CLIPS_ROOT = Path("datasets/shot_vs_noshot_clips")
#: label 1 = made, 0 = missed -- matching `rim_centric.discover_labeled_clips`
SOURCE_DIRS: Tuple[Tuple[str, int], ...] = (("shot_made", 1), ("shot_missed", 0))
LABELS_FILENAME = "labels_made_missed.csv"


def outcome_by_stem(clips_root: Path = DEFAULT_CLIPS_ROOT) -> Dict[str, int]:
    """stem -> 1 (made) / 0 (missed), raising if the two source pools ever overlap."""
    mapping: Dict[str, int] = {}
    for class_dir, label in SOURCE_DIRS:
        directory = Path(clips_root) / class_dir
        if not directory.exists():
            raise FileNotFoundError(f"Missing source pool {directory}")
        for clip in directory.iterdir():
            if clip.suffix.lower() != ".mp4":
                continue
            if clip.stem in mapping and mapping[clip.stem] != label:
                raise ValueError(
                    f"{clip.stem} appears in both made and missed -- the label mapping "
                    "would be ambiguous, so refusing to guess."
                )
            mapping[clip.stem] = label
    return mapping


def write_made_missed_labels(
    cache_dir: Path,
    clips_root: Path = DEFAULT_CLIPS_ROOT,
    class_dir: str = "shot",
    filename: str = LABELS_FILENAME,
) -> Dict[str, int]:
    """Write `labels_made_missed.csv` beside a cache's `labels.csv`.

    Only clips present in the cache *and* in the made/missed pools are written. Returns
    counts so the caller can assert the expected 736/1266 rather than trust it.
    """
    cache_dir = Path(cache_dir)
    source = cache_dir / class_dir
    if not source.exists():
        raise FileNotFoundError(f"No '{class_dir}' subdirectory in {cache_dir}")

    outcomes = outcome_by_stem(clips_root)
    rows = []
    counts = {"made": 0, "missed": 0, "unmatched": 0}
    for item in sorted(source.iterdir()):
        if item.name.startswith("."):
            continue
        label = outcomes.get(item.stem)
        if label is None:
            counts["unmatched"] += 1
            continue
        rows.append((class_dir, item.stem, label))
        counts["made" if label == 1 else "missed"] += 1

    with (cache_dir / filename).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_dir", "stem", "label"])
        writer.writerows(rows)
    return counts


def annotate_caches(
    caches: Iterable[Path],
    clips_root: Path = DEFAULT_CLIPS_ROOT,
    verbose: bool = True,
) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for cache in caches:
        cache = Path(cache)
        if not cache.exists():
            continue
        counts = write_made_missed_labels(cache, clips_root=clips_root)
        out[str(cache)] = counts
        if verbose:
            print(f"  {cache}: {counts['made']} made / {counts['missed']} missed"
                  + (f"  ({counts['unmatched']} unmatched)" if counts["unmatched"] else ""))
    return out
