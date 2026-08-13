"""Shared training loop and dataset-splitting utilities.

Every trainer in the original prototype (`training_scripts/train_*.py`) carried its
own copy of the same epoch loop, checkpoint format, and split logic, drifting in
small ways -- some had label smoothing, some had freeze/unfreeze phases, only the
newest had a group-aware split. This module holds one implementation; per-backend
trainers supply a model, a dataset, and a config.

Plain PyTorch by design -- no Lightning. The loops here are short enough to read in
full, which matters more than framework features for a project whose main problem
was too many divergent copies of the same code.

**Checkpoint format** is deliberately the same dict the inference backends already
load (`model_state_dict` / `config` / `best_val_acc`), so a model trained here drops
straight into `bed.shot_classification` without a conversion step.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Grouped splitting
# ---------------------------------------------------------------------------


def infer_group_id(path: Path, mode: str = "auto", regex: Optional[str] = None) -> str:
    """Derive a grouping key so near-duplicate clips can't straddle the train/val split.

    Clips cut from the same source play (``play12_clip001``, ``play12_clip002``, ...)
    are highly correlated; splitting them randomly leaks the validation set and
    inflates accuracy. Ported from `train_lstm_shot_made_missed_v2.py`.

    modes: ``auto`` (strip trailing clip/window indices from the stem),
    ``parent`` (use the containing directory), ``regex`` (first capture group,
    falling back to ``auto`` when it doesn't match).
    """
    if mode == "parent":
        return path.parent.name

    stem = path.stem
    if mode == "regex" and regex:
        match = re.search(regex, stem)
        if match and match.groups():
            return match.group(1)

    s = stem
    for _ in range(3):
        stripped = re.sub(r"([_-](?:clip|window|win|seg|part)?[_-]?\d{1,6})$", "", s, flags=re.IGNORECASE)
        stripped = re.sub(r"([_-]\d{1,6})$", "", stripped)
        if stripped == s:
            break
        s = stripped
    return s or stem


def group_by_id_proximity(
    paths: Sequence[Path], max_gap: int = 5, namespace_by_dir: bool = True
) -> List[str]:
    """Group clips by numeric-ID proximity, namespaced by their parent directory.

    The shot/no-shot clip set is full of near-duplicates: 82% of adjacent clip IDs
    are within 5 of each other (1, 5, 7, 14, 15, 18, 20, 21, 22, ...), i.e.
    overlapping windows cut from the same play. `infer_group_id` cannot see this --
    filenames like `10034_cropped` carry no play identifier, so every clip becomes
    its own group and a "grouped" split silently degenerates to a random one. That
    is how the prototype's val accuracies got inflated.

    This does single-linkage clustering along the ID axis: sort the IDs within a
    directory and start a new group wherever the gap exceeds `max_gap`.

    Namespacing by parent directory matters -- 72 IDs appear in *both* the shot and
    no_shot directories, so the ID spaces are per-class and a bare ID is ambiguous.
    That also means this cannot catch a shot clip and a no_shot clip that happen to
    be temporally adjacent in the source footage; it catches same-play duplicates,
    which share a label and therefore a directory.

    Set `namespace_by_dir=False` for the **made/missed** pool, where the opposite is
    true: made and missed share one global ID space (zero stem overlap) and 88% of made
    clips have a missed clip within 5 IDs -- typically a miss and the putback seconds
    later. Grouping on the union axis keeps that possession on one side of the split.

    Returns a group id per input path, in the input order.
    """
    leading_digits = re.compile(r"^(\d+)")

    by_directory: Dict[str, List[Tuple[int, int]]] = {}
    ungrouped: Dict[int, str] = {}
    for position, path in enumerate(paths):
        namespace = Path(path).parent.name if namespace_by_dir else ""
        match = leading_digits.match(Path(path).stem)
        if match is None:
            # no numeric id to cluster on -- fall back to a unique group so the clip
            # is never silently merged with an unrelated one
            ungrouped[position] = f"{namespace}:{Path(path).stem}"
            continue
        by_directory.setdefault(namespace, []).append((int(match.group(1)), position))

    groups: List[Optional[str]] = [None] * len(paths)
    for directory, entries in by_directory.items():
        entries.sort()
        group_index = 0
        previous_id = None
        for clip_id, position in entries:
            if previous_id is not None and clip_id - previous_id > max_gap:
                group_index += 1
            groups[position] = f"{directory}:{group_index}"
            previous_id = clip_id

    for position, name in ungrouped.items():
        groups[position] = name
    return [g for g in groups if g is not None]


def group_shuffle_split(
    items: Sequence[Any],
    groups: Sequence[str],
    val_fraction: float,
    seed: int = 42,
) -> Tuple[List[Any], List[Any]]:
    """Split so that all items sharing a group land on the same side.

    Uses sklearn's ``GroupShuffleSplit`` when available and an equivalent
    group-holdout otherwise (sklearn is not installed in this project's
    environment, so the fallback is the path normally taken).

    Unlike the prototype's version -- which passed ``random_state=None`` to sklearn
    and used an unseeded ``random.shuffle`` in its fallback, making every run's split
    different and its reported accuracies incomparable -- this is seeded and
    therefore reproducible.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if len(items) != len(groups):
        raise ValueError("items and groups must be the same length")

    try:
        from sklearn.model_selection import GroupShuffleSplit

        splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        train_idx, val_idx = next(splitter.split(np.arange(len(items)), groups=groups))
        return [items[i] for i in train_idx], [items[i] for i in val_idx]
    except ImportError:
        unique_groups = sorted(set(groups))
        rng = random.Random(seed)
        rng.shuffle(unique_groups)
        n_val = max(1, round(len(unique_groups) * val_fraction))
        val_groups = set(unique_groups[:n_val])
        train = [it for it, g in zip(items, groups) if g not in val_groups]
        val = [it for it, g in zip(items, groups) if g in val_groups]
        return train, val


def stratified_group_split(
    items: Sequence[Any],
    groups: Sequence[str],
    strata: Sequence[Any],
    val_fraction: float,
    seed: int = 42,
) -> Tuple[List[Any], List[Any]]:
    """Group-respecting split that also matches the composition of `strata`.

    `group_shuffle_split` keeps groups whole but lets composition drift, which matters
    on the made/missed pool for two reasons: it is 63/37 imbalanced, so an unlucky split
    shifts prevalence and moves accuracy without any model change; and it carries a
    clip-ID-region confound, so the held-out set must span both regions or the confound
    detector is blind.

    Pass `strata=list(zip(labels, regions))` to balance both at once. Each group is
    assigned the stratum of its majority item, then groups are held out per stratum, so
    every stratum contributes about `val_fraction` of its items.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if not (len(items) == len(groups) == len(strata)):
        raise ValueError("items, groups and strata must be the same length")

    members: Dict[str, List[int]] = {}
    for index, group in enumerate(groups):
        members.setdefault(group, []).append(index)

    # one stratum per group: the most common stratum among its members
    by_stratum: Dict[Any, List[str]] = {}
    for group, indices in members.items():
        counts: Dict[Any, int] = {}
        for i in indices:
            counts[strata[i]] = counts.get(strata[i], 0) + 1
        majority = max(sorted(counts, key=repr), key=lambda s: counts[s])
        by_stratum.setdefault(majority, []).append(group)

    rng = random.Random(seed)
    val_groups: set = set()
    for stratum in sorted(by_stratum, key=repr):
        stratum_groups = sorted(by_stratum[stratum])
        rng.shuffle(stratum_groups)
        target = val_fraction * sum(len(members[g]) for g in stratum_groups)
        taken = 0
        for group in stratum_groups:
            if taken >= target:
                break
            val_groups.add(group)
            taken += len(members[group])

    train = [it for it, g in zip(items, groups) if g not in val_groups]
    val = [it for it, g in zip(items, groups) if g in val_groups]
    return train, val


# ---------------------------------------------------------------------------
# Config / metrics
# ---------------------------------------------------------------------------


@dataclass
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-3
    label_smoothing: float = 0.0
    val_split: float = 0.2
    seed: int = 42
    num_workers: int = 0
    early_stopping_patience: Optional[int] = None
    scheduler_patience: int = 3
    #: which validation metric selects the checkpoint: "val_acc" (default, unchanged
    #: for every existing caller) or "val_auc" for imbalanced tasks
    monitor: str = "val_acc"
    #: extra fields recorded verbatim into the checkpoint's `config` (architecture
    #: hyperparameters the inference backend needs to rebuild the model)
    model_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    lr: float
    seconds: float
    #: threshold-free and prevalence-independent; the selection metric for imbalanced
    #: tasks (the made/missed pool is 63/37, where val_acc is a poor criterion)
    val_auc: float = float("nan")
    val_balanced_acc: float = float("nan")

    def format(self) -> str:
        auc = "" if np.isnan(self.val_auc) else f" auc {self.val_auc:.3f}"
        return (
            f"epoch {self.epoch:>3} | "
            f"train {self.train_loss:.4f}/{self.train_acc:.3f} | "
            f"val {self.val_loss:.4f}/{self.val_acc:.3f}{auc} | "
            f"lr {self.lr:.2e} | {self.seconds:.0f}s"
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Loops
# ---------------------------------------------------------------------------


def _step(model, batch, device, label_smoothing: float, train: bool, optimizer=None):
    from bed.training.augment import soft_target_cross_entropy

    x, y = batch
    x, y = x.to(device), y.to(device)
    logits = model(x)
    # y may be class indices or mixup's soft targets; the loss handles both
    loss = soft_target_cross_entropy(logits, y, label_smoothing=label_smoothing)
    if train:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    hard = y.argmax(dim=1) if y.ndim > 1 else y
    correct = (logits.argmax(dim=1) == hard).sum().item()
    probs = torch.softmax(logits.detach(), dim=1)[:, 1].cpu().numpy()
    return loss.item() * hard.size(0), correct, hard.size(0), probs, hard.detach().cpu().numpy()


def run_epoch(model, loader, device, label_smoothing: float, optimizer=None,
              return_probs: bool = False):
    """One pass over `loader`. Training when `optimizer` is given, else evaluation.

    With `return_probs`, also returns the per-sample P(class 1) and the true labels, so
    the caller can compute threshold-free metrics (AUC) without a second forward pass.
    """
    train = optimizer is not None
    model.train() if train else model.eval()

    total_loss, total_correct, total_n = 0.0, 0, 0
    all_probs, all_labels = [], []
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            loss_sum, correct, n, probs, labels = _step(
                model, batch, device, label_smoothing, train, optimizer)
            total_loss += loss_sum
            total_correct += correct
            total_n += n
            if return_probs:
                all_probs.append(probs)
                all_labels.append(labels)

    loss = total_loss / total_n if total_n else 0.0
    acc = total_correct / total_n if total_n else 0.0
    if not return_probs:
        return loss, acc
    probs = np.concatenate(all_probs) if all_probs else np.zeros(0)
    labels = np.concatenate(all_labels) if all_labels else np.zeros(0)
    return loss, acc, probs, labels


def fit(
    model: torch.nn.Module,
    train_dataset: Dataset,
    val_dataset: Dataset,
    config: TrainingConfig,
    output_dir: Path,
    device: Optional[str] = None,
    on_epoch_end: Optional[Callable[[int, torch.nn.Module], None]] = None,
    collate_fn=None,
) -> Dict[str, Any]:
    """Train `model`, checkpointing the best-validation-accuracy weights.

    `on_epoch_end(epoch, model)` runs before each epoch's training pass, which is how
    backends implement freeze-then-unfreeze schedules (the ResNet+LSTM and ViT
    trainers both do) without needing their own copy of this loop.

    Returns the run's history; writes `best_model.pt` and `history.json` into
    `output_dir`. The prototype's runs frequently left no metrics file at all, which
    is why several of its architectures have no recoverable accuracy -- history is
    always written here, after every epoch, so an interrupted run still reports.
    """
    from bed.common.config import resolve_device

    device = torch.device(resolve_device(device))
    set_seed(config.seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.to(device)
    # collate_fn applies to training only: mixup creates blended targets, which is a
    # regulariser, not something validation should ever see
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers
    )

    def build_optimizer(lr: float) -> torch.optim.Optimizer:
        """Honour a model's own parameter grouping when it defines one.

        Fine-tuning wants a lower learning rate on a pretrained backbone than on a
        freshly-initialised head; a model exposes that by implementing
        `param_groups(lr, weight_decay)`. Everything else gets one flat group.
        """
        grouper = getattr(model, "param_groups", None)
        if callable(grouper):
            groups = grouper(lr, config.weight_decay)
        else:
            groups = [{"params": [p for p in model.parameters() if p.requires_grad],
                       "lr": lr, "weight_decay": config.weight_decay}]
        return torch.optim.AdamW(groups, lr=lr, weight_decay=config.weight_decay)

    optimizer = build_optimizer(config.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=config.scheduler_patience)

    history: List[Dict[str, Any]] = []
    # starts below zero so the first epoch always checkpoints: initializing to 0.0
    # means a run that never exceeds 0% val accuracy (a degenerate split, a broken
    # label mapping) finishes having written no weights at all, leaving nothing to
    # inspect afterwards.
    best_val_acc = -1.0
    epochs_without_improvement = 0

    logger.info(
        "training on %s | %d train / %d val samples", device, len(train_dataset), len(val_dataset)
    )

    for epoch in range(1, config.epochs + 1):
        if on_epoch_end is not None:
            on_epoch_end(epoch, model)
            # a freeze/unfreeze hook can change which params require grad, so the
            # optimizer must be rebuilt to pick up newly-trainable tensors
            optimizer = build_optimizer(optimizer.param_groups[0]["lr"])

        started = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, device, config.label_smoothing, optimizer)
        val_loss, val_acc, val_probs, val_labels = run_epoch(
            model, val_loader, device, config.label_smoothing, return_probs=True)
        scheduler.step(val_loss)

        from bed.evaluation.classification import balanced_accuracy, roc_auc

        val_auc = roc_auc(val_labels, val_probs)
        val_balanced = balanced_accuracy(val_labels, (val_probs >= 0.5).astype(int))

        metrics = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
            lr=optimizer.param_groups[0]["lr"],
            seconds=time.time() - started,
            val_auc=val_auc,
            val_balanced_acc=val_balanced,
        )
        logger.info(metrics.format())
        history.append(asdict(metrics))

        # `monitor` selects the checkpoint. Accuracy is a poor criterion on an
        # imbalanced task -- on the 63/37 made/missed pool a majority-class epoch
        # scores 0.632 -- so that campaign monitors val_auc instead. NaN (a
        # single-class val batch) never beats the incumbent.
        selected = val_auc if config.monitor == "val_auc" else val_acc
        if not np.isnan(selected) and selected > best_val_acc:
            best_val_acc = selected
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config.model_config,
                    "best_val_acc": best_val_acc,
                    "epoch": epoch,
                },
                output_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1

        # written every epoch so an interrupted run still leaves usable metrics
        with open(output_dir / "history.json", "w") as f:
            json.dump({"history": history, "best_val_acc": best_val_acc}, f, indent=2)

        if (
            config.early_stopping_patience is not None
            and epochs_without_improvement >= config.early_stopping_patience
        ):
            logger.info("early stopping after %d epochs without improvement", epochs_without_improvement)
            break

    logger.info("done. best val_acc=%.4f -> %s", best_val_acc, output_dir / "best_model.pt")
    return {"history": history, "best_val_acc": best_val_acc, "output_dir": str(output_dir)}
