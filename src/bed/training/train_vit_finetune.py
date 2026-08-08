"""Fine-tune the ViT backbone end-to-end, rather than training a head over cached features.

The frozen-backbone ViT reached 0.9066 while SlowFast, trained end-to-end, reached
0.9265. That comparison conflates two things -- reading motion versus simply having
more trainable parameters -- so this exists to separate them: same architecture as
the frozen run, same data, same seeds, only the backbone unfrozen.

**Partial unfreezing by default, and deliberately so.** Every model tried on this
dataset drives training accuracy to ~1.000 while validation plateaus near 0.92, i.e.
the ceiling is data volume, not capacity. Unfreezing all ~5.7M ViT parameters
against 2766 clips adds capacity to a model that is already memorising, and can
easily score worse than the frozen version. The defaults therefore:

  epochs 1-2   backbone frozen, head warms up. A randomly-initialised head sends
               large gradients backwards; letting those hit pretrained features
               immediately is the classic way to destroy them.
  epoch 3+     unfreeze the last `unfreeze_blocks` transformer blocks only, with
               the backbone on `backbone_lr_scale` x the head learning rate.

Because caching is impossible here (the backbone changes every step), a run costs
minutes per epoch rather than seconds. 32 frames per clip rather than the 150 used
for the cached features keeps that affordable and matches SlowFast's input length --
see `train_vit_temporal` for the frozen-at-32-frames control that makes the
frozen-vs-finetuned comparison clean.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from bed.data_prep.rim_centric import RimClipDataset, discover_labeled_clips
from bed.shot_classification.vit_temporal import TemporalAttnPool
from bed.training.common import TrainingConfig, fit, group_by_id_proximity, group_shuffle_split

logger = logging.getLogger(__name__)

SHOT_CLASS_DIRS = (("no_shot", 0), ("shot", 1))


class ViTTemporalEndToEnd(nn.Module):
    """ViT backbone + temporal transformer + attention pooling, trainable end to end.

    Mirrors `bed.training.train_vit_temporal.TemporalTransformerHead` above the
    backbone so the two are comparable, and returns 2-class logits as a plain tensor
    so the shared training loop's cross-entropy path applies unchanged.
    """

    def __init__(
        self,
        vit_name: str = "vit_tiny_patch16_224",
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        max_T: int = 64,
        num_classes: int = 2,
        backbone_lr_scale: float = 0.1,
    ):
        super().__init__()
        self.backbone_lr_scale = backbone_lr_scale
        import timm

        self.vit = timm.create_model(vit_name, pretrained=True, num_classes=0)
        d_model = int(getattr(self.vit, "num_features", None) or getattr(self.vit, "embed_dim", 192))
        self.d_model = d_model

        self.temporal_pos = nn.Parameter(torch.zeros(1, max_T, d_model))
        self.clip_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        nn.init.trunc_normal_(self.clip_cls, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model, dropout=dropout,
            batch_first=True, activation="gelu", norm_first=True,
        )
        # enable_nested_tensor=False: norm_first disables the fast path anyway, and
        # leaving it on has crashed MPS elsewhere in this codebase
        self.temporal_encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                                      enable_nested_tensor=False)
        self.pool = TemporalAttnPool(d_model, n_heads=nhead, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

    # ---- freezing control -------------------------------------------------

    def set_backbone_trainable(self, unfreeze_blocks: int) -> int:
        """Unfreeze the final `unfreeze_blocks` transformer blocks (0 = all frozen).

        Also unfreezes the final norm when anything is trainable -- leaving it frozen
        while the blocks beneath it move puts the head behind stale normalisation
        statistics. Returns the number of trainable backbone parameters.
        """
        for p in self.vit.parameters():
            p.requires_grad = False

        if unfreeze_blocks > 0:
            blocks = getattr(self.vit, "blocks", [])
            for block in list(blocks)[-unfreeze_blocks:]:
                for p in block.parameters():
                    p.requires_grad = True
            for name in ("norm", "fc_norm"):
                module = getattr(self.vit, name, None)
                if isinstance(module, nn.Module):
                    for p in module.parameters():
                        p.requires_grad = True

        return sum(p.numel() for p in self.vit.parameters() if p.requires_grad)

    def param_groups(self, lr: float, weight_decay: float):
        """Pretrained backbone on a lower LR than the freshly-initialised head.

        The head starts from noise and needs to move fast; the backbone carries
        pretrained features that a full-speed update would wash out, which is the
        usual way fine-tuning ends up worse than freezing.
        """
        backbone = [p for p in self.vit.parameters() if p.requires_grad]
        rest = [p for n, p in self.named_parameters()
                if p.requires_grad and not n.startswith("vit.")]
        groups = [{"params": rest, "lr": lr, "weight_decay": weight_decay}]
        if backbone:
            groups.append({"params": backbone, "lr": lr * self.backbone_lr_scale,
                           "weight_decay": weight_decay})
        return groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 3, H, W) -> logits (B, num_classes)."""
        if x.ndim != 5:
            raise ValueError(f"Expected (B, T, 3, H, W); got {tuple(x.shape)}")
        b, t, c, h, w = x.shape
        if t > self.temporal_pos.shape[1]:
            raise ValueError(f"T={t} exceeds max_T={self.temporal_pos.shape[1]}")

        feats = self.vit(x.view(b * t, c, h, w))
        if feats.ndim == 3:
            feats = feats[:, 0]
        e = feats.view(b, t, -1) + self.temporal_pos[:, :t, :]

        tokens = torch.cat([self.clip_cls.expand(b, -1, -1), e], dim=1)
        z = self.temporal_encoder(tokens)
        clip_vec, _ = self.pool(z[:, 1:, :], need_weights=False)
        return self.head(clip_vec)


def train_vit_finetune(
    clips_root: Path,
    output_dir: Path,
    config: Optional[TrainingConfig] = None,
    num_frames: int = 32,
    resize: int = 224,
    vit_name: str = "vit_tiny_patch16_224",
    unfreeze_blocks: int = 4,
    freeze_epochs: int = 2,
    backbone_lr_scale: float = 0.1,
    num_layers: int = 4,
    dropout: float = 0.1,
    group_max_gap: int = 5,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    config = config or TrainingConfig(epochs=15, batch_size=8, lr=1e-4)

    items = discover_labeled_clips(Path(clips_root), class_dirs=SHOT_CLASS_DIRS)
    if not items:
        raise FileNotFoundError(f"no shot/no_shot clips under {clips_root}")

    groups = group_by_id_proximity([p for p, _ in items], max_gap=group_max_gap)
    train_items, val_items = group_shuffle_split(items, groups, config.val_split, seed=config.seed)

    if verbose:
        positives = sum(1 for _, label in items if label == 1)
        logger.info("%d clips (%d shot / %d no_shot) in %d groups -> %d train / %d val",
                    len(items), positives, len(items) - positives, len(set(groups)),
                    len(train_items), len(val_items))

    model = ViTTemporalEndToEnd(vit_name=vit_name, num_layers=num_layers, dropout=dropout,
                                max_T=max(64, num_frames), backbone_lr_scale=backbone_lr_scale)
    model.set_backbone_trainable(0)

    state = {"unfrozen": False}

    def schedule(epoch: int, m: nn.Module) -> None:
        """Warm the head up first, then unfreeze the top of the backbone."""
        if epoch > freeze_epochs and not state["unfrozen"]:
            trainable = m.set_backbone_trainable(unfreeze_blocks)
            state["unfrozen"] = True
            logger.info("epoch %d: unfroze last %d ViT blocks (%s trainable backbone params)",
                        epoch, unfreeze_blocks, f"{trainable:,}")

    config.model_config = {
        "arch": "vit_temporal_finetuned",
        "vit_name": vit_name,
        "num_frames": num_frames,
        "resize": resize,
        "unfreeze_blocks": unfreeze_blocks,
        "freeze_epochs": freeze_epochs,
        "backbone_lr_scale": backbone_lr_scale,
        "num_temporal_layers": num_layers,
        "dropout": dropout,
        "num_classes": 2,
        "group_max_gap": group_max_gap,
    }

    result = fit(
        model,
        RimClipDataset(train_items, num_frames=num_frames, resize=resize),
        RimClipDataset(val_items, num_frames=num_frames, resize=resize),
        config, Path(output_dir), device=device, on_epoch_end=schedule,
    )
    result.update(num_train=len(train_items), num_val=len(val_items), num_groups=len(set(groups)))
    return result
