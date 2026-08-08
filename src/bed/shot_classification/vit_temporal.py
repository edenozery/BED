"""ViT backbone + temporal Transformer shot classifier.

Ported from `bed_pipeline/pipeline.py` (architecture) and
`training_scripts/train_vit.py` (its final, attention-pooling form). Documented
val_acc ~0.84 / F1 ~0.87 on shot-vs-no-shot.

Per frame a ViT produces one embedding; a Transformer encoder mixes them across
time; a learned-query attention pool collapses the sequence to one clip vector,
and also yields per-frame attention weights, which say *which frames* the model
thought mattered -- useful for locating the shot within a window, not just scoring it.

The prototype went through three pooling designs (CLS-token -> MIL -> attention),
keeping each as a `train_vit copy N.py` file. Only the final attention-pool version
is ported; `ViTTemporalLegacy` reproduces the MIL variant purely so older
checkpoints still load, and `from_checkpoint` picks between them by inspecting the
state dict, the same way `pipeline.py` did.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from bed.common.config import resolve_device
from bed.common.registry import ModelRegistry
from bed.shot_classification.base import ShotResult


class TemporalAttnPool(nn.Module):
    """Learned-query multi-head attention pooling over time.

    Collapses a (B, T, D) sequence to one clip vector, and reports how much weight
    each frame received -- which says *when* in the clip the model thinks the shot
    happens, not just whether one occurred.

    The attention is written out by hand rather than using `nn.MultiheadAttention`.
    That module's **backward** pass crashes on MPS whenever the query has length 1
    (`MPSNDArray ... buffer is not large enough. Must be 1536 bytes`, which is
    exactly B x 1 x D x 4 -- the query gradient). Forward is fine, so it only
    surfaces once training starts, and it happens however the query is built:
    `expand`, `repeat` and a plain parameter all fail. The maths here is the
    standard scaled dot-product attention the module would run anyway.
    """

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} must be divisible by n_heads {n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.query = nn.Parameter(torch.zeros(1, n_heads, 1, self.head_dim))
        nn.init.trunc_normal_(self.query, std=0.02)

        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, key_padding_mask=None, need_weights: bool = True):
        """(B, T, D) -> (clip_vector (B, D), frame_weights (B, T) or None)."""
        b, t, _ = h.shape

        k = self.key_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.value_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (self.query * k).sum(dim=-1) / (self.head_dim ** 0.5)   # (B, heads, T)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)

        pooled = (self.dropout(weights).unsqueeze(-1) * v).sum(dim=2)     # (B, heads, head_dim)
        clip_vec = self.out_proj(pooled.reshape(b, self.d_model))

        frame_weights = weights.mean(dim=1) if need_weights else None
        return self.norm(clip_vec), frame_weights


class _ViTTemporalBase(nn.Module):
    def __init__(
        self,
        vit_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        d_model: Optional[int] = None,
        nhead: int = 8,
        num_temporal_layers: int = 4,
        max_T: int = 360,
        dropout: float = 0.1,
        add_clip_cls: bool = True,
        img_size: int = 224,
    ):
        super().__init__()
        try:
            import timm
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError("timm is required for the ViT backend (`pip install timm`).") from exc

        self.vit = timm.create_model(vit_name, pretrained=pretrained, num_classes=0, img_size=img_size)
        self.use_forward_features = hasattr(self.vit, "forward_features")

        if d_model is None:
            d_model = getattr(self.vit, "num_features", None) or getattr(self.vit, "embed_dim", None)
        if d_model is None:
            raise ValueError("Could not infer d_model from the ViT; pass d_model explicitly.")
        self.d_model = d_model

        self.temporal_pos = nn.Parameter(torch.zeros(1, max_T, d_model))
        self.clip_cls = nn.Parameter(torch.zeros(1, 1, d_model)) if add_clip_cls else None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_temporal_layers)

        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        if self.clip_cls is not None:
            nn.init.trunc_normal_(self.clip_cls, std=0.02)

    def _frame_embeddings(self, frames: torch.Tensor) -> torch.Tensor:
        if self.use_forward_features:
            feats = self.vit.forward_features(frames)
            if isinstance(feats, dict) and "x" in feats:
                feats = feats["x"]
            return feats[:, 0] if feats.dim() == 3 else feats
        out = self.vit(frames)
        return out[:, 0] if out.dim() == 3 else out

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, H, W) -> per-frame temporal tokens (B, T, D)."""
        if x.ndim != 5:
            raise ValueError(f"Expected (B, T, 3, H, W); got {tuple(x.shape)}")
        b, t, c, h, w = x.shape
        if t > self.temporal_pos.shape[1]:
            raise ValueError(f"T={t} exceeds max_T={self.temporal_pos.shape[1]}")

        e = self._frame_embeddings(x.view(b * t, c, h, w)).view(b, t, -1)
        e = e + self.temporal_pos[:, :t, :]

        tokens = e if self.clip_cls is None else torch.cat([self.clip_cls.expand(b, -1, -1), e], dim=1)
        z = self.temporal_encoder(tokens)
        return z[:, 1:, :] if self.clip_cls is not None else z


class ViTTemporal(_ViTTemporalBase):
    """Attention-pooled variant -- the prototype's final design."""

    def __init__(self, *args, nhead: int = 8, dropout: float = 0.1, **kwargs):
        super().__init__(*args, nhead=nhead, dropout=dropout, **kwargs)
        self.pool = TemporalAttnPool(self.d_model, n_heads=nhead, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, 1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (clip_logit (B,1), frame_weights (B,T))."""
        frame_tokens = self._encode(x)
        clip_vec, frame_weights = self.pool(frame_tokens)
        return self.head(clip_vec), frame_weights


class ViTTemporalLegacy(_ViTTemporalBase):
    """MIL-pooled variant, kept only so pre-attention-pool checkpoints still load."""

    def __init__(self, *args, mil_pooling: str = "logsumexp", mil_alpha: float = 10.0, mil_topk: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.mil_pooling = mil_pooling
        self.mil_alpha = mil_alpha
        self.mil_topk = mil_topk
        self.head = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, 1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        frame_tokens = self._encode(x)
        frame_logits = self.head(frame_tokens).squeeze(-1)  # (B, T)

        if self.mil_pooling == "max":
            clip_logit = frame_logits.max(dim=1).values
        elif self.mil_pooling == "topk":
            k = min(self.mil_topk, frame_logits.shape[1])
            clip_logit = frame_logits.topk(k, dim=1).values.mean(dim=1)
        elif self.mil_pooling == "logsumexp":
            clip_logit = torch.logsumexp(frame_logits * self.mil_alpha, dim=1) / self.mil_alpha
        else:
            raise ValueError(f"Unknown mil_pooling '{self.mil_pooling}'")

        return clip_logit.unsqueeze(-1), torch.softmax(frame_logits, dim=1)


def build_from_checkpoint(checkpoint: dict, pretrained: bool = False) -> nn.Module:
    """Rebuild whichever ViT variant a checkpoint came from.

    Attention-pool checkpoints carry `pool.*` keys; legacy MIL ones don't. Same
    discrimination `bed_pipeline/pipeline.py` used.
    """
    config = checkpoint.get("config", {}) or {}
    state_keys = set(checkpoint.get("model_state_dict", {}).keys())
    common = dict(
        vit_name=config.get("vit_name", "vit_base_patch16_224"),
        pretrained=pretrained,
        d_model=config.get("d_model"),
        nhead=config.get("nhead", 8),
        num_temporal_layers=config.get("num_temporal_layers", 4),
        max_T=config.get("max_T", 360),
        dropout=config.get("dropout", 0.1),
        add_clip_cls=config.get("add_clip_cls", True),
        img_size=config.get("crop_size", 224),
    )
    if any(k.startswith("pool.") for k in state_keys):
        return ViTTemporal(**common)
    return ViTTemporalLegacy(
        mil_pooling=config.get("mil_pooling", "logsumexp"),
        mil_alpha=config.get("mil_alpha", 10.0),
        mil_topk=config.get("mil_topk", 8),
        **common,
    )


class ViTTemporalShotClassifier:
    """Inference wrapper. Consumes image crops, not precomputed embeddings."""

    def __init__(self, version: str = "latest", device: Optional[str] = None):
        entry = ModelRegistry().get("shot_classification", "vit_temporal", version)
        if entry.path is None or not entry.path.exists():
            raise FileNotFoundError(
                f"ViT-temporal weights not available ({entry.path}). Train one with "
                "`bed train vit-temporal`, then point the registry entry at it."
            )
        self.device = torch.device(resolve_device(device))
        checkpoint = torch.load(entry.path, map_location=self.device, weights_only=False)
        self.model = build_from_checkpoint(checkpoint)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        self.model.to(self.device)
        self.model.eval()
        self.target_frames = (checkpoint.get("config", {}) or {}).get("target_frames", 150)

    @torch.no_grad()
    def classify_clip(self, crops: torch.Tensor, threshold: float = 0.5) -> Tuple[float, np.ndarray]:
        """crops: (T, 3, H, W) -> (shot probability, per-frame attention weights)."""
        logit, frame_weights = self.model(crops.unsqueeze(0).to(self.device))
        prob = torch.sigmoid(logit).item()
        return prob, frame_weights.squeeze(0).cpu().numpy()

    def classify_from_embeddings(
        self,
        embeddings: Sequence[np.ndarray],
        fps: float,
        window_sec: float = 6.0,
        stride_sec: float = 2.0,
        threshold: float = 0.5,
    ) -> List[ShotResult]:
        raise NotImplementedError(
            "vit_temporal classifies image crops, not precomputed embeddings -- "
            "its ViT backbone must see pixels. Use classify_clip() with a (T, 3, H, W) "
            "crop tensor from bed.data_prep.embeddings.crop_ball_context."
        )
