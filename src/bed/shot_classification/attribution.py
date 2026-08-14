"""Which frames drove the shot/no-shot decision?

The classifier emits one logit per window with no temporal supervision, so it cannot say
*when* the shot was. Attribution recovers that from the model itself: score the window
once, then ask which of its frames the score depended on.

This asks a different question from the sliding-window rising edge, and that difference is
the point. The edge needs an **off-state** -- windows without the shot must score
differently from windows with it -- which fails when a neighbouring shot sits inside every
window in the search range (measured: 3 of 7 shots on finals2025, curves pinned at 0.99).
Attribution instead asks "given this window that scores 0.99, which frames produced it",
so saturation is not fatal.

Two methods, deliberately both:

* `occlusion_attribution` -- neutralise each frame in turn and measure the logit drop.
  Model-agnostic, no gradients, and it means literally what it says. ~T forward passes.
* `gradcam_attribution` -- gradient-weighted activations from SlowFast's **fast** pathway,
  which keeps full temporal resolution through the network. One forward+backward pass.

Occlusion is the reference; Grad-CAM is the cheap approximation. Saliency methods can look
convincing while being nearly independent of the model's weights, so `sanity_check` runs
the standard model-randomisation test -- if attribution barely changes when the weights are
randomised, it is reading the input, not the model, and must not be trusted.

**Expect the peak to mark the rim arrival, not the release.** This model family keys on
what happens after the ball reaches the hoop (that is why the made/missed tail window beat
the arrival-aligned one), so a peak at the arrival is the likely outcome and is still a
useful timing signal -- just not the release.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch


@dataclass
class FrameAttribution:
    """Per-frame importance for one scored window."""

    #: source-frame index of each attribution sample
    frames: List[int]
    #: importance per sampled frame, normalised to peak 1.0
    scores: List[float]
    #: source-frame index of the highest-attribution sample
    peak_frame: int
    peak_time: float
    #: probability of the window as a whole, for context
    window_prob: float
    method: str
    #: attribution mass concentration: 1.0 = one frame carries everything, 0.0 = uniform.
    #: Low values mean the model used the whole window and no timing can be read off it.
    concentration: float

    def to_dict(self) -> dict:
        out = asdict(self)
        out["scores"] = [round(v, 4) for v in self.scores]
        out["peak_time"] = round(self.peak_time, 3)
        out["window_prob"] = round(self.window_prob, 4)
        out["concentration"] = round(self.concentration, 4)
        return out


def _concentration(scores: np.ndarray) -> float:
    """1 - (normalised entropy). 1.0 = all mass on one frame, 0.0 = flat."""
    total = scores.sum()
    if total <= 0 or len(scores) < 2:
        return 0.0
    p = scores / total
    p = p[p > 0]
    entropy = -(p * np.log(p)).sum()
    return float(1.0 - entropy / np.log(len(scores)))


def _summarise(raw: np.ndarray, frame_indices: Sequence[int], fps: float,
               window_prob: float, method: str) -> FrameAttribution:
    scores = np.clip(raw, 0.0, None)
    peak = int(np.argmax(scores))
    normalised = scores / scores.max() if scores.max() > 0 else scores
    return FrameAttribution(
        frames=[int(i) for i in frame_indices],
        scores=[float(v) for v in normalised],
        peak_frame=int(frame_indices[peak]),
        peak_time=float(frame_indices[peak]) / fps,
        window_prob=float(window_prob),
        method=method,
        concentration=_concentration(scores),
    )


@torch.no_grad()
def occlusion_attribution(
    model: torch.nn.Module,
    clip: torch.Tensor,
    frame_indices: Sequence[int],
    fps: float,
    device,
    span: int = 1,
    mode: str = "freeze",
) -> FrameAttribution:
    """Importance = drop in P(shot) when each frame (or `span` frames) is neutralised.

    `mode="freeze"` replaces the frames with a repeat of the preceding frame, which kills
    the *motion* at that instant while leaving appearance intact. `mode="mean"` replaces
    them with the clip mean, which removes appearance too but injects a frame unlike
    anything in training. Freeze is the better probe for a motion-driven model.
    """
    clip = clip.to(device)
    base = float(torch.softmax(model(clip.unsqueeze(0)), dim=1)[0, 1])

    num = clip.shape[0]
    drops = np.zeros(num, dtype=float)
    for start in range(0, num, span):
        stop = min(num, start + span)
        perturbed = clip.clone()
        if mode == "mean":
            perturbed[start:stop] = clip.mean(dim=0, keepdim=True)
        else:
            source = max(0, start - 1)
            perturbed[start:stop] = clip[source:source + 1]
        prob = float(torch.softmax(model(perturbed.unsqueeze(0)), dim=1)[0, 1])
        drops[start:stop] = base - prob

    return _summarise(drops, frame_indices, fps, base, f"occlusion_{mode}")


def gradcam_attribution(
    model: torch.nn.Module,
    clip: torch.Tensor,
    frame_indices: Sequence[int],
    fps: float,
    device,
    layer: Optional[torch.nn.Module] = None,
) -> FrameAttribution:
    """Gradient-weighted activations, collapsed to a per-frame curve.

    Hooks the deepest 3D conv whose activation still has a temporal axis -- on SlowFast
    that is in the fast pathway, which preserves full temporal resolution. The map is
    interpolated back to the input frame count, so the returned curve is per sampled frame.
    """
    clip = clip.to(device)
    target = layer or _last_temporal_conv(model)
    if target is None:
        raise RuntimeError("No 3D conv with a temporal axis found to hook.")

    activations, gradients = {}, {}

    def forward_hook(_module, _inputs, output):
        activations["value"] = output

    def backward_hook(_module, _grad_in, grad_out):
        gradients["value"] = grad_out[0]

    handles = [target.register_forward_hook(forward_hook),
               target.register_full_backward_hook(backward_hook)]
    try:
        model.zero_grad(set_to_none=True)
        logits = model(clip.unsqueeze(0))
        prob = float(torch.softmax(logits, dim=1)[0, 1])
        logits[0, 1].backward()

        act, grad = activations.get("value"), gradients.get("value")
        if act is None or grad is None:
            raise RuntimeError("Grad-CAM hooks did not fire.")
        # weight each channel by its mean gradient, then keep only positive evidence
        weights = grad.mean(dim=(2, 3, 4), keepdim=True) if grad.ndim == 5 else grad.mean()
        cam = torch.relu((weights * act).sum(dim=1))          # (1, T', H', W')
        curve = cam.mean(dim=(2, 3))[0] if cam.ndim == 4 else cam.flatten()
    finally:
        for handle in handles:
            handle.remove()

    raw = curve.detach().cpu().numpy().astype(float)
    if len(raw) != len(frame_indices):  # temporal stride in the network
        raw = np.interp(np.linspace(0, 1, len(frame_indices)),
                        np.linspace(0, 1, len(raw)), raw)
    return _summarise(raw, frame_indices, fps, prob, "gradcam")


MASK_FILLS = ("black", "grey", "freeze")


def masked_span_probs(
    model: torch.nn.Module,
    clip: torch.Tensor,
    device,
    visible_frames: int,
    stride_frames: int = 1,
    fill: str = "black",
    batch_size: int = 8,
) -> List[float]:
    """P(shot) when only a contiguous span of the window is visible.

    The model always receives its trained number of frames -- only their *content*
    changes -- so window length stays in-distribution and the temporal sampling is
    identical across positions. The visible span slides through the window; everything
    outside it is replaced according to `fill`.

    This is a far blunter probe than per-frame occlusion, and deliberately so: freezing
    one frame of 32 barely moves the logit, whereas hiding most of the window forces the
    model to commit to what it actually needs. The position that scores highest is the
    span the decision rests on.

    `fill` choices matter because all of them are off-distribution to some degree:
    ``black`` is what a masking test conventionally uses but the model never saw it;
    ``grey`` fills with the per-clip mean, which is closer to natural statistics;
    ``freeze`` repeats the visible span's edge frame, which removes motion while keeping
    plausible appearance. Every position carries the same amount of fill, so positions
    remain comparable to each other whichever is used.

    Returns one probability per position, in order.
    """
    if fill not in MASK_FILLS:
        raise ValueError(f"fill must be one of {MASK_FILLS}, got {fill!r}")

    total = clip.shape[0]
    visible = max(1, min(visible_frames, total))
    starts = list(range(0, total - visible + 1, max(1, stride_frames)))
    if not starts:
        starts = [0]

    variants = []
    for start in starts:
        masked = clip.clone()
        stop = start + visible
        if fill == "grey":
            masked[:start] = clip.mean(dim=(0, 2, 3), keepdim=True)[0]
            masked[stop:] = clip.mean(dim=(0, 2, 3), keepdim=True)[0]
        elif fill == "freeze":
            if start > 0:
                masked[:start] = clip[start:start + 1]
            if stop < total:
                masked[stop:] = clip[stop - 1:stop]
        else:  # black, in normalised space
            masked[:start] = _black_like(clip)
            masked[stop:] = _black_like(clip)
        variants.append(masked)

    probs: List[float] = []
    with torch.no_grad():
        for i in range(0, len(variants), batch_size):
            batch = torch.stack(variants[i:i + batch_size]).to(device)
            out = torch.softmax(model(batch), dim=1)[:, 1]
            probs.extend(float(v) for v in out.cpu())
    return probs


def _black_like(clip: torch.Tensor) -> torch.Tensor:
    """A black RGB frame expressed in the clip's normalised space."""
    from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD

    return ((torch.zeros(1, *clip.shape[1:]) - IMAGENET_MEAN) / IMAGENET_STD).to(clip.device)


def _last_temporal_conv(model: torch.nn.Module) -> Optional[torch.nn.Module]:
    found = None
    for module in model.modules():
        if isinstance(module, torch.nn.Conv3d) and module.kernel_size[0] > 1:
            found = module
    if found is None:  # fall back to any Conv3d
        for module in model.modules():
            if isinstance(module, torch.nn.Conv3d):
                found = module
    return found


def sanity_check(
    attribution_fn: Callable[[torch.nn.Module], FrameAttribution],
    model: torch.nn.Module,
    build_model_fn: Callable[[], torch.nn.Module],
    device,
) -> float:
    """Model-randomisation test: correlation between real and random-weight attribution.

    Saliency can look plausible while being essentially independent of the learned weights.
    If randomising the model barely changes the attribution, the map reflects the input,
    not the model, and the timing read off it is meaningless. Returns Pearson r -- values
    near 1.0 mean the attribution FAILED the check.
    """
    real = np.array(attribution_fn(model).scores)
    random_model = build_model_fn().to(device).eval()
    random = np.array(attribution_fn(random_model).scores)
    if real.std() == 0 or random.std() == 0:
        return float("nan")
    return float(np.corrcoef(real, random)[0, 1])
