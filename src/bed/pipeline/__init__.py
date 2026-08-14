"""End-to-end analysis of a basketball video: ball -> rim -> shots -> outcomes.

`stages` holds the cached per-video artefacts (frames, ball detections, ball track, rim
track, scene cuts); `events` turns those into shot releases and made/missed calls. The
`bed analyze` CLI command is a thin wrapper over both.

This package existed as an empty `__init__.py` from Phase 1 until the event work was
ported into it -- before that, every orchestration path lived in `scripts/`, and two of
them hardcoded a single video's cache directory.
"""
from bed.pipeline.stages import VideoContext, cache_key, load_frames

__all__ = ["VideoContext", "cache_key", "load_frames"]
