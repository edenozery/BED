# SAM / SAMURAI setup for possessor refinement

`bed.possession.sam_refinement` can tighten the possessor's bounding box using
segmentation masks, via two backends. Both were verified working on this machine
(Apple Silicon, MPS, Python 3.9) during the Phase 3 port.

> **This supersedes the prototype's INSTALL_SAMURAI.md**, which assumed SAM2/SAMURAI
> would not run reliably outside CUDA. It does run on MPS — measured below. That
> legacy file is left untouched as part of the original prototype; trust this one.

## Measured on 1280x720 footage (MPS)

| Backend | Checkpoint | Speed | Character |
|---|---|---|---|
| `sam2_samurai` (**recommended**) | `sam2.1_hiera_tiny.pt` | **0.39 s/frame** | seeded once per span, propagates; boxes evolve smoothly |
| `sam1` | `sam_vit_h_4b8939.pth` | 2.86 s/frame | needs a prompt every frame; boxes visibly jitter |

SAM2 is both ~7x faster and temporally coherent, because it tracks an object
through a segment rather than segmenting each frame independently.

## `sam1` backend

Needs only the `segment-anything` package plus a checkpoint:

```bash
pip3 install --user 'bed[sam]'
```

Checkpoints already in the repo: `bed_pipeline/sam_vit_h_4b8939.pth` (2.5 GB, what
the registry points at) and `bed_pipeline/sam_vit_b_01ec64.pth` (375 MB, much
lighter). The architecture is inferred from the filename — passing a `vit_h`
checkpoint while the code assumes `vit_b` produces a wall of shape-mismatch errors
rather than a clean failure, which is why inference is automatic.

## `sam2_samurai` backend

```bash
pip3 install --user 'bed[samurai]'   # hydra-core, iopath, eva-decord
```

It additionally needs the vendored SAMURAI checkout at `SAMURAI/sam2/` (already
present in this repo) and SAM 2.1 checkpoints in `SAMURAI/sam2/checkpoints/`
(already downloaded — all four variants, ~1.5 GB total; otherwise run
`SAMURAI/sam2/checkpoints/download_ckpts.sh`).

Two deliberate quirks, both handled in `bed.possession.samurai_backend`:

- **It is imported via `sys.path`, not `pip install -e`.** SAM2's `setup.py`
  declares `python_requires>=3.10` while this machine runs Python 3.9. The package
  imports and runs correctly regardless, so the version gate is bypassed rather
  than forcing a Python upgrade across the whole project.
- **The optional C++ post-processing extension is not built**, so SAM2 logs a
  warning and skips mask hole-filling on startup. SAM2's own `INSTALL.md` states
  this is safe to ignore and does not affect results in most cases.

### Known cosmetic warning

`decord` and `av` each bundle their own `libavdevice`, so macOS prints an
`objc[...] Class AVFFrameReceiver is implemented in both ...` warning on first use.
It is noisy but harmless in practice — refinement runs to completion. If it ever
does turn into a real crash, uninstalling whichever of the two isn't needed for the
current task resolves it.

## Usage

```bash
bed track-possession --video game.mp4 --output spans.json --refine sam2_samurai
```

Refinement is best-effort: if a backend fails to load or a span fails to track, the
span keeps its original state-machine box and processing continues, rather than
failing the whole run.
