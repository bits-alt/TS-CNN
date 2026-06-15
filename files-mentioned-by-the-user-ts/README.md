# TS-CNN for Continuous Sign Language Recognition

This is a PyTorch implementation scaffold for the paper **"A dual-stream deep learning framework for continuous sign language recognition to enhance communication accessibility in the Ha'il region"**.

The repository implements the paper's main components:

- Dual spatial streams for manual hand cues and non-manual head-pose heatmaps.
- VGG11-style 2D CNN frame encoders.
- Three temporal modeling entities with separate and joint branches.
- BLSTM sequence learner trained with CTC.
- Feature Enhancement Module (FEM) auxiliary loss with blank-label reweighting.

The paper relies on external hand/head landmark preprocessing. This code expects that preprocessing to produce per-sample arrays, but includes a heatmap utility for converting landmarks to 64x64 maps.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Expected Data Manifest

Create JSONL files where each line is one sample:

```json
{"manual": "sample_001_manual.npy", "head": "sample_001_head.npy", "gloss": [12, 44, 9]}
```

Array shapes:

- `manual`: `[T, C, H, W]`, normally RGB hand/full frames, e.g. `[T, 3, 224, 224]`.
- `head`: `[T, C, H, W]`, normally head-pose heatmaps, e.g. `[T, 1, 112, 112]`.
- `gloss`: sentence-level gloss ids, excluding the CTC blank id.

Paths may be absolute or relative to `--data-root`.

## Train

```bash
python -m tscnn.train \
  --train-manifest path/to/train.jsonl \
  --val-manifest path/to/dev.jsonl \
  --data-root path/to/features \
  --num-classes 1296 \
  --epochs 60 \
  --batch-size 2 \
  --lr 1e-5
```

Class `0` is reserved for the CTC blank label.

## Smoke Test

Once PyTorch is installed:

```bash
python -m tscnn.train --smoke-test --num-classes 32
```

