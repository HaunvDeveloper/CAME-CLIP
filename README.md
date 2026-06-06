# Tri-Stream Engagement Recognition

Engagement recognition from video sequences using a three-stream architecture built on a frozen CLIP visual backbone and learnable soft-text prompts.

## Architecture overview

```
Input: (Face frames, Full frames)  — T segments per video
         │                │
  CLIP ViT-B/32 (frozen)  CLIP ViT-B/32 (frozen)
         │                │
         └──── CrossTemporalTransformerMean ────┘
                          │
                     f_context (B, 512)
                          │
   face_feat[:, 1:] – face_feat[:, :-1]   ← motion diff
                     ↓ L2 norm
               motion_proj (MLP)
                     ↓
            TemporalTransformerMean
                     │
                f_motion (B, 512)
                     │
              GatedFusion (gate × f_context + (1-gate) × f_motion)
                     │
            visual_features  (L2 normalised)
                     │
              @ text_features  ← PromptLearner + TextEncoder
                     │
             logit_scale × cosine sim
                     │
               class logits (B, 5)
```

### Three streams

| Stream | Module | Role |
|--------|--------|------|
| **Context** | `CrossTemporalTransformerMean` | Cross-attention between face and full-frame temporal sequences |
| **Motion** | `TemporalTransformerMean` on frame-diff magnitudes | Captures body movement dynamics |
| **Text** | `PromptLearner` + `TextEncoder` | Learnable soft prompts matched via CLIP contrastive loss |

## Dataset — RAER

| Class | Label | Count |
|-------|-------|-------|
| Neutrality | 0 | 1 383 |
| Enjoyment | 1 | 129 |
| Confusion | 2 | 30 |
| Fatigue | 3 | 157 |
| Distraction | 4 | 422 |

Expected directory layout:

```
RAER/
├── Face/
│   └── <rel_path>/   ← face-crop frames (*.jpg / *.png)
└── Full/
    └── <rel_path>/   ← full-body frames (*.jpg / *.png)
```

Annotation files (one sample per line):

```
<rel_path>  <n_frames>  <label_1indexed>
```

## Project structure

```
TrainingModel/
├── config.py               # All hyper-parameters and paths
├── train.py                # Entry point
├── requirements.txt
│
├── datasets/
│   ├── __init__.py
│   └── raw_dataset.py      # RawTriStreamDataset
│
├── models/
│   ├── __init__.py
│   ├── text_encoder.py     # CLIP text branch wrapper
│   ├── prompt_learner.py   # Soft prompt (CoCoOp-style)
│   ├── visual_modules.py   # Transformer, CrossTemporal, GatedFusion
│   └── tristream_model.py  # Top-level model
│
├── losses/
│   ├── __init__.py
│   └── balanced_losses.py  # LogitAdjustedCE + BalancedSoftmax
│
├── trainer/
│   ├── __init__.py
│   └── trainer.py          # Train/val loop, checkpointing
│
├── utils/
│   ├── __init__.py
│   ├── seed.py             # setup_seed()
│   └── visualization.py    # plot_training_log, save_confusion_matrix
│
├── annotation/             # train.txt / test.txt (not tracked)
└── outputs/                # checkpoints, plots (not tracked)
```

## Installation

```bash
# 1. Clone CLIP (no official PyPI release)
pip install git+https://github.com/openai/CLIP.git

# 2. Install remaining dependencies
pip install -r requirements.txt
```

GPU with ≥ 16 GB VRAM is recommended when running with `batch_size=16` and
on-the-fly CLIP feature extraction. Reduce to `batch_size=8` if OOM.

## Quick start

```bash
# Edit paths in config.py, then:
python train.py
```

Checkpoints and plots are saved to `Config.output_dir` (default `./outputs/motion_text_caer_run_raw`).

## Key hyper-parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `epochs` | 20 | Training epochs |
| `batch_size` | 16 | Samples per batch |
| `num_segments` | 16 | Frames uniformly sampled per video |
| `n_ctx` | 16 | Learnable context token count |
| `lr_head` | 1e-4 | LR for transformer heads |
| `lr_prompt` | 1e-3 | LR for prompt context vectors |
| `backbone_name` | `ViT-B/32` | CLIP backbone variant |

## Loss functions

* **Main loss** — `LogitAdjustedCELoss` (τ = 1.0): corrects for long-tail class distribution.
* **Aux losses** (× 0.3 each) — `BalancedSoftmaxLoss` on context and motion streams.

## Metrics

* **UAR** (Unweighted Average Recall) — primary metric; robust to class imbalance.
* **Accuracy** — reported for reference.

The best checkpoint (highest validation UAR) is saved as `best_model.pth`.
