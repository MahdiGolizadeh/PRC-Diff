# PRC-Diff: two-stage diffusion-guided detection

This repository contains the Stage 1 teacher, Stage 2 student distillation, optional ablations, and student-only inference implementation. Training targets VOC-style SIM10K with the `car` class by default. The vendored `mmdet/` directory supplies the MMDetection framework components used by these pipelines.

## Colab notebooks

Open a notebook under [`prc_diff/notebooks`](prc_diff/notebooks) in Colab and select a T4 GPU when available. The notebooks create a Python 3.10 environment with PyTorch 2.1.0 + CUDA 12.1, MMCV 2.1.0, MMEngine 0.10.7, MMDetection 3.3.0, and Diffusers 0.30.0. This isolates the legacy-compatible stack from Colab's changing system Python. GPU type and availability depend on the Colab runtime.

- `stage1_teacher_t4.ipynb`: Stage 1 teacher training.
- `stage1_no_contrastive_t4.ipynb`: Stage 1 PIOC ablation.
- `stage2_mixed_t4.ipynb`: Stage 2 with mixed clean and corrupted teacher views.
- `stage2_clean_only_t4.ipynb`: clean-only teacher-view ablation.
- `stage2_corrupted_only_t4.ipynb`: corrupted-only teacher-view ablation.
- `stage2_no_contrastive_t4.ipynb`: Stage 2 PIOC ablation.
- `student_inference_t4.ipynb`: inference from exported student weights.

Each training notebook defaults to a two-iteration smoke run. Change `max_iters` to `20000` in each notebook for a full configured run. Set the `REPO_URL` and `BRANCH` cells to a remote branch containing this implementation before launching Colab. Stage 2 requires the selected Stage 1 checkpoint in Drive.

## Data requirements

Provide a VOC-style directory containing:

```text
SIM10K/
  JPEGImages/*.jpg
  Annotations/*.xml
  ImageSets/Main/train.txt   # optional when both splits are generated
  ImageSets/Main/val.txt
```

If both split files are absent, training creates a deterministic 90/10 split from annotated image IDs. Image-only archives cannot train the detector. The previously supplied SIM10K image archive does not establish that the matching XML annotations are included; add the annotations before starting a run. Stage 1 validation selects checkpoints by VOC AP@0.5 using 11-point interpolation.

## Local entry points

Install a compatible Python 3.10 / PyTorch / MMCV / MMDetection / Diffusers environment, then run from the repo root:

```bash
python -m prc_diff.train_stage1 --config prc_diff/configs/stage1_default.yaml --work-dir work_dirs/stage1
python -m prc_diff.train_stage2 --config prc_diff/configs/stage2_mixed.yaml --work-dir work_dirs/stage2 --export-student
```

Stage 2 ablation configs are `stage2_clean_only.yaml` and `stage2_corrupted_only.yaml`. Set `stage1.checkpoint` to the selected Stage 1 checkpoint and fill the learning rates in the config. Stage 2 PIOC contrastive learning reuses the Stage 1 `pioc_loss`, applied to student RoI embeddings with a student-owned EMA prototype bank. It is enabled by default; set `contrastive.enabled: false` to disable it.

Student inference is available through `prc_diff.inference.predict_image(image_path, detector_config, checkpoint)`. Inference requires only the detector config and exported detector checkpoint, not Stable Diffusion or the teacher.

## Method details and assumptions

The Stage 1 feature extractor uses frozen Stable Diffusion 1.5 U-Net taps and trainable four-level aggregation with MMDetection Faster R-CNN RPN/RoI heads. The Stage 2 student is a ResNet-101 FPN Faster R-CNN trained on clean source images using detection, spatial-correlation feature distillation, classification and foreground box KD, and optional PIOC regularization.

Implementation defaults fill gaps not fixed by the supplied method description: cosine object/class alignment, a configurable cosine-margin uniformity term, normalized weighted top-down pyramid fusion, equal Stage 2 correlation-level weights, λ_f=0.5, λ_o=1.0, and the detector baseline's SGD schedule. The SD1.5 decoder exposes four convolutional levels and fewer cross-attention taps; the nearest captured attention map is resized to levels without a tap. Verify the configured channel counts and hook shapes against the selected Diffusers checkpoint before a full run.

The notebook archive and annotation provenance, final Stage 1 decoder tap/channel mapping, the exact PIOC equations if they differ from these defaults, and the final Stage 2 λ_contrastive remain items to confirm. See [`prc_diff/README.md`](prc_diff/README.md) for pipeline details and verification limits.
