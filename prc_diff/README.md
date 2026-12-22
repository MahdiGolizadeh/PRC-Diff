# PRC-Diff Stage 1 and Stage 2

This package implements the supplied two-stage method as modules alongside the repository's MMDetection 3.x code. Stage 1 reuses the weather and time-of-day prompt wording in `notebooks/sim10k_one_step_features_colab.ipynb`. VOC XML parsing and class mapping are configurable; the defaults assume SIM10K's car-only annotations.

## Stage 1: train the teacher

The pipeline includes a SIM10K/VOC dataset, geometry-preserving resize and padding, frozen Stable Diffusion 1.5 latent/noise/prompt extraction, spectral-residual saliency normalization, object-aware residual masks, prompt feature injection, four-level aggregation, MMDetection Faster R-CNN RPN/RoI heads, shared RoIs, PIOC projection/losses, JS consistency, EMA prototypes, warm-up/joint training, source validation, checkpoints, resume, and per-iteration prompt/loss logs.

Prepare the dataset with `ImageSets/Main/{train,val}.txt`, `JPEGImages/`, and `Annotations/`, and install the repository's MMDetection 3.x/MMCV dependencies plus Diffusers and the Stable Diffusion 1.5 weights. Set `dataset.root` and `diffusion.model_id` in `prc_diff/configs/stage1_default.yaml`, then run:

```powershell
python -m prc_diff.train_stage1 --config prc_diff/configs/stage1_default.yaml
```

The default `dataset.max_size` is 512 pixels on the longest side. Images retain their aspect ratio and are padded to multiples of 64. Stage 2 uses the Stage 1 resize settings. A square 512 × 512 input produces a 64 × 64 diffusion latent. The diffusion model remains frozen.

The aggregation module fuses the four decoder levels and uses a learned transposed convolution and residual refinement to produce P2 at stride 4. It returns P2–P5 at strides 4, 8, 16 and 32. The stride-64 input contributes through top-down fusion. Stage 2 pairs these outputs with the first four ResNet FPN levels.

The Stage 1 detector applies a trainable four-level FPN neck to the aggregated maps before RPN and RoI heads. Stage 2 uses the same teacher neck, loaded from the Stage 1 checkpoint and frozen during distillation.

## Explore prompt residuals in Colab

Run `notebooks/extract_prompt_residuals_colab.ipynb` with a GPU and Google Drive mounted. Set the image directory and model ID, and make the current repository available in Colab. Install PyTorch, Diffusers, Transformers, Pillow, NumPy and Matplotlib if needed. The notebook saves resumable per-image shards with layer and prompt metadata. It can use fixed prompts or the repository's attribute sampler.

Run `notebooks/analyze_prompt_residuals_colab.ipynb` to plot PCA and K-means per layer. It requires scikit-learn and exports coordinates and cluster labels to Drive. The extraction notebook also previews a residual L2 heatmap. Saved residuals are raw prompt-minus-neutral features before mask and strength injection.

Prompt combinations are disabled by default. Set `prompt_combinations.enabled: true` in the Stage 1 YAML to sample pairs from distinct vocabulary groups. The configurable template uses `{first}` and `{second}` after removing the leading article and trailing “photo”. Stage 2 uses the Stage 1 setting.

For independent attribute sampling, enable `prompt_attributes.enabled` and leave `prompt_combinations.enabled` false. Each time, weather, sensor and scene group is activated with its configured probability, then one attribute is chosen uniformly. Empty draws are resampled. The probabilities in the YAML are example settings and can be changed. Each of the K prompted views is sampled independently, with the neutral view shared. Scene context is optional by setting its probability to zero. Stage 2 inherits these settings from Stage 1.

Aggregation first projects each decoder level through a configurable 512-channel bottleneck to 256 channels. After top-down fusion and stride-4 upsampling, a PANet-style bottom-up path adds downsampled fine features to coarser levels. The resulting four maps feed the detector FPN.

The trainer estimates global p5/p95 saliency values from the training split on its first run and records them in the experiment config and checkpoints. It selects checkpoints using SIM10K validation AP@0.5 (11-point VOC interpolation). `--resume CHECKPOINT` restores model, optimizer, prototypes, prompt sampling state, and random-number-generator state.

## Stage 2: distill to a student

Stage 2 rebuilds and freezes the Stage 1 teacher, samples clean/corrupted/mixed teacher views, uses teacher RPN proposals plus GT for shared RoIs, trains a ResNet-101 FPN Faster R-CNN on clean source images, and computes spatial self-similarity, classification KD, and foreground-only box KD. It validates on the source split, writes checkpoints and per-iteration view logs, supports resume, and can export a detector-only checkpoint:

```powershell
python -m prc_diff.train_stage2 --config prc_diff/configs/stage2_mixed.yaml --export-student
```

Use `stage2_clean_only.yaml` or `stage2_corrupted_only.yaml` for the two ablations. Set `stage1.checkpoint` to the selected Stage 1 checkpoint. The defaults use λ_f=0.5 and λ_o=1.0; these are method initialization choices, not values specified by the stage descriptions. The optimizer uses SGD, base LR 0.02, momentum 0.9, weight decay 0.0001, gradient clipping at 2, 500-iteration linear warm-up, and a 0.1 LR drop at 18,000/20,000 iterations. LR is auto-scaled from base batch size 16. These choices are configurable in YAML.

Stage 2 contrastive learning reuses the same `pioc_loss` function as Stage 1 and applies it to student RoI embeddings with the shared RoI metadata. It uses the same object alignment, within-image class alignment, allowed negative pairs, and loss weights. It is enabled by default and can be disabled for an ablation with `contrastive.enabled: false`. A student-owned EMA prototype bank is updated from clean-source student embeddings; teacher embeddings and prototypes are not transferred. Its contribution is controlled by `loss_weights.contrastive`.

Student-only image inference is available through `prc_diff.inference.predict_image`; it loads only the exported Faster R-CNN detector and does not load the teacher or diffusion model.

## Explicit assumptions and unresolved method choices

- The extractor concatenates three internal ResNet `conv2` outputs per block and three post-feed-forward transformer outputs in L1–L3. L0 has no transformer taps. The default `model.decoder_channels` is `[3840, 7680, 3840, 1920]`. Features are captured before block upsampling. Verify shapes against the selected checkpoint.
- The supplied Stage 1 text does not fully specify the PIOC alignment/uniformity equations or feature-aggregation fusion details. The implementation uses cosine-distance object/class alignment, a configurable cosine hinge for uniformity, and trainable weighted top-down fusion. The initial mask strength, uniformity margin, and fusion settings are configurable; these are implementation defaults, not additional claims about a finalized research equation.
- Stage 2 feature/object KD weights default to 0.5/1.0, correlation level weights start equal, and box KD weight defaults to 1.0. The Stage 2 contrastive term reuses the Stage 1 PIOC objective; its optional student EMA prototypes are separate from the frozen teacher's prototypes. The total contrastive multiplier defaults to 0.1 and should be selected or confirmed for the final experiment.
- The selected validation metric is AP@0.5 with VOC 11-point interpolation, rather than COCO AP@[.5:.95].
- The notebook supplies weather and time-of-day prompt terms but no sensor/rendering vocabulary. A project-specific sensor vocabulary can be added to the YAML without changing the sampler.

## Verification status

Standalone unit tests cover annotation parsing, masks and residual injection, aggregation shapes/gradients, RoI assignment, finite JS/KD/correlation losses, normalized embeddings, prototype absent-class behavior, prompt reproducibility, optional Stage 2 PIOC gradients, and optimizer exclusion. The current environment has PyTorch but lacks MMCV (`import mmdet` fails with `ModuleNotFoundError: mmcv`); no SIM10K data or SD1.5 weights are present. Therefore an end-to-end training smoke run and Diffusers hook-shape verification could not be performed here.
