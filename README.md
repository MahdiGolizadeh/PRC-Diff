# PRC-Diff

PRC-Diff trains an object detector using a diffusion teacher and distills it into a ResNet-101 Faster R-CNN student. The default experiment uses VOC style SIM10K annotations for cars.

## Method

### Stage 1 — Train the teacher

1. Encode each image with frozen Stable Diffusion 1.5. Run the U-Net at timestep 100 with a neutral prompt and sampled domain prompts using the same noisy latent.
2. Extract 12 ResNet convolution activations and 9 transformer activations across four decoder blocks. Concatenate the taps per block to obtain 3840, 7680, 3840 and 1920 channels.
3. Calculate the prompt residual as the prompted feature minus the neutral feature. Build an object-aware mask from full-image spectral saliency and ground-truth boxes. Resize the mask to each feature level and inject the scaled residual.
4. Project the channels through bottlenecks, fuse features across scales, and apply learned upsampling and a PANet style bottom-up path. The detector FPN produces P2–P5 at strides 4, 8, 16 and 32.
5. Train the RPN and RoI heads on neutral and prompted views. After detection warm-up, add JS consistency and PIOC losses on shared RoIs. PIOC includes object and class alignment, balanced uniformity and EMA prototype alignment.

The diffusion model stays frozen. The aggregation module, FPN, detector heads and PIOC projection head are trainable.

### Stage 2 — Train the student

The frozen teacher supplies FPN features and predictions on shared RoIs. The ResNet-101 student receives clean source images and learns from:

- Detection losses against ground truth.
- Feature distillation using spatial correlation matrices at corresponding FPN levels.
- Classification distillation using temperature scaled KL divergence.
- Box distillation using Smooth L1 on foreground RoIs.
- Optional student PIOC regularization with its own EMA prototypes.

Student PIOC is **disabled by default**. Student inference uses the exported detector alone.

## Data and environment

Install compatible versions of PyTorch, MMDetection 3.x, MMCV, MMEngine, Diffusers, Transformers, PyYAML, Pillow and NumPy. Use a GPU for practical diffusion training.

Provide a VOC style directory with matching images and XML annotations.

```text
SIM10K/
  JPEGImages/*.jpg
  Annotations/*.xml
  ImageSets/Main/train.txt
  ImageSets/Main/val.txt
```

Set `dataset.root` in the Stage 1 and Stage 2 YAML files. If split files are absent, the configured split generation creates a deterministic held-out split from annotated images. The default longest image side is 512 pixels.

## Train

Run commands from the repository root.

```bash
python -m prc_diff.train_stage1 --config prc_diff/configs/stage1_default.yaml --work-dir work_dirs/stage1
```

Stage 1 writes logs, `latest.pth` and the best validation checkpoint to the work directory. Validation uses VOC AP at IoU 0.5 with 11-point interpolation. The optional `--max-iters 2` flag limits Stage 1 to a short run.

Set `stage1.checkpoint` in `prc_diff/configs/stage2_mixed.yaml` or a copy of that config to the path of `work_dirs/stage1/best_source_validation.pth`. Then run

```bash
python -m prc_diff.train_stage2 --config prc_diff/configs/stage2_mixed.yaml --work-dir work_dirs/stage2 --export-student
```

Both trainers accept `--resume CHECKPOINT`. Stage 2 exports `student_inference.pth` when `--export-student` is set. The Stage 1 checkpoint must match the current teacher architecture.

## Student PIOC ablation

Use [student_pioc_ablation.ipynb](notebooks/student_pioc_ablation.ipynb) to compare Stage 2 runs with PIOC disabled and enabled. Set the teacher checkpoint in the notebook and set `RUN = True` to launch both experiments.

The notebook holds the teacher, seed, data and training settings fixed. The enabled run uses `loss_weights.contrastive: 0.1` by default. It plots validation AP50 and detection loss. Repeat with multiple seeds to assess variation.

You can also copy the Stage 2 YAML and set `contrastive.enabled: true` for the enabled run. The clean-only and corrupted-only teacher view configurations are available in `prc_diff/configs/stage2_clean_only.yaml` and `stage2_corrupted_only.yaml`.

Additional studies have notebooks that generate experiment configs, launch training and plot validation AP50. Set the checkpoint where requested and set `RUN = True` to launch.

- [PIOC components](notebooks/pioc_components_ablation.ipynb) adds class, uniformity and prototype terms to object alignment.
- [Distillation components](notebooks/distillation_ablation.ipynb) compares detection alone, each KD component and combined KD.
- [Prompt composition](notebooks/prompt_composition_ablation.ipynb) trains teachers with individual prompts, paired prompts and independent attribute sampling. Distill each teacher with the same Stage 2 settings to compare student results.

## Evaluate and run inference

Both training stages evaluate on the validation split at the configured frequency and select the best checkpoint by AP50. To evaluate another dataset, configure the corresponding validation split and class mapping. The training entry points run training and validation together.

For a single image, use the exported student from Stage 2.

```python
from prc_diff.inference import predict_image

prediction = predict_image(
    "path/to/image.jpg",
    checkpoint="work_dirs/stage2/student_inference.pth",
)
print(prediction.pred_instances.bboxes)
print(prediction.pred_instances.scores)
```

## Other notebooks

- [Decoder feature maps](notebooks/sd15_decoder_feature_maps.ipynb) plots channel L2 magnitudes for ResNet and attention activations.
- [Extract prompt residuals](notebooks/extract_prompt_residuals_colab.ipynb) saves labeled tensors to Google Drive and previews residual heatmaps.
- [Analyze prompt residuals](notebooks/analyze_prompt_residuals_colab.ipynb) plots PCA and K-means results by decoder level.

See [package documentation](prc_diff/README.md) for configuration details.

## Citation

If you use PRC-Diff or its code in your research, please cite this repository.

```bibtex
@software{prcdiff,
  title = {PRC-Diff},
  author = {{PRC-Diff contributors}},
  url = {https://github.com/MahdiGolizadeh/PRC-Diff}
}
```

## Domain generalization benchmarks

See [DG pipeline and Colab notebooks](DG_PIPELINE.md) for the five source-to-target protocols, data preparation, training and evaluation.
