# Single-stage distillation

The additive YOLO path supports YOLO11n and YOLO26n. It uses the existing Stage 1 diffusion-assisted Faster R-CNN checkpoint, with neutral diffusion features during distillation. Source annotations supervise the native YOLO head. The adapter supplies P2–P5, shared RoIs use the top three RPN proposals plus GT, and the frozen teacher box head supplies class and localization targets. Spatial correlation, temperature-scaled KL, foreground class-specific Smooth L1 and same-region contrastive cross-entropy are combined with native detection loss. Duplicate region coordinates are excluded as contrastive negatives. No optional same-class positives are used.

## Colab

The Ultralytics source is included under `vendor/ultralytics` (version 8.4.255).
The notebooks install this local package from the cloned `base1` repository.
Its upstream license is in `vendor/ultralytics/LICENSE`. No sibling checkout is required.

Open the corresponding training and testing notebooks in `prc_diff/notebooks`. Select a T4 runtime, set the branch and Drive paths, and run setup. The training notebooks share a Stage 1 teacher. Set `TRAIN_TEACHER=True` to train it or provide its checkpoint. Set `SMOKE=False` for full runs. Teacher and student smoke runs are for checking execution only.

- [YOLO11 training](prc_diff/notebooks/yolo11n_train_t4.ipynb) and [testing](prc_diff/notebooks/yolo11n_test_t4.ipynb)
- [YOLO26 training](prc_diff/notebooks/yolo26n_train_t4.ipynb) and [testing](prc_diff/notebooks/yolo26n_test_t4.ipynb)

SIM10K requires JPEGImages and Annotations XML. Missing split files are generated deterministically. BDD100K evaluation accepts native detection validation JSON converted with `prc_diff.convert_bdd` and matching image files. Only car is evaluated. The reported metric is VOC 11-point AP50, and differs from official BDD100K metrics. Target labels never enter training.

## CLI

```bash
python -m pip install -e vendor/ultralytics
python -m prc_diff.prepare_yolo_kd --sim10k /data/SIM10K --output runs/stage1.yaml
python -m prc_diff.train_stage1 --config runs/stage1.yaml --work-dir runs/teacher
python -m prc_diff.train_yolo_kd --config runs/stage1.yaml --teacher runs/teacher/best_source_validation.pth --model yolo11n --work-dir runs/yolo11n
python -m prc_diff.convert_bdd --input bdd_val.json --output runs/bdd_val_coco.json
python -m prc_diff.eval_yolo_kd --weights runs/yolo11n/student.pt --images /data/bdd/images --annotations runs/bdd_val_coco.json --output runs/yolo11n/bdd_metrics.json
```

Replace `yolo11n` with `yolo26n` for the other model. The default pretrained weights are fetched by Ultralytics. Supply `--weights` for local weights. Use `--max-steps 2` for a short run. Batch size 1, 512-pixel square inputs and mixed precision on CUDA are the defaults. Reduce image size in multiples of 64 if memory is limited. The exported `student.pt` contains the native detector only and can be loaded with `ultralytics.YOLO`. Training currently exports the final student and does not implement resume or source-validation checkpoint selection.

## Model YAML and scale

Use `--model yolo11m` or `--model yolo26m` for a pretrained medium model.
Alternatively, pass `--model path/to/model.yaml` to build directly from a YAML.
Explicit YAML paths initialize from scratch unless `--weights compatible.pt` is supplied.
The adapter measures the three neck outputs during a dry forward pass and builds
its input projections from their actual channel counts. The teacher-facing
outputs remain 256 channels at strides 4, 8, 16 and 32. Detection YAMLs must
provide three head inputs at strides 8, 16 and 32.

The adapter and teacher are separate training modules. The exported checkpoint
uses the native Ultralytics detector and can be loaded for prediction:

```python
from ultralytics import YOLO
model = YOLO("runs/yolo11n/student.pt")
results = model.predict("image.jpg")
```
