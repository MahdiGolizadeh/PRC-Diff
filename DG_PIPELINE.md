# DG detection pipeline

The protocols follow the source/target split conventions in base2. Each protocol trains its own PRC-Diff teacher and R101 student using source train and source validation only. Target labels are used for final evaluation.

| Protocol | Source | Targets | Classes |
|---|---|---|---|
| cross_camera | Cityscapes | BDD100K daytime clear | 8 road classes |
| adverse_weather | Cityscapes | FoggyCityscapes, RainyCityscapes | 8 road classes |
| synthetic_to_real | SIM10K | Cityscapes, BDD100K | car |
| real_to_artistic | VOC | Clipart, Comic, Watercolor | 20 VOC classes |
| diverse_weather | Daytime-Sunny | Night-Sunny, Night-Rainy, Dusk-Rainy, Daytime-Foggy | 8 road classes |

## Data layout

Provide COCO detection JSON with images, annotations and categories. Boxes use pixel xywh. The loader maps category names to the protocol class order. Export annotations from the dataset you have available, retaining the original image filenames. No datasets are downloaded by the pipeline.

```text
dg_data/
  cityscapes/
    images/
    train.json
    val.json
    test.json
  bdd_day_clear/
    images/
    test.json
  foggy_cityscapes/  images/ and test.json
  rainy_cityscapes/  images/ and test.json
  sim10k/            images/ and train.json and val.json
  bdd100k/           images/ and test.json
  voc/               images/ and train.json and val.json
  clipart/           images/ and test.json
  comic/             images/ and test.json
  watercolor/        images/ and test.json
  daytime_sunny/     images/ and train.json and val.json
  night_sunny/       images/ and test.json
  night_rainy/       images/ and test.json
  dusk_rainy/        images/ and test.json
  daytime_foggy/     images/ and test.json
```

Only the domains used by the selected protocol are required. Separate source validation images from training images. For SIM10K and VOC, convert XML boxes from one-based inclusive coordinates to zero-based xywh. Keep dataset-specific splits and document any conversion. For BDD100K native detection labels, use:

```bash
python -m prc_diff.convert_bdd --input bdd_val.json --output dg_data/bdd_day_clear/test.json --day-clear
```

This selects records with timeofday=daytime and weather=clear. Place the corresponding images under the images directory. Omit --day-clear for the full BDD split.

## Train and evaluate

```bash
python -m prc_diff.prepare_dg --protocol cross_camera --data-root /data/dg_data --output work_dirs/dg/configs --teacher-checkpoint work_dirs/dg/teacher/best_source_validation.pth
python -m prc_diff.train_stage1 --config work_dirs/dg/configs/stage1.yaml --work-dir work_dirs/dg/teacher
python -m prc_diff.train_stage2 --config work_dirs/dg/configs/stage2.yaml --work-dir work_dirs/dg/student --export-student
python -m prc_diff.eval_dg --config work_dirs/dg/configs/stage2.yaml --checkpoint work_dirs/dg/student/student_inference.pth --split bdd_day_clear
```

Use the target names in the table or val for source validation. The evaluator reports the existing PRC-Diff VOC 11-point mAP at IoU 0.5. Classes without ground truth are excluded. Crowd and ignored annotations are dropped by the loader, so this is not official COCO AP. Use the official benchmark evaluator for leaderboard comparisons.

## Colab

Open dg_teacher_t4.ipynb, dg_student_t4.ipynb and dg_test_t4.ipynb in prc_diff/notebooks. Select a GPU runtime and set the repository URL and branch in the setup cell to a pushed copy containing these changes. Set PROTOCOL and DATA_ROOT consistently in all three notebooks. The notebooks use an isolated Python environment and store checkpoints on Drive. Smoke mode defaults to two training iterations and ten target images. Set SMOKE=False for full experiments. T4 memory and session limits can constrain full diffusion training. Resume from latest.pth with the trainer's --resume option when appropriate.
