"""Generate the four Colab notebooks for SIM10K to BDD100K YOLO KD."""
import json
from pathlib import Path

root = Path(__file__).parent
template = json.loads((root / "stage1_teacher_t4.ipynb").read_text(encoding="utf-8-sig"))


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.splitlines(True))


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.splitlines(True))


settings = """from pathlib import Path
import subprocess
MODEL = '{model}'
DATA = Path('/content/drive/MyDrive/dg_data')
SIM10K = Path('/content/drive/MyDrive/SIM10K')
RUN = Path('/content/drive/MyDrive/prc_yolo_kd')
CONFIG = RUN / 'stage1.yaml'
TEACHER = RUN / 'teacher' / 'best_source_validation.pth'
STUDENT = RUN / MODEL / 'student.pt'
SMOKE = True
def run(*args):
    subprocess.run([PY, *map(str, args)], cwd=REPO_DIR, check=True)
"""
for model in ("yolo11n", "yolo26n"):
    for task in ("train", "test"):
        cells = [md(f"# {model} {task} · SIM10K → BDD100K\n\nSelect a T4 GPU runtime. Set the repository branch to one containing these files.\n")]
        cells += json.loads(json.dumps(template["cells"][1:4]))
        cells += [code("subprocess.run([PY, '-m', 'pip', 'install', '-e', os.path.join(REPO_DIR, 'vendor', 'ultralytics')], check=True)\n"),
                  md("## Settings\n"), code(settings.format(model=model))]
        if task == "train":
            cells += [md("## Prepare the source and teacher\n\nSet TRAIN_TEACHER to True to train the diffusion teacher. A smoke teacher is suitable only for pipeline checks. Use a fully trained matching checkpoint for experiments.\n"),
                code("""run('-m', 'prc_diff.prepare_yolo_kd', '--sim10k', SIM10K, '--output', CONFIG)
TRAIN_TEACHER = False
if TRAIN_TEACHER:
    args = ['-m', 'prc_diff.train_stage1', '--config', CONFIG, '--work-dir', RUN / 'teacher']
    if SMOKE:
        args += ['--max-iters', '2']
    run(*args)
"""), md("## Distill the student\n"),
                code("""assert TEACHER.exists(), 'Provide the Stage 1 teacher checkpoint or enable TRAIN_TEACHER'
args = ['-m', 'prc_diff.train_yolo_kd', '--config', CONFIG, '--teacher', TEACHER,
        '--model', MODEL, '--work-dir', STUDENT.parent, '--batch', '1', '--imgsz', '512']
if SMOKE:
    args += ['--max-steps', '2']
run(*args)
""")]
        else:
            cells += [md("## Evaluate on BDD100K\n\nPlace native BDD detection labels and matching images at the paths below, or adjust them. The metric is VOC 11-point car AP50.\n"),
                code("""BDD_LABELS = DATA / 'bdd100k' / 'bdd_val.json'
BDD_IMAGES = DATA / 'bdd100k' / 'images'
COCO = RUN / 'bdd100k_val_coco.json'
COCO.parent.mkdir(parents=True, exist_ok=True)
run('-m', 'prc_diff.convert_bdd', '--input', BDD_LABELS, '--output', COCO)
args = ['-m', 'prc_diff.eval_yolo_kd', '--weights', STUDENT, '--images', BDD_IMAGES,
        '--annotations', COCO, '--output', RUN / MODEL / 'bdd_metrics.json']
if SMOKE:
    args += ['--limit', '10']
run(*args)
""")]
        cells += [md("Set SMOKE to False for full training or evaluation. Results and native student weights are saved to Drive.\n")]
        nb = dict(cells=cells, metadata={"colab": {"provenance": []},
                  "kernelspec": {"display_name": "Python 3", "name": "python3"}},
                  nbformat=4, nbformat_minor=5)
        (root / f"{model}_{task}_t4.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
