"""Generate Colab notebooks for the DG training and evaluation workflow."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
template = json.loads((root / "stage1_teacher_t4.ipynb").read_text(encoding="utf-8-sig"))
def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.splitlines(True))
def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.splitlines(True))

setup = template["cells"][1:4]
settings = """from pathlib import Path
import subprocess
PY = '/content/prc-diff-env/bin/python'
PROTOCOL = 'cross_camera'  # adverse_weather, synthetic_to_real, real_to_artistic, diverse_weather
DATA_ROOT = '/content/drive/MyDrive/dg_data'
RUN_ROOT = Path('/content/drive/MyDrive/prc_diff_dg') / PROTOCOL
CONFIG_DIR = RUN_ROOT / 'configs'
TEACHER_DIR = RUN_ROOT / 'teacher'
STUDENT_DIR = RUN_ROOT / 'student'
def run(*args):
    subprocess.run([PY, *map(str, args)], cwd=REPO_DIR, check=True)
"""
prepare = """# Set SMOKE = False for a full run. Smoke runs still evaluate the source val split.
SMOKE = True
args = ['-m', 'prc_diff.prepare_dg', '--protocol', PROTOCOL, '--data-root', DATA_ROOT,
        '--output', CONFIG_DIR, '--teacher-checkpoint', TEACHER_DIR / 'best_source_validation.pth']
if SMOKE:
    args += ['--max-iters', '2']
run(*args)
"""
tasks = [
    ("dg_teacher_t4.ipynb", "DG teacher training", prepare + """
run('-m', 'prc_diff.train_stage1', '--config', CONFIG_DIR / 'stage1.yaml', '--work-dir', TEACHER_DIR)
"""),
    ("dg_student_t4.ipynb", "DG student distillation", prepare + """
run('-m', 'prc_diff.train_stage2', '--config', CONFIG_DIR / 'stage2.yaml',
    '--work-dir', STUDENT_DIR, '--export-student')
"""),
    ("dg_test_t4.ipynb", "DG student target evaluation", """# Use the configs and exported student from the preceding notebooks.
TARGETS = {
    'cross_camera': ['bdd_day_clear'],
    'adverse_weather': ['foggy_cityscapes', 'rainy_cityscapes'],
    'synthetic_to_real': ['cityscapes', 'bdd100k'],
    'real_to_artistic': ['clipart', 'comic', 'watercolor'],
    'diverse_weather': ['night_sunny', 'night_rainy', 'dusk_rainy', 'daytime_foggy'],
}
SMOKE = True
for target in TARGETS[PROTOCOL]:
    args = ['-m', 'prc_diff.eval_dg', '--config', CONFIG_DIR / 'stage2.yaml',
            '--checkpoint', STUDENT_DIR / 'student_inference.pth', '--split', target,
            '--output', RUN_ROOT / (target + '_metrics.json')]
    if SMOKE:
        args += ['--limit', '10']
    run(*args)
"""),
]
for filename, title, action in tasks:
    cells = [md(f"# {title}\n\nSelect a T4 GPU runtime. Configure the repository branch in the next cell and push these changes before cloning. Prepare the COCO manifests described in DG_PIPELINE.md on Drive.\n")]
    cells += json.loads(json.dumps(setup))
    cells += [md("## Experiment settings\n"), code(settings), md("## Run\n"), code(action),
              md("Smoke mode is for checking the pipeline. Use full runs for reported metrics. Each protocol needs its own teacher and student.\n")]
    notebook = dict(cells=cells, metadata={"colab":{"provenance":[]}, "kernelspec":{"display_name":"Python 3","name":"python3"}}, nbformat=4, nbformat_minor=5)
    (root / filename).write_text(json.dumps(notebook, indent=1), encoding="utf-8")
