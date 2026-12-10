"""Generate the small, separately runnable Google Colab notebooks."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def md(text):
    return {"cell_type":"markdown","metadata":{},"source":text.splitlines(True)}

def code(text):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":text.splitlines(True)}

def notebook(title, test, stage, config=None, mode=None):
    cells=[md(f"# {title}\n\nRun with **Runtime → Change runtime type → T4 GPU** when available. Colab GPU availability varies. This notebook keeps Colab's own Python kernel intact and installs the legacy-compatible training stack in an isolated Python 3.10 environment.\n\nThis notebook runs {test} separately."),
      code("from google.colab import drive\ndrive.mount('/content/drive')\nimport os, subprocess, pathlib, textwrap, json\nREPO_URL = 'https://github.com/MahdiGolizadeh/base1.git'\nBRANCH = 'main'  # Set this to the branch containing the method implementation\nREPO_DIR = '/content/base1'\nif not os.path.isdir(REPO_DIR):\n    subprocess.run(['git','clone','--branch',BRANCH,REPO_URL,REPO_DIR],check=True)\nos.chdir(REPO_DIR)\n"),
      md("## Install the compatible stack\n\nMMDetection 3.3 requires MMCV below 2.2. A separate Python 3.10 environment avoids conflicting with the current Colab kernel. The pinned CUDA 12.1 PyTorch wheel targets T4-class GPUs."),
      code("import urllib.request\nsubprocess.run('''set -e\ncurl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba\n./bin/micromamba create -y -p /content/prc-diff-env python=3.10 pip\n''',shell=True,check=True,cwd='/content')\nPY='/content/prc-diff-env/bin/python'\nsubprocess.run([PY,'-m','pip','install','--upgrade','pip'],check=True)\nsubprocess.run([PY,'-m','pip','install','torch==2.1.0+cu121','torchvision==0.16.0+cu121','--index-url','https://download.pytorch.org/whl/cu121'],check=True)\nsubprocess.run([PY,'-m','pip','install','numpy<2','mmengine==0.10.7','diffusers==0.30.0','transformers==4.44.2','accelerate==0.34.2','safetensors','pycocotools','Pillow','PyYAML','gdown'],check=True)\nsubprocess.run([PY,'-m','pip','install','openmim'],check=True)\nsubprocess.run(['/content/prc-diff-env/bin/mim','install','mmcv==2.1.0'],check=True)\nsubprocess.run([PY,'-m','pip','install','mmdet==3.3.0'],check=True)\nsubprocess.run([PY,'-c','import torch,mmcv,mmdet; print(torch.__version__,mmcv.__version__,mmdet.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'],check=True)\n"),
      md("## Data and run settings\n\nPoint `DATA_ROOT` at a VOC-style SIM10K folder with `JPEGImages/`, `Annotations/*.xml`, and optional `ImageSets/Main/{train,val}.txt`. The Drive archive linked by the older notebook appears image-only; images alone are insufficient for supervised training. The code can create deterministic splits only when XML annotations exist."),
      code("DATA_ROOT='/content/drive/MyDrive/SIM10K'\n"),
    ]
    if stage in ('stage1','stage2'):
        cells += [md("## Run"), code("")]
        if stage=='stage1':
            if mode=='no_contrastive':
                cells[-1]['source'][-1]=cells[-1]['source'][-1].replace("pathlib.Path('/content/stage1_colab.yaml')", "cfg['training']['lambda_pioc']=0.0  # PIOC ablation\npathlib.Path('/content/stage1_colab.yaml')").replace("MyDrive/prc_diff/stage1'", "MyDrive/prc_diff/stage1_no_pioc'")
        else:
            cells[-1]['source']=["import yaml, pathlib, subprocess\n",f"cfg_path='prc_diff/configs/{config}'\n", "base=yaml.safe_load(open('prc_diff/configs/stage2_default.yaml'))\noverride=yaml.safe_load(open(cfg_path))\ncfg={**base,**override}\ncfg['view_sampling']={**base['view_sampling'],**override.get('view_sampling',{})}\ncfg['dataset']['root']=DATA_ROOT\ncfg['training']['batch_size']=1\ncfg['training']['mixed_precision']=True\ncfg['training']['max_iters']=2  # Set to 20000 for a full run\ncfg['stage1']['checkpoint']='/content/drive/MyDrive/prc_diff/stage1/best_source_validation.pth'\ncfg['student']['student_learning_rate']=0.02\ncfg['student']['backbone_learning_rate']=0.002\ncfg['student']['projection_learning_rate']=0.02\npathlib.Path('/content/stage2_colab.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))\nsubprocess.run(['/content/prc-diff-env/bin/python','-m','prc_diff.train_stage2','--config','/content/stage2_colab.yaml','--work-dir','/content/drive/MyDrive/prc_diff/"+mode+"','--export-student'],check=True,cwd=REPO_DIR)\n"]
            if mode=='no_contrastive':
                cells[-1]['source'][-1]=cells[-1]['source'][-1].replace("pathlib.Path('/content/stage2_colab.yaml')", "cfg['contrastive']['enabled']=False  # PIOC ablation\npathlib.Path('/content/stage2_colab.yaml')")
        cells += [md("## Important data and setup notes\n\nThe repository/branch must be pushed before Colab can clone it. Hugging Face may require access to the SD 1.5 model; authenticate in the notebook if the model download is gated. Full runs can exceed Colab session limits; checkpoints are written to Drive each epoch.")]
    else:
        cells += [md("## Run image inference"), code("IMAGE_PATH='/content/drive/MyDrive/example.jpg'\nCHECKPOINT='/content/drive/MyDrive/prc_diff/student/student_inference.pth'\nsubprocess.run(['/content/prc-diff-env/bin/python','-c',\"from prc_diff.inference import predict_image; p=predict_image(r'%s',checkpoint=r'%s'); print(p)\"%(IMAGE_PATH,CHECKPOINT)],check=True,cwd=REPO_DIR)\n")]
    return {"cells":cells,"metadata":{"colab":{"provenance":[]},"kernelspec":{"display_name":"Python 3","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}

specs=[("stage1_teacher_t4.ipynb","Stage 1: teacher training","teacher training",'stage1'),
 ("stage1_no_contrastive_t4.ipynb","Ablation: Stage 1 PIOC disabled","no-contrastive ablation",'stage1'),
 ("stage2_mixed_t4.ipynb","Stage 2: mixed clean/corrupted views","mixed-view student training",'stage2','stage2_mixed.yaml','mixed'),
 ("stage2_clean_only_t4.ipynb","Ablation: clean teacher views only","clean-only ablation",'stage2','stage2_clean_only.yaml','clean_only'),
 ("stage2_corrupted_only_t4.ipynb","Ablation: corrupted teacher views only","corrupted-only ablation",'stage2','stage2_corrupted_only.yaml','corrupted_only'),
 ("stage2_no_contrastive_t4.ipynb","Ablation: Stage 2 PIOC disabled","no-contrastive ablation",'stage2','stage2_mixed.yaml','no_contrastive'),
 ("student_inference_t4.ipynb","Student inference","student inference",'inference')]
for spec in specs:
    (ROOT/spec[0]).write_text(json.dumps(notebook(*spec[1:]),indent=1),encoding='utf-8')
