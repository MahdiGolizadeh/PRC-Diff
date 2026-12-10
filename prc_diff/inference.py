"""Minimal student-only image inference without teacher or diffusion loading."""
from pathlib import Path
import torch
from PIL import Image
from .data import DetectionTransform
from .mmdet_adapter import build_detector, make_data_samples

@torch.no_grad()
def predict_image(image_path, detector_config="prc_diff/configs/stage2_student_r101.py",
                  checkpoint="work_dirs/prc_diff_stage2/student_inference.pth", device=None, max_size=1024):
    device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    detector,_=build_detector(detector_config,checkpoint,device); detector.eval()
    image=Image.open(image_path).convert("RGB")
    sample=DetectionTransform(max_size)( {"image":image,"boxes":torch.empty((0,4)),"labels":torch.empty((0,),dtype=torch.long),
        "image_id":Path(image_path).stem,"original_size":(image.height,image.width)} )
    img_size=sample["resized_size"]; pad_size=sample["image"].shape[-2:]
    data_sample=make_data_samples([sample["boxes"]],[sample["labels"]],[sample["image_id"]],[img_size],device,
        [sample["original_size"]],[pad_size],[(sample["scale"],sample["scale"])])[0]
    inputs=[sample["image"].to(device).float()*255]
    processed=detector.data_preprocessor({"inputs":inputs,"data_samples":[data_sample]},training=False)
    return detector(**processed,mode="predict")[0]
