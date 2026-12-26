# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
import ultralytics.utils  # noqa: F401 - initialize torch before direct imports

from .base import BaseDataset
from .build import build_dataloader, build_yolo_dataset, load_inference_source
from .dataset import YOLODataset

__all__ = ("BaseDataset", "YOLODataset", "build_dataloader", "build_yolo_dataset", "load_inference_source")
