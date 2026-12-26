# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path
from typing import Any


from ultralytics.engine.model import Model
from ultralytics.models import yolo
from ultralytics.nn.tasks import DetectionModel


class YOLO(Model):
    """YOLO (You Only Look Once) object detection model.

    This class provides the object detection training and prediction interface.

    Attributes:
        model: The loaded YOLO model instance.
        task: The task type (detect).
        overrides: Configuration overrides for the model.

    Methods:
        __init__: Initialize a YOLO model with automatic type detection.
        task_map: Map tasks to their corresponding model, trainer, validator, and predictor classes.

    Examples:
        Load a pretrained YOLO26n detection model
        >>> model = YOLO("yolo26n.pt")

        Initialize from a YAML configuration
        >>> model = YOLO("yolo26n.yaml")
    """

    def __init__(self, model: str | Path | Model = "yolo26n.pt", task: str | None = None, verbose: bool = False):
        """Initialize a YOLO model.

        Initialize a YOLO model from a checkpoint or YAML configuration.

        Args:
            model (str | Path | Model): Model name or path to model file, e.g. 'yolo26n.pt', 'yolo26n.yaml', or an
                already initialized Model instance.
            task (str, optional): Object detection task.
            verbose (bool): Display model info on load.
        """
        if task not in (None, "detect"):
            raise ValueError(f"Only object detection is supported, got task={task!r}.")
        super().__init__(model=model, task=task, verbose=verbose)
        if self.task != "detect":
            raise ValueError(f"Only object detection is supported, got {self.task!r}.")

    @property
    def task_map(self) -> dict[str, dict[str, Any]]:
        """Map head to model, trainer, validator, and predictor classes."""
        return {
            "detect": {
                "model": DetectionModel,
                "trainer": yolo.detect.DetectionTrainer,
                "validator": yolo.detect.DetectionValidator,
                "predictor": yolo.detect.DetectionPredictor,
            }
        }
