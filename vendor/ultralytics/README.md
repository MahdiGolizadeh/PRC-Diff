# YOLO11 and YOLO26 object detection

Install with `pip install -e .`.

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(data="coco8.yaml", epochs=10)
results = model.predict("image.jpg")

model = YOLO("yolo26n.pt")
```

See `ultralytics/cfg/models/11` and `ultralytics/cfg/models/26` for available architectures.

Licensed under AGPL-3.0.
