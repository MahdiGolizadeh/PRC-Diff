"""Faster R-CNN heads for the Stage 1 /8 through /64 pyramid."""
from prc_diff.mmdet_config import faster_rcnn_config
model=faster_rcnn_config(depth=50,num_classes=1,strides=(8,16,32,64),pretrained=False)
