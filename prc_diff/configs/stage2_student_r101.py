"""Conventional ResNet-101 FPN Faster R-CNN student."""
from prc_diff.mmdet_config import faster_rcnn_config
model=faster_rcnn_config(depth=101,num_classes=1,strides=(4,8,16,32,64),pretrained=True)
