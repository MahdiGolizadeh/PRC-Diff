"""Faster R-CNN heads for the Stage 1 /4 through /32 pyramid."""
from prc_diff.mmdet_config import faster_rcnn_config
model=faster_rcnn_config(depth=50,num_classes=1,strides=(4,8,16,32),pretrained=False)
model["neck"] = dict(type="FPN", in_channels=[256, 256, 256, 256], out_channels=256, num_outs=4)
