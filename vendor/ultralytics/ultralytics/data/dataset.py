# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import os
from itertools import repeat
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics.utils import LOCAL_RANK, LOGGER, NUM_THREADS, TQDM, IterableSimpleNamespace
from ultralytics.utils.files import missing_path_hint
from ultralytics.utils.instance import Instances
from ultralytics.utils.ops import resample_segments

from .augment import Compose, Format, LetterBox, v8_transforms
from .base import BaseDataset
from .utils import (
    HELP_URL,
    get_hash,
    img2label_paths,
    load_dataset_cache_file,
    save_dataset_cache_file,
    verify_image_label,
)

# Ultralytics dataset *.cache version, >= 1.0.0 for Ultralytics YOLO models.
# 1.0.13: EXIF-rotated WebP shapes are upright on every OpenCV version.
# 1.0.12: Accept UTF-8 byte-order marks in labels (since removed, version kept to avoid cache rescans).
# 1.0.11: Reject negative box dimensions.
# 1.0.10: EXIF-rotated image shapes match the decoded image.
DATASET_CACHE_VERSION = "1.0.13"


class YOLODataset(BaseDataset):
    """Load YOLO object detection labels and images for training and validation.

    Attributes:
        data (dict): Dataset configuration.

    Examples:
        >>> dataset = YOLODataset(img_path="path/to/images", data={"names": {0: "person"}}, task="detect")
        >>> dataset.get_labels()
    """

    format_class = Format

    def __init__(self, *args, data: dict, task: str = "detect", **kwargs):
        """Initialize the YOLODataset.

        Args:
            data (dict): Dataset configuration dictionary.
            task (str): Object detection task.
            *args (Any): Additional positional arguments for the parent class.
            **kwargs (Any): Additional keyword arguments for the parent class.

        Raises:
            ValueError: If task is not object detection.
        """
        if task != "detect":
            raise ValueError(f"Only object detection is supported, got {task!r}.")
        self.use_segments = self.use_keypoints = self.use_obb = False
        self.data = data
        super().__init__(*args, channels=self.data.get("channels", 3), **kwargs)

    def cache_labels(self, path: Path = Path("./labels.cache")) -> dict:
        """Cache dataset labels, check images and read shapes.

        This is the shared scanning skeleton for file-based datasets; subclasses customize it through the
        `get_label_files`, `get_cache_hash`, `verify_args`, `result_to_label` and `scan_summary` hooks instead of
        duplicating this method.

        Args:
            path (Path): Path where to save the cache file.

        Returns:
            (dict): Dictionary containing cached labels and related information.
        """
        x = {"labels": []}
        nm, nf, ne, nc, msgs = 0, 0, 0, 0, []  # number missing, found, empty, corrupt, messages
        desc = f"{self.prefix}Scanning {path.parent / path.stem}..."
        total = len(self.im_files)
        with ThreadPool(NUM_THREADS) as pool:
            func, iterable = self.verify_args()
            results = pool.imap(func=func, iterable=iterable)
            pbar = TQDM(results, desc=desc, total=total)
            for result in pbar:
                label, nm_f, nf_f, ne_f, nc_f, msg = self.result_to_label(result)
                nm += nm_f
                nf += nf_f
                ne += ne_f
                nc += nc_f
                if label is not None:
                    x["labels"].append(label)
                if msg:
                    msgs.append(msg)
                pbar.desc = f"{desc} {self.scan_summary(nf, nm, ne, nc)}"
            pbar.close()

        if msgs:
            LOGGER.info("\n".join(msgs))
        if nf == 0 and x["labels"]:  # with no valid images, get_labels() raises 'No valid images found' and why
            d = path.parent / path.stem  # labels directory
            m = (
                f"{self.prefix}No labels found in '{d}' for {total} images like '{Path(self.im_files[0]).name}'."
                f"{missing_path_hint(d)} {HELP_URL}"
            )
            if self.augment:  # training requires labels; unlabeled val splits (e.g. COCO test-dev) only warn
                raise ValueError(m)
            LOGGER.warning(m)
        x["hash"] = self.get_cache_hash()
        x["results"] = nf, nm, ne, nc, total
        x["msgs"] = msgs  # warnings
        if x["labels"]:
            save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
        return x

    def get_label_files(self) -> list[str]:
        """Return the companion label files for the dataset's images, storing them on the instance.

        Returns:
            (list[str]): List of label file paths.
        """
        self.label_files = img2label_paths(self.im_files)
        return self.label_files

    def get_cache_hash(self) -> str:
        """Return the hash used to validate a label cache against the current dataset files and scan settings.

        Returns:
            (str): Dataset cache hash.
        """
        # add_polygon_background() class is not a label class, so segment and semantic share one cache
        nc = self.data.get("bg_class_idx") or len(self.data["names"])
        scan_args = (self.use_keypoints, nc, self.data.get("kpt_shape"), self.single_cls)
        return get_hash(self.label_files + self.im_files + [str(scan_args)])

    def scan_summary(self, nf: int, nm: int, ne: int, nc: int) -> str:
        """Return a one-line summary of scan counters for progress bars and cache logs.

        Args:
            nf (int): Number of found images.
            nm (int): Number of missing labels.
            ne (int): Number of empty labels.
            nc (int): Number of corrupt images.

        Returns:
            (str): Scan summary message.
        """
        return f"{nf} images, {nm + ne} backgrounds, {nc} corrupt"

    def verify_args(self) -> tuple:
        """Return the per-image verification function and its argument iterable used by `cache_labels`.

        Returns:
            (tuple): (verify function, zipped argument iterable) for ThreadPool.imap.
        """
        nkpt, ndim = self.data.get("kpt_shape", (0, 0))
        return verify_image_label, zip(
            self.im_files,
            self.label_files,
            repeat(self.prefix),
            repeat(self.use_keypoints),
            repeat(self.data.get("bg_class_idx") or len(self.data["names"])),  # label classes, no semantic background
            repeat(nkpt),
            repeat(ndim),
            repeat(self.single_cls),
        )

    def result_to_label(self, result: list) -> tuple[dict | None, int, int, int, int, str]:
        """Convert one verification result into a label dict and scan counter increments.

        Args:
            result (list): One result from the verification function returned by `verify_args`.

        Returns:
            (tuple): (label dict or None, missing, found, empty, corrupt, message).
        """
        im_file, lb, shape, segments, keypoint, nm_f, nf_f, ne_f, nc_f, msg = result
        label = (
            {
                "im_file": im_file,
                "shape": shape,
                "cls": lb[:, 0:1],  # n, 1
                "bboxes": lb[:, 1:],  # n, 4
                "segments": segments,
                "keypoints": keypoint,
                "normalized": True,
                "bbox_format": "xywh",
            }
            if im_file
            else None
        )
        return label, nm_f, nf_f, ne_f, nc_f, msg

    def verify_labels(self, labels: list[dict], cache_path: Path) -> None:
        """Check that the dataset is all boxes or all segments, removing mixed segments if necessary.

        Args:
            labels (list[dict]): List of label dictionaries.
            cache_path (Path): Path of the dataset cache file, used in warning messages.
        """
        # Check if the dataset is all boxes or all segments
        lengths = ((len(lb["cls"]), len(lb["bboxes"]), len(lb["segments"])) for lb in labels)
        len_cls, len_boxes, len_segments = (sum(x) for x in zip(*lengths))
        if len_segments and len_boxes != len_segments:
            LOGGER.warning(
                f"Box and segment counts should be equal, but got len(segments) = {len_segments}, "
                f"len(boxes) = {len_boxes}. To resolve this only boxes will be used and all segments will be removed. "
                "To avoid this please supply either a detect or segment dataset, not a detect-segment mixed dataset."
            )
            for lb in labels:
                lb["segments"] = []
        if len_cls == 0:
            LOGGER.warning(f"Labels are missing or empty in {cache_path}, training may not work correctly. {HELP_URL}")

    def _load_or_scan_cache(self, cache_path: Path, cache_hash: str) -> tuple[dict, bool]:
        """Load a dataset cache file if it matches the current version and hash, otherwise rescan and rebuild it.

        Args:
            cache_path (Path): Path of the cache file.
            cache_hash (str): Expected hash of the dataset files.

        Returns:
            (tuple): (cache dict, True if a valid existing cache file was loaded).
        """
        try:
            cache, exists = load_dataset_cache_file(cache_path), True  # attempt to load a *.cache file
            assert cache["version"] == DATASET_CACHE_VERSION  # matches current version
            assert cache["hash"] == cache_hash  # identical hash
        except Exception:  # missing, stale, or unreadable (e.g. truncated) cache
            cache, exists = self.cache_labels(cache_path), False  # run cache ops
        return cache, exists

    def get_labels(self) -> list[dict]:
        """Return list of label dictionaries for YOLO training.

        This method loads labels from disk or cache, verifies their integrity, and prepares them for training.

        Returns:
            (list[dict]): List of label dictionaries, each containing information about an image and its annotations.

        Raises:
            RuntimeError: If no valid images are found.
        """
        label_files = self.get_label_files()
        cache_path = Path(label_files[0]).parent.with_suffix(".cache")
        cache, exists = self._load_or_scan_cache(cache_path, self.get_cache_hash())

        # Display cache
        nf, nm, ne, nc, n = cache.pop("results")  # found, missing, empty, corrupt, total
        if exists and LOCAL_RANK in {-1, 0}:
            d = f"Scanning {cache_path}... {self.scan_summary(nf, nm, ne, nc)}"
            TQDM(None, desc=self.prefix + d, total=n, initial=n)  # display results
            if cache["msgs"]:
                LOGGER.info("\n".join(cache["msgs"]))  # display warnings

        # Read cache
        labels = cache["labels"]
        if not labels:
            issues = "\n  ".join(sorted(set(cache["msgs"]))) or "no error details"
            raise RuntimeError(f"No valid images found in {cache_path}.\n  {issues}\n{HELP_URL}")
        [cache.pop(k) for k in ("hash", "version", "msgs")]  # remove items
        self.im_files = [lb["im_file"] for lb in labels]  # update im_files
        self.verify_labels(labels, cache_path)
        return labels

    def build_transforms(self, hyp: IterableSimpleNamespace) -> Compose:
        """Build and append transforms to the list.

        Args:
            hyp (IterableSimpleNamespace): Hyperparameters for transforms.

        Returns:
            (Compose): Composed transforms.
        """
        if self.augment:
            hyp.mosaic = hyp.mosaic if self.augment and not self.rect else 0.0
            hyp.mixup = hyp.mixup if self.augment and not self.rect else 0.0
            hyp.cutmix = hyp.cutmix if self.augment and not self.rect else 0.0
            transforms = v8_transforms(self, self.imgsz, hyp)
        else:
            transforms = Compose([LetterBox(new_shape=self.imgsz, scaleup=False)])
        transforms.append(
            self.format_class(
                bbox_format="xywh",
                normalize=True,
                return_mask=self.use_segments,
                return_keypoint=self.use_keypoints,
                return_obb=self.use_obb,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio,
                mask_overlap=hyp.overlap_mask and self.augment,  # validation scores each object's full mask
                bgr=hyp.bgr if self.augment else 0.0,  # only affect training.
            )
        )
        return transforms

    def close_mosaic(self, hyp: IterableSimpleNamespace) -> None:
        """Disable mosaic, copy_paste, mixup and cutmix augmentations by setting their values to 0.0.

        Args:
            hyp (IterableSimpleNamespace): Hyperparameters for transforms.
        """
        hyp.mosaic = 0.0
        hyp.copy_paste = 0.0
        hyp.mixup = 0.0
        hyp.cutmix = 0.0
        self.transforms = self.build_transforms(hyp)

    def update_labels_info(self, label: dict) -> dict:
        """Update label format for different tasks.

        Args:
            label (dict): Label dictionary containing bboxes, segments, keypoints, etc.

        Returns:
            (dict): Updated label dictionary with instances.

        Notes:
            cls is not with bboxes now, classification and semantic segmentation need an independent cls label
            Can also support classification and semantic segmentation by adding or removing dict keys there.
        """
        bboxes = label.pop("bboxes")
        segments = label.pop("segments", [])
        keypoints = label.pop("keypoints", None)
        bbox_format = label.pop("bbox_format")
        normalized = label.pop("normalized")

        if "tile" in label:
            h, w = label.pop("source_shape")
            x1, y1, x2, y2 = label["tile"]
            bounds = Instances(bboxes.copy(), bbox_format=bbox_format, normalized=normalized)
            bounds.denormalize(w, h)
            bounds.convert_bbox("xyxy")
            keep = ((bounds.bboxes[:, 2:] > (x1, y1)) & (bounds.bboxes[:, :2] < (x2, y2))).all(1)
            bboxes, label["cls"] = bboxes[keep], label["cls"][keep]
            if len(segments):
                segments = [segments[i] for i in np.flatnonzero(keep)]
            if keypoints is not None:
                keypoints = keypoints[keep]

        # NOTE: do NOT resample oriented boxes
        segment_resamples = 1000
        if len(segments) > 0:
            # make sure segments interpolate correctly if original length is greater than segment_resamples
            max_len = max(len(s) for s in segments)
            segment_resamples = (max_len + 1) if segment_resamples < max_len else segment_resamples
            # list[np.array(segment_resamples, 2)] * num_samples
            segments = np.stack(resample_segments(segments, n=segment_resamples), axis=0)
        else:
            segments = np.zeros((0, segment_resamples, 2), dtype=np.float32)
        instances = Instances(bboxes, segments, keypoints, bbox_format=bbox_format, normalized=normalized)
        if "tile" in label:
            instances.denormalize(w, h)
            keep = instances.crop(label["tile"], preserve_obb=False)
            label["cls"], instances = label["cls"][keep], instances[keep]
            h, w = label["ori_shape"]
            instances.normalize(w, h)
        label["instances"] = instances
        return label

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        """Collate data samples into batches.

        Args:
            batch (list[dict]): List of dictionaries containing sample data.

        Returns:
            (dict): Collated batch with stacked tensors.
        """
        new_batch = {}
        batch = [dict(sorted(b.items())) for b in batch]  # make sure the keys are in the same order
        keys = batch[0].keys()
        values = list(zip(*[list(b.values()) for b in batch]))
        for i, k in enumerate(keys):
            value = values[i]
            if k in {"img", "text_feats", "semantic_mask", "sem_masks", "depth"}:
                value = torch.stack(value, 0)
            elif k == "visuals":
                value = torch.nn.utils.rnn.pad_sequence(value, batch_first=True)
            if k in {"masks", "keypoints", "bboxes", "cls", "segments", "obb"}:
                value = torch.cat(value, 0)
            new_batch[k] = value
        if "batch_idx" in new_batch:
            new_batch["batch_idx"] = list(new_batch["batch_idx"])
            for i in range(len(new_batch["batch_idx"])):
                new_batch["batch_idx"][i] += i  # add target image index for build_targets()
            new_batch["batch_idx"] = torch.cat(new_batch["batch_idx"], 0)
        return new_batch
