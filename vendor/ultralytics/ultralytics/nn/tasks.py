# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license


import contextlib
import importlib
import pickle
import re
import threading
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ultralytics.nn.modules import (
    C2PSA,
    SPPF,
    C3k2,
    Concat,
    Conv,
    Conv2,
    ConvTranspose,
    Detect,
    DWConv,
    RepConv,
    RepVGGDW,
)
from ultralytics.utils import (
    DEFAULT_CFG_DICT,
    LOGGER,
    SAFE_LOAD,
    SETTINGS,
    WINDOWS,
    YAML,
    IterableSimpleNamespace,
    colorstr,
    emojis,
)
from ultralytics.utils.checks import REMOTE_FILE_PREFIXES, check_file, check_suffix, check_yaml
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss

from ultralytics.utils.ops import make_divisible
from ultralytics.utils.patches import torch_load
from ultralytics.utils.torch_utils import (
    _profile_flops,
    fuse_conv_and_bn,
    fuse_deconv_and_bn,
    get_num_params,
    initialize_weights,
    intersect_dicts,
    is_qat,
    model_info,
    restore_qat,
    scale_img,
    time_sync,
)


class BaseModel(torch.nn.Module):
    """Base class for all YOLO models in the Ultralytics family.

    This class provides common functionality for YOLO models including forward pass handling, model fusion, information
    display, and weight loading capabilities.

    Attributes:
        model (torch.nn.Sequential): The neural network model.
        save (list): List of layer indices to save outputs from.
        stride (torch.Tensor): Model stride values.

    Methods:
        forward: Perform forward pass for training or inference.
        predict: Perform inference on input tensor.
        fuse: Fuse Conv/BatchNorm layers and reparameterize for optimization.
        info: Print model information.
        load: Load weights into the model.
        loss: Compute loss for training.

    Examples:
        Use BaseModel functionality through a subclass
        >>> model = DetectionModel("yolo26n.yaml")
        >>> model.info()  # Display model information
    """

    def forward(self, x, *args, **kwargs):
        """Perform forward pass of the model for either training or inference.

        If x is a dict, calculates and returns the loss for training. Otherwise, returns predictions for inference.

        Args:
            x (torch.Tensor | dict): Input tensor for inference, or dict with image tensor and labels for training.
            *args (Any): Variable length argument list.
            **kwargs (Any): Arbitrary keyword arguments.

        Returns:
            (Any): Loss tuple from `loss()` if x is a dict (training), or network predictions from `predict()`
                (inference).
        """
        if isinstance(x, dict):  # for cases of training and validating while training.
            return self.loss(x, *args, **kwargs)
        return self.predict(x, *args, **kwargs)

    def predict(self, x, profile=False, augment=False, embed=None):
        """Perform a forward pass through the network.

        Args:
            x (torch.Tensor): The input tensor to the model.
            profile (bool): Print the computation time of each layer if True.
            augment (bool): Augment image during prediction.
            embed (list | int, optional): A list of layer indices to return embeddings from, or an int n to return the
                first n Detect head input feature maps (finest first) after the predictions.

        Returns:
            (torch.Tensor | tuple[torch.Tensor, ...]): The last output of the model, per-image embedding vectors if
                `embed` is a list, or the outputs followed by n feature maps if `embed` is an int.
        """
        if augment:
            return self._predict_augment(x, embed if isinstance(embed, int) else None)
        return self._predict_once(x, profile, embed)

    def _predict_once(self, x, profile=False, embed=None):
        """Perform a forward pass through the network.

        Args:
            x (torch.Tensor): The input tensor to the model.
            profile (bool): Print the computation time of each layer if True.
            embed (list | int, optional): A list of layer indices to return embeddings from, or an int n to return the
                first n Detect head input feature maps (finest first) after the predictions.

        Returns:
            (torch.Tensor | tuple[torch.Tensor, ...]): The last output of the model, per-image embedding vectors if
                `embed` is a list, or the outputs followed by n feature maps if `embed` is an int.
        """
        y, dt, embeddings = [], [], []  # outputs
        n = embed if isinstance(embed, int) else 0
        embed = frozenset(range(len(self.model))[i] for i in embed) if embed and not n else {-1}
        max_idx = max(embed)
        for m in self.model:
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if m.i in self.save else None)  # save output
            if m.i in embed:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return (*(x if isinstance(x, tuple) else (x,)), *(y[j] for j in m.f[:n])) if n else x

    def _predict_augment(self, x, embed=None):
        """Perform augmentations on input image x and return augmented inference."""
        LOGGER.warning(
            f"{self.__class__.__name__} does not support 'augment=True' prediction. "
            f"Reverting to single-scale prediction."
        )
        return self._predict_once(x, embed=embed)

    def _profile_one_layer(self, m, x, dt):
        """Profile the computation time and FLOPs of a single layer of the model on a given input.

        Args:
            m (torch.nn.Module): The layer to be profiled.
            x (torch.Tensor): The input data to the layer.
            dt (list): A list to store the computation time of the layer.
        """
        c = m == self.model[-1] and isinstance(x, list)  # is final layer list, copy input as inplace fix
        _, flops = _profile_flops(m, x.copy() if c else x)
        device = next(self.parameters()).device
        t = time_sync(device)
        for _ in range(10):
            m(x.copy() if c else x)
        dt.append((time_sync(device) - t) * 100)
        if m == self.model[0]:
            LOGGER.info(f"{'time (ms)':>10s} {'GFLOPs':>10s} {'params':>10s}  module")
        LOGGER.info(f"{dt[-1]:10.2f} {flops:10.2f} {m.np:10.0f}  {m.type}")
        if c:
            LOGGER.info(f"{sum(dt):10.2f} {'-':>10s} {'-':>10s}  Total")

    def fuse(self, verbose=True, imgsz=640):
        """Fuse Conv/ConvTranspose and BatchNorm layers, and reparameterize RepConv/RepVGGDW for improved efficiency.

        Args:
            verbose (bool): Whether to print model information after fusion.
            imgsz (int | list): Input image size used for FLOPs calculation.

        Returns:
            (BaseModel): The fused model.
        """
        # BN folds into a QAT conv exactly, its per-channel weight range scales along; merged branches and transposed
        # convs have no such rescale for their ranges, so they stay as trained
        skip = (Conv2, ConvTranspose, RepConv, RepVGGDW) if is_qat(self) else ()
        if not self.is_fused():
            for m in self.model.modules():
                if isinstance(m, skip):
                    continue
                if isinstance(m, (Conv, Conv2, DWConv)) and hasattr(m, "bn"):
                    if isinstance(m, Conv2):
                        m.fuse_convs()
                    m.conv = fuse_conv_and_bn(m.conv, m.bn)  # update conv
                    delattr(m, "bn")  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, ConvTranspose) and hasattr(m, "bn"):
                    m.conv_transpose = fuse_deconv_and_bn(m.conv_transpose, m.bn)
                    delattr(m, "bn")  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, RepConv):
                    m.fuse_convs()
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, RepVGGDW):
                    m.fuse()
                    m.forward = m.forward_fuse
                if isinstance(m, Detect):
                    m.fuse()  # remove the unused detection branch
            self.info(verbose=verbose, imgsz=imgsz)

        return self

    def is_fused(self):
        """Return True once fuse() has nothing left to do."""
        return not any(
            (isinstance(m, (Conv, ConvTranspose)) and hasattr(m, "bn"))
            or (isinstance(m, (RepConv, RepVGGDW)) and hasattr(m, "conv1"))
            or (isinstance(m, Detect) and m.cv2 is not None and getattr(m, "one2one_cv2", None) is not None)
            for m in self.modules()
        )

    def info(self, detailed=False, verbose=True, imgsz=640):
        """Print model information.

        Args:
            detailed (bool): If True, prints out detailed information about the model.
            verbose (bool): If True, prints out the model information.
            imgsz (int | list): The size of the image used for computing model information.

        Returns:
            (tuple | None): Number of layers, parameters, gradients, and GFLOPs, or None if `verbose` is False.
        """
        return model_info(self, detailed=detailed, verbose=verbose, imgsz=imgsz)

    def _apply(self, fn):
        """Apply a function to all tensors in the model, including Detect head attributes like stride and anchors.

        Args:
            fn (function): The function to apply to the model.

        Returns:
            (BaseModel): An updated BaseModel object.
        """
        super()._apply(fn)
        m = self.model[-1]  # Detect()
        if isinstance(
            m, Detect
        ):  # includes all Detect subclasses like Segment, Pose, OBB, WorldDetect, YOLOEDetect, YOLOESegment
            m.stride = fn(m.stride)
            m.anchors = fn(m.anchors)
            m.strides = fn(m.strides)
        return self

    def load(self, weights, verbose=True):
        """Load weights into the model.

        A first convolution whose input channel count differs from the source is filled from the source filters, summed
        for a single-channel model. When every tensor transfers, a YAML-built model with placeholder class names takes
        the source model's names.

        Args:
            weights (dict | torch.nn.Module): The pre-trained weights to be loaded.
            verbose (bool, optional): Whether to log the transfer progress.
        """
        model = (weights.get("ema") or weights["model"]) if isinstance(weights, dict) else weights  # ema first
        csd = model.float().state_dict()  # checkpoint state_dict as FP32
        # Detect cls branch width (c3) depends on nc, so rebuild it at the source width to transfer its hidden layers,
        # but only when the head input widths match, since a branch from another model scale cannot run on this neck
        head, src_head = self.model[-1], getattr(model, "model", [None])[-1]
        if (
            isinstance(head, Detect)
            and isinstance(src_head, Detect)
            and not (self.is_fused() or model.is_fused())
            and [m[0].conv.in_channels for m in head.cv2] == [m[0].conv.in_channels for m in src_head.cv2]
        ):
            for attr in ("cv3", "one2one_cv3"):
                dst, src = getattr(head, attr, None), getattr(src_head, attr, None)
                if dst is not None and src is not None and dst[0][-1].in_channels != src[0][-1].in_channels:
                    src = deepcopy(src)
                    for s, d in zip(src, dst):
                        if s[-1].out_channels != d[-1].out_channels:  # new class count
                            s[-1] = nn.Conv2d(s[-1].in_channels, d[-1].out_channels, 1)
                        for sp, dp in zip(s.parameters(), d.parameters()):
                            sp.requires_grad_(dp.requires_grad)
                    setattr(head, attr, src.to(dst[0][-1].weight.device, dst[0][-1].weight.dtype).train(dst.training))
                    head.bias_init()

        # Remap classification head rows by class-name when nc differs (e.g. Obj365 -> COCO fine-tune)
        cls_remapped = self._remap_cls_by_names(csd, model, verbose=verbose)

        updated_csd = intersect_dicts(csd, self.state_dict())  # intersect
        self.load_state_dict(updated_csd, strict=False)  # load
        len_updated_csd = len(updated_csd) + cls_remapped
        first_conv = "model.0.conv.weight"  # hard-coded to yolo models, mostly used to boost multi-channel training
        w, src = self.state_dict().get(first_conv), csd.get(first_conv)
        if first_conv not in updated_csd and w is not None and src is not None and w.shape[2:] == src.shape[2:]:
            c1, c2 = min(len(w), len(src)), min(w.shape[1], src.shape[1])
            w[:c1, :c2] = src[:c1].sum(1, keepdim=True) if c2 == 1 else src[:c1, :c2]  # gray input sums RGB filters
            len_updated_csd += 1
        if len_updated_csd == len(self.state_dict()) and not hasattr(self, "set_classes"):  # World/YOLOE use embeddings
            names = getattr(model, "names", {})
            if getattr(self, "names", None) == {i: str(i) for i in range(len(names))}:  # YAML placeholder names
                self.names = dict(names)
        self.pt_path = getattr(model, "pt_path", None)  # provenance follows the weights selected above
        self.ckpt_max_det = _checkpoint_max_det(weights, model)
        if verbose:
            LOGGER.info(f"Transferred {len_updated_csd}/{len(self.model.state_dict())} items from pretrained weights")
            if getattr(model, "is_fused", lambda: False)() and not self.is_fused():
                LOGGER.warning("Pretrained weights are fused for inference; train from the unfused checkpoint instead.")

    def _remap_cls_by_names(self, csd: dict[str, torch.Tensor], src_model: torch.nn.Module, verbose: bool = True):
        """Remap pretrained classification head rows to current class order by name.

        Copies rows from pretrained cls layers into the current model's state_dict where the destination class name
        matches a source class name (case-insensitive, whitespace-stripped). Useful when fine-tuning across datasets
        with overlapping classes, whether the class counts differ (e.g. Objects365 -> COCO) or match but the class
        order differs. Mutates the destination tensors in-place via state_dict references; matched cls tensors are
        removed from `csd` so the subsequent intersect_dicts skips them.

        Args:
            csd (dict): Pretrained checkpoint state_dict (will be mutated).
            src_model (torch.nn.Module): Pretrained module, used to read `.names` and `.nc`.
            verbose (bool): Log mapping summary.

        Returns:
            (int): Number of cls tensors remapped (counted toward "Transferred" log line).
        """
        src_names = getattr(src_model, "names", None)
        tgt_names = getattr(self, "names", None)
        if not (isinstance(src_names, dict) and isinstance(tgt_names, dict)):
            return 0
        src_nc, tgt_nc = len(src_names), len(tgt_names)

        def _norm(s):
            return str(s).strip().lower()

        # Skip default placeholder names {0:"0", 1:"1", ...} (also catches empty dicts) — nothing to match on
        if any(all(str(k) == str(v) for k, v in n.items()) for n in (src_names, tgt_names)):
            return 0

        src_lookup = {_norm(v): k for k, v in src_names.items()}
        idx = torch.tensor([src_lookup.get(_norm(tgt_names.get(k)), -1) for k in range(tgt_nc)], dtype=torch.long)
        n_match = int((idx >= 0).sum())
        # Skip if nothing matches, or class names already share order and count (intersect_dicts copies directly)
        if n_match == 0 or (src_nc == tgt_nc and torch.equal(idx, torch.arange(tgt_nc))):
            return 0

        valid = idx >= 0
        state_dict = self.state_dict()

        # Only remap class-logit convs, never other tensors that happen to share the class dimension.
        cls_keys = set()
        for name, m in self.named_modules():
            if isinstance(m, Detect):
                branches = {
                    f"{attr}.{i}": seq
                    for attr in ("cv3", "one2one_cv3")
                    for i, seq in enumerate(getattr(m, attr, None) or ())
                }
                branches["proto.semseg"] = getattr(getattr(m, "proto", None), "semseg", None)
            else:
                continue
            for prefix, seq in branches.items():
                if seq is not None and getattr(seq[-1], "out_channels", None) == tgt_nc:
                    cls_keys.update(f"{name}.{prefix}.{len(seq) - 1}.{p}" for p in ("weight", "bias"))

        remapped = 0
        for k in cls_keys & csd.keys():
            v_src, v_tgt = csd[k], state_dict[k]
            if v_src.shape[1:] != v_tgt.shape[1:]:  # cls-conv input width differs across model scales; copy bias only
                continue
            v_tgt[valid] = v_src[idx[valid]].to(v_tgt)
            csd.pop(k)  # prevent intersect_dicts from copying these rows in the wrong (source) order
            remapped += 1
        if verbose and remapped:
            LOGGER.info(f"Remapped {n_match}/{tgt_nc} cls head rows from pretrained weights by class name")
        return remapped

    def loss(self, batch, preds=None):
        """Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Predictions.

        Returns:
            loss (torch.Tensor): Loss tensor for backpropagation.
            loss_items (dict[str, torch.Tensor]): Detached loss components, as returned by the criterion.
        """
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()

        if preds is None:
            preds = self.forward(batch["img"])
        return self.criterion(preds, batch)

    def init_criterion(self):
        """Initialize the loss criterion for the BaseModel."""
        raise NotImplementedError("compute_loss() needs to be implemented by task heads")


def _initialize_yolo_model(model, cfg, ch, nc, verbose):
    """Initialize common YOLO model attributes from a YAML config."""
    model.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)  # cfg dict
    if model.yaml["backbone"][0][2] == "Silence":
        LOGGER.warning(
            "YOLOv9 `Silence` module is deprecated in favor of torch.nn.Identity. "
            "Please delete local *.pt file and re-download the latest model checkpoint."
        )
        model.yaml["backbone"][0][2] = "nn.Identity"

    model.yaml["channels"] = ch  # save channels
    if nc and nc != model.yaml["nc"]:
        LOGGER.info(f"Overriding model.yaml nc={model.yaml['nc']} with nc={nc}")
        model.yaml["nc"] = nc  # override YAML value
    model.model, model.save = parse_model(deepcopy(model.yaml), ch=ch, verbose=verbose)  # model, savelist
    model.names = {i: f"{i}" for i in range(model.yaml["nc"])}  # default names dict
    model.inplace = model.yaml.get("inplace", True)


class DetectionModel(BaseModel):
    """YOLO detection model.

    This class implements the YOLO detection architecture, handling model initialization, forward pass, augmented
    inference, and loss computation for object detection tasks.

    Attributes:
        yaml (dict): Model configuration dictionary.
        model (torch.nn.Sequential): The neural network model.
        save (list): List of layer indices to save outputs from.
        names (dict): Class names dictionary.
        inplace (bool): Whether to use inplace operations.
        end2end (bool): Whether the model uses end-to-end detection.
        stride (torch.Tensor): Model stride values.

    Methods:
        __init__: Initialize the YOLO detection model.
        _predict_augment: Perform augmented inference.
        _descale_pred: De-scale predictions following augmented inference.
        _clip_augmented: Clip YOLO augmented inference tails.
        init_criterion: Initialize the loss criterion.

    Examples:
        Initialize a detection model
        >>> model = DetectionModel("yolo26n.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolo26n.yaml", ch=3, nc=None, verbose=True):
        """Initialize the YOLO detection model with the given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__()
        _initialize_yolo_model(self, cfg, ch, nc, verbose)

        # Build strides
        m = self.model[-1]  # Detect()
        if isinstance(m, Detect):  # includes all Detect subclasses like Segment, Pose, OBB, YOLOEDetect, YOLOESegment
            s = 256  # 2x min stride
            m.inplace = self.inplace

            def _forward(x):
                """Perform a forward pass through the model, handling different Detect subclass types accordingly."""
                output = self.forward(x)
                if "one2many" in output:
                    output = output["one2many"]
                return output["feats"]

            self.model.eval()  # Avoid changing batch statistics until training begins
            m.training = True  # Setting it to True to properly return strides
            m.stride = torch.tensor([s / x.shape[-2] for x in _forward(torch.zeros(1, ch, s, s))])  # forward
            self.stride = m.stride
            self.model.train()  # Set model back to training(default) mode
            m.bias_init()  # only run once
        else:
            self.stride = torch.Tensor([32])  # default stride, e.g., RTDETR

        # Init weights, biases
        initialize_weights(self)
        if verbose:
            self.info()
            LOGGER.info("")

    @property
    def end2end(self):
        """Return whether the model uses end-to-end NMS-free detection."""
        return getattr(self.model[-1], "end2end", False)

    @end2end.setter
    def end2end(self, value):
        """Select the inference head while retaining both branches for training."""
        if isinstance(self.model[-1], Detect):
            self.model[-1].end2end = value

    def set_head_attr(self, **kwargs):
        """Set attributes of the model head (last layer).

        Args:
            **kwargs (Any): Arbitrary keyword arguments representing attributes to set.
        """
        head = self.model[-1]
        for k, v in kwargs.items():
            if not hasattr(head, k):
                LOGGER.warning(f"Head has no attribute '{k}'.")
                continue
            setattr(head, k, v)

    def _predict_augment(self, x, embed=None):
        """Perform augmentations on input image x and return augmented inference and train outputs.

        Args:
            x (torch.Tensor): Input image tensor.
            embed (int, optional): Number of Detect head input feature maps of the unaugmented image to append.

        Returns:
            (tuple): Augmented inference output and None for train output, followed by any `embed` feature maps.
        """
        if getattr(self, "end2end", False) or type(self.model[-1]) is not Detect:
            LOGGER.warning("Model does not support 'augment=True', reverting to single-scale prediction.")
            return self._predict_once(x, embed=embed)
        img_size = x.shape[-2:]  # height, width
        s = [1, 0.83, 0.67]  # scales
        f = [None, 3, None]  # flips (2-ud, 3-lr)
        y, maps = [], []  # outputs
        for si, fi in zip(s, f):
            xi = scale_img(x.flip(fi) if fi else x, si, gs=int(self.stride.max()))
            yi, _, *m = super().predict(xi, embed=None if y else embed)  # forward, the first is the unaugmented image
            maps += m
            yi = self._descale_pred(yi, fi, si, img_size)
            y.append(yi)
        y = self._clip_augmented(y)  # clip augmented tails
        return (torch.cat(y, -1), None, *maps)  # augmented inference, train

    @staticmethod
    def _descale_pred(p, flips, scale, img_size, dim=1):
        """De-scale predictions following augmented inference (inverse operation).

        Args:
            p (torch.Tensor): Predictions tensor.
            flips (int | None): Flip type (None=none, 2=ud, 3=lr).
            scale (float): Scale factor.
            img_size (tuple): Original image size (height, width).
            dim (int): Dimension to split at.

        Returns:
            (torch.Tensor): De-scaled predictions.
        """
        p[:, :4].div_(scale)  # de-scale
        x, y, wh, cls = p.split((1, 1, 2, p.shape[dim] - 4), dim)
        if flips == 2:
            y = img_size[0] - y  # de-flip ud
        elif flips == 3:
            x = img_size[1] - x  # de-flip lr
        return torch.cat((x, y, wh, cls), dim)

    def _clip_augmented(self, y):
        """Clip YOLO augmented inference tails.

        Args:
            y (list[torch.Tensor]): List of detection tensors.

        Returns:
            (list[torch.Tensor]): Clipped detection tensors.
        """
        nl = self.model[-1].nl  # number of detection layers (P3-P5)
        g = sum(4**x for x in range(nl))  # grid points
        e = 1  # exclude layer count
        i = (y[0].shape[-1] // g) * sum(4**x for x in range(e))  # indices
        y[0] = y[0][..., :-i]  # large
        i = (y[-1].shape[-1] // g) * sum(4 ** (nl - 1 - x) for x in range(e))  # indices
        y[-1] = y[-1][..., i:]  # small
        return y

    def init_criterion(self):
        """Initialize the loss criterion for the DetectionModel."""
        return E2ELoss(self) if getattr(self.model[-1], "one2one_cv2", None) is not None else v8DetectionLoss(self)


class Ensemble(torch.nn.ModuleList):
    """Ensemble of models.

    This class allows combining multiple YOLO models into an ensemble for improved performance through model averaging
    or other ensemble techniques.

    Methods:
        __init__: Initialize an ensemble of models.
        forward: Generate predictions from all models in the ensemble.

    Examples:
        Create an ensemble of models
        >>> ensemble = Ensemble()
        >>> ensemble.append(model1)
        >>> ensemble.append(model2)
        >>> results = ensemble(image_tensor)
    """

    def __init__(self):
        """Initialize an ensemble of models."""
        super().__init__()

    def forward(self, x, augment=False, profile=False):
        """Run ensemble forward pass and concatenate predictions from all models.

        Args:
            x (torch.Tensor): Input tensor.
            augment (bool): Whether to augment the input.
            profile (bool): Whether to profile the model.

        Returns:
            y (torch.Tensor): Predictions from all models concatenated along the anchor dimension.
            train_out (None): Always None for ensemble inference.
        """
        y = [module(x, augment=augment, profile=profile)[0] for module in self]
        # y = torch.stack(y).max(0)[0]  # max ensemble
        # y = torch.stack(y).mean(0)  # mean ensemble
        y = torch.cat(y, 2)  # nms ensemble, y shape(B, C, HW*num_models)
        return y, None  # inference, train output


# Functions ------------------------------------------------------------------------------------------------------------


_temporary_modules_lock = threading.RLock()


@contextlib.contextmanager
def temporary_modules(modules=None, attributes=None):
    """Context manager for temporarily adding or modifying modules in Python's module cache (`sys.modules`).

    This function can be used to change the module paths during runtime. It's useful when refactoring code, where you've
    moved a module from one location to another, but you still want to support the old import paths for backwards
    compatibility.

    Args:
        modules (dict, optional): A dictionary mapping old module paths to new module paths.
        attributes (dict, optional): A dictionary mapping old module attributes to new module attributes.

    Examples:
        >>> with temporary_modules({"old.module": "new.module"}, {"old.module.attribute": "new.module.attribute"}):
        ...     import old.module  # this will now import new.module
        ...     from old.module import attribute  # this will now import new.module.attribute

    Notes:
        The changes are only in effect inside the context manager and are undone once the context manager exits.
        Be aware that directly manipulating `sys.modules` can lead to unpredictable results, especially in larger
        applications or libraries. Use this function with caution.
    """
    if modules is None:
        modules = {}
    if attributes is None:
        attributes = {}
    import sys
    from importlib import import_module

    missing = object()
    previous = []  # (module, attribute, prior value) so exiting restores e.g. pathlib.WindowsPath
    previous_modules = []  # (module path, prior value) so existing aliases survive the context
    with _temporary_modules_lock:
        try:
            # Set attributes in sys.modules under their old name
            for old, new in attributes.items():
                old_module, old_attr = old.rsplit(".", 1)
                new_module, new_attr = new.rsplit(".", 1)
                module = import_module(old_module)
                previous.append((module, old_attr, module.__dict__.get(old_attr, missing)))
                setattr(module, old_attr, getattr(import_module(new_module), new_attr))

            # Set modules in sys.modules under their old name
            for old, new in modules.items():
                previous_modules.append((old, sys.modules.get(old, missing)))
                sys.modules[old] = import_module(new)

            yield
        finally:
            # Restore the temporary module paths and attributes
            for old, value in reversed(previous_modules):
                if value is missing:
                    sys.modules.pop(old, None)
                else:
                    sys.modules[old] = value
            for module, attr, value in previous:
                if value is missing:
                    delattr(module, attr)
                else:
                    setattr(module, attr, value)


class _SafeLoad:
    """Opt-in restricted checkpoint loading that reconstructs only known model classes.

    Loading uses `weights_only=True` plus an allow-list of known classes. Enabled per-process by the
    `ULTRALYTICS_SAFE_LOAD` env flag, or per-call by `torch_safe_load(..., safe_only=True)`. Default loading (flag off)
    is unchanged. The globals a restricted load registers stay registered for the process, so they also apply to any
    other `torch.load(weights_only=True)` call made afterwards.
    """

    # Restricted loading needs torch 2.6+: the checkpoint global scan and `(obj, "module.Name")` allow-list aliases.
    # On older torch a restricted load raises: it must never fall back to a standard load.
    SUPPORTED = hasattr(torch.serialization, "get_unsafe_globals_in_checkpoint")
    _registry = None  # {"module.Name": allow-list entry}, built once per process
    _lock = (
        threading.Lock()
    )  # add_safe_globals rebinds a process-global set; held across _build(), so no load may run at import

    @classmethod
    def register(cls, weight):
        """Prepare a `weights_only=True` load by registering the globals a checkpoint needs.

        Globals are registered with `add_safe_globals` for the life of the process, never scoped per load: the
        `safe_globals()` context manager removes its entries from a process-global set on exit, so with concurrent
        loads one thread's exit strips the allow-list out of another thread's in-flight unpickle. Registering only
        the globals a checkpoint references also keeps the restricted unpickler fast — torch rebuilds its lookup from
        the whole registered set on every GLOBAL/NEWOBJ/REDUCE/BUILD opcode, so a 660-entry allow-list nearly doubled
        the load time of a checkpoint that references 20 of them.

        Args:
            weight (str | Path): Path to the checkpoint about to be loaded.
        """
        try:
            needed = torch.serialization.get_unsafe_globals_in_checkpoint(weight)
        except ValueError:  # Not a torch.save() zip archive; torch.load reports the format error, nothing to register
            needed = []
        with cls._lock:
            if cls._registry is None:
                cls._registry = cls._build()
            class_modules = {"ultralytics.nn.distill_model", "ultralytics.utils.loss", "ultralytics.utils.tal"}
            for name in needed:
                module, _, attr = name.rpartition(".")
                if name not in cls._registry and (
                    module in {"torch.nn.modules", "ultralytics.nn.modules", "ultralytics.nn.tasks"}
                    or module.rpartition(".")[0] in {"torch.nn.modules", "ultralytics.nn.modules"}
                    or module in class_modules
                ):
                    obj = getattr(importlib.import_module(module), attr, None)
                    if isinstance(obj, type) and (
                        obj.__module__ == module if module in class_modules else issubclass(obj, nn.Module)
                    ):
                        cls._registry[name] = obj
            entries = [(cls._registry[name], name) for name in needed if name in cls._registry]
            if "numpy.dtype" in needed:
                entries.append(type(np.dtype(np.float64)))  # Built dynamically, absent from the checkpoint global scan.
            if entries:
                torch.serialization.add_safe_globals(entries)

    @staticmethod
    def activation(act):
        """Resolve a model-yaml `activation` spec to a `torch.nn` module instance without `eval()`.

        Accepts only the documented `[torch.]nn.<Class>(literal args)` shape (e.g. `nn.SiLU()`,
        `torch.nn.LeakyReLU(0.1)`) with literal arguments, and rejects anything else.

        Args:
            act (str): Activation spec from the model YAML.

        Returns:
            (torch.nn.Module): The instantiated activation module.

        Raises:
            TypeError: If the spec is not a literal-argument `torch.nn` module call.
        """
        import ast

        try:
            call = ast.parse(act.strip(), mode="eval").body
            assert isinstance(call, ast.Call)
            attrs = []
            node = call.func
            while isinstance(node, ast.Attribute):  # unwind e.g. torch.nn.SiLU -> ["SiLU","nn","torch"]
                attrs.append(node.attr)
                node = node.value
            assert isinstance(node, ast.Name)
            attrs.append(node.id)  # e.g. ["SiLU", "nn"] or ["SiLU", "nn", "torch"]
            assert attrs[1:] in (["nn"], ["nn", "torch"]), "activation must be a torch.nn class"
            klass = getattr(nn, attrs[0])
            assert isinstance(klass, type) and issubclass(klass, nn.Module)
            args = [ast.literal_eval(a) for a in call.args]
            kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
            return klass(*args, **kwargs)
        except Exception as e:
            raise TypeError(
                emojis(f"ERROR ❌️ unsupported activation '{act}', expected a torch.nn module e.g. 'nn.SiLU()'.")
            ) from e

    @classmethod
    def _build(cls):
        """Build the known data globals and legacy aliases; model classes are resolved only when referenced."""
        import enum
        import pathlib

        import ultralytics.utils.loss as ul_loss

        allow = []

        # Non-nn.Module data globals in official checkpoints, incl. the pre-8.0.44 `ultralytics.yolo.utils` path.
        scalar = np.float64(0).__reduce__()[0]
        allow += [np.dtype, (scalar, "numpy.core.multiarray.scalar"), (scalar, "numpy._core.multiarray.scalar")]
        allow.append(IterableSimpleNamespace)
        allow.append((IterableSimpleNamespace, "ultralytics.yolo.utils.IterableSimpleNamespace"))

        # Legacy/cross-platform aliases (pickled paths with no current class namespace), mirroring temporary_modules().
        def _getattr(obj, name):  # ckpts pickle `Detect.forward` and `InterpolationMode.BILINEAR` via getattr
            if isinstance(obj, type) and not name.startswith("__") and issubclass(obj, (nn.Module, enum.Enum)):
                return getattr(obj, name)
            if isinstance(obj, nn.Module) and name in {"forward", "forward_fuse"}:
                return getattr(type(obj), name).__get__(obj)
            raise pickle.UnpicklingError(
                f"unsafe getattr({type(obj).__name__}, {name!r}) blocked during restricted model load"
            )

        allow += [
            (nn.Identity, "ultralytics.nn.modules.block.Silence"),  # YOLOv9e
            (DetectionModel, "ultralytics.nn.tasks.YOLOv10DetectionModel"),  # YOLOv10
            (ul_loss.E2EDetectLoss, "ultralytics.utils.loss.v10DetectLoss"),  # YOLOv10
            (_getattr, "builtins.getattr"),  # non-det YOLOv8, YOLO11 ckpts (restrict to nn.Module attrs)
        ]
        # Map either OS's pickled path to the local class; Python 3.13 pickles name them under `pathlib._local`.
        path = pathlib.WindowsPath if WINDOWS else pathlib.PosixPath
        allow += [(path, f"{m}.{c}") for m in ("pathlib", "pathlib._local") for c in ("PosixPath", "WindowsPath")]
        return {
            (e[1] if isinstance(e, tuple) else f"{e.__module__}.{e.__qualname__}"): (
                e[0] if isinstance(e, tuple) else e
            )
            for e in allow
        }


def torch_safe_load(weight, safe_only=None):
    """Load a PyTorch checkpoint with torch.load(), handling legacy module paths and common load failures.

    A checkpoint that needs a missing third-party module raises a ModuleNotFoundError, and nothing is installed. A
    corrupt cached official asset requested by bare name is re-downloaded once; other unreadable files raise a
    TypeError.

    Args:
        weight (str | Path): The file path of the PyTorch model.
        safe_only (bool, optional): Load with `torch.load(weights_only=True)`, reconstructing only the known
            Ultralytics/torch model classes on the allow-list. Defaults to the `ULTRALYTICS_SAFE_LOAD` environment
            variable (off), so standard usage is unchanged; set the env to opt in.

    Returns:
        ckpt (dict): The loaded model checkpoint.
        file (str): The loaded filename.

    Examples:
        >>> from ultralytics.nn.tasks import torch_safe_load
        >>> ckpt, file = torch_safe_load("path/to/best.pt", safe_only=True)
    """
    from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES, attempt_download_asset

    if safe_only is None:
        safe_only = SAFE_LOAD
    if safe_only and not _SafeLoad.SUPPORTED:
        raise RuntimeError(f"Safe checkpoint loading requires torch>=2.6, but torch=={torch.__version__} is installed.")
    check_suffix(file=weight, suffix=".pt")
    file = attempt_download_asset(weight)  # search online if missing locally

    def _load():
        with temporary_modules(
            modules={
                "ultralytics.yolo.utils": "ultralytics.utils",
                "ultralytics.yolo.v8": "ultralytics.models.yolo",
                "ultralytics.yolo.data": "ultralytics.data",
            },
            attributes={
                "ultralytics.nn.modules.block.Silence": "torch.nn.Identity",  # YOLOv9e
                "ultralytics.nn.tasks.YOLOv10DetectionModel": "ultralytics.nn.tasks.DetectionModel",  # YOLOv10
                "ultralytics.utils.loss.v10DetectLoss": "ultralytics.utils.loss.E2EDetectLoss",  # YOLOv10
                # resolve cross-platform pathlib pickle incompatibility
                **(
                    {"pathlib.PosixPath": "pathlib.WindowsPath"}
                    if WINDOWS
                    else {"pathlib.WindowsPath": "pathlib.PosixPath"}
                ),
            },
        ):
            if safe_only:
                _SafeLoad.register(file)  # weights_only load against the known-class allow-list
                return torch_load(file, map_location="cpu", weights_only=True)
            return torch_load(file, map_location="cpu")

    # weights_only=True raises on a TorchScript archive; the default path returns a ScriptModule instead.
    torchscript_error = emojis(
        f"ERROR ❌️ {weight} is a TorchScript archive, not an Ultralytics PyTorch checkpoint.\n"
        f"Load the original .pt weights, or export again with format='torchscript' and load that file directly."
    )

    try:
        ckpt = _load()

    except (RuntimeError, EOFError, pickle.UnpicklingError) as e:
        # An unreadable file reaches the loader as one of three internal errors depending on how it is damaged:
        # RuntimeError for a truncated zip, EOFError for an empty one, UnpicklingError for bytes that are not a
        # pickle at all (an image or archive renamed .pt). They are one user-facing condition, so they share one
        # handler and one message.
        if isinstance(e, RuntimeError) and "TorchScript archive" in str(e):
            raise TypeError(torchscript_error) from e
        if isinstance(e, RuntimeError) and "PytorchStreamReader" not in str(e):
            raise  # an unrelated RuntimeError is a real failure, not a damaged file
        if safe_only and isinstance(e, pickle.UnpicklingError):
            # weights_only=True refused a global outside the allow-list: a format problem, not a damaged file
            raise TypeError(
                emojis(
                    f"ERROR ❌️ {weight} references types outside the supported Ultralytics checkpoint format. "
                    f"Use an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
                )
            ) from e
        # Recover only a corrupt cached official asset requested by bare name; never touch user-supplied paths.
        name = Path(str(weight)).name
        if str(weight) != name or name not in GITHUB_ASSETS_NAMES:
            raise TypeError(
                emojis(
                    f"ERROR ❌️ {weight} is not a loadable checkpoint — the file is empty, truncated or corrupted "
                    f"({type(e).__name__}: {e}).\nRecommended fixes are to re-download or re-export the file, or to "
                    f"run a command with an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
                )
            ) from e
        LOGGER.warning(f"Corrupt cache {file}, re-downloading {weight}...")
        Path(file).unlink(missing_ok=True)
        file = attempt_download_asset(weight)
        ckpt = _load()

    except ModuleNotFoundError as e:  # e.name is missing module name
        if e.name in {"models", "models.yolo", "models.common", "models.experimental"}:
            raise TypeError(
                emojis(
                    f"ERROR ❌️ {weight} appears to be an Ultralytics YOLOv5 model originally trained "
                    f"with https://github.com/ultralytics/yolov5. This model is NOT forwards compatible with "
                    f"YOLOv8 at https://github.com/ultralytics/ultralytics."
                    f"\nRecommended fixes are to train a new model using the latest 'ultralytics' package or to "
                    f"run a command with an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
                )
            ) from e
        elif e.name == "numpy._core":
            raise ModuleNotFoundError(
                emojis(
                    f"ERROR ❌️ {weight} requires numpy>=1.26.1, however numpy=={__import__('numpy').__version__} is installed."
                )
            ) from e
        elif e.name and e.name.startswith("ultralytics."):
            raise ModuleNotFoundError(
                emojis(
                    f"ERROR ❌️ {weight} requires missing Ultralytics module '{e.name}'. "
                    "Train a new model using the latest 'ultralytics' package or run a command with an official "
                    "Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
                )
            ) from e
        elif e.name == "omegaconf":
            raise ModuleNotFoundError(
                emojis(
                    f"ERROR ❌️ {weight} was saved by an early YOLOv8 release (ultralytics<=8.0.11) and needs "
                    "'omegaconf' to load. Install it in this environment with 'python -m pip install omegaconf'."
                )
            ) from e
        raise

    if isinstance(ckpt, torch.jit.ScriptModule):
        raise TypeError(torchscript_error)  # default path: torch.load dispatched to torch.jit.load and succeeded

    if not isinstance(ckpt, dict):
        # File is likely a YOLO instance saved with i.e. torch.save(model, "saved_model.pt")
        LOGGER.warning(
            f"The file '{weight}' appears to be improperly saved or formatted. "
            f"For optimal results, use model.save('filename.pt') to correctly save YOLO models."
        )
        ckpt = {"model": ckpt.model}

    return ckpt, file


def _checkpoint_max_det(weights, model):
    """Prefer the latest training limit and preserve it across module transfers without training arguments."""
    args = weights.get("train_args", {}) if isinstance(weights, dict) else {}
    return args.get("max_det", getattr(model, "ckpt_max_det", None))


def load_checkpoint(weight, device=None, inplace=True, fuse=False):
    """Load single model weights.

    Args:
        weight (str | Path): Model weight path.
        device (torch.device, optional): Device to load model to.
        inplace (bool): Whether to do inplace operations.
        fuse (bool): Whether to fuse model.

    Returns:
        model (torch.nn.Module): Loaded FP32 model in eval mode.
        ckpt (dict): Model checkpoint dictionary.
    """
    if str(weight).lower().startswith(REMOTE_FILE_PREFIXES):
        weight = check_file(weight, download_dir=SETTINGS["weights_dir"])
    ckpt, weight = torch_safe_load(weight)  # load ckpt
    args = {**DEFAULT_CFG_DICT, **(ckpt.get("train_args", {}))}  # combine model and default args, preferring model args
    candidate = ckpt.get("ema") or ckpt.get("model")
    if not isinstance(candidate, torch.nn.Module):
        raise TypeError(
            emojis(
                f"ERROR ❌️ {weight} references types outside the supported Ultralytics checkpoint format. "
                f"Use an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
            )
        )
    if hasattr(candidate, "student_model"):  # mid-run distillation checkpoint: load its student
        candidate._remove_feature_hooks()
        candidate = candidate.student_model
    model = candidate.float()  # FP32 model
    if ckpt.get("modelopt"):  # QAT checkpoint: re-apply the fake-quantization it learned
        restore_qat(model, ckpt["modelopt"])

    # Model compatibility updates
    model.args = args  # attach args to model
    model.ckpt_max_det = _checkpoint_max_det(ckpt, model)  # prediction mutates the head limit
    model.pt_path = str(weight)  # attach *.pt file path to model as string (avoids WindowsPath pickle issues)
    model.task = getattr(model, "task", guess_model_task(model))
    if not hasattr(model, "stride"):
        model.stride = torch.tensor([32.0])

    model = (model.fuse() if fuse and hasattr(model, "fuse") else model).eval().to(device)  # model in eval mode

    # Module updates
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = inplace
        elif isinstance(m, torch.nn.Upsample) and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None  # torch 1.11.0 compatibility

    # Return model and ckpt
    return model, ckpt


def parse_model(d, ch, verbose=True):
    """Parse a YOLO model.yaml dictionary into a PyTorch model.

    Args:
        d (dict): Model dictionary.
        ch (int): Input channels.
        verbose (bool): Whether to print model details.

    Returns:
        model (torch.nn.Sequential): PyTorch model.
        save (list): Sorted list of layer indices whose outputs need to be saved.
    """
    import ast

    # Args
    legacy = True  # backward compatibility for v3/v5/v8/v9 models
    max_channels = float("inf")
    nc, act, scales, end2end = (d.get(x) for x in ("nc", "activation", "scales", "end2end"))
    reg_max = d.get("reg_max", 16)
    depth, width, kpt_shape = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
    scale = d.get("scale")
    if scales:
        if not scale:
            scale = next(iter(scales.keys()))
            LOGGER.warning(f"no model scale passed. Assuming scale='{scale}'.")
        depth, width, max_channels = scales[scale]

    default_act = Conv.default_act  # restore before returning: Conv.default_act is process-wide state
    if act:
        Conv.default_act = _SafeLoad.activation(act)  # redefine default activation, i.e. Conv.default_act = nn.SiLU()
        if verbose:
            LOGGER.info(f"{colorstr('activation:')} {act}")  # print

    if verbose:
        LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")
    ch = [ch]
    layers, save, c2 = [], [], ch[-1]  # layers, savelist, ch out
    base_modules = {Conv, C3k2, SPPF, C2PSA}
    repeat_modules = {C3k2, C2PSA}
    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):  # from, number, module, args
        m = (
            getattr(torch.nn, m[3:])
            if m.startswith("nn.")
            else getattr(__import__("torchvision").ops, m[16:])
            if m.startswith("torchvision.ops.")
            else globals()[m]
        )  # get module
        if not (isinstance(m, type) and issubclass(m, torch.nn.Module)):
            raise TypeError(emojis(f"ERROR ❌️ module '{m}' is not a permitted model layer."))
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    args[j] = locals()[a] if a in locals() else ast.literal_eval(a)
        n = n_ = max(round(n * depth), 1) if n > 1 else n  # depth gain
        if m in base_modules:
            c1, c2 = ch[f], make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
            if m in repeat_modules:
                args.insert(2, n)
                n = 1
            if m is C3k2:
                legacy = False
                if scale in {"m", "l", "x"}:
                    args[3:4] = [True]
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m is Detect:
            args.extend([reg_max, end2end, [ch[x] for x in f]])
            m.legacy = legacy
        else:
            c2 = ch[f]

        m_ = torch.nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)  # module
        if m is SPPF and len(args) <= 3:  # Legacy YAML rows predate the unactivated YOLO26 SPPF.
            for block in m_ if n > 1 else [m_]:
                block.cv1.act = Conv.default_act
        t = str(m)[8:-2].replace("__main__.", "")  # module type
        m_.np = get_num_params(m_)
        m_.i, m_.f, m_.type = i, f, t  # attach index, 'from' index, type
        if verbose:
            LOGGER.info(f"{i:>3}{f!s:>20}{n_:>3}{m_.np:10.0f}  {t:<45}{args!s:<30}")  # print
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    Conv.default_act = default_act
    return torch.nn.Sequential(*layers), sorted(save)


def yaml_model_load(path):
    """Load a YOLO model from a YAML file.

    Args:
        path (str | Path): Path to the YAML file.

    Returns:
        (dict): Model dictionary.
    """
    path = Path(path)
    if path.stem in (f"yolov{d}{x}6" for x in "nsmlx" for d in (5, 8)):
        new_stem = re.sub(r"(\d+)([nslmx])6(.+)?$", r"\1\2-p6\3", path.stem)
        LOGGER.warning(f"Ultralytics YOLO P6 models now use -p6 suffix. Renaming {path.stem} to {new_stem}.")
        path = path.with_name(new_stem + path.suffix)

    unified_path = re.sub(r"(\d+)([nslmx])(.+)?$", r"\1\3", str(path))  # i.e. yolov8x.yaml -> yolov8.yaml
    yaml_file = check_yaml(path, hard=False) or check_yaml(unified_path)
    d = YAML.load(yaml_file)  # model dict
    d["scale"] = guess_model_scale(path)
    d["yaml_file"] = str(path)
    return d


def guess_model_scale(model_path):
    """Extract the size character n, s, m, l, or x of the model's scale from the model path.

    Args:
        model_path (str | Path): The path to the YOLO model's YAML file.

    Returns:
        (str): The size character of the model's scale (n, s, m, l, or x), or empty string if not found.
    """
    try:
        return re.search(r"yolo(e-)?[v]?\d+([nslmx])", Path(model_path).stem).group(2)
    except AttributeError:
        return ""


def guess_model_task(model):
    """Guess the task of a PyTorch model from its architecture or configuration.

    Args:
        model (torch.nn.Module | dict | str | Path): PyTorch model, model configuration dict, or model file path.

    Returns:
        (str | None): The detection task when recognized.
    """

    if isinstance(model, dict):
        head = model["head"][-1][-2]
        return "detect" if head == "Detect" else None
    if isinstance(model, torch.nn.Module):
        for m in reversed(list(model.modules())):
            if type(m) is Detect:
                return "detect"
        return None
    if isinstance(model, (str, Path)):
        from ultralytics.nn.backends.base import BaseBackend

        return BaseBackend.read_metadata(model).get("task", "detect")
    return None
