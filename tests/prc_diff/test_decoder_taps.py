import sys
from types import SimpleNamespace

import torch
from torch import nn
from prc_diff.diffusion import SD15FeatureExtractor
from prc_diff.aggregation import FeatureAggregation
from prc_diff.stage1 import Stage1TrainableModel


class Transformer(nn.Module):
    def forward(self, x):
        return x + 10


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([Transformer()])

    def forward(self, x):
        return self.transformer_blocks[0](x.flatten(2).transpose(1, 2))


class Block(nn.Module):
    def __init__(self, channels, attention):
        super().__init__()
        self.resnets = nn.ModuleList()
        for _ in range(3):
            res = nn.Module()
            res.conv2 = nn.Conv2d(channels, channels, 1)
            self.resnets.append(res)
        if attention:
            self.attentions = nn.ModuleList([Attention() for _ in range(3)])


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_blocks = nn.ModuleList([Block(c, i > 0) for i, c in enumerate((4, 4, 2, 1))])

    def forward(self, x, timestep, encoder_hidden_states):
        for block, size in zip(self.up_blocks, (2, 4, 8, 8)):
            channels = block.resnets[0].conv2.in_channels
            value = torch.ones(len(x), channels, size, size)
            for j, res in enumerate(block.resnets):
                result = res.conv2(value)
                if hasattr(block, "attentions"):
                    block.attentions[j](result)


def test_internal_decoder_taps(monkeypatch):
    pipe = SimpleNamespace(vae=nn.Linear(1, 1), text_encoder=nn.Identity(), unet=UNet(),
                           tokenizer=lambda *a, **k: SimpleNamespace(input_ids=torch.zeros(1, 2)),
                           scheduler=None)
    class Tokenizer:
        model_max_length = 2
        def __call__(self, *a, **k):
            return SimpleNamespace(input_ids=torch.zeros(1, 2))
    pipe.tokenizer = Tokenizer()
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(
        StableDiffusionPipeline=SimpleNamespace(from_pretrained=lambda *a, **k: pipe)))
    extractor = SD15FeatureExtractor(device="cpu")
    features = extractor.extract(torch.zeros(1, 4, 8, 8), 100, "")
    assert [tuple(x.shape) for x in features.values()] == [
        (1, 12, 2, 2), (1, 24, 4, 4), (1, 12, 8, 8), (1, 6, 8, 8)]
    for level in range(1, 4):
        feature = features[f"L{level}"]
        c = feature.shape[1] // 6
        assert torch.allclose(feature[:, 3*c:], feature[:, :3*c] + 10)
    extractor.close()
    assert not extractor._handles


def test_teacher_pyramid_passes_through_trainable_neck():
    detector = nn.Module()
    detector.backbone = nn.Identity()
    detector.neck = nn.ModuleList([nn.Conv2d(8, 8, 1) for _ in range(4)])
    class Neck(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = layers
        def forward(self, xs):
            return tuple(layer(x) for layer, x in zip(self.layers, xs))
    detector.neck = Neck(detector.neck)
    detector.rpn_head = nn.Identity()
    detector.roi_head = nn.Identity()
    model = Stage1TrainableModel(FeatureAggregation([2, 2, 2, 2], 8), detector)
    features = [torch.randn(1, 2, s, s) for s in (2, 4, 8, 16)]
    pyramid = model.extract_pyramid(features)
    assert [x.shape[-1] for x in pyramid] == [32, 16, 8, 4]
    sum(x.mean() for x in pyramid).backward()
    assert all(p.grad is not None for p in detector.neck.parameters())
