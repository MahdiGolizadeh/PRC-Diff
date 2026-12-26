import pytest
import torch
from torchvision.ops import roi_align

from prc_diff.yolo_kd import YoloAdapter, aligned_roi_features, validate_pyramid


def test_adapter_shapes_and_gradients():
    features = [torch.randn(2, c, 128//s, 192//s, requires_grad=True)
                for c, s in zip((64, 128, 256), (8, 16, 32))]
    rois = torch.tensor([[0., 2.5, 4., 42., 50.], [1., 0., 0., 190., 125.]])
    adapter = YoloAdapter((64, 128, 256))
    pyramid, pooled, embedding = adapter(features, rois, [(128, 192)] * 2)
    assert [tuple(x.shape) for x in pyramid] == [
        (2, 256, 32, 48), (2, 256, 16, 24), (2, 256, 8, 12), (2, 256, 4, 6)]
    assert pooled.shape == (2, 256, 7, 7)
    assert embedding.shape == (2, 128)
    embedding.sum().backward()
    assert adapter.p2.weight.grad is not None
    assert features[0].grad is not None


def test_roi_alignment_and_shape_errors():
    pyramid = [torch.randn(1, 256, 128//s, 192//s) for s in (4, 8, 16, 32)]
    rois = torch.tensor([[0., 2.5, 4., 42., 50.]])
    expected = roi_align(pyramid[0], rois, 7, spatial_scale=.25, sampling_ratio=0, aligned=True)
    torch.testing.assert_close(aligned_roi_features(pyramid, rois), expected)
    assert aligned_roi_features(pyramid, rois[:0]).shape == (0, 256, 7, 7)
    with pytest.raises(ValueError, match="P2"):
        validate_pyramid([pyramid[1], *pyramid[1:]], [(128, 192)], "teacher")
