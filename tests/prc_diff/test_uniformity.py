import math
import torch
import torch.nn.functional as F
from prc_diff.roi import RoiSet
from prc_diff.teacher import uniformity_loss


def test_balanced_uniformity_per_image():
    z = F.normalize(torch.tensor([[1., 0.], [0., 1.], [1., 0.], [1., 1.],
                                  [-1., 0.], [0., -1.]], requires_grad=True), dim=-1)
    sim = z @ z.T
    rois = RoiSet(torch.zeros(6, 4), torch.tensor([1, 1, 0, 0, 1, 0], dtype=torch.bool),
                  torch.arange(6), torch.tensor([0, 1, -1, -1, 0, -1]),
                  torch.tensor([0, 0, 0, 0, 1, 1]))
    kernel = torch.exp(-2 * (1 - sim))
    ff = kernel[0, 1]
    fb = torch.stack([kernel[i, j] for i in (0, 1) for j in (2, 3)]).mean()
    expected = (torch.log((ff + fb) / 2) + torch.log(kernel[4, 5])) / 2
    actual = uniformity_loss(sim, rois)
    assert torch.allclose(actual, expected)
    actual.backward()


def test_uniformity_without_negatives():
    sim = torch.eye(2, requires_grad=True)
    rois = RoiSet(torch.zeros(2, 4), torch.ones(2, dtype=torch.bool),
                  torch.arange(2), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long))
    loss = uniformity_loss(sim, rois)
    assert loss.item() == 0
    loss.backward()
