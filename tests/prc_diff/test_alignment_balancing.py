import torch
import torch.nn.functional as F
from prc_diff.roi import RoiSet
from prc_diff.teacher import pioc_loss


def test_alignment_balances_objects_and_images():
    z = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [1., 0.], [-1., 0.],
                      [1., 0.], [-1., 0.]], requires_grad=True)
    rois = RoiSet(torch.zeros(7, 4), torch.ones(7, dtype=torch.bool),
                  torch.tensor([0, 0, 0, 1, 1, 0, 0]), torch.zeros(7, dtype=torch.long),
                  torch.tensor([0, 0, 0, 0, 0, 1, 1]))
    sim = F.normalize(z, dim=-1) @ F.normalize(z, dim=-1).T
    object0 = torch.stack([1-sim[0, 1], 1-sim[0, 2], 1-sim[1, 2]]).mean()
    object1 = 1-sim[3, 4]
    image1 = 1-sim[5, 6]
    expected_object = ((object0 + object1) / 2 + image1) / 2
    expected_class = torch.stack([1-sim[i, j] for i in range(3) for j in (3, 4)]).mean()
    losses = pioc_loss(z, rois)
    assert torch.allclose(losses["object"], expected_object)
    assert torch.allclose(losses["class"], expected_class)
    losses["total"].backward()
    assert z.grad is not None


def test_class_ignores_images_without_class_pairs():
    z = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [1., 0.], [1., 0.]])
    rois = RoiSet(torch.zeros(5, 4), torch.ones(5, dtype=torch.bool),
                  torch.tensor([0, 1, 0, 1, 1]), torch.zeros(5, dtype=torch.long),
                  torch.tensor([0, 0, 1, 1, 1]))
    # Image 0 has one class pair with loss 1. Image 1 has two with mean 0.
    assert torch.allclose(pioc_loss(z, rois)["class"], torch.tensor(.5))
    rois.gt_indices[0:2] = 0
    assert torch.allclose(pioc_loss(z, rois)["class"], torch.tensor(0.))
