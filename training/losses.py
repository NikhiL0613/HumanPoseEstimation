# training/losses.py
import torch
import torch.nn as nn

class KeypointLoss(nn.Module):
    """Smooth L1 loss for visible keypoints only."""
    def __init__(self):
        super(KeypointLoss, self).__init__()
        self.smooth_l1 = nn.SmoothL1Loss(reduction='none')

    def forward(self, pred, target, visibility):
        loss = self.smooth_l1(pred, target)
        loss = loss.mean(dim=-1)
        loss = loss * visibility
        num_visible = visibility.sum() + 1e-6
        loss = loss.sum() / num_visible
        return loss