# models/pose_model.py
import torch
import torch.nn as nn
from models.backbone import PoseBackbone
from models.regression_head import JointRegressionHead

class PoseEstimationModel(nn.Module):
    """Enhanced Pose Estimation with FPN + Spatial Attention."""
    def __init__(self, num_keypoints=17, pretrained=True):
        super(PoseEstimationModel, self).__init__()
        self.backbone = PoseBackbone(pretrained=pretrained)
        self.head = JointRegressionHead(
            in_channels=self.backbone.output_channels,
            num_keypoints=num_keypoints
        )

    def forward(self, x):
        features = self.backbone(x)
        keypoints = self.head(features)
        return keypoints

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

if __name__ == "__main__":
    model = PoseEstimationModel()
    total, trainable = model.count_parameters()
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    x = torch.randn(2, 3, 256, 192)
    out = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")