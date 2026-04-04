# models/regression_head.py
import torch
import torch.nn as nn

class JointRegressionHead(nn.Module):
    """Enhanced regression head with spatial attention and residual blocks."""
    def __init__(self, in_channels=256, num_keypoints=17, hidden_dim=1024):
        super(JointRegressionHead, self).__init__()
        self.num_keypoints = num_keypoints
        
        # Spatial attention - learn where to look
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_keypoints, 1),
            nn.Sigmoid()
        )
        
        # Per-keypoint feature extraction
        self.keypoint_conv = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # Coordinate regression with residual connections
        self.regressor = nn.Sequential(
            nn.Linear(256 + in_channels, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_keypoints * 2),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Spatial attention
        attn = self.attention(x)  # (B, 17, H, W)
        
        # Enhanced features
        feat = self.keypoint_conv(x)  # (B, 256, H, W)
        
        # Attend and pool
        attended = feat * attn.mean(dim=1, keepdim=True)  # (B, 256, H, W)
        pooled_attn = self.gap(attended).flatten(1)  # (B, 256)
        pooled_orig = self.gap(x).flatten(1)  # (B, in_channels)
        
        # Combine original + attended features
        combined = torch.cat([pooled_attn, pooled_orig], dim=1)
        
        # Predict keypoints
        out = self.regressor(combined)
        out = out.view(-1, self.num_keypoints, 2)
        return out

if __name__ == "__main__":
    head = JointRegressionHead(in_channels=256)
    x = torch.randn(2, 256, 32, 24)
    out = head(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")