# models/backbone.py
import torch
import torch.nn as nn
from torchvision import models

class PoseBackbone(nn.Module):
    """Enhanced ResNet-50 backbone with multi-scale features."""
    def __init__(self, pretrained=True):
        super(PoseBackbone, self).__init__()
        resnet = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT if pretrained else None
        )
        
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1  # 256 channels
        self.layer2 = resnet.layer2  # 512 channels
        self.layer3 = resnet.layer3  # 1024 channels
        self.layer4 = resnet.layer4  # 2048 channels
        
        # Feature Pyramid Network - fuse multi-scale features
        self.lateral4 = nn.Conv2d(2048, 256, 1)
        self.lateral3 = nn.Conv2d(1024, 256, 1)
        self.lateral2 = nn.Conv2d(512, 256, 1)
        
        self.smooth4 = nn.Conv2d(256, 256, 3, padding=1)
        self.smooth3 = nn.Conv2d(256, 256, 3, padding=1)
        self.smooth2 = nn.Conv2d(256, 256, 3, padding=1)
        
        self.output_channels = 256
    
    def forward(self, x):
        c1 = self.layer0(x)
        c2 = self.layer1(c1)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        
        # Top-down pathway
        p5 = self.lateral4(c5)
        p4 = self.lateral3(c4) + nn.functional.interpolate(p5, size=c4.shape[2:], mode='nearest')
        p3 = self.lateral2(c3) + nn.functional.interpolate(p4, size=c3.shape[2:], mode='nearest')
        
        p5 = self.smooth4(p5)
        p4 = self.smooth3(p4)
        p3 = self.smooth2(p3)
        
        # Combine all scales
        target_size = p3.shape[2:]
        combined = p3 + nn.functional.interpolate(p4, size=target_size, mode='nearest') + \
                   nn.functional.interpolate(p5, size=target_size, mode='nearest')
        
        return combined

if __name__ == "__main__":
    model = PoseBackbone()
    x = torch.randn(1, 3, 256, 192)
    out = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")
    print(f"Channels: {model.output_channels}")