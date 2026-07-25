"""
models.py
---------
Defines:
  - TeacherModel: a larger network (ResNet50 backbone, pretrained on
    ImageNet, fine-tuned on the pumpkin leaf dataset). This is the
    high-accuracy but heavier model.
  - StudentModel: a small custom CNN trained via knowledge distillation
    to mimic the teacher's behaviour, intended to be light enough for
    fast inference in the web app.
"""

import torch
import torch.nn as nn
import timm
import config

import torch
import torch.nn as nn
from torchvision import models
import config

class TeacherModel(nn.Module):
    """ResNet50 backbone with a new classification head."""
    def __init__(self, num_classes=len(config.CLASS_NAMES), pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes)
        )
        self.backbone = backbone

    def forward(self, x):
        return self.backbone(x)


class StudentModel(nn.Module):
    """
    Small custom CNN (~1-2M params) used as the distillation target.
    Designed to be fast enough for CPU inference in a web server.
    """

    def __init__(self, num_classes=len(config.CLASS_NAMES)):
        super().__init__()

        def conv_block(in_ch, out_ch, pool=True):
            layers = [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            conv_block(3, 32),      # 224 -> 112
            conv_block(32, 64),     # 112 -> 56
            conv_block(64, 128),    # 56  -> 28
            conv_block(128, 128),   # 28  -> 14
            conv_block(128, 256),   # 14  -> 7
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    t = TeacherModel(pretrained=False)
    s = StudentModel()
    print(f"Teacher params: {count_parameters(t):,}")
    print(f"Student params: {count_parameters(s):,}")
    x = torch.randn(2, 3, config.IMG_SIZE, config.IMG_SIZE)
    print("Teacher out:", t(x).shape)
    print("Student out:", s(x).shape)
