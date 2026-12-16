"""Stage 2 classifiers: ResNet50 + CBAM and baselines (ResNet50, DenseNet121, VGG16)."""

import torch
import torch.nn as nn
from torchvision import models

from src.models.cbam import CBAM


class ResNet50CBAM(nn.Module):
    """Pretrained ResNet50 enhanced with CBAM modules after stages 1-4."""

    def __init__(self, num_classes: int = 3, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base = models.resnet50(weights=weights)

        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool

        self.layer1 = base.layer1
        self.cbam1 = CBAM(256)
        self.layer2 = base.layer2
        self.cbam2 = CBAM(512)
        self.layer3 = base.layer3
        self.cbam3 = CBAM(1024)
        self.layer4 = base.layer4
        self.cbam4 = CBAM(2048)

        self.avgpool = base.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(2048, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.cbam1(self.layer1(x))
        x = self.cbam2(self.layer2(x))
        x = self.cbam3(self.layer3(x))
        x = self.cbam4(self.layer4(x))
        x = torch.flatten(self.avgpool(x), 1)
        return self.classifier(x)


def build_classifier(
    backbone: str,
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Instantiate ResNet50+CBAM or one of the baseline CNN/transfer architectures."""
    name = backbone.strip().lower()

    if name == "resnet50_cbam":
        return ResNet50CBAM(num_classes=num_classes, pretrained=pretrained, dropout=dropout)

    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        return model

    if name == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        return model

    if name == "vgg16":
        weights = models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vgg16_bn(weights=weights)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(
        f"Unknown backbone '{backbone}'. Choose from: resnet50_cbam, resnet50, densenet121, vgg16"
    )


def disable_inplace_relu(module: nn.Module) -> nn.Module:
    """Set all ReLU layers to inplace=False so Grad-CAM++ and SHAP hooks never fail."""
    for child in module.modules():
        if isinstance(child, nn.ReLU) and child.inplace:
            child.inplace = False
    return module


def get_gradcam_target_layer(model: nn.Module, backbone: str) -> nn.Module:
    """Return the final spatial convolutional block for Grad-CAM++ visualization."""
    name = backbone.strip().lower()
    if name == "resnet50_cbam":
        return model.cbam4
    if name == "resnet50":
        return model.layer4[-1]
    if name == "densenet121":
        return model.features.denseblock4
    if name == "vgg16":
        return model.features[-1]
    raise ValueError(f"Unsupported backbone for Grad-CAM++: {backbone}")
