# helper_lib/model.py
from __future__ import annotations
import torch
import torch.nn as nn

# ------------------------ FCNN ------------------------
class FCNN(nn.Module):
    """
    Fully-connected network. Uses LazyLinear to auto-infer input features
    from whatever image size/channels you pass (MNIST or CIFAR-10).
    """
    def __init__(self, hidden: int = 256, num_classes: int = 10, p_drop: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.LazyLinear(hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden, num_classes)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# ------------------------ CNN ------------------------
class CNN(nn.Module):
    """
    Small CNN that works for 1-channel (MNIST) or 3-channel (CIFAR-10).
    AdaptiveAvgPool2d(4,4) fixes the spatial size before the linear head (no shape math headaches).
    """
    def __init__(self, in_channels: int = 1, num_classes: int = 10, p_drop: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
            nn.MaxPool2d(2),          # 28->14 or 32->16
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(),
            nn.MaxPool2d(2),          # 14->7 or 16->8
        )
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))  # -> (128,4,4) regardless of input size
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(256, num_classes),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return self.classifier(x)

# ------------------------ Enhanced CNN (optional) ------------------------
class EnhancedCNN(nn.Module):
    """
    Slightly deeper CNN with BatchNorm; still uses AdaptiveAvgPool2d to keep FC size stable.
    """
    def __init__(self, in_channels: int = 1, num_classes: int = 10, p_drop: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(256, num_classes),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return self.classifier(x)
# ------------------------ CNN64 (optional) ------------------------
class CNN64(nn.Module):
    """
    CNN for 3x64x64 inputs (CIFAR-10 resized to 64).
    """
    def __init__(self, num_classes: int = 10, p_drop: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(),
            nn.MaxPool2d(2),  # 64 -> 32

            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(),
            nn.MaxPool2d(2),  # 32 -> 16

            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(128,128, 3, 1, 1), nn.ReLU(),
            nn.MaxPool2d(2),  # 16 -> 8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*8*8, 256), nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
# ------------------------ SpecCNN (optional) ------------------------
import torch
import torch.nn as nn

class SpecCNN(nn.Module):
    """
    Assignment-spec CNN:
    64x64x3 -> [Conv16 3x3 s1 p1, ReLU, MaxPool2] -> [Conv32 3x3 s1 p1, ReLU, MaxPool2]
    -> Flatten -> FC100 -> ReLU -> FC10
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 64 -> 32
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 32 -> 16
        )
        # After two pools: (C=32, H=W=16) => 32*16*16 = 8192
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 100), nn.ReLU(),
            nn.Linear(100, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)

# ------------------------ Factory ------------------------
def get_model(name: str, dataset: str = "mnist"):
    """
    Return a model by name.
      - FCNN, CNN, EnhancedCNN respect `dataset` for input channels (1 for MNIST, 3 for CIFAR-10).
      - CNN64 is a fixed 3-channel model for 64x64 RGB inputs (e.g., CIFAR-10 resized to 64).
    """
    n = name.lower()
    in_ch = 1 if dataset.lower() == "mnist" else 3

    if n == "fcnn":
        return FCNN()  # LazyLinear inside FCNN will infer features
    if n == "cnn":
        return CNN(in_channels=in_ch)
    if n == "enhancedcnn":
        return EnhancedCNN(in_channels=in_ch)
    if n == "cnn64":
        return CNN64()  # fixed 3-channel model for 64x64
    if n == "speccnn":
        return SpecCNN()

    raise ValueError("Unknown model name. Use 'FCNN' | 'CNN' | 'EnhancedCNN' | 'CNN64'| 'SpecCNN'.")

