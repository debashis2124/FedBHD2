import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """MPS-safe CNN for 28x28 grayscale/RGB datasets."""
    def __init__(self, in_channels=1, num_classes=10, input_hw=28):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.25)
        pooled_hw = input_hw // 4
        self.fc1 = nn.Linear(64 * pooled_hw * pooled_hw, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


class TabularMLP(nn.Module):
    """LayerNorm MLP for CICIoV2024; avoids BatchNorm state issues in FL."""
    def __init__(self, input_dim=9, num_classes=6):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.ln1 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 64)
        self.ln2 = nn.LayerNorm(64)
        self.dropout = nn.Dropout(0.20)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.dropout(F.relu(self.ln1(self.fc1(x))))
        x = self.dropout(F.relu(self.ln2(self.fc2(x))))
        return self.fc3(x)


def build_model(dataset: str, model_meta=None):
    ds = dataset.lower().replace("-", "").replace("_", "")
    model_meta = model_meta or {}
    if ds in {"mnist", "fashionmnist", "fmnist"}:
        return SmallCNN(in_channels=1, num_classes=10, input_hw=28)
    if ds == "pathmnist":
        return SmallCNN(
            in_channels=int(model_meta.get("in_channels", 3)),
            num_classes=int(model_meta.get("num_classes", 9)),
            input_hw=int(model_meta.get("input_hw", 28)),
        )
    if ds in {"ciciov", "ciciov2024", "ciciov24"}:
        return TabularMLP(
            input_dim=int(model_meta.get("input_dim", 9)),
            num_classes=int(model_meta.get("num_classes", 6)),
        )
    raise ValueError(f"Unsupported dataset: {dataset}")
