from __future__ import annotations

import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_SPECS: list[dict[str, Any]] = [
    {
        "id": "resnet18",
        "name": "ResNet-18",
        "checkpoint": "resnet18_best_model.pth",
        "architecture": "resnet18",
        "confusion_matrices": {
            "all": "resnet18_confusion_matrix.png",
            "nmnist": "resnet18_nmnist_confusion_matrix.png",
            "svhn": "resnet18_svhn_confusion_matrix.png",
        },
    },
    {
        "id": "densenet56",
        "name": "CBAM-DenseNet-56",
        "checkpoint": "drive-download-20261219T031130Z-1-001/best_model.pth",
        "architecture": "densenet56",
        "metrics_file": "drive-download-20261219T031130Z-1-001/densenet_summary.json",
        "classification_report": "drive-download-20261219T031130Z-1-001/classification_report.txt",
        "confusion_matrices": {
            "all": "drive-download-20261219T031130Z-1-001/confusion_matrices_all_domains.png",
        },
    },
    {
        "id": "mobilenetv2",
        "name": "MobileNetV2",
        "checkpoint": "results/checkpoints/best_model.pth",
        "architecture": "mobilenetv2",
        "metrics_file": "results/mobilenetv2_results.json",
        "classification_report": "results/mobilenetv2_test_report.txt",
        "confusion_matrices": {
            "all": "results/mobilenetv2_confusion_matrix.png",
            "nmnist": "results/mobilenetv2_confusion_matrix_nmnist.png",
            "svhn": "results/mobilenetv2_confusion_matrix_svhn.png",
        },
    },
    {
        "id": "lenet5",
        "name": "LeNet-5",
        "checkpoint": "results_B/best_model.pth",
        "architecture": "lenet5",
        "metrics_file": "results_B/lenet5_results.json",
        "confusion_matrices": {
            "all": "results_B/lenet5_confusion_matrix.png",
            "nmnist": "results_B/lenet5_confusion_matrix_nmnist.png",
            "svhn": "results_B/lenet5_confusion_matrix_svhn.png",
        },
    },
]


class ResidualBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                nn.BatchNorm2d(channels),
            )
            if stride != 1 or in_channels != channels
            else nn.Sequential()
        )

    def forward(self, inputs: Tensor) -> Tensor:
        output = F.relu(self.bn1(self.conv1(inputs)), inplace=True)
        output = self.bn2(self.conv2(output))
        return F.relu(output + self.shortcut(inputs), inplace=True)


class ResNet18(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.fc = nn.Linear(512, 10)

    def _make_layer(self, channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [ResidualBlock(self.in_channels, channels, stride)]
        self.in_channels = channels
        layers.extend(ResidualBlock(channels, channels) for _ in range(blocks - 1))
        return nn.Sequential(*layers)

    def forward(self, inputs: Tensor) -> Tensor:
        output = F.relu(self.bn1(self.conv1(inputs)), inplace=True)
        output = self.layer1(output)
        output = self.layer2(output)
        output = self.layer3(output)
        output = self.layer4(output)
        return self.fc(F.adaptive_avg_pool2d(output, 1).flatten(1))


class DenseLayer(nn.Module):
    def __init__(self, in_channels: int, growth_rate: int, bottleneck: int = 4) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, bottleneck * growth_rate, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(bottleneck * growth_rate)
        self.conv2 = nn.Conv2d(bottleneck * growth_rate, growth_rate, 3, padding=1, bias=False)

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.conv1(F.relu(self.bn1(inputs), inplace=True))
        output = self.conv2(F.relu(self.bn2(output), inplace=True))
        return torch.cat((inputs, output), dim=1)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        average = self.mlp(F.adaptive_avg_pool2d(inputs, 1))
        maximum = self.mlp(F.adaptive_max_pool2d(inputs, 1))
        return torch.sigmoid(average + maximum)


class SpatialAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 3, padding=1, bias=False)

    def forward(self, inputs: Tensor) -> Tensor:
        average = torch.mean(inputs, dim=1, keepdim=True)
        maximum = torch.max(inputs, dim=1, keepdim=True).values
        return torch.sigmoid(self.conv(torch.cat((average, maximum), dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, inputs: Tensor) -> Tensor:
        output = inputs * self.ca(inputs)
        return output * self.sa(output)


class Transition(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.conv(F.relu(self.bn(inputs), inplace=True))
        return F.avg_pool2d(output, 2)


class CBAMDenseNet56(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        growth_rate = 16
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        channels = 32
        self.blocks = nn.ModuleList()
        self.transitions = nn.ModuleList()
        self.cbams = nn.ModuleList()
        for index, layer_count in enumerate((6, 12, 8)):
            block = nn.ModuleList()
            for _ in range(layer_count):
                block.append(DenseLayer(channels, growth_rate))
                channels += growth_rate
            self.blocks.append(block)
            self.cbams.append(CBAM(channels))
            if index < 2:
                next_channels = channels // 2
                self.transitions.append(Transition(channels, next_channels))
                channels = next_channels
        self.final_bn = nn.BatchNorm2d(channels)
        self.classifier = nn.Linear(channels, 10)

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.stem(inputs)
        for index, block in enumerate(self.blocks):
            for layer in block:
                output = layer(output)
            output = self.cbams[index](output)
            if index < len(self.transitions):
                output = self.transitions[index](output)
        output = F.relu(self.final_bn(output), inplace=True)
        return self.classifier(F.adaptive_avg_pool2d(output, 1).flatten(1))


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel: int, stride: int, groups: int = 1) -> None:
        padding = (kernel - 1) // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, expand_ratio: int) -> None:
        super().__init__()
        hidden_channels = in_channels * expand_ratio
        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_channels, hidden_channels, 1, 1))
        layers.extend(
            (
                ConvBNReLU(hidden_channels, hidden_channels, 3, stride, hidden_channels),
                nn.Conv2d(hidden_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.block = nn.Sequential(*layers)
        self.use_res_connect = stride == 1 and in_channels == out_channels

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.block(inputs)
        return inputs + output if self.use_res_connect else output


class MobileNetV2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        input_channels = 32
        features: list[nn.Module] = [ConvBNReLU(3, input_channels, 3, 1)]
        settings = (
            (1, 16, 1, 1),
            (6, 24, 2, 2),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        )
        for expand_ratio, channels, repeats, stride in settings:
            for block_index in range(repeats):
                block_stride = stride if block_index == 0 else 1
                features.append(InvertedResidual(input_channels, channels, block_stride, expand_ratio))
                input_channels = channels
        features.append(ConvBNReLU(input_channels, 1280, 1, 1))
        self.features = nn.Sequential(*features)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 10))

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.features(inputs)
        output = F.adaptive_avg_pool2d(output, 1).flatten(1)
        return self.classifier(output)


class LeNet5(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 6, 5),
            nn.Tanh(),
            nn.AvgPool2d(2),
            nn.Conv2d(6, 16, 5),
            nn.Tanh(),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 120, 5),
            nn.Tanh(),
            nn.Flatten(),
            nn.Linear(120, 84),
            nn.Tanh(),
            nn.Linear(84, 10),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.net(inputs)


def _checkpoint_state(spec: dict[str, Any]) -> dict[str, Tensor]:
    path = ROOT / spec["checkpoint"]
    allowed_numpy_globals = [
        np._core.multiarray.scalar,
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Int64DType,
    ]
    with torch.serialization.safe_globals(allowed_numpy_globals):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if spec["architecture"] == "densenet56":
        state = checkpoint["model_state_dict"]
    elif spec["architecture"] == "mobilenetv2":
        state = checkpoint["model"]
    elif spec["architecture"] == "lenet5":
        state = checkpoint["state_dict"]
    else:
        state = checkpoint
    if not isinstance(state, dict) or not all(isinstance(value, Tensor) for value in state.values()):
        raise ValueError(f"Checkpoint has an invalid state dictionary: {path.name}")
    return state


_MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "resnet18": ResNet18,
    "densenet56": CBAMDenseNet56,
    "mobilenetv2": MobileNetV2,
    "lenet5": LeNet5,
}
_LOADED_MODELS: dict[str, nn.Module] = {}
_MODEL_LOCK = threading.Lock()


@lru_cache(maxsize=None)
def model_parameter_count(architecture: str) -> int:
    model = _MODEL_CLASSES[architecture]()
    return sum(parameter.numel() for parameter in model.parameters())


def load_model(spec: dict[str, Any]) -> nn.Module:
    model_id = spec["id"]
    if model_id not in _LOADED_MODELS:
        with _MODEL_LOCK:
            if model_id not in _LOADED_MODELS:
                model = _MODEL_CLASSES[spec["architecture"]]()
                model.load_state_dict(_checkpoint_state(spec), strict=True)
                model.to(DEVICE)
                model.eval()
                _LOADED_MODELS[model_id] = model
    return _LOADED_MODELS[model_id]


def preprocess_image(image: Image.Image) -> Tensor:
    resized = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0)
    mean = torch.full((1, 3, 1, 1), 0.5, dtype=tensor.dtype)
    std = torch.full((1, 3, 1, 1), 0.5, dtype=tensor.dtype)
    return ((tensor - mean) / std).to(DEVICE)


def predict_image(image: Image.Image, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    input_tensor = preprocess_image(image)
    results: list[dict[str, Any]] = []
    for spec in specs:
        model = load_model(spec)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        started = time.perf_counter()
        with torch.inference_mode():
            logits = model(input_tensor)
            probabilities = torch.softmax(logits[0], dim=0)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        elapsed_ms = (time.perf_counter() - started) * 1000
        prediction = int(torch.argmax(probabilities).item())
        results.append(
            {
                "id": spec["id"],
                "name": spec["name"],
                "prediction": prediction,
                "confidence": float(probabilities[prediction].item()),
                "probabilities": [float(value) for value in probabilities.tolist()],
                "inference_ms": elapsed_ms,
            }
        )
    return results
