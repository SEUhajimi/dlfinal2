"""Width-parameterised networks from Nakkiran et al. (2019), "Deep Double Descent".

- PreActResNet18 with layer widths [k, 2k, 4k, 8k]; k = 64 is the standard ResNet18.
- mCNN: 5-layer CNN with widths [k, 2k, 4k, 8k] (4 conv-BN-ReLU-pool blocks + linear head).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PreActBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = None
        if stride != 1 or cin != cout:
            self.shortcut = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        sc = self.shortcut(out) if self.shortcut is not None else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + sc


class PreActResNet18(nn.Module):
    def __init__(self, k=64, num_classes=10):
        super().__init__()
        w = [k, 2 * k, 4 * k, 8 * k]
        self.conv1 = nn.Conv2d(3, w[0], 3, 1, 1, bias=False)
        layers, cin = [], w[0]
        for i, c in enumerate(w):
            for s in ([1 if i == 0 else 2, 1]):
                layers.append(PreActBlock(cin, c, s))
                cin = c
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        return self.fc(self.features(x)[-1])

    def features(self, x):
        """Global-average-pooled output of each of the 4 stages; the last entry is exactly the input of fc."""
        out, feats = self.conv1(x), []
        for i, block in enumerate(self.layers):
            out = block(out)
            if i % 2 == 1:  # end of a stage (2 blocks per stage)
                h = F.relu(self.bn(out)) if i == len(self.layers) - 1 else out
                feats.append(F.adaptive_avg_pool2d(h, 1).flatten(1))
        return feats


class MCNN(nn.Module):
    def __init__(self, k=64, num_classes=10):
        super().__init__()
        w = [k, 2 * k, 4 * k, 8 * k]
        blocks, cin = [], 3
        for i, c in enumerate(w):
            blocks += [nn.Conv2d(cin, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            if i > 0:
                blocks.append(nn.MaxPool2d(2))
            cin = c
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        return self.fc(self.features(x)[-1])

    def features(self, x):
        """Global-average-pooled output of each conv block; the last entry is exactly the input of fc."""
        feats, out = [], x
        for m in self.blocks:
            out = m(out)
            if isinstance(m, nn.ReLU):
                feats.append(F.adaptive_avg_pool2d(out, 1).flatten(1))
        return feats


def make_model(arch: str, k: int) -> nn.Module:
    return {"resnet18": PreActResNet18, "mcnn": MCNN}[arch](k)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
