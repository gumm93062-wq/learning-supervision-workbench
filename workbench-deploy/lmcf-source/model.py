import torch
from torch import nn
from torch.nn import functional as F


BIN_COUNTS = (4, 16, 36, 90, 180)
GAZE360_WEIGHTS = (5, 4, 3, 2, 0)


def conv_bn(in_channels, out_channels, size, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, size, stride, size // 2,
                  groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
    )


def separable(channels, stride):
    return nn.Sequential(
        conv_bn(channels, channels, 3, stride, groups=channels),
        nn.ReLU(inplace=True),
        conv_bn(channels, channels, 1),
        nn.ReLU(inplace=True),
    )


class DLFE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.tiles = nn.ModuleList(
            nn.Sequential(separable(channels, 1), separable(channels, 2))
            for _ in range(16)
        )

    def forward(self, x):
        rows = []
        for row_index, row in enumerate(x.chunk(4, dim=2)):
            tiles = [self.tiles[row_index * 4 + i](tile)
                     for i, tile in enumerate(row.chunk(4, dim=3))]
            rows.append(torch.cat(tiles, dim=3))
        return torch.cat(rows, dim=2)


class SEAB(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.squeeze = nn.LayerNorm(channels)
        self.excite = nn.LayerNorm(channels)

    def forward(self, x):
        weights = self.excite(self.squeeze(x.mean(dim=(2, 3))).relu()).sigmoid()
        return x + weights[:, :, None, None]


class MSARM(nn.Module):
    def __init__(self, in_channels, stage_width, stride):
        super().__init__()
        group_width = stage_width * 26 // 64
        out_channels = stage_width * 4
        self.reduce = conv_bn(in_channels, group_width * 4, 1, stride)
        self.branches = nn.ModuleList(conv_bn(group_width, group_width, 3) for _ in range(3))
        self.expand = conv_bn(group_width * 4, out_channels, 1)
        self.attention = SEAB(out_channels)
        self.skip = (conv_bn(in_channels, out_channels, 1, stride)
                     if stride != 1 or in_channels != out_channels else nn.Identity())

    def forward(self, x):
        first, second, third, fourth = self.reduce(x).relu().chunk(4, dim=1)
        b2 = self.branches[0](second).relu()
        b3 = self.branches[1](third + b2).relu()
        b4 = self.branches[2](fourth + b3).relu()
        residual = self.expand(torch.cat((first, b2, b3, b4), dim=1))
        return (self.attention(residual) + self.skip(x)).relu()


class LMCFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = conv_bn(3, 64, 7, 2)
        self.local = DLFE(64)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        layers = []
        channels = 64
        for stage, (width, depth) in enumerate(zip((64, 128, 256, 512), (3, 4, 6, 3))):
            for block in range(depth):
                layers.append(MSARM(channels, width, 2 if stage and block == 0 else 1))
                channels = width * 4
        self.backbone = nn.Sequential(*layers)
        self.heads = nn.ModuleList(nn.Linear(channels, 2 * count) for count in BIN_COUNTS)

    def forward(self, images):
        stem = self.stem(images).relu()
        features = self.backbone(self.pool(stem) + self.local(stem)).mean(dim=(2, 3))
        return [head(features).reshape(features.shape[0], 2, -1) for head in self.heads]


def angle_fraction(angles):
    spans = angles.new_tensor([360, 180])
    return angles / spans + 0.5


def expected_angles(logits):
    bins = logits.shape[-1]
    centers = (torch.arange(bins, device=logits.device, dtype=torch.float32) + 0.5) / bins
    fraction = (logits.float().softmax(dim=-1) * centers).sum(dim=-1)
    return (fraction - 0.5) * fraction.new_tensor([360, 180])


def multilevel_loss(outputs, target):
    fraction = angle_fraction(target)
    loss = target.new_zeros(())
    active = sum(weight > 0 for weight in GAZE360_WEIGHTS)
    for logits, weight in zip(outputs, GAZE360_WEIGHTS):
        if not weight:
            continue
        bins = logits.shape[-1]
        classes = (fraction * bins).floor().long().clamp(0, bins - 1)
        classification = F.cross_entropy(logits.float().flatten(0, 1), classes.flatten())
        error = angle_fraction(expected_angles(logits)) - fraction
        yaw_error = (error[:, 0] + 0.5).remainder(1) - 0.5
        regression = torch.stack((yaw_error, error[:, 1]), dim=1).square().mean()
        loss = loss + weight * classification + regression / active
    return loss


def predict_angles(outputs):
    index = max(i for i, weight in enumerate(GAZE360_WEIGHTS) if weight > 0)
    return expected_angles(outputs[index])


def angular_error(prediction, truth):
    def vector(angles):
        yaw, pitch = torch.deg2rad(angles).unbind(dim=1)
        return torch.stack((pitch.cos() * yaw.sin(), pitch.sin(),
                            -pitch.cos() * yaw.cos()), dim=1)

    predicted = vector(prediction)
    actual = vector(truth)
    cross = torch.linalg.cross(predicted, actual).norm(dim=1)
    dot = (predicted * actual).sum(dim=1)
    return torch.rad2deg(torch.atan2(cross, dot))
