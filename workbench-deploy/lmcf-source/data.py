import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset


MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def vector_angles(x, y, z):
    return math.degrees(math.atan2(x, -z)), math.degrees(math.atan2(y, math.hypot(x, z)))

def dataset_image(root, name):
    root = root.resolve()
    path = (root / name.replace(chr(92), '/')).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
        raise ValueError('Invalid image path in gaze annotation')
    return path


def gaze360_records(root, split):
    root = Path(root)
    label = root / 'Label' / f'{split}.label'
    with label.open(encoding='utf-8-sig') as source:
        if next(source).split() != ['Face', 'Left', 'Right', 'Origin', '3DGaze', '2DGaze']:
            raise ValueError(f'无法识别 Gaze360 标签格式：{label}')
        for line in source:
            face, _, _, _, gaze, _ = line.split()
            angles = vector_angles(*map(float, gaze.split(',')))
            yield dataset_image(root / 'Image', face), angles, split, None


def mpii_records(root):
    root = Path(root)
    if (root / 'MPIIFaceGaze').is_dir():
        root = root / 'MPIIFaceGaze'
    for index in range(15):
        subject = f'p{index:02d}'
        folder = root / subject
        with (folder / f'{subject}.txt').open(encoding='utf-8-sig') as source:
            for line in source:
                fields = line.split()
                if not fields:
                    continue
                path = dataset_image(folder, fields[0])
                landmarks = np.array(fields[3:15], dtype=float).reshape(6, 2)
                center = np.array(fields[21:24], dtype=float)
                target = np.array(fields[24:27], dtype=float)
                yield path, vector_angles(*(target - center)), subject, landmarks


def crop_face(image, landmarks):
    # 在原相机平面裁剪全脸，因此视线仍使用原相机坐标。
    left, top = landmarks.min(axis=0)
    right, bottom = landmarks.max(axis=0)
    side = max((right - left) * 1.45, (bottom - top) * 2.05, 1)
    cx = (left + right) / 2
    cy = (top + bottom) / 2 - 0.08 * side
    box = tuple(round(value) for value in (cx - side / 2, cy - side / 2,
                                            cx + side / 2, cy + side / 2))
    return image.crop(box)


class FaceDataset(Dataset):
    def __init__(self, records, augment=False, limit=None):
        self.records = list(records)
        if limit is not None:
            self.records = self.records[:limit]
        if not self.records:
            raise ValueError('视线数据集为空')
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, (yaw, pitch), subject, landmarks = self.records[index]
        with Image.open(path) as source:
            image = source.convert('RGB')
        if landmarks is not None:
            image = crop_face(image, landmarks)
        image = image.resize((448, 448), Image.Resampling.BILINEAR)
        if self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
                yaw = -yaw
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        return (rgb - MEAN) / STD, torch.tensor((yaw, pitch), dtype=torch.float32), subject
