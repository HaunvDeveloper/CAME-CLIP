import os
import glob
from typing import Optional, Callable

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class RawTriStreamDataset(Dataset):
    """
    Loads paired (face-crop, full-frame) image sequences for tri-stream learning.

    Directory layout expected under ``root_dir``::

        root_dir/
            Face/<rel_path>/*.jpg   # face-crop frames
            Full/<rel_path>/*.jpg   # full-body frames

    Annotation file format (one sample per line)::

        <rel_path>  <n_frames>  <label_1indexed>
    """

    def __init__(
        self,
        list_file: str,
        root_dir: str,
        num_segments: int,
        transform: Optional[Callable] = None,
    ) -> None:
        self.root_dir     = root_dir
        self.num_segments = num_segments
        self.transform    = transform
        self.data_list    = self._parse_annotation(list_file)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_annotation(list_file: str) -> list:
        samples = []
        with open(list_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    rel_path = parts[0]
                    label    = int(parts[2]) - 1   # convert 1-indexed → 0-indexed
                    samples.append((rel_path, label))
        return samples

    def _load_frames(self, video_dir: str) -> torch.Tensor:
        frames = sorted(
            glob.glob(os.path.join(video_dir, '*.jpg')) +
            glob.glob(os.path.join(video_dir, '*.png'))
        )

        if not frames:
            dummy = Image.new('RGB', (224, 224), (0, 0, 0))
            imgs  = [self.transform(dummy) if self.transform else dummy
                     for _ in range(self.num_segments)]
            return torch.stack(imgs)

        indices = np.linspace(0, len(frames) - 1, self.num_segments).astype(int)
        imgs = []
        for idx in indices:
            img = Image.open(frames[idx]).convert('RGB')
            if self.transform:
                img = self.transform(img)
            imgs.append(img)

        return torch.stack(imgs)   # (T, C, H, W)

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, index: int):
        rel_path, label = self.data_list[index]

        face_dir = os.path.join(self.root_dir, 'Face', rel_path)
        full_dir = os.path.join(self.root_dir, 'Full', rel_path)

        face_imgs = self._load_frames(face_dir)   # (T, C, H, W)
        full_imgs = self._load_frames(full_dir)   # (T, C, H, W)

        return face_imgs, full_imgs, label
