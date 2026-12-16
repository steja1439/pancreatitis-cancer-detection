"""PyTorch Datasets for Stage 1 segmentation and Stage 2 3-class classification."""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from src.config import CLASS_TO_IDX


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PancreasSegDataset(Dataset):
    """2D CT slice dataset for U-Net pancreas segmentation with train-only augmentations."""

    def __init__(self, manifest_csv: Path, split: str, augment: bool = False, seed: int = 42):
        df = pd.read_csv(manifest_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def _apply_paired_augment(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.rng.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        if self.rng.random() < 0.25:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        angle = float(self.rng.uniform(-15.0, 15.0))
        scale = float(self.rng.uniform(0.9, 1.1))
        image = TF.affine(
            image,
            angle=angle,
            translate=[0, 0],
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=TF.InterpolationMode.BILINEAR,
        )
        mask = TF.affine(
            mask,
            angle=angle,
            translate=[0, 0],
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=TF.InterpolationMode.NEAREST,
        )
        return image, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        data = np.load(row["npz_path"])
        image = torch.from_numpy(data["image"].astype(np.float32)).unsqueeze(0)
        mask = torch.from_numpy((data["mask"] > 0).astype(np.float32)).unsqueeze(0)

        if self.augment:
            image, mask = self._apply_paired_augment(image, mask)

        return image, mask


class PancreasClassificationDataset(Dataset):
    """Manifest-driven 3-class (normal, pancreatitis, cancer) ROI dataset."""

    def __init__(
        self,
        manifest_csv: Path,
        split: str,
        image_size: Tuple[int, int] = (224, 224),
        augment: bool = False,
    ):
        df = pd.read_csv(manifest_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.image_size = image_size
        self.augment = augment

        if augment:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(image_size),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=15),
                    transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )

    def __len__(self) -> int:
        return len(self.df)

    def _load_rgb_image(self, path: str) -> Image.Image:
        p = Path(path)
        if p.suffix.lower() == ".npy":
            arr = np.load(p)
            arr = np.clip(arr, 0.0, 1.0)
            arr_u8 = (arr * 255.0).astype(np.uint8)
            return Image.fromarray(arr_u8).convert("RGB")
        if p.suffix.lower() == ".npz":
            data = np.load(p)
            arr = np.clip(data["image"], 0.0, 1.0)
            arr_u8 = (arr * 255.0).astype(np.uint8)
            return Image.fromarray(arr_u8).convert("RGB")
        return Image.open(p).convert("RGB")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, dict]:
        row = self.df.iloc[idx]
        img = self._load_rgb_image(row["image_path"])
        tensor = self.transform(img)

        raw_label = row["label"]
        if isinstance(raw_label, str):
            label = CLASS_TO_IDX[raw_label.strip().lower()]
        else:
            label = int(raw_label)

        meta = {
            "patient_id": str(row.get("patient_id", "")),
            "source": str(row.get("source", "unknown")),
            "stage": str(row.get("stage", "unknown")),
            "image_path": str(row["image_path"]),
        }
        return tensor, label, meta
