"""Central configuration for the Hybrid U-Net + ResNet50-CBAM pipeline."""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Dict, Tuple


CLASS_NAMES: Tuple[str, ...] = ("normal", "pancreatitis", "cancer")
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def default_num_workers() -> int:
    """Use 0 DataLoader workers on Windows to avoid spawn overhead/hangs in VS Code."""
    return 0 if os.name == "nt" else 2


@dataclass
class PreprocessConfig:
    """CT preprocessing parameters (Section 5.2)."""

    hu_min: float = -160.0  # Abdominal soft-tissue window (WL=40, WW=400)
    hu_max: float = 240.0
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 2.5)
    seg_image_size: Tuple[int, int] = (256, 256)
    cls_image_size: Tuple[int, int] = (224, 224)
    min_pancreas_pixels: int = 25
    negative_slice_ratio: float = 0.25
    roi_margin_ratio: float = 0.15
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42


@dataclass
class SegmentationConfig:
    """Stage 1 U-Net training configuration (Section 5.3)."""

    in_channels: int = 1
    base_channels: int = 32
    epochs: int = 40
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = field(default_factory=default_num_workers)
    use_amp: bool = True


@dataclass
class ClassificationConfig:
    """Stage 2 classifier training configuration (Section 5.4)."""

    backbone: str = "resnet50_cbam"
    num_classes: int = 3
    pretrained: bool = True
    dropout: float = 0.3
    epochs: int = 30
    batch_size: int = 32
    lr: float = 2e-4
    weight_decay: float = 1e-2
    focal_gamma: float = 2.0
    use_focal_loss: bool = True
    num_workers: int = field(default_factory=default_num_workers)
    use_amp: bool = True


@dataclass
class ProjectPaths:
    """Default workspace paths (override via CLI or Colab Drive mount)."""

    root: Path = Path(".")
    raw_dir: Path = field(init=False)
    processed_seg_dir: Path = field(init=False)
    processed_cls_dir: Path = field(init=False)
    checkpoints_dir: Path = field(init=False)
    outputs_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.raw_dir = self.root / "data" / "raw"
        self.processed_seg_dir = self.root / "data" / "processed" / "segmentation"
        self.processed_cls_dir = self.root / "data" / "processed" / "classification"
        self.checkpoints_dir = self.root / "checkpoints"
        self.outputs_dir = self.root / "outputs"

    def ensure_dirs(self) -> None:
        for path in (
            self.raw_dir,
            self.processed_seg_dir,
            self.processed_cls_dir,
            self.checkpoints_dir,
            self.outputs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
