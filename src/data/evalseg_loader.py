"""Load Task002_Pancreas GroundTruth .pkl masks (evalseg.io.segment_array) safely."""

import pickle
from pathlib import Path
from typing import Any, Optional, Tuple

import nibabel as nib
import numpy as np


class _FallbackSingleSegment:
    """Minimal stand-in for evalseg.io.segment_array.SingleSegment."""

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)


class _FallbackSegmentArray:
    """Minimal stand-in for evalseg.io.segment_array.SegmentArray."""

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)


class _EvalSegUnpickler(pickle.Unpickler):
    """Unpickler that maps evalseg SegmentArray classes without requiring evalseg."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "evalseg.io.segment_array":
            if name == "SegmentArray":
                return _FallbackSegmentArray
            if name == "SingleSegment":
                return _FallbackSingleSegment
        return super().find_class(module, name)


def _reconstruct_segment_array(obj: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Convert a SegmentArray instance into a dense 3D numpy mask and voxel spacing."""
    voxelsize = getattr(obj, "voxelsize", None)
    if voxelsize is not None:
        voxelsize = np.asarray(voxelsize, dtype=np.float64)

    if hasattr(obj, "to_array") and callable(obj.to_array):
        return np.asarray(obj.to_array()), voxelsize

    if isinstance(obj, np.ndarray):
        return obj, voxelsize

    shape = tuple(obj.shape)
    dtype = np.dtype(getattr(obj, "dtype", np.uint8))
    fill_value = getattr(obj, "fill_value", 0)
    dense = np.full(shape, fill_value, dtype=dtype)

    for seg in getattr(obj, "segments", []):
        data = np.asarray(seg.data)
        if data.dtype == np.bool_:
            data = data.astype(dtype)
        roi = getattr(seg, "roi", None)
        if roi is not None:
            dense[roi] = np.where(data != 0, data, dense[roi])
        else:
            dense = np.where(data != 0, data, dense)

    return dense, voxelsize


def load_mask_volume(path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load a ground-truth mask from .pkl (evalseg), .nii/.nii.gz, or .npy."""
    path = Path(path)
    suffix = path.name.lower()

    if suffix.endswith(".pkl"):
        with open(path, "rb") as f:
            try:
                obj = pickle.load(f)
            except ModuleNotFoundError:
                f.seek(0)
                obj = _EvalSegUnpickler(f).load()
        return _reconstruct_segment_array(obj)

    if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
        img = nib.load(str(path))
        spacing = np.asarray(img.header.get_zooms()[:3], dtype=np.float64)
        return np.asarray(img.get_fdata(), dtype=np.uint8), spacing

    if suffix.endswith(".npy"):
        return np.load(str(path)), None

    raise ValueError(f"Unsupported mask format: {path}")


def load_ct_volume(path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load a CT volume from .nii/.nii.gz or .npy along with voxel spacing."""
    path = Path(path)
    suffix = path.name.lower()

    if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
        img = nib.load(str(path))
        spacing = np.asarray(img.header.get_zooms()[:3], dtype=np.float64)
        return np.asarray(img.get_fdata(), dtype=np.float32), spacing

    if suffix.endswith(".npy"):
        return np.load(str(path)).astype(np.float32), None

    raise ValueError(f"Unsupported CT format: {path}")
