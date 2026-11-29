"""PadChest dataset loader with optional acquisition conditioning for Rectified Flow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

from flow_tta.paths import DATA_ROOT

FRONTAL_PROJECTIONS = ("PA", "AP", "AP_horizontal")

# Reserve index 0 for null/unknown token so classifier-free guidance and cond=None
# share a clean embedding index.
DEFAULT_PROJECTION_VOCAB = {proj: idx + 1 for idx, proj in enumerate(FRONTAL_PROJECTIONS)}
DEFAULT_MODALITY_VOCAB = {"CR": 1, "DX": 2}


def build_vocab(values: pd.Series, min_count: int = 100) -> dict[str, int]:
    """Build a 1-indexed vocabulary mapping frequent string values to IDs."""
    counts = values.fillna("UNKNOWN").astype(str).value_counts()
    kept = sorted(k for k, v in counts.items() if v >= min_count and k != "UNKNOWN")
    return {val: idx + 1 for idx, val in enumerate(kept)}


class PadChestFlowDataset(Dataset):
    """Frontal PadChest radiographs normalized to [-1, 1] with optional acquisition tags."""

    def __init__(
        self,
        split: Literal["train", "valid", "test"] = "train",
        data_root: Path | None = None,
        return_cond: bool = True,
        manufacturer_vocab: dict[str, int] | None = None,
        max_samples: int | None = None,
    ) -> None:
        self.split = split
        self.data_root = Path(data_root) if data_root is not None else DATA_ROOT
        self.return_cond = return_cond

        stage_dir = self.data_root / "padchest/input-stage/images-224"
        manifest = stage_dir / "padchest-stage-manifest.jsonl"
        pc_csv = self.data_root / "padchest/metadata/PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv"

        m_rows: list[tuple[str, str]] = []
        with manifest.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("kind") == "item" and rec.get("split") == split:
                    m_rows.append((str(rec["image_id"]), str(rec["relative_path"])))
        mdf = pd.DataFrame(m_rows, columns=["ImageID", "relative_path"]).drop_duplicates("ImageID")

        usecols = ["ImageID", "Projection", "Modality_DICOM", "Manufacturer_DICOM"]
        pc_df = pd.read_csv(pc_csv, usecols=usecols, low_memory=False)
        pc_df["ImageID"] = pc_df["ImageID"].astype(str)
        pc_df = pc_df[pc_df["Projection"].isin(FRONTAL_PROJECTIONS)].drop_duplicates("ImageID")

        merged = mdf.merge(pc_df, on="ImageID", how="inner")
        if max_samples is not None:
            merged = merged.iloc[:max_samples].reset_index(drop=True)

        self.image_paths = [stage_dir / rel for rel in merged["relative_path"].astype(str)]
        self.projections = merged["Projection"].fillna("UNKNOWN").astype(str).tolist()
        self.modalities = merged["Modality_DICOM"].fillna("UNKNOWN").astype(str).tolist()
        self.manufacturers = merged["Manufacturer_DICOM"].fillna("UNKNOWN").astype(str).tolist()

        self.projection_vocab = DEFAULT_PROJECTION_VOCAB
        self.modality_vocab = DEFAULT_MODALITY_VOCAB
        self.manufacturer_vocab = (
            manufacturer_vocab
            if manufacturer_vocab is not None
            else build_vocab(merged["Manufacturer_DICOM"], min_count=100)
        )

    @property
    def cond_dims(self) -> tuple[int, int, int]:
        """Vocabulary sizes (including index 0 for null/unknown) for each conditioning field."""
        return (
            len(self.projection_vocab) + 1,
            len(self.modality_vocab) + 1,
            len(self.manufacturer_vocab) + 1,
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.image_paths[index]) as pil_img:
            img = np.asarray(pil_img)
        if img.ndim == 3:
            img = img[..., 0]
        maxval = 65535.0 if img.dtype == np.uint16 else 255.0
        x = (img.astype(np.float32) / maxval) * 2.0 - 1.0
        tensor = torch.from_numpy(x).unsqueeze(0)  # (1, 224, 224) in [-1, 1]

        if not self.return_cond:
            return tensor

        cond = torch.tensor(
            [
                self.projection_vocab.get(self.projections[index], 0),
                self.modality_vocab.get(self.modalities[index], 0),
                self.manufacturer_vocab.get(self.manufacturers[index], 0),
            ],
            dtype=torch.long,
        )
        return tensor, cond
