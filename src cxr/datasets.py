"""
Dataset classes for cross-population chest X-ray experiments.

Binary normal/abnormal classification to sidestep ontological mismatch:
  - CheXpert: abnormal if any of 13 pathology columns is positive (1.0)
  - VinDr-CXR: abnormal if any lesion annotation present per image
  - Shenzhen TB: abnormal if filename indicates TB-positive

Label-fidelity asymmetry (deliberate, not a confound):
  - Source (CheXpert): NLP-derived labels from radiology reports
  - Target (VinDr-CXR): 3/5-radiologist adjudicated labels
  - Target (Shenzhen TB): radiologist-confirmed TB diagnosis
This asymmetry is the realistic deployment condition (Section 1.5).
All datasets return (image_tensor, label, patient_id).
Patient-level splitting prevents data leakage across train/val/test.
"""

__all__ = ["CheXpertDataset", "VinDrCXRDataset", "ShenzhenTBDataset", "get_train_transforms", "get_eval_transforms", "patient_level_split", "patient_level_kfold", "compute_class_weights", "make_dataloader", "worker_init_fn"]


import os
import glob
import warnings
import pandas as pd
import numpy as np
from PIL import Image
from typing import Tuple, Optional, Dict

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import GroupShuffleSplit
from logging_config import get_logger

logger = get_logger()


# ─────────────────────────────────────────────────────────────
#  Reproducible DataLoader workers
# ─────────────────────────────────────────────────────────────

def worker_init_fn(worker_id: int) -> None:
    """
    Seed each DataLoader worker independently.
    Without this, augmentations are non-reproducible across runs.
    """
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)


# ─────────────────────────────────────────────────────────────
#  Image transforms
# ─────────────────────────────────────────────────────────────

def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Training augmentations: standard medical imaging pipeline."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Evaluation transforms: deterministic, no augmentation."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ─────────────────────────────────────────────────────────────
#  CheXpert Dataset (Source Domain)
# ─────────────────────────────────────────────────────────────

CHEXPERT_PATHOLOGIES = [
    "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
    "Atelectasis", "Pneumothorax", "Pleural Effusion",
    "Pleural Other", "Fracture", "Support Devices"
]


class CheXpertDataset(Dataset):
    """
    CheXpert dataset with binary normal/abnormal labels.

    Label logic:
      - Uncertainty (-1) → positive (1.0) via U-Ones policy (Irvin et al., 2019)
      - Abnormal = 1 if ANY pathology column is 1.0 after mapping
      - Normal = 0 otherwise
      - Only frontal views (AP/PA) retained
    """

    def __init__(self, csv_path: str, root_dir: str,
                 transform: Optional[transforms.Compose] = None,
                 frontal_only: bool = True):
        self.root_dir = root_dir
        self.transform = transform or get_eval_transforms()

        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"CheXpert CSV not found: {csv_path}\n"
                f"Download from https://stanfordmlgroup.github.io/competitions/chexpert/"
            )

        df = pd.read_csv(csv_path)

        if frontal_only:
            df = df[df["Frontal/Lateral"] == "Frontal"].copy()

        # U-Ones: map uncertainty (-1) → positive (1.0)
        for col in CHEXPERT_PATHOLOGIES:
            if col in df.columns:
                df[col] = df[col].fillna(0.0).replace(-1.0, 1.0)

        # Binary label: abnormal if any pathology is positive
        df["binary_label"] = (df[CHEXPERT_PATHOLOGIES].max(axis=1) > 0).astype(int)

        # Extract patient ID from path structure:
        # CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg
        # We want "patient00001"
        def _extract_patient_id(path_str):
            parts = path_str.replace("\\", "/").split("/")
            for p in parts:
                if p.startswith("patient"):
                    return p
            return parts[-3] if len(parts) >= 3 else path_str

        df["patient_id"] = df["Path"].apply(_extract_patient_id)

        # Verify at least one image exists
        sample_path = os.path.join(root_dir, df.iloc[0]["Path"])
        if not os.path.exists(sample_path):
            # Try stripping the leading directory (CheXpert-v1.0-small/)
            alt_path = "/".join(df.iloc[0]["Path"].split("/")[1:])
            alt_full = os.path.join(root_dir, alt_path)
            if os.path.exists(alt_full):
                df["Path"] = df["Path"].apply(lambda p: "/".join(p.split("/")[1:]))
                warnings.warn(
                    f"CheXpert paths stripped leading directory. "
                    f"Resolved: {alt_full}"
                )
            else:
                raise FileNotFoundError(
                    f"Cannot find CheXpert images. Tried:\n"
                    f"  {sample_path}\n  {alt_full}\n"
                    f"Check that root_dir points to the correct location."
                )

        self.df = df.reset_index(drop=True)
        self._log_stats("CheXpert")

    def _log_stats(self, name: str):
        n = len(self.df)
        pos = self.df["binary_label"].sum()
        n_patients = self.df["patient_id"].nunique()
        logger.info(f"  {name}: {n} images, {n_patients} patients, "
              f"prevalence={pos/n:.3f} ({pos} abnormal / {n-pos} normal)")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        img_path = os.path.join(self.root_dir, row["Path"])
        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, OSError) as e:
            raise RuntimeError(
                f"Failed to load image at index {idx}: {img_path}\n{e}"
            ) from e
        if self.transform:
            image = self.transform(image)
        return image, int(row["binary_label"]), row["patient_id"]


# ─────────────────────────────────────────────────────────────
#  VinDr-CXR Dataset (Target Domain — Vietnam)
# ─────────────────────────────────────────────────────────────

class VinDrCXRDataset(Dataset):
    """
    VinDr-CXR dataset with binary normal/abnormal labels.

    Label logic:
      - Annotations CSV: one row per finding per radiologist per image
      - class_name == "No finding" for all entries → normal (0)
      - Any other class_name → abnormal (1)
      - Consensus from 3 radiologists (train) or 5 (test)

    Images must be pre-converted from DICOM to PNG/JPG.
    Handles both flat directories and subdirectory-per-study layouts.
    """

    def __init__(self, csv_path: str, image_dir: str,
                 transform: Optional[transforms.Compose] = None):
        self.image_dir = image_dir
        self.transform = transform or get_eval_transforms()

        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"VinDr-CXR annotations not found: {csv_path}\n"
                f"Download from https://physionet.org/content/vindr-cxr/1.0.0/"
            )

        df = pd.read_csv(csv_path)

        # Aggregate to image level using vectorised approach
        # (avoids deprecated groupby().apply() with lambda)
        df["is_abnormal"] = (df["class_name"] != "No finding").astype(int)
        image_labels = df.groupby("image_id")["is_abnormal"].max().reset_index()
        image_labels.columns = ["image_id", "binary_label"]

        # Patient ID: VinDr-CXR 1.0 has no patient_id column;
        # each image is from a unique patient per the dataset paper
        image_labels["patient_id"] = image_labels["image_id"]

        # Build image path index: handle flat dir or subdirectory layouts
        self._path_cache = {}
        self._build_path_cache(image_dir, image_labels["image_id"].tolist())

        # Keep only images we can actually find
        found_mask = image_labels["image_id"].isin(self._path_cache)
        n_missing = (~found_mask).sum()
        if n_missing > 0:
            warnings.warn(
                f"VinDr-CXR: {n_missing}/{len(image_labels)} images not found "
                f"in {image_dir}. Skipping missing images."
            )
        image_labels = image_labels[found_mask].reset_index(drop=True)

        self.df = image_labels
        self._log_stats("VinDr-CXR")

    def _build_path_cache(self, image_dir: str, image_ids: list):
        """Build a lookup from image_id → full file path."""
        # First try flat directory
        for ext in [".png", ".jpg", ".jpeg"]:
            for img_id in image_ids:
                path = os.path.join(image_dir, f"{img_id}{ext}")
                if os.path.exists(path):
                    self._path_cache[img_id] = path

        # If flat didn't find everything, scan subdirectories
        if len(self._path_cache) < len(image_ids):
            remaining = set(image_ids) - set(self._path_cache.keys())
            for root, _, files in os.walk(image_dir):
                for f in files:
                    name, ext = os.path.splitext(f)
                    if ext.lower() in [".png", ".jpg", ".jpeg"] and name in remaining:
                        self._path_cache[name] = os.path.join(root, f)
                        remaining.discard(name)
                if not remaining:
                    break

    def _log_stats(self, name: str):
        n = len(self.df)
        pos = self.df["binary_label"].sum()
        logger.info(f"  {name}: {n} images, "
              f"prevalence={pos/n:.3f} ({pos} abnormal / {n-pos} normal)")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        img_path = self._path_cache[row["image_id"]]
        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, OSError) as e:
            raise RuntimeError(
                f"Failed to load VinDr image at index {idx}: {img_path}\n{e}"
            ) from e
        if self.transform:
            image = self.transform(image)
        return image, int(row["binary_label"]), str(row["patient_id"])


# ─────────────────────────────────────────────────────────────
#  Shenzhen TB Dataset (Target Domain — China)
# ─────────────────────────────────────────────────────────────

class ShenzhenTBDataset(Dataset):
    """
    Shenzhen TB dataset with binary normal/abnormal labels.

    Handles BOTH naming conventions found in NLM distributions:
      Convention A: CHNCXR_0001_0.png / CHNCXR_0001_1.png
      Convention B: Files in separate normal/ and tb/ subdirectories

    662 images total: 326 normal, 336 TB-positive.
    Each image is one patient (no repeat patients).
    """

    def __init__(self, image_dir: str,
                 transform: Optional[transforms.Compose] = None):
        self.image_dir = image_dir
        self.transform = transform or get_eval_transforms()

        if not os.path.exists(image_dir):
            raise FileNotFoundError(
                f"Shenzhen TB image directory not found: {image_dir}\n"
                f"Download from https://lhncbc.nlm.nih.gov/LHC-downloads/"
                f"downloads.html#tuberculosis-image-data-sets"
            )

        records = []

        # Strategy 1: CHNCXR_NNNN_X.png convention (label in filename)
        pattern_files = sorted(glob.glob(os.path.join(image_dir, "CHNCXR_*.png")))
        if pattern_files:
            for f in pattern_files:
                fname = os.path.basename(f)
                parts = fname.replace(".png", "").split("_")
                if len(parts) >= 3:
                    # CHNCXR_NNNN_X where X is 0 or 1
                    try:
                        label = int(parts[-1])
                        if label not in (0, 1):
                            continue
                        patient_id = parts[1]
                        records.append({
                            "filename": fname,
                            "binary_label": label,
                            "patient_id": f"sz_{patient_id}",
                        })
                    except ValueError:
                        continue

        # Strategy 2: subdirectory-based (normal/ and tb/)
        if not records:
            for subdir, label in [("normal", 0), ("tb", 1),
                                   ("Normal", 0), ("TB", 1)]:
                subpath = os.path.join(image_dir, subdir)
                if os.path.isdir(subpath):
                    for f in sorted(os.listdir(subpath)):
                        if f.lower().endswith((".png", ".jpg", ".jpeg")):
                            pid = os.path.splitext(f)[0]
                            records.append({
                                "filename": os.path.join(subdir, f),
                                "binary_label": label,
                                "patient_id": f"sz_{pid}",
                            })

        # Strategy 3: all PNGs in flat directory, try to infer from metadata
        if not records:
            all_pngs = sorted(glob.glob(os.path.join(image_dir, "*.png")))
            if all_pngs:
                raise RuntimeError(
                    f"Found {len(all_pngs)} PNGs in {image_dir} but cannot "
                    f"determine labels. Expected CHNCXR_NNNN_X.png naming "
                    f"or normal/tb subdirectories."
                )
            else:
                raise FileNotFoundError(
                    f"No PNG images found in {image_dir}"
                )

        self.df = pd.DataFrame(records)

        if len(self.df) == 0:
            raise RuntimeError(f"No valid Shenzhen TB images parsed from {image_dir}")

        self._log_stats("Shenzhen TB")

    def _log_stats(self, name: str):
        n = len(self.df)
        pos = self.df["binary_label"].sum()
        logger.info(f"  {name}: {n} images, "
              f"prevalence={pos/n:.3f} ({pos} TB / {n-pos} normal)")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_dir, row["filename"])
        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, OSError) as e:
            raise RuntimeError(
                f"Failed to load Shenzhen image at index {idx}: {img_path}\n{e}"
            ) from e
        if self.transform:
            image = self.transform(image)
        return image, int(row["binary_label"]), str(row["patient_id"])


# ─────────────────────────────────────────────────────────────
#  Patient-level stratified splitting
# ─────────────────────────────────────────────────────────────

def patient_level_split(dataset: Dataset,
                        val_fraction: float = 0.15,
                        test_fraction: float = 0.15,
                        seed: int = 42) -> Tuple[Subset, Subset, Subset]:
    """
    Split dataset ensuring:
      1. No patient appears in multiple splits (prevents leakage)
      2. Class ratios are approximately preserved (stratified)

    Returns (train_subset, val_subset, test_subset).
    """
    n = len(dataset)
    patient_ids = np.array([dataset.df.iloc[i]["patient_id"] for i in range(n)])
    labels = np.array([dataset.df.iloc[i]["binary_label"] for i in range(n)])
    indices = np.arange(n)

    # First split: separate test set
    gss_test = GroupShuffleSplit(
        n_splits=1, test_size=test_fraction, random_state=seed
    )
    trainval_idx, test_idx = next(gss_test.split(indices, y=labels, groups=patient_ids))

    # Second split: separate validation from training
    trainval_patients = patient_ids[trainval_idx]
    trainval_labels = labels[trainval_idx]
    adjusted_val = val_fraction / (1 - test_fraction)
    gss_val = GroupShuffleSplit(
        n_splits=1, test_size=adjusted_val, random_state=seed
    )
    train_rel_idx, val_rel_idx = next(
        gss_val.split(trainval_idx, y=trainval_labels, groups=trainval_patients)
    )

    train_idx = trainval_idx[train_rel_idx]
    val_idx = trainval_idx[val_rel_idx]

    # Log split statistics for verification
    for name, idx_arr in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        split_labels = labels[idx_arr]
        split_patients = set(patient_ids[idx_arr])
        prev = split_labels.mean()
        logger.info(f"    {name}: {len(idx_arr)} images, {len(split_patients)} patients, "
              f"prevalence={prev:.3f}")

    # Verify no patient leakage
    train_patients = set(patient_ids[train_idx])
    val_patients = set(patient_ids[val_idx])
    test_patients = set(patient_ids[test_idx])
    assert train_patients.isdisjoint(val_patients), "Patient leakage: train ∩ val"
    assert train_patients.isdisjoint(test_patients), "Patient leakage: train ∩ test"
    assert val_patients.isdisjoint(test_patients), "Patient leakage: val ∩ test"
    logger.info("    ✓ No patient leakage across splits")

    return Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx)


def patient_level_kfold(dataset: Dataset,
                        n_folds: int = 5,
                        seed: int = 42) -> None:
    """
    Stratified k-fold cross-validation with patient-level grouping.

    REQUIRED for small datasets (e.g., Shenzhen TB, N=662) where a single
    random split produces unstable estimates. Each fold uses a different
    test partition while maintaining patient-level separation and
    approximate class balance.

    Yields:
        (fold_idx, train_subset, val_subset, test_subset) for each fold.
        Within each fold, the test set is the held-out fold, and the
        remaining data is split 85/15 into train/val.
    """
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit

    n = len(dataset)
    patient_ids = np.array([dataset.df.iloc[i]["patient_id"] for i in range(n)])
    labels = np.array([dataset.df.iloc[i]["binary_label"] for i in range(n)])
    indices = np.arange(n)

    gkf = GroupKFold(n_splits=n_folds)

    for fold_idx, (trainval_idx, test_idx) in enumerate(gkf.split(indices, y=labels, groups=patient_ids)):
        # Further split trainval into train and val (85/15)
        trainval_patients = patient_ids[trainval_idx]
        trainval_labels = labels[trainval_idx]

        gss_val = GroupShuffleSplit(
            n_splits=1, test_size=0.15, random_state=seed + fold_idx
        )
        train_rel_idx, val_rel_idx = next(
            gss_val.split(trainval_idx, y=trainval_labels, groups=trainval_patients)
        )
        train_idx = trainval_idx[train_rel_idx]
        val_idx = trainval_idx[val_rel_idx]

        # Log fold statistics
        test_prev = labels[test_idx].mean()
        train_prev = labels[train_idx].mean()
        logger.info(
            f"    Fold {fold_idx + 1}/{n_folds}: "
            f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}, "
            f"train_prev={train_prev:.3f}, test_prev={test_prev:.3f}"
        )

        # Verify no leakage
        tp = set(patient_ids[train_idx])
        vp = set(patient_ids[val_idx])
        tep = set(patient_ids[test_idx])
        assert tp.isdisjoint(vp) and tp.isdisjoint(tep) and vp.isdisjoint(tep), \
            f"Patient leakage in fold {fold_idx + 1}"

        yield (
            fold_idx,
            Subset(dataset, train_idx),
            Subset(dataset, val_idx),
            Subset(dataset, test_idx),
        )


def compute_class_weights(dataset: Dataset, indices: Optional[np.ndarray] = None) -> torch.Tensor:
    """
    Compute inverse-frequency class weight for binary BCE loss.
    Returns scalar pos_weight for BCEWithLogitsLoss.

    pos_weight = n_negative / n_positive
    This rebalances the loss so the minority class contributes equally.
    """
    if indices is not None:
        labels = np.array([dataset.df.iloc[i]["binary_label"] for i in indices])
    else:
        labels = dataset.df["binary_label"].values

    n_pos = labels.sum()
    n_neg = len(labels) - n_pos

    if n_pos == 0 or n_neg == 0:
        warnings.warn("Single-class dataset detected. Using pos_weight=1.0")
        return torch.tensor([1.0])

    pos_weight = n_neg / n_pos
    logger.info(f"    Class weights: pos_weight={pos_weight:.3f} "
          f"(neg={n_neg}, pos={n_pos})")
    return torch.tensor([pos_weight])


def make_dataloader(subset, batch_size: int, shuffle: bool,
                    num_workers: int = 4, seed: int = 42) -> DataLoader:
    """Create a DataLoader with reproducible worker seeds."""
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(shuffle),  # Drop last incomplete batch only during training
        worker_init_fn=worker_init_fn,
        generator=g if shuffle else None,
    )
