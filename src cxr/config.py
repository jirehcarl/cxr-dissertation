"""
Configuration for Cross-Population Domain Shift Experiments.
DenseNet-121 trained on CheXpert, evaluated on VinDr-CXR and Shenzhen TB.
Binary normal/abnormal classification. Co-primary metrics: AUROC and ECE.

Auto-detects Kaggle, Google Colab, or local environments.
All paths are discovered automatically — no manual editing required.
"""

__all__ = ["Paths", "TrainingConfig", "FineTuneConfig", "DistillationConfig", "CalibrationConfig", "EvalConfig", "ExperimentConfig"]

import os
import glob
import warnings
from dataclasses import dataclass, field
from typing import List, Optional


def _find_first(*candidates):
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def _find_dir_with_pngs(candidates, min_count=1):
    for p in candidates:
        if p and os.path.exists(p):
            try:
                pngs = [f for f in os.listdir(p) if f.endswith(".png")]
                if len(pngs) >= min_count:
                    return p
            except (PermissionError, OSError):
                continue
    return None


@dataclass
class Paths:
    """Dataset and output paths. Auto-detects environment."""
    data_root: str = ""
    chexpert_root: str = ""
    chexpert_train_csv: str = ""
    chexpert_valid_csv: str = ""
    vindr_root: str = ""
    vindr_train_csv: str = ""
    vindr_test_csv: str = ""
    vindr_image_dir: str = ""
    shenzhen_root: str = ""
    shenzhen_image_dir: str = ""
    vindr_test_image_dir: str = ""
    output_dir: str = ""
    checkpoint_dir: str = ""
    results_dir: str = ""
    log_dir: str = ""
    predictions_dir: str = ""

    def __post_init__(self):
        on_kaggle = os.path.exists("/kaggle/input")
        on_colab = os.path.exists("/content") and not on_kaggle

        if on_kaggle:
            self._setup_kaggle()
        elif on_colab:
            self._setup_colab()
        else:
            self._setup_local()

        for d in [self.output_dir, self.checkpoint_dir, self.results_dir,
                  self.log_dir, self.predictions_dir]:
            os.makedirs(d, exist_ok=True)

    def _setup_kaggle(self):
        self.chexpert_root = _find_first(
            "/kaggle/input/datasets/ashery/chexpert",
            "/kaggle/input/chexpert",
            *glob.glob("/kaggle/input/*/chexpert"),
        ) or "/kaggle/input/datasets/ashery/chexpert"
        self.chexpert_train_csv = os.path.join(self.chexpert_root, "train.csv")
        self.chexpert_valid_csv = os.path.join(self.chexpert_root, "valid.csv")

        self.vindr_root = _find_first(
            "/kaggle/input/competitions/vinbigdata-chest-xray-abnormalities-detection",
            "/kaggle/input/vinbigdata-chest-xray-abnormalities-detection",
        ) or "/kaggle/input/competitions/vinbigdata-chest-xray-abnormalities-detection"
        self.vindr_train_csv = os.path.join(self.vindr_root, "train.csv")
        self.vindr_test_csv = self.vindr_train_csv
        self.vindr_image_dir = _find_first("/kaggle/working/vindr_png",
            os.path.join(self.vindr_root, "train")) or "/kaggle/working/vindr_png"
        self.vindr_test_image_dir = self.vindr_image_dir

        self.shenzhen_image_dir = _find_dir_with_pngs([
            "/kaggle/working/shenzhen/images/images",
            "/kaggle/working/shenzhen/ChinaSet_AllFiles/CXR_png",
            "/kaggle/input/tuberculosis-chest-xrays-shenzhen/images/images",
        ], min_count=600) or "/kaggle/working/shenzhen/images/images"
        self.shenzhen_root = os.path.dirname(self.shenzhen_image_dir)

        self.output_dir = "/kaggle/working/results"
        self.checkpoint_dir = "/kaggle/working/checkpoints"
        self.results_dir = "/kaggle/working/results"
        self.log_dir = "/kaggle/working/logs"
        self.predictions_dir = "/kaggle/working/predictions"

    def _setup_colab(self):
        # CheXpert
        self.chexpert_root = _find_first(
            "/content/data/chexpert",
            "/content/data/CheXpert-v1.0-small",
            *glob.glob("/content/data/*/chexpert"),
        ) or "/content/data/chexpert"
        self.chexpert_train_csv = os.path.join(self.chexpert_root, "train.csv")
        self.chexpert_valid_csv = os.path.join(self.chexpert_root, "valid.csv")

        # VinDr-CXR — images are pre-converted PNGs from xhlulu dataset
        # CRITICAL: test images use the SAME folder as train
        # (competition test set has no labels; code splits train internally)
        self.vindr_image_dir = _find_dir_with_pngs([
            "/content/data/vindr/train",
            "/content/data/vindr_png",
        ], min_count=100) or "/content/data/vindr/train"
        self.vindr_test_image_dir = self.vindr_image_dir

        self.vindr_train_csv = _find_first(
            "/content/data/vindr_csv/train.csv",
            "/content/data/vindr/train.csv",
        ) or "/content/data/vindr_csv/train.csv"
        self.vindr_test_csv = self.vindr_train_csv
        self.vindr_root = os.path.dirname(self.vindr_image_dir)

        # Shenzhen TB
        self.shenzhen_image_dir = _find_dir_with_pngs([
            "/content/shenzhen/ChinaSet_AllFiles/CXR_png",
            "/content/shenzhen/images/images",
            "/content/data/shenzhen/CXR_png",
        ], min_count=600) or "/content/shenzhen/ChinaSet_AllFiles/CXR_png"
        self.shenzhen_root = os.path.dirname(self.shenzhen_image_dir)

        self.output_dir = "/content/results"
        self.checkpoint_dir = "/content/checkpoints"
        self.results_dir = "/content/results"
        self.log_dir = "/content/logs"
        self.predictions_dir = "/content/predictions"

    def _setup_local(self):
        if not self.data_root:
            self.data_root = os.path.expanduser("~/dissertation_data")
        self.chexpert_root = os.path.join(self.data_root, "chexpert")
        self.chexpert_train_csv = os.path.join(self.chexpert_root, "train.csv")
        self.chexpert_valid_csv = os.path.join(self.chexpert_root, "valid.csv")
        self.vindr_root = os.path.join(self.data_root, "vindr-cxr")
        self.vindr_train_csv = os.path.join(self.vindr_root, "train.csv")
        self.vindr_test_csv = self.vindr_train_csv
        self.vindr_image_dir = os.path.join(self.vindr_root, "train")
        self.vindr_test_image_dir = self.vindr_image_dir
        self.shenzhen_root = os.path.join(self.data_root, "shenzhen")
        self.shenzhen_image_dir = os.path.join(self.shenzhen_root, "CXR_png")
        self.output_dir = os.path.join(self.data_root, "outputs")
        self.checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        self.results_dir = os.path.join(self.output_dir, "results")
        self.log_dir = os.path.join(self.output_dir, "logs")
        self.predictions_dir = os.path.join(self.output_dir, "predictions")


@dataclass
class TrainingConfig:
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    epochs: int = 30
    patience: int = 5
    scheduler_factor: float = 0.1
    scheduler_patience: int = 3
    seed: int = 42
    device: str = "cuda"
    use_amp: bool = True
    gradient_clip_norm: float = 1.0
    use_class_weights: bool = True


@dataclass
class FineTuneConfig:
    learning_rate: float = 1e-5
    weight_decay: float = 1e-5
    epochs: int = 20
    patience: int = 5
    freeze_layers: int = 0
    batch_size: int = 16
    use_amp: bool = True
    gradient_clip_norm: float = 1.0


@dataclass
class DistillationConfig:
    temperature: float = 4.0
    alpha: float = 0.7
    student_lr: float = 1e-4
    epochs: int = 30
    patience: int = 5
    batch_size: int = 32
    use_amp: bool = True
    gradient_clip_norm: float = 1.0


@dataclass
class CalibrationConfig:
    max_iter: int = 100
    lr: float = 0.01
    min_temperature: float = 0.1
    max_temperature: float = 10.0


@dataclass
class EvalConfig:
    n_bootstrap: int = 1000
    ece_n_bins: int = 15
    mc_dropout_iterations: int = 50
    confidence_level: float = 0.95
    delong_alpha: float = 0.05
    save_predictions: bool = True


@dataclass
class ExperimentConfig:
    paths: Paths = field(default_factory=Paths)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    finetune: FineTuneConfig = field(default_factory=FineTuneConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    experiment_name: str = "cross_population_cxr"
