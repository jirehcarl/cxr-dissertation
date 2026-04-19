"""
Training and evaluation pipeline for cross-population CXR experiments.

Stages: source training → baseline eval → fine-tuning → distillation →
        temperature scaling → full evaluation
"""

__all__ = ["set_seed", "train_epoch", "evaluate", "collect_logits", "train_source_model", "fine_tune", "distill", "calibrate_model", "full_evaluation", "print_results_summary"]


import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from typing import Tuple, Dict, Optional, List
from tqdm import tqdm

from config import ExperimentConfig
from models import (CXRClassifier, TemperatureScaler, DistillationLoss,
                    create_teacher_student, mc_dropout_predict)
from metrics import (
    compute_all_metrics, delong_test, save_predictions,
    plot_reliability_diagram, plot_roc_curves,
    plot_dissociation_scatter, plot_training_curves,
    generate_results_table
)
from logging_config import get_logger

logger = get_logger()


# ─────────────────────────────────────────────────────────────
#  Reproducibility
# ─────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────────────────────
#  Training Loop (with AMP + gradient clipping)
# ─────────────────────────────────────────────────────────────

def train_epoch(model: CXRClassifier,
                loader: DataLoader,
                criterion: nn.Module,
                optimiser: torch.optim.Optimizer,
                device: str,
                scaler: Optional[GradScaler] = None,
                clip_norm: float = 1.0) -> float:
    """Single training epoch with optional mixed precision."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for images, labels, _ in tqdm(loader, desc="  Training", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float()

        optimiser.zero_grad(set_to_none=True)  # Faster than zero_grad()

        if scaler is not None:
            with autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimiser)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimiser.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model: CXRClassifier,
             loader: DataLoader,
             criterion: nn.Module,
             device: str) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate model. Returns (loss, labels, probabilities)."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_labels = []
    all_logits = []

    for images, labels, _ in tqdm(loader, desc="  Evaluating", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float()

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        n_batches += 1
        all_labels.append(labels.cpu().numpy())
        all_logits.append(logits.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_logits = np.concatenate(all_logits)
    all_probs = 1.0 / (1.0 + np.exp(-all_logits))  # Sigmoid

    return total_loss / max(n_batches, 1), all_labels, all_probs


@torch.no_grad()
def collect_logits(model: CXRClassifier,
                   loader: DataLoader,
                   device: str) -> Tuple[np.ndarray, np.ndarray]:
    """Collect all logits and labels."""
    model.eval()
    all_labels = []
    all_logits = []

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        all_labels.append(labels.numpy())
        all_logits.append(logits.cpu().numpy())

    return np.concatenate(all_labels), np.concatenate(all_logits)


# ─────────────────────────────────────────────────────────────
#  Source Training (CheXpert)
# ─────────────────────────────────────────────────────────────

def train_source_model(model: CXRClassifier,
                       train_loader: DataLoader,
                       val_loader: DataLoader,
                       cfg: ExperimentConfig,
                       pos_weight: Optional[torch.Tensor] = None) -> Tuple[str, Dict]:
    """
    Train DenseNet-121 on CheXpert.
    Returns (checkpoint_path, training_history).
    """
    device = cfg.training.device
    model.to(device)

    # Class-weighted BCE if enabled
    if pos_weight is not None and cfg.training.use_class_weights:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
        logger.info(f"  Using class-weighted BCE (pos_weight={pos_weight.item():.3f})")
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min",
        factor=cfg.training.scheduler_factor,
        patience=cfg.training.scheduler_patience
    )

    # Mixed precision
    scaler = GradScaler() if cfg.training.use_amp and device == "cuda" else None

    best_val_loss = float("inf")
    patience_counter = 0
    checkpoint_path = os.path.join(cfg.paths.checkpoint_dir, "source_best.pt")

    history = {"train_loss": [], "val_loss": [], "val_auroc": []}

    logger.info("\n" + "=" * 60)
    logger.info("STAGE 1: Source Training on CheXpert")
    logger.info("=" * 60)

    for epoch in range(1, cfg.training.epochs + 1):
        train_loss = train_epoch(
            model, train_loader, criterion, optimiser, device,
            scaler=scaler, clip_norm=cfg.training.gradient_clip_norm
        )
        val_loss, val_labels, val_probs = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        val_auroc = roc_auc_score(val_labels, val_probs) if len(np.unique(val_labels)) > 1 else 0.0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auroc"].append(val_auroc)

        lr = optimiser.param_groups[0]["lr"]
        logger.info(f"  Epoch {epoch:3d} | Train: {train_loss:.4f} | "
              f"Val: {val_loss:.4f} | AUROC: {val_auroc:.4f} | LR: {lr:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            logger.info(f"           ✓ Saved best (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg.training.patience:
                logger.warning(f"           ✗ Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))

    # Save training curves
    curves_path = os.path.join(cfg.paths.log_dir, "source_training_curves.png")
    plot_training_curves(history, curves_path)
    logger.info(f"  Training curves saved: {curves_path}")

    # Save history as JSON
    json_path = os.path.join(cfg.paths.log_dir, "source_training_history.json")
    with open(json_path, "w") as f:
        json.dump(history, f, indent=2)

    return checkpoint_path, history


# ─────────────────────────────────────────────────────────────
#  Fine-Tuning
# ─────────────────────────────────────────────────────────────

def fine_tune(model: CXRClassifier,
              train_loader: DataLoader,
              val_loader: DataLoader,
              cfg: ExperimentConfig,
              target_name: str,
              pos_weight: Optional[torch.Tensor] = None) -> Tuple[str, Dict]:
    """Fine-tune source model on target. Returns (checkpoint, history)."""
    device = cfg.training.device
    model.to(device)

    if cfg.finetune.freeze_layers > 0:
        model.freeze_backbone(cfg.finetune.freeze_layers)

    if pos_weight is not None:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimiser = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.finetune.learning_rate,
        weight_decay=cfg.finetune.weight_decay
    )

    scaler = GradScaler() if cfg.finetune.use_amp and device == "cuda" else None

    best_val_loss = float("inf")
    patience_counter = 0
    safe_name = target_name.replace(" ", "_").replace("/", "_")
    checkpoint_path = os.path.join(cfg.paths.checkpoint_dir, f"finetune_{safe_name}.pt")

    history = {"train_loss": [], "val_loss": [], "val_auroc": []}

    logger.info(f"\n{'=' * 60}")
    logger.info(f"FINE-TUNING on {target_name}")
    logger.info(f"{'=' * 60}")

    for epoch in range(1, cfg.finetune.epochs + 1):
        train_loss = train_epoch(
            model, train_loader, criterion, optimiser, device,
            scaler=scaler, clip_norm=cfg.finetune.gradient_clip_norm
        )
        val_loss, val_labels, val_probs = evaluate(model, val_loader, criterion, device)

        val_auroc = roc_auc_score(val_labels, val_probs) if len(np.unique(val_labels)) > 1 else 0.0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auroc"].append(val_auroc)

        logger.info(f"  Epoch {epoch:3d} | Train: {train_loss:.4f} | "
              f"Val: {val_loss:.4f} | AUROC: {val_auroc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= cfg.finetune.patience:
                logger.warning(f"           ✗ Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    model.unfreeze_all()

    curves_path = os.path.join(cfg.paths.log_dir, f"finetune_{safe_name}_curves.png")
    plot_training_curves(history, curves_path)

    return checkpoint_path, history


# ─────────────────────────────────────────────────────────────
#  Knowledge Distillation
# ─────────────────────────────────────────────────────────────

def distill(teacher: CXRClassifier,
            student: CXRClassifier,
            train_loader: DataLoader,
            val_loader: DataLoader,
            cfg: ExperimentConfig,
            target_name: str) -> Tuple[str, Dict]:
    """Knowledge distillation. Returns (checkpoint, history)."""
    device = cfg.training.device
    teacher.to(device)
    student.to(device)
    teacher.eval()

    kd_loss_fn = DistillationLoss(
        temperature=cfg.distillation.temperature,
        alpha=cfg.distillation.alpha
    )
    bce_criterion = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.Adam(
        student.parameters(),
        lr=cfg.distillation.student_lr,
        weight_decay=cfg.training.weight_decay
    )

    scaler = GradScaler() if cfg.distillation.use_amp and device == "cuda" else None

    best_val_loss = float("inf")
    patience_counter = 0
    safe_name = target_name.replace(" ", "_").replace("/", "_")
    checkpoint_path = os.path.join(cfg.paths.checkpoint_dir, f"distill_{safe_name}.pt")

    history = {"train_loss": [], "val_loss": [], "val_auroc": []}

    logger.info(f"\n{'=' * 60}")
    logger.info(f"KNOWLEDGE DISTILLATION → {target_name}")
    logger.info(f"  T={cfg.distillation.temperature}, alpha={cfg.distillation.alpha}")
    logger.info(f"{'=' * 60}")

    for epoch in range(1, cfg.distillation.epochs + 1):
        student.train()
        total_loss = 0.0
        n_batches = 0

        for images, labels, _ in tqdm(train_loader, desc="  Distilling", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()

            with torch.no_grad():
                teacher_logits = teacher(images)

            optimiser.zero_grad(set_to_none=True)

            if scaler is not None:
                with autocast():
                    student_logits = student(images)
                    loss = kd_loss_fn(student_logits, teacher_logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimiser)
                nn.utils.clip_grad_norm_(student.parameters(), cfg.distillation.gradient_clip_norm)
                scaler.step(optimiser)
                scaler.update()
            else:
                student_logits = student(images)
                loss = kd_loss_fn(student_logits, teacher_logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), cfg.distillation.gradient_clip_norm)
                optimiser.step()

            total_loss += loss.item()
            n_batches += 1

        train_loss = total_loss / max(n_batches, 1)
        val_loss, val_labels, val_probs = evaluate(student, val_loader, bce_criterion, device)
        val_auroc = roc_auc_score(val_labels, val_probs) if len(np.unique(val_labels)) > 1 else 0.0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auroc"].append(val_auroc)

        logger.info(f"  Epoch {epoch:3d} | KD: {train_loss:.4f} | "
              f"Val BCE: {val_loss:.4f} | AUROC: {val_auroc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(student.state_dict(), checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= cfg.distillation.patience:
                logger.warning(f"           ✗ Early stopping at epoch {epoch}")
                break

    student.load_state_dict(torch.load(checkpoint_path, weights_only=True))

    curves_path = os.path.join(cfg.paths.log_dir, f"distill_{safe_name}_curves.png")
    plot_training_curves(history, curves_path)

    return checkpoint_path, history


# ─────────────────────────────────────────────────────────────
#  Post-Hoc Calibration
# ─────────────────────────────────────────────────────────────

def calibrate_model(model: CXRClassifier,
                    val_loader: DataLoader,
                    cfg: ExperimentConfig,
                    label: str) -> TemperatureScaler:
    """Fit temperature scaling on validation logits."""
    device = cfg.training.device
    labels, logits = collect_logits(model, val_loader, device)

    scaler = TemperatureScaler(
        min_temperature=cfg.calibration.min_temperature,
        max_temperature=cfg.calibration.max_temperature
    ).to(device)

    logits_t = torch.tensor(logits, dtype=torch.float32, device=device)
    labels_t = torch.tensor(labels, dtype=torch.float32, device=device)

    scaler.fit(logits_t, labels_t,
               max_iter=cfg.calibration.max_iter,
               lr=cfg.calibration.lr)

    return scaler


# ─────────────────────────────────────────────────────────────
#  Full Evaluation
# ─────────────────────────────────────────────────────────────

def full_evaluation(model: CXRClassifier,
                    test_loader: DataLoader,
                    cfg: ExperimentConfig,
                    label: str,
                    temp_scaler: Optional[TemperatureScaler] = None) -> Dict:
    """Full evaluation with AUROC, ECE, bootstrap CIs, MC Dropout uncertainty, optional calibration."""
    device = cfg.training.device
    criterion = nn.BCEWithLogitsLoss()

    _, y_true, y_prob_uncalibrated = evaluate(model, test_loader, criterion, device)

    results_uncal = compute_all_metrics(
        y_true, y_prob_uncalibrated,
        n_bins=cfg.evaluation.ece_n_bins,
        n_bootstrap=cfg.evaluation.n_bootstrap,
        label=f"{label} (uncal)"
    )

    results = {"uncalibrated": results_uncal}

    # ── MC Dropout epistemic uncertainty ──
    # Methodology §3.3: epistemic uncertainty is compared across populations.
    # High uncertainty → predictions outside the model's training manifold.
    logger.info(f"  MC Dropout ({cfg.evaluation.mc_dropout_iterations} passes)...")
    all_mean_probs = []
    all_uncertainty = []
    model.to(device)
    for images, labels_batch, _ in test_loader:
        images = images.to(device)
        mean_p, unc = mc_dropout_predict(
            model, images, n_iterations=cfg.evaluation.mc_dropout_iterations
        )
        all_mean_probs.append(mean_p.cpu().numpy())
        all_uncertainty.append(unc.cpu().numpy())

    mc_mean_probs = np.concatenate(all_mean_probs)
    mc_uncertainty = np.concatenate(all_uncertainty)

    results["mc_dropout"] = {
        "mean_epistemic_uncertainty": float(np.mean(mc_uncertainty)),
        "median_epistemic_uncertainty": float(np.median(mc_uncertainty)),
        "std_epistemic_uncertainty": float(np.std(mc_uncertainty)),
        "max_epistemic_uncertainty": float(np.max(mc_uncertainty)),
    }

    # Test: do high-uncertainty predictions have larger calibration errors?
    # Split predictions into high/low uncertainty by median
    median_unc = np.median(mc_uncertainty)
    high_unc_mask = mc_uncertainty >= median_unc
    low_unc_mask = ~high_unc_mask

    if high_unc_mask.sum() > 10 and low_unc_mask.sum() > 10:
        high_unc_errors = np.abs(y_prob_uncalibrated[high_unc_mask] - y_true[high_unc_mask])
        low_unc_errors = np.abs(y_prob_uncalibrated[low_unc_mask] - y_true[low_unc_mask])
        results["mc_dropout"]["high_unc_mean_error"] = float(np.mean(high_unc_errors))
        results["mc_dropout"]["low_unc_mean_error"] = float(np.mean(low_unc_errors))
        results["mc_dropout"]["uncertainty_error_correlation"] = float(
            np.corrcoef(mc_uncertainty, np.abs(y_prob_uncalibrated - y_true))[0, 1]
        )
        logger.info(f"    Epistemic uncertainty: mean={np.mean(mc_uncertainty):.4f}, "
                     f"high-unc error={np.mean(high_unc_errors):.4f}, "
                     f"low-unc error={np.mean(low_unc_errors):.4f}")

    if temp_scaler is not None:
        labels_all, logits_all = collect_logits(model, test_loader, device)
        logits_t = torch.tensor(logits_all, dtype=torch.float32, device=device)
        y_prob_calibrated = temp_scaler.calibrate(logits_t).cpu().numpy()

        results_cal = compute_all_metrics(
            y_true, y_prob_calibrated,
            n_bins=cfg.evaluation.ece_n_bins,
            n_bootstrap=cfg.evaluation.n_bootstrap,
            label=f"{label} (cal)"
        )
        results["calibrated"] = results_cal

    results["y_true"] = y_true
    results["y_prob"] = y_prob_uncalibrated

    # Save per-sample predictions
    if cfg.evaluation.save_predictions:
        save_predictions(y_true, y_prob_uncalibrated, label, cfg.paths.predictions_dir)

    return results


def print_results_summary(all_results: Dict[str, Dict]) -> None:
    """Formatted results table to console."""
    logger.info("\n" + "=" * 100)
    logger.info(f"{'Condition':<30} {'AUROC (95% CI)':<25} {'ECE (95% CI)':<25} "
          f"{'MCE':<8} {'Brier':<8} {'N':<6}")
    logger.info("-" * 100)

    for condition, result_set in all_results.items():
        r = result_set.get("uncalibrated", result_set)
        if not isinstance(r, dict) or "auroc" not in r:
            continue
        auroc_str = f"{r['auroc']:.3f} ({r['auroc_ci'][0]:.3f}–{r['auroc_ci'][1]:.3f})"
        ece_str = f"{r['ece']:.3f} ({r['ece_ci'][0]:.3f}–{r['ece_ci'][1]:.3f})"
        logger.info(f"{condition:<30} {auroc_str:<25} {ece_str:<25} "
              f"{r['mce']:.3f}   {r['brier']:.3f}   {r['n_samples']}")

        if "calibrated" in result_set and result_set["calibrated"] is not None:
            rc = result_set["calibrated"]
            ece_cal = f"{rc['ece']:.3f} ({rc['ece_ci'][0]:.3f}–{rc['ece_ci'][1]:.3f})"
            logger.info(f"  + temp scaling{'':<14} {'—':<25} {ece_cal:<25} "
                  f"{rc['mce']:.3f}   {rc['brier']:.3f}   —")

    logger.info("=" * 100)
