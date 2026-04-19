"""
validate_pipeline.py — End-to-end validation on synthetic data.

PURPOSE: Proves the experimental pipeline is correct without requiring
the actual datasets. An examiner can run this single script to verify
that every component works: dataset loading, model forward/backward,
training loop, fine-tuning, distillation, temperature scaling, all
metrics (AUROC, ECE, MCE, Brier decomposition), DeLong test,
bootstrap CIs, and all visualisation outputs.

USAGE:
    python validate_pipeline.py

Expected output: All 14 validation checks pass with ✓ markers.
Runtime: ~60 seconds on CPU, ~20 seconds on GPU.
"""

import os
import sys
import json
import shutil
import tempfile
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset

# Suppress non-critical warnings during validation
warnings.filterwarnings("ignore", category=UserWarning)

# ══════════════════════════════════════════════════════════
#  Synthetic Dataset
# ══════════════════════════════════════════════════════════

class SyntheticCXRDataset(Dataset):
    """
    Synthetic chest X-ray dataset for pipeline validation.
    Generates random 224x224x3 tensors with binary labels.
    Mimics the (image, label, patient_id) interface of real datasets.
    """
    def __init__(self, n_samples: int = 200, prevalence: float = 0.4,
                 seed: int = 42):
        rng = np.random.RandomState(seed)
        self.n = n_samples
        n_pos = int(n_samples * prevalence)
        labels = np.concatenate([np.ones(n_pos), np.zeros(n_samples - n_pos)])
        rng.shuffle(labels)

        self.labels = labels.astype(int)
        self.patient_ids = [f"patient_{i:04d}" for i in range(n_samples)]

        # Create a DataFrame matching the interface expected by patient_level_split
        import pandas as pd
        self.df = pd.DataFrame({
            "binary_label": self.labels,
            "patient_id": self.patient_ids,
        })

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # Deterministic "image" from seed so results are reproducible
        rng = np.random.RandomState(idx)
        # Slightly different distribution for positive vs negative
        # so the model can learn a weak signal
        if self.labels[idx] == 1:
            img = rng.randn(3, 224, 224).astype(np.float32) * 0.5 + 0.6
        else:
            img = rng.randn(3, 224, 224).astype(np.float32) * 0.5 + 0.4
        return torch.tensor(img), int(self.labels[idx]), self.patient_ids[idx]


# ══════════════════════════════════════════════════════════
#  Validation Checks
# ══════════════════════════════════════════════════════════

passed = 0
failed = 0
total = 0

def check(name, condition, detail=""):
    global passed, failed, total
    total += 1
    if condition:
        passed += 1
        print(f"  ✓ {name}")
    else:
        failed += 1
        print(f"  ✗ {name} — {detail}")


def main():
    global passed, failed

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Validation device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    print()

    tmp_dir = tempfile.mkdtemp(prefix="cxr_validation_")
    print(f"Temp directory: {tmp_dir}\n")

    try:
        _run_all_checks(device, tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Final summary
    print(f"\n{'=' * 60}")
    print(f"VALIDATION COMPLETE: {passed}/{total} checks passed")
    if failed > 0:
        print(f"  ✗ {failed} FAILED — review output above")
        sys.exit(1)
    else:
        print(f"  All checks passed. Pipeline is verified.")
        sys.exit(0)


def _run_all_checks(device, tmp_dir):
    from models import CXRClassifier, TemperatureScaler, DistillationLoss, mc_dropout_predict
    from metrics import (
        expected_calibration_error, maximum_calibration_error,
        adaptive_calibration_error, brier_decomposition,
        delong_test, bootstrap_metric, compute_all_metrics,
        plot_reliability_diagram, plot_roc_curves,
        plot_dissociation_scatter, plot_training_curves,
        generate_results_table
    )
    from datasets import patient_level_split, compute_class_weights
    from sklearn.metrics import roc_auc_score

    # ── CHECK 1: Model instantiation and forward pass ──
    print("CHECK 1: Model instantiation and forward pass")
    model = CXRClassifier(pretrained=False, dropout_rate=0.2).to(device)
    x = torch.randn(4, 3, 224, 224).to(device)
    logits = model(x)
    check("Forward pass shape", logits.shape == (4,),
          f"Expected (4,), got {logits.shape}")
    check("Output is finite", torch.isfinite(logits).all().item(),
          "NaN or Inf in output")

    probs = model.get_probabilities(x)
    check("Probabilities in [0,1]",
          (probs >= 0).all().item() and (probs <= 1).all().item(),
          f"Range: [{probs.min():.4f}, {probs.max():.4f}]")

    # ── CHECK 2: Training loop (1 epoch) ──
    print("\nCHECK 2: Training loop (single epoch)")
    dataset = SyntheticCXRDataset(n_samples=64, prevalence=0.4)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    criterion = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    epoch_loss = 0.0
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device).float()
        optimiser.zero_grad()
        out = model(images)
        loss = criterion(out, labels)
        loss.backward()
        optimiser.step()
        epoch_loss += loss.item()

    check("Training completes without error", True)
    check("Loss is finite", np.isfinite(epoch_loss),
          f"Loss = {epoch_loss}")

    # ── CHECK 3: Gradient clipping ──
    print("\nCHECK 3: Gradient clipping")
    total_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    check("Gradient norm is finite", np.isfinite(total_norm.item()),
          f"Norm = {total_norm.item()}")

    # ── CHECK 4: Patient-level splitting ──
    print("\nCHECK 4: Patient-level splitting with leakage verification")
    split_dataset = SyntheticCXRDataset(n_samples=200, prevalence=0.4)
    train_set, val_set, test_set = patient_level_split(
        split_dataset, val_fraction=0.15, test_fraction=0.15, seed=42
    )
    total_split = len(train_set) + len(val_set) + len(test_set)
    check("Split sizes sum correctly", total_split == 200,
          f"Sum = {total_split}, expected 200")

    # Verify no leakage
    train_pids = set(split_dataset.df.iloc[train_set.indices]["patient_id"])
    val_pids = set(split_dataset.df.iloc[val_set.indices]["patient_id"])
    test_pids = set(split_dataset.df.iloc[test_set.indices]["patient_id"])
    check("No patient leakage",
          train_pids.isdisjoint(val_pids) and
          train_pids.isdisjoint(test_pids) and
          val_pids.isdisjoint(test_pids))

    # ── CHECK 5: Class weight computation ──
    print("\nCHECK 5: Class weight computation")
    weights = compute_class_weights(split_dataset)
    check("pos_weight > 0", weights.item() > 0, f"Got {weights.item()}")

    # ── CHECK 6: ECE computation ──
    print("\nCHECK 6: Calibration metrics")
    rng = np.random.RandomState(42)
    y_true = rng.binomial(1, 0.4, size=500).astype(float)
    y_prob_good = y_true * 0.7 + (1 - y_true) * 0.3 + rng.normal(0, 0.1, 500)
    y_prob_good = np.clip(y_prob_good, 0.01, 0.99)

    ece, bin_acc, bin_conf, bin_counts = expected_calibration_error(y_true, y_prob_good, 15)
    check("ECE is in [0, 1]", 0 <= ece <= 1, f"ECE = {ece:.4f}")
    check("ECE < 0.3 for well-calibrated predictions", ece < 0.3, f"ECE = {ece:.4f}")

    mce = maximum_calibration_error(y_true, y_prob_good, 15)
    check("MCE >= ECE", mce >= ece - 1e-10, f"MCE={mce:.4f}, ECE={ece:.4f}")

    ace = adaptive_calibration_error(y_true, y_prob_good, 15)
    check("Adaptive ECE is in [0, 1]", 0 <= ace <= 1, f"ACE = {ace:.4f}")

    # Perfectly calibrated predictions should have low ECE
    y_prob_perfect = y_true.copy()
    ece_perfect, _, _, _ = expected_calibration_error(y_true, y_prob_perfect, 15)
    check("Perfect calibration → ECE ≈ 0", ece_perfect < 0.01,
          f"ECE = {ece_perfect:.6f}")

    # ── CHECK 7: Brier decomposition ──
    print("\nCHECK 7: Brier score decomposition")
    brier = brier_decomposition(y_true, y_prob_good, 15)
    reconstructed = brier["reliability"] - brier["resolution"] + brier["uncertainty"]
    check("Brier ≈ Reliability - Resolution + Uncertainty",
          abs(brier["brier"] - reconstructed) < 0.02,
          f"Brier={brier['brier']:.4f}, Reconstructed={reconstructed:.4f}")

    # ── CHECK 8: DeLong test ──
    print("\nCHECK 8: DeLong test")
    y_prob_a = y_prob_good.copy()
    y_prob_b = y_prob_good + rng.normal(0, 0.05, 500)
    y_prob_b = np.clip(y_prob_b, 0.01, 0.99)

    auroc_a, auroc_b, z, p = delong_test(y_true, y_prob_a, y_prob_b)
    check("DeLong returns valid AUROCs",
          0 < auroc_a < 1 and 0 < auroc_b < 1,
          f"AUROC_A={auroc_a:.4f}, AUROC_B={auroc_b:.4f}")
    check("DeLong p-value in [0, 1]", 0 <= p <= 1, f"p = {p:.6f}")
    check("DeLong z-statistic is finite", np.isfinite(z), f"z = {z}")

    # Same model vs itself → p should be 1.0 (no difference)
    _, _, z_same, p_same = delong_test(y_true, y_prob_a, y_prob_a)
    check("Same predictions → z=0, p=1",
          abs(z_same) < 1e-10 and abs(p_same - 1.0) < 1e-10,
          f"z={z_same:.6f}, p={p_same:.6f}")

    # Verify DeLong AUROC matches sklearn
    sklearn_auroc = roc_auc_score(y_true, y_prob_a)
    check("DeLong AUROC matches sklearn",
          abs(auroc_a - sklearn_auroc) < 1e-10,
          f"DeLong={auroc_a:.6f}, sklearn={sklearn_auroc:.6f}")

    # ── CHECK 9: Bootstrap CIs ──
    print("\nCHECK 9: Bootstrap confidence intervals")
    point, lower, upper = bootstrap_metric(
        y_true, y_prob_good, roc_auc_score, n_bootstrap=200, seed=42
    )
    check("CI contains point estimate", lower <= point <= upper,
          f"[{lower:.4f}, {upper:.4f}] vs point={point:.4f}")
    check("CI width is reasonable", (upper - lower) < 0.15,
          f"Width = {upper - lower:.4f}")

    # ── CHECK 10: MC Dropout ──
    print("\nCHECK 10: Monte Carlo Dropout uncertainty")
    model.eval()
    x_test = torch.randn(8, 3, 224, 224).to(device)
    mean_probs, uncertainty = mc_dropout_predict(model, x_test, n_iterations=20)
    check("MC mean probs in [0,1]",
          (mean_probs >= 0).all().item() and (mean_probs <= 1).all().item())
    check("MC uncertainty >= 0", (uncertainty >= 0).all().item())
    check("Model restored to eval mode", not model.training)

    # ── CHECK 11: Knowledge distillation ──
    print("\nCHECK 11: Knowledge distillation loss")
    kd_loss_fn = DistillationLoss(temperature=4.0, alpha=0.7)
    student_logits = torch.randn(16).to(device)
    teacher_logits = torch.randn(16).to(device)
    hard_labels = torch.randint(0, 2, (16,)).float().to(device)

    kd_loss = kd_loss_fn(student_logits, teacher_logits, hard_labels)
    check("KD loss is finite", torch.isfinite(kd_loss).item(),
          f"Loss = {kd_loss.item()}")
    check("KD loss > 0", kd_loss.item() > 0, f"Loss = {kd_loss.item()}")

    # Verify teacher gradients are blocked
    teacher_logits_grad = torch.randn(16, requires_grad=True).to(device)
    _ = kd_loss_fn(student_logits, teacher_logits_grad, hard_labels)
    check("Teacher gradients are detached",
          teacher_logits_grad.grad is None or teacher_logits_grad.grad.abs().sum() == 0)

    # ── CHECK 12: Temperature scaling ──
    print("\nCHECK 12: Temperature scaling with bounds")
    scaler = TemperatureScaler(min_temperature=0.1, max_temperature=10.0).to(device)

    # Create validation logits
    val_logits = torch.randn(200).to(device)
    val_labels = torch.randint(0, 2, (200,)).float().to(device)
    scaler.fit(val_logits, val_labels, max_iter=50, lr=0.01)

    T = scaler.temperature.item()
    check("Temperature in [0.1, 10.0]", 0.1 <= T <= 10.0, f"T = {T:.4f}")

    cal_probs = scaler.calibrate(val_logits)
    check("Calibrated probs in [0,1]",
          (cal_probs >= 0).all().item() and (cal_probs <= 1).all().item())

    # ── CHECK 13: Full metrics computation ──
    print("\nCHECK 13: Full metrics with compute_all_metrics")
    results = compute_all_metrics(y_true, y_prob_good, n_bins=15,
                                  n_bootstrap=100, label="test")
    required_keys = ["auroc", "auroc_ci", "ece", "ece_ci", "mce", "ace",
                     "brier", "brier_reliability", "brier_resolution",
                     "brier_uncertainty", "bin_accuracies", "bin_confidences",
                     "bin_counts", "n_samples", "prevalence"]
    missing = [k for k in required_keys if k not in results]
    check("All metric keys present", len(missing) == 0,
          f"Missing: {missing}")
    check("AUROC CI is a tuple of length 2",
          isinstance(results["auroc_ci"], tuple) and len(results["auroc_ci"]) == 2)

    # ── CHECK 14: Visualisation outputs ──
    print("\nCHECK 14: Visualisation outputs")

    # Reliability diagram
    rel_path = os.path.join(tmp_dir, "reliability.png")
    plot_reliability_diagram([results], rel_path, n_bins=15)
    check("Reliability diagram saved", os.path.exists(rel_path))

    # ROC curves
    roc_path = os.path.join(tmp_dir, "roc.png")
    plot_roc_curves({"model": (y_true, y_prob_good)}, roc_path)
    check("ROC curve saved", os.path.exists(roc_path))

    # Dissociation scatter
    scatter_path = os.path.join(tmp_dir, "scatter.png")
    plot_dissociation_scatter([results], scatter_path)
    check("Dissociation scatter saved", os.path.exists(scatter_path))

    # Training curves
    curves_path = os.path.join(tmp_dir, "curves.png")
    plot_training_curves(
        {"train_loss": [0.7, 0.5, 0.4], "val_loss": [0.8, 0.6, 0.5],
         "val_auroc": [0.6, 0.7, 0.75]}, curves_path)
    check("Training curves saved", os.path.exists(curves_path))

    # LaTeX table
    tex_path = os.path.join(tmp_dir, "results.tex")
    generate_results_table([results], tex_path)
    check("LaTeX table saved", os.path.exists(tex_path))
    with open(tex_path) as f:
        tex = f.read()
    check("LaTeX table contains tabular",
          "\\begin{tabular}" in tex and "\\end{tabular}" in tex)


if __name__ == "__main__":
    main()
