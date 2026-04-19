"""
Evaluation metrics for cross-population CXR experiments.

Co-primary: AUROC (discrimination), ECE (calibration)
Secondary: Brier score with decomposition, MCE, adaptive ECE
Statistical: DeLong test (vectorised O(n log n)), bootstrap CIs
Visualisation: reliability diagrams, ROC curves, dissociation scatter, training curves
"""

__all__ = ["expected_calibration_error", "maximum_calibration_error", "adaptive_calibration_error", "brier_decomposition", "delong_test", "bootstrap_metric", "paired_bootstrap_ece_test", "clinical_threshold_analysis", "compute_all_metrics", "plot_reliability_diagram", "plot_roc_curves", "plot_dissociation_scatter", "plot_training_curves", "generate_results_table", "save_predictions"]


import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from scipy import stats
from typing import Tuple, Dict, List
import json
import os


# ─────────────────────────────────────────────────────────────
#  Expected Calibration Error (ECE) and variants
# ─────────────────────────────────────────────────────────────

def expected_calibration_error(y_true: np.ndarray,
                               y_prob: np.ndarray,
                               n_bins: int = 15
                               ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    ECE with equal-width binning (Naeini et al., 2015).
    ECE = sum_m (|B_m|/N) * |acc(B_m) - conf(B_m)|
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accuracies = np.zeros(n_bins)
    bin_confidences = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)

    for i in range(n_bins):
        lower, upper = bin_boundaries[i], bin_boundaries[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lower) & (y_prob <= upper)
        else:
            mask = (y_prob >= lower) & (y_prob < upper)

        bin_counts[i] = mask.sum()
        if bin_counts[i] > 0:
            bin_accuracies[i] = y_true[mask].mean()
            bin_confidences[i] = y_prob[mask].mean()

    weights = bin_counts / max(len(y_true), 1)
    ece = np.sum(weights * np.abs(bin_accuracies - bin_confidences))

    return ece, bin_accuracies, bin_confidences, bin_counts


def maximum_calibration_error(y_true: np.ndarray,
                               y_prob: np.ndarray,
                               n_bins: int = 15) -> float:
    """MCE: worst-case calibration error across bins."""
    _, bin_acc, bin_conf, bin_counts = expected_calibration_error(y_true, y_prob, n_bins)
    mask = bin_counts > 0
    if not mask.any():
        return 0.0
    return np.max(np.abs(bin_acc[mask] - bin_conf[mask]))


def adaptive_calibration_error(y_true: np.ndarray,
                                y_prob: np.ndarray,
                                n_bins: int = 15) -> float:
    """Adaptive ECE using equal-mass (quantile) binning."""
    sorted_indices = np.argsort(y_prob)
    bins = np.array_split(sorted_indices, n_bins)

    ace = 0.0
    n = len(y_true)
    for bin_indices in bins:
        if len(bin_indices) == 0:
            continue
        ace += (len(bin_indices) / n) * abs(
            y_true[bin_indices].mean() - y_prob[bin_indices].mean()
        )
    return ace


# ─────────────────────────────────────────────────────────────
#  Brier Score Decomposition
# ─────────────────────────────────────────────────────────────

def brier_decomposition(y_true: np.ndarray,
                        y_prob: np.ndarray,
                        n_bins: int = 15
                        ) -> Dict[str, float]:
    """
    Murphy (1973) decomposition: Brier = Reliability - Resolution + Uncertainty

    - Reliability (calibration): lower is better
    - Resolution (discrimination ability): higher is better
    - Uncertainty (inherent data variability): fixed for a given dataset
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    base_rate = y_true.mean()

    # Bin predictions
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    reliability = 0.0
    resolution = 0.0

    for i in range(n_bins):
        lower, upper = bin_boundaries[i], bin_boundaries[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lower) & (y_prob <= upper)
        else:
            mask = (y_prob >= lower) & (y_prob < upper)

        n_k = mask.sum()
        if n_k == 0:
            continue

        bin_acc = y_true[mask].mean()
        bin_conf = y_prob[mask].mean()

        reliability += (n_k / n) * (bin_acc - bin_conf) ** 2
        resolution += (n_k / n) * (bin_acc - base_rate) ** 2

    uncertainty = base_rate * (1 - base_rate)
    brier = brier_score_loss(y_true, y_prob)

    return {
        "brier": brier,
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
    }


# ─────────────────────────────────────────────────────────────
#  DeLong Test — Vectorised O(n log n)
# ─────────────────────────────────────────────────────────────

def _fast_delong_placement(y_true: np.ndarray,
                            y_score: np.ndarray
                            ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute structural components for DeLong test using the
    Wilcoxon-Mann-Whitney rank relationship (Bamber, 1975).

    For each positive sample i with overall rank r_i and within-positive
    rank r_i^+: V10_i = (r_i - r_i^+) / n_neg
    This gives the fraction of negatives ranked below positive i.
    Symmetric formula for V01 on negatives.

    Complexity: O(n log n) via sorting. No pairwise comparisons.
    """
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    n_pos = pos_mask.sum()
    n_neg = neg_mask.sum()

    # Step 1: Compute midranks across ALL samples (handles ties correctly)
    order = np.argsort(y_score)
    ranks = np.zeros(len(y_score), dtype=float)
    i = 0
    n = len(y_score)
    while i < n:
        j = i
        while j < n and y_score[order[j]] == y_score[order[i]]:
            j += 1
        midrank = 0.5 * (i + j + 1)  # 1-indexed midrank
        ranks[order[i:j]] = midrank
        i = j

    # Step 2: Extract ranks for each class
    pos_ranks = ranks[pos_mask]
    neg_ranks = ranks[neg_mask]

    # Step 3: V10 — placement values for positive samples
    # Sort positives by score to get within-class rank (1, 2, ..., n_pos)
    pos_sort = np.argsort(y_score[pos_mask])
    v10 = np.empty(n_pos, dtype=float)
    v10[pos_sort] = (pos_ranks[pos_sort] - np.arange(1, n_pos + 1)) / n_neg

    # Step 4: V01 — placement values for negative samples (symmetric)
    neg_sort = np.argsort(y_score[neg_mask])
    v01 = np.empty(n_neg, dtype=float)
    v01[neg_sort] = (neg_ranks[neg_sort] - np.arange(1, n_neg + 1)) / n_pos

    return v10, v01


def delong_test(y_true: np.ndarray,
                y_prob_a: np.ndarray,
                y_prob_b: np.ndarray) -> Tuple[float, float, float, float]:
    """
    DeLong's test for comparing two correlated AUROCs (DeLong et al., 1988).
    Tests H0: AUROC_A = AUROC_B on the same labels.

    Returns: (auroc_a, auroc_b, z_statistic, p_value)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob_a = np.asarray(y_prob_a, dtype=float)
    y_prob_b = np.asarray(y_prob_b, dtype=float)

    n_pos = (y_true == 1).sum()
    n_neg = (y_true == 0).sum()

    if n_pos == 0 or n_neg == 0:
        return np.nan, np.nan, 0.0, 1.0

    auroc_a = roc_auc_score(y_true, y_prob_a)
    auroc_b = roc_auc_score(y_true, y_prob_b)

    v10_a, v01_a = _fast_delong_placement(y_true, y_prob_a)
    v10_b, v01_b = _fast_delong_placement(y_true, y_prob_b)

    # Covariance
    s10 = np.cov(v10_a, v10_b) if len(v10_a) > 1 else np.zeros((2, 2))
    s01 = np.cov(v01_a, v01_b) if len(v01_a) > 1 else np.zeros((2, 2))
    s = s10 / n_pos + s01 / n_neg

    diff = auroc_a - auroc_b
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]

    if var <= 0:
        return auroc_a, auroc_b, 0.0, 1.0

    z = diff / np.sqrt(var)
    p_value = 2 * stats.norm.sf(abs(z))

    return auroc_a, auroc_b, z, p_value


# ─────────────────────────────────────────────────────────────
#  Bootstrap Confidence Intervals
# ─────────────────────────────────────────────────────────────

def bootstrap_metric(y_true: np.ndarray,
                     y_prob: np.ndarray,
                     metric_fn,
                     n_bootstrap: int = 1000,
                     confidence: float = 0.95,
                     seed: int = 42) -> Tuple[float, float, float]:
    """Bootstrap CI for any metric. Returns (point, lower, upper)."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    point = metric_fn(y_true, y_prob)
    values = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            values.append(metric_fn(y_true[idx], y_prob[idx]))
        except (ValueError, ZeroDivisionError):
            continue

    if len(values) < 10:
        return point, point, point

    values = np.array(values)
    alpha = (1 - confidence) / 2
    return point, np.percentile(values, 100 * alpha), np.percentile(values, 100 * (1 - alpha))


def paired_bootstrap_ece_test(y_true: np.ndarray,
                               y_prob_a: np.ndarray,
                               y_prob_b: np.ndarray,
                               n_bins: int = 15,
                               n_bootstrap: int = 1000,
                               seed: int = 42) -> Tuple[float, float, float]:
    """
    Paired bootstrap test for ECE difference between two models.

    DeLong tests AUROC differences. This is the calibration equivalent:
    tests whether the ECE difference between two models on the same data
    is statistically significant.

    Returns: (ece_diff, p_value, ci_width)
        ece_diff: ECE_A - ECE_B (positive = A is worse calibrated)
        p_value: two-sided p-value for H0: ECE_A = ECE_B
        ci_width: 95% CI width of the difference
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)

    ece_a = expected_calibration_error(y_true, y_prob_a, n_bins)[0]
    ece_b = expected_calibration_error(y_true, y_prob_b, n_bins)[0]
    observed_diff = ece_a - ece_b

    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        ea = expected_calibration_error(y_true[idx], y_prob_a[idx], n_bins)[0]
        eb = expected_calibration_error(y_true[idx], y_prob_b[idx], n_bins)[0]
        diffs.append(ea - eb)

    diffs = np.array(diffs)
    if len(diffs) < 10:
        return observed_diff, 1.0, 0.0

    # Two-sided p-value: proportion of bootstrap diffs on opposite side of zero
    p_value = 2 * min(np.mean(diffs >= 0), np.mean(diffs <= 0))
    ci_width = np.percentile(diffs, 97.5) - np.percentile(diffs, 2.5)

    return observed_diff, p_value, ci_width


def clinical_threshold_analysis(y_true: np.ndarray,
                                 y_prob: np.ndarray,
                                 thresholds: List[float] = None,
                                 label: str = "model") -> Dict:
    """
    Analyse model behaviour at clinically relevant decision thresholds.

    The literature review argues that probabilities, not rankings, drive
    clinical decisions (Section 2.3). This function shows what happens at
    the thresholds where clinicians actually act: sensitivity, specificity,
    PPV, NPV, and the number of patients affected by each threshold.

    Returns dict mapping each threshold to its clinical performance metrics.
    """
    if thresholds is None:
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    results = {"label": label, "thresholds": {}}

    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        tn = ((pred == 0) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()

        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        ppv = tp / max(tp + fp, 1)
        npv = tn / max(tn + fn, 1)

        results["thresholds"][str(t)] = {
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "ppv": float(ppv),
            "npv": float(npv),
            "n_positive_predictions": int(pred.sum()),
            "n_total": int(len(pred)),
        }

    return results


def compute_all_metrics(y_true: np.ndarray,
                        y_prob: np.ndarray,
                        n_bins: int = 15,
                        n_bootstrap: int = 1000,
                        label: str = "model") -> Dict:
    """Compute all metrics with bootstrap CIs."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    # AUROC
    auroc, auroc_lo, auroc_hi = bootstrap_metric(
        y_true, y_prob, roc_auc_score, n_bootstrap
    )

    # ECE
    ece_fn = lambda yt, yp: expected_calibration_error(yt, yp, n_bins)[0]
    ece, ece_lo, ece_hi = bootstrap_metric(y_true, y_prob, ece_fn, n_bootstrap)

    # MCE
    mce = maximum_calibration_error(y_true, y_prob, n_bins)

    # Adaptive ECE
    ace = adaptive_calibration_error(y_true, y_prob, n_bins)

    # Brier decomposition
    brier = brier_decomposition(y_true, y_prob, n_bins)

    # Full ECE bins
    _, bin_acc, bin_conf, bin_counts = expected_calibration_error(y_true, y_prob, n_bins)

    return {
        "label": label,
        "auroc": auroc,
        "auroc_ci": (auroc_lo, auroc_hi),
        "ece": ece,
        "ece_ci": (ece_lo, ece_hi),
        "mce": mce,
        "ace": ace,
        "brier": brier["brier"],
        "brier_reliability": brier["reliability"],
        "brier_resolution": brier["resolution"],
        "brier_uncertainty": brier["uncertainty"],
        "bin_accuracies": bin_acc,
        "bin_confidences": bin_conf,
        "bin_counts": bin_counts,
        "n_samples": len(y_true),
        "prevalence": float(y_true.mean()),
    }


# ─────────────────────────────────────────────────────────────
#  Visualisations
# ─────────────────────────────────────────────────────────────

def plot_reliability_diagram(results_list: List[Dict],
                             save_path: str,
                             n_bins: int = 15,
                             figsize: Tuple = (8, 7)) -> None:
    """Reliability diagram with histogram of predictions."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, height_ratios=[3, 1],
                                    gridspec_kw={"hspace": 0.05})

    colours = plt.cm.tab10(np.linspace(0, 0.7, len(results_list)))
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centres = (bin_edges[:-1] + bin_edges[1:]) / 2

    ax1.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration", alpha=0.6)

    for result, colour in zip(results_list, colours):
        mask = result["bin_counts"] > 0
        ax1.plot(result["bin_confidences"][mask], result["bin_accuracies"][mask],
                 "o-", color=colour, linewidth=2, markersize=5,
                 label=f'{result["label"]} (ECE={result["ece"]:.3f})')

        ax2.bar(bin_centres, result["bin_counts"] / result["n_samples"],
                width=1.0 / n_bins * 0.8, alpha=0.4, color=colour)

    ax1.set_ylabel("Observed frequency", fontsize=11)
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
    ax1.legend(loc="lower right", fontsize=8)
    ax1.set_title("Reliability diagram", fontsize=13, fontweight="bold")
    ax1.set_xticklabels([])
    ax1.grid(True, alpha=0.15)

    ax2.set_xlabel("Mean predicted probability", fontsize=11)
    ax2.set_ylabel("Fraction", fontsize=9)
    ax2.set_xlim(0, 1)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_roc_curves(results_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
                    save_path: str, figsize: Tuple = (8, 7)) -> None:
    """ROC curves for multiple conditions."""
    fig, ax = plt.subplots(figsize=figsize)
    colours = plt.cm.tab10(np.linspace(0, 0.7, len(results_dict)))

    for (label, (y_true, y_prob)), colour in zip(results_dict.items(), colours):
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auroc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, color=colour, linewidth=2,
                label=f"{label} (AUROC={auroc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False positive rate", fontsize=11)
    ax.set_ylabel("True positive rate", fontsize=11)
    ax.set_title("ROC curves", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.15)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_dissociation_scatter(results_list: List[Dict],
                               save_path: str, figsize: Tuple = (8, 7)) -> None:
    """AUROC vs ECE scatter — visualises calibration-discrimination dissociation."""
    fig, ax = plt.subplots(figsize=figsize)
    colours = plt.cm.tab10(np.linspace(0, 0.7, len(results_list)))

    for result, colour in zip(results_list, colours):
        ax.errorbar(
            result["auroc"], result["ece"],
            xerr=[[result["auroc"] - result["auroc_ci"][0]],
                   [result["auroc_ci"][1] - result["auroc"]]],
            yerr=[[result["ece"] - result["ece_ci"][0]],
                   [result["ece_ci"][1] - result["ece"]]],
            fmt="o", color=colour, markersize=10, capsize=5,
            label=result["label"])

    ax.set_xlabel("AUROC (discrimination →)", fontsize=11)
    ax.set_ylabel("ECE (miscalibration →)", fontsize=11)
    ax.set_title("Calibration–discrimination dissociation", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.15)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_training_curves(history: Dict[str, List[float]],
                         save_path: str, figsize: Tuple = (12, 5)) -> None:
    """
    Plot training/validation loss and AUROC across epochs.
    history keys: train_loss, val_loss, val_auroc
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "b-", label="Train loss", linewidth=1.5)
    ax1.plot(epochs, history["val_loss"], "r-", label="Val loss", linewidth=1.5)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Loss curves", fontweight="bold")
    ax1.legend(); ax1.grid(True, alpha=0.15)

    ax2.plot(epochs, history["val_auroc"], "g-", linewidth=1.5)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("AUROC")
    ax2.set_title("Validation AUROC", fontweight="bold")
    ax2.grid(True, alpha=0.15)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_results_table(results_list: List[Dict], save_path: str) -> None:
    """Generate LaTeX results table."""
    header = (
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Discrimination and calibration across experimental conditions.}\n"
        "\\label{tab:results}\n"
        "\\begin{tabular}{lccccc}\n\\toprule\n"
        "Condition & AUROC (95\\% CI) & ECE (95\\% CI) & MCE & Brier & $N$ \\\\\n"
        "\\midrule\n"
    )
    rows = []
    for r in results_list:
        row = (
            f'{r["label"]} & '
            f'{r["auroc"]:.3f} ({r["auroc_ci"][0]:.3f}--{r["auroc_ci"][1]:.3f}) & '
            f'{r["ece"]:.3f} ({r["ece_ci"][0]:.3f}--{r["ece_ci"][1]:.3f}) & '
            f'{r["mce"]:.3f} & '
            f'{r["brier"]:.3f} & '
            f'{r["n_samples"]} \\\\'
        )
        rows.append(row)

    footer = "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"

    with open(save_path, "w") as f:
        f.write(header + "\n".join(rows) + footer)


def save_predictions(y_true: np.ndarray, y_prob: np.ndarray,
                     label: str, save_dir: str) -> None:
    """Save per-sample predictions for post-hoc analysis."""
    path = os.path.join(save_dir, f"predictions_{label.replace(' ', '_')}.npz")
    np.savez(path, y_true=y_true, y_prob=y_prob, label=label)
