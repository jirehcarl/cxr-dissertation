"""
main.py — Complete experimental pipeline.

Run: python main.py

Pipeline:
  1. Load datasets, compute class weights, log split statistics
  2. Train DenseNet-121 on CheXpert (source domain)
  3. Evaluate source model on all datasets (baseline)
  4. Fine-tune on each target
  5. Knowledge distillation on each target
  6. Temperature scaling (post-hoc calibration)
  7. DeLong tests for statistical comparisons
  8. Save: results.json, predictions.npz, all plots, LaTeX table
"""

import os
import json
import numpy as np
import torch

from config import ExperimentConfig
from datasets import (
    CheXpertDataset, VinDrCXRDataset, ShenzhenTBDataset,
    get_train_transforms, get_eval_transforms,
    patient_level_split, patient_level_kfold,
    compute_class_weights, make_dataloader
)
from models import CXRClassifier, create_teacher_student
from train import (
    set_seed, train_source_model, fine_tune, distill,
    calibrate_model, full_evaluation, print_results_summary
)
from metrics import (
    delong_test, paired_bootstrap_ece_test, clinical_threshold_analysis,
    plot_reliability_diagram, plot_roc_curves,
    plot_dissociation_scatter, generate_results_table
)
from logging_config import setup_logging, get_logger

logger = get_logger()


def main():
    cfg = ExperimentConfig()

    # Initialise structured logging (console + file)
    global logger
    logger = setup_logging(
        log_dir=cfg.paths.log_dir,
        experiment_name=cfg.experiment_name
    )

    set_seed(cfg.training.seed)
    device = cfg.training.device if torch.cuda.is_available() else "cpu"
    cfg.training.device = device
    logger.info(f"Device: {device}")
    if device == "cuda":
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    if device == "cpu":
        cfg.training.use_amp = False
        cfg.finetune.use_amp = False
        cfg.distillation.use_amp = False
        logger.info("  AMP disabled (CPU mode)")

    # Save complete configuration for reproducibility audit
    import dataclasses
    config_dict = dataclasses.asdict(cfg)
    config_path = os.path.join(cfg.paths.results_dir, "experiment_config.json")
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2, default=str)
    logger.info(f"  Config saved: {config_path}")

    # Stage timing
    import time
    stage_times = {}

    def timed_stage(name):
        """Context manager for timing pipeline stages."""
        class _Timer:
            def __enter__(self):
                self.start = time.time()
                logger.info(f"\n{'=' * 60}")
                logger.info(f"{name}")
                logger.info(f"{'=' * 60}")
                return self
            def __exit__(self, *args):
                elapsed = time.time() - self.start
                stage_times[name] = elapsed
                logger.info(f"  [{name}] completed in {elapsed:.1f}s")
                if device == "cuda":
                    mem = torch.cuda.max_memory_allocated() / 1e9
                    logger.info(f"  Peak GPU memory: {mem:.2f} GB")
        return _Timer()

    # ══════════════════════════════════════════════════════════
    #  1. LOAD DATASETS
    # ══════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("LOADING DATASETS")
    logger.info("=" * 60)

    # ── CheXpert (source) ──
    logger.info("\nCheXpert (source):")
    chexpert_train = CheXpertDataset(
        csv_path=cfg.paths.chexpert_train_csv,
        root_dir=cfg.paths.chexpert_root,
        transform=get_train_transforms(cfg.training.image_size),
        frontal_only=True,
    )
    chexpert_val = CheXpertDataset(
        csv_path=cfg.paths.chexpert_valid_csv,
        root_dir=cfg.paths.chexpert_root,
        transform=get_eval_transforms(cfg.training.image_size),
        frontal_only=True,
    )

    # Class weights for imbalanced CheXpert
    source_pos_weight = compute_class_weights(chexpert_train)

    chexpert_train_loader = make_dataloader(
        chexpert_train, cfg.training.batch_size, shuffle=True,
        num_workers=cfg.training.num_workers, seed=cfg.training.seed
    )
    chexpert_val_loader = make_dataloader(
        chexpert_val, cfg.training.batch_size, shuffle=False,
        num_workers=cfg.training.num_workers
    )

    # ── VinDr-CXR (target — Vietnam) ──
    # VinDr-CXR has an official train/test split:
    #   - Training: 3-radiologist consensus per image
    #   - Test: 5-radiologist consensus per image (stronger ground truth)
    # We use the official test set for evaluation (matching the literature
    # review's claim about 5-radiologist consensus) and split the training
    # set into train/val for fine-tuning and distillation.
    logger.info("\nVinDr-CXR (target — Vietnam):")

    # Training portion: split into train/val for adaptation
    vindr_train_full = VinDrCXRDataset(
        csv_path=cfg.paths.vindr_train_csv,
        image_dir=cfg.paths.vindr_image_dir,
        transform=get_eval_transforms(cfg.training.image_size),
    )

    logger.info("  Splitting training set (patient-level, for adaptation):")
    vindr_train_set, vindr_val_set, _ = patient_level_split(
        vindr_train_full, val_fraction=0.15, test_fraction=0.01, seed=cfg.training.seed
    )

    # Augmented version for training splits
    vindr_train_aug = VinDrCXRDataset(
        csv_path=cfg.paths.vindr_train_csv,
        image_dir=cfg.paths.vindr_image_dir,
        transform=get_train_transforms(cfg.training.image_size),
    )
    vindr_train_aug_subset = torch.utils.data.Subset(vindr_train_aug, vindr_train_set.indices)

    vindr_pos_weight = compute_class_weights(vindr_train_full, vindr_train_set.indices)

    vindr_train_loader = make_dataloader(
        vindr_train_aug_subset, cfg.finetune.batch_size, shuffle=True,
        num_workers=cfg.training.num_workers, seed=cfg.training.seed
    )
    vindr_val_loader = make_dataloader(
        vindr_val_set, cfg.training.batch_size, shuffle=False,
        num_workers=cfg.training.num_workers
    )

    # Official VinDr-CXR test set: 5-radiologist consensus ground truth
    # This is the held-out evaluation set with stronger labels than the
    # 3-radiologist training annotations (Nguyen et al., 2022).
    vindr_test = VinDrCXRDataset(
        csv_path=cfg.paths.vindr_test_csv,
        image_dir=cfg.paths.vindr_test_image_dir,
        transform=get_eval_transforms(cfg.training.image_size),
    )
    vindr_test_loader = make_dataloader(
        vindr_test, cfg.training.batch_size, shuffle=False,
        num_workers=cfg.training.num_workers
    )

    # ── Shenzhen TB (target — China) ──
    logger.info("\nShenzhen TB (target — China):")
    shenzhen_full = ShenzhenTBDataset(
        image_dir=cfg.paths.shenzhen_image_dir,
        transform=get_eval_transforms(cfg.training.image_size),
    )

    logger.info("  Splitting (patient-level):")
    sz_train_set, sz_val_set, sz_test_set = patient_level_split(
        shenzhen_full, val_fraction=0.15, test_fraction=0.15, seed=cfg.training.seed
    )

    shenzhen_train_aug = ShenzhenTBDataset(
        image_dir=cfg.paths.shenzhen_image_dir,
        transform=get_train_transforms(cfg.training.image_size),
    )
    sz_train_aug_subset = torch.utils.data.Subset(shenzhen_train_aug, sz_train_set.indices)

    sz_pos_weight = compute_class_weights(shenzhen_full, sz_train_set.indices)

    sz_train_loader = make_dataloader(
        sz_train_aug_subset, cfg.finetune.batch_size, shuffle=True,
        num_workers=cfg.training.num_workers, seed=cfg.training.seed
    )
    sz_val_loader = make_dataloader(
        sz_val_set, cfg.training.batch_size, shuffle=False,
        num_workers=cfg.training.num_workers
    )
    sz_test_loader = make_dataloader(
        sz_test_set, cfg.training.batch_size, shuffle=False,
        num_workers=cfg.training.num_workers
    )

    # ── Prevalence comparison (supports Section 2.2 label shift analysis) ──
    # The lit review argues that prevalence differences between populations
    # constitute label shift that degrades calibration even when discrimination
    # holds. This summary quantifies the shift the model will encounter.
    logger.info("\n" + "-" * 60)
    logger.info("PREVALENCE COMPARISON (label shift quantification)")
    logger.info("-" * 60)
    prevalence_summary = {
        "CheXpert (US, source)": float(chexpert_train.df["binary_label"].mean()),
        "VinDr-CXR (Vietnam, target)": float(vindr_test.df["binary_label"].mean()),
        "Shenzhen TB (China, target)": float(shenzhen_full.df["binary_label"].mean()),
    }
    for name, prev in prevalence_summary.items():
        logger.info(f"  {name}: {prev:.3f}")
    logger.info(f"  Source→VinDr shift: {abs(prevalence_summary['CheXpert (US, source)'] - prevalence_summary['VinDr-CXR (Vietnam, target)']):.3f}")
    logger.info(f"  Source→Shenzhen shift: {abs(prevalence_summary['CheXpert (US, source)'] - prevalence_summary['Shenzhen TB (China, target)']):.3f}")

    # ══════════════════════════════════════════════════════════
    #  2. SOURCE TRAINING
    # ══════════════════════════════════════════════════════════
    with timed_stage("Source Training (CheXpert)"):
        source_model = CXRClassifier(pretrained=True)
        source_checkpoint, source_history = train_source_model(
            source_model, chexpert_train_loader, chexpert_val_loader, cfg,
            pos_weight=source_pos_weight
        )

    # ══════════════════════════════════════════════════════════
    #  3. BASELINE EVALUATION (source model, no adaptation)
    # ══════════════════════════════════════════════════════════
    with timed_stage("Baseline Evaluation"):
        all_results = {}

        source_model.load_state_dict(torch.load(source_checkpoint, weights_only=True))
        source_model.to(device)

        logger.info("\nEvaluating: CheXpert (source)")
        all_results["CheXpert (source)"] = full_evaluation(
            source_model, chexpert_val_loader, cfg, "CheXpert_source"
        )

        logger.info("Evaluating: VinDr-CXR (unadapted)")
        all_results["VinDr-CXR (unadapted)"] = full_evaluation(
            source_model, vindr_test_loader, cfg, "VinDr_unadapted"
        )

        logger.info("Evaluating: Shenzhen TB (unadapted)")
        all_results["Shenzhen TB (unadapted)"] = full_evaluation(
            source_model, sz_test_loader, cfg, "Shenzhen_unadapted"
        )

    # ══════════════════════════════════════════════════════════
    #  4. FINE-TUNING
    # ══════════════════════════════════════════════════════════
    with timed_stage("Fine-Tuning"):
        # VinDr-CXR
        ft_vindr_model = CXRClassifier(pretrained=False)
        ft_vindr_model.load_state_dict(torch.load(source_checkpoint, weights_only=True))
        fine_tune(ft_vindr_model, vindr_train_loader, vindr_val_loader, cfg, "VinDr-CXR",
                  pos_weight=vindr_pos_weight)
        all_results["VinDr-CXR (fine-tuned)"] = full_evaluation(
            ft_vindr_model, vindr_test_loader, cfg, "VinDr_finetuned"
        )

        # Shenzhen TB
        ft_sz_model = CXRClassifier(pretrained=False)
        ft_sz_model.load_state_dict(torch.load(source_checkpoint, weights_only=True))
        fine_tune(ft_sz_model, sz_train_loader, sz_val_loader, cfg, "Shenzhen TB",
                  pos_weight=sz_pos_weight)
        all_results["Shenzhen TB (fine-tuned)"] = full_evaluation(
            ft_sz_model, sz_test_loader, cfg, "Shenzhen_finetuned"
        )

    # ══════════════════════════════════════════════════════════
    #  5. KNOWLEDGE DISTILLATION
    # ══════════════════════════════════════════════════════════
    with timed_stage("Knowledge Distillation"):
        teacher_vindr, student_vindr = create_teacher_student(source_checkpoint, device)
        distill(teacher_vindr, student_vindr, vindr_train_loader, vindr_val_loader, cfg, "VinDr-CXR")
        all_results["VinDr-CXR (distilled)"] = full_evaluation(
            student_vindr, vindr_test_loader, cfg, "VinDr_distilled"
        )

        teacher_sz, student_sz = create_teacher_student(source_checkpoint, device)
        distill(teacher_sz, student_sz, sz_train_loader, sz_val_loader, cfg, "Shenzhen TB")
        all_results["Shenzhen TB (distilled)"] = full_evaluation(
            student_sz, sz_test_loader, cfg, "Shenzhen_distilled"
        )

    # ══════════════════════════════════════════════════════════
    #  6. TEMPERATURE SCALING
    # ══════════════════════════════════════════════════════════
    with timed_stage("Temperature Scaling"):
        calibration_conditions = {
            "VinDr-CXR (unadapted)": (source_model, vindr_val_loader, vindr_test_loader),
            "VinDr-CXR (fine-tuned)": (ft_vindr_model, vindr_val_loader, vindr_test_loader),
            "VinDr-CXR (distilled)": (student_vindr, vindr_val_loader, vindr_test_loader),
            "Shenzhen TB (unadapted)": (source_model, sz_val_loader, sz_test_loader),
            "Shenzhen TB (fine-tuned)": (ft_sz_model, sz_val_loader, sz_test_loader),
            "Shenzhen TB (distilled)": (student_sz, sz_val_loader, sz_test_loader),
        }

        for cond_name, (model, val_loader, test_loader) in calibration_conditions.items():
            logger.info(f"\n  Fitting temperature: {cond_name}")
            scaler = calibrate_model(model, val_loader, cfg, cond_name)
            cal_result = full_evaluation(model, test_loader, cfg, cond_name, temp_scaler=scaler)
            all_results[cond_name]["calibrated"] = cal_result.get("calibrated")

    # ══════════════════════════════════════════════════════════
    #  7. STATISTICAL TESTS
    # ══════════════════════════════════════════════════════════
    with timed_stage("Statistical Comparisons"):
        delong_results = []

        for target in ["VinDr-CXR", "Shenzhen TB"]:
            unadapted = all_results[f"{target} (unadapted)"]
            finetuned = all_results[f"{target} (fine-tuned)"]
            distilled = all_results[f"{target} (distilled)"]

            pairs = [
                (f"{target}: unadapted vs fine-tuned", unadapted, finetuned),
                (f"{target}: unadapted vs distilled", unadapted, distilled),
                (f"{target}: fine-tuned vs distilled", finetuned, distilled),
            ]

            for name, res_a, res_b in pairs:
                auroc_a, auroc_b, z, p = delong_test(
                    res_a["y_true"], res_a["y_prob"], res_b["y_prob"]
                )
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
                line = (f"  {name}: AUROC {auroc_a:.3f} vs {auroc_b:.3f}, "
                        f"z={z:.3f}, p={p:.4f} {sig}")
                delong_results.append(line)
                logger.info(line)

                ece_diff, ece_p, ece_ci = paired_bootstrap_ece_test(
                    res_a["y_true"], res_a["y_prob"], res_b["y_prob"],
                    n_bins=cfg.evaluation.ece_n_bins, n_bootstrap=500
                )
                ece_sig = "***" if ece_p < 0.001 else "**" if ece_p < 0.01 else "*" if ece_p < 0.05 else "ns"
                ece_line = (f"    ECE diff: {ece_diff:+.3f}, p={ece_p:.4f} {ece_sig}")
                delong_results.append(ece_line)
                logger.info(ece_line)

        # Clinical threshold analysis (supports Section 2.3)
        logger.info("\n  CLINICAL THRESHOLD ANALYSIS")
        threshold_results = {}
        for cond in ["VinDr-CXR (unadapted)", "VinDr-CXR (fine-tuned)",
                     "Shenzhen TB (unadapted)", "Shenzhen TB (fine-tuned)"]:
            r = all_results[cond]
            ta = clinical_threshold_analysis(
                r["y_true"], r["y_prob"],
                thresholds=[0.3, 0.5, 0.7], label=cond
            )
            threshold_results[cond] = ta
            for t, m in ta["thresholds"].items():
                logger.info(
                    f"  {cond} @ p={t}: sens={m['sensitivity']:.3f}, "
                    f"spec={m['specificity']:.3f}, PPV={m['ppv']:.3f}, "
                    f"NPV={m['npv']:.3f}"
                )

        # Epistemic uncertainty comparison (Methodology §3.3)
        # Tests whether target populations show elevated uncertainty
        logger.info("\n  CROSS-POPULATION EPISTEMIC UNCERTAINTY")
        uncertainty_summary = {}
        for cond in ["CheXpert (source)", "VinDr-CXR (unadapted)",
                     "Shenzhen TB (unadapted)", "VinDr-CXR (fine-tuned)",
                     "Shenzhen TB (fine-tuned)", "VinDr-CXR (distilled)",
                     "Shenzhen TB (distilled)"]:
            if cond in all_results and "mc_dropout" in all_results[cond]:
                mc = all_results[cond]["mc_dropout"]
                uncertainty_summary[cond] = mc
                corr = mc.get("uncertainty_error_correlation", "N/A")
                logger.info(
                    f"  {cond}: mean_unc={mc['mean_epistemic_uncertainty']:.4f}, "
                    f"unc-error corr={corr}"
                )

    # ══════════════════════════════════════════════════════════
    #  8. K-FOLD STABILITY ANALYSIS (Shenzhen TB)
    # ══════════════════════════════════════════════════════════
    with timed_stage("K-Fold Stability (Shenzhen TB, k=5)"):
        kfold_results = {"unadapted": [], "fine-tuned": [], "distilled": []}

        shenzhen_eval = ShenzhenTBDataset(
            image_dir=cfg.paths.shenzhen_image_dir,
            transform=get_eval_transforms(cfg.training.image_size),
        )
        shenzhen_aug = ShenzhenTBDataset(
            image_dir=cfg.paths.shenzhen_image_dir,
            transform=get_train_transforms(cfg.training.image_size),
        )

        for fold_idx, train_set, val_set, test_set in patient_level_kfold(
            shenzhen_eval, n_folds=5, seed=cfg.training.seed
        ):
            fold_train_aug = torch.utils.data.Subset(shenzhen_aug, train_set.indices)
            fold_train_loader = make_dataloader(fold_train_aug, cfg.finetune.batch_size,
                shuffle=True, num_workers=cfg.training.num_workers,
                seed=cfg.training.seed + fold_idx)
            fold_val_loader = make_dataloader(val_set, cfg.training.batch_size,
                shuffle=False, num_workers=cfg.training.num_workers)
            fold_test_loader = make_dataloader(test_set, cfg.training.batch_size,
                shuffle=False, num_workers=cfg.training.num_workers)

            # (a) Unadapted source model
            source_model.load_state_dict(torch.load(source_checkpoint, weights_only=True))
            source_model.to(device)
            fold_res = full_evaluation(source_model, fold_test_loader, cfg, f"SZ_unadapted_f{fold_idx}")
            kfold_results["unadapted"].append(fold_res["uncalibrated"])

            # (b) Fine-tuned
            ft_model = CXRClassifier(pretrained=False)
            ft_model.load_state_dict(torch.load(source_checkpoint, weights_only=True))
            fine_tune(ft_model, fold_train_loader, fold_val_loader, cfg, f"SZ_fold{fold_idx}")
            fold_res_ft = full_evaluation(ft_model, fold_test_loader, cfg, f"SZ_finetuned_f{fold_idx}")
            kfold_results["fine-tuned"].append(fold_res_ft["uncalibrated"])

            # (c) Distilled
            teacher_f, student_f = create_teacher_student(source_checkpoint, device)
            distill(teacher_f, student_f, fold_train_loader, fold_val_loader, cfg, f"SZ_fold{fold_idx}")
            fold_res_kd = full_evaluation(student_f, fold_test_loader, cfg, f"SZ_distilled_f{fold_idx}")
            kfold_results["distilled"].append(fold_res_kd["uncalibrated"])

        # Aggregate k-fold results
        kfold_summary = {}
        for cond, fold_list in kfold_results.items():
            aurocs = [r["auroc"] for r in fold_list]
            eces = [r["ece"] for r in fold_list]
            kfold_summary[f"SZ_{cond}_kfold"] = {
                "auroc_mean": float(np.mean(aurocs)),
                "auroc_std": float(np.std(aurocs)),
                "ece_mean": float(np.mean(eces)),
                "ece_std": float(np.std(eces)),
                "per_fold_auroc": [float(a) for a in aurocs],
                "per_fold_ece": [float(e) for e in eces],
            }
            logger.info(
                f"  {cond:<18} "
                f"AUROC {np.mean(aurocs):.3f} +/- {np.std(aurocs):.3f}  "
                f"ECE {np.mean(eces):.3f} +/- {np.std(eces):.3f}"
            )

    # ══════════════════════════════════════════════════════════
    #  9. SAVE EVERYTHING
    # ══════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("SAVING RESULTS")
    logger.info("=" * 60)

    results_dir = cfg.paths.results_dir
    print_results_summary(all_results)

    # Collect plot data
    uncal_list = []
    roc_dict = {}
    for cond, r in all_results.items():
        uncal = r.get("uncalibrated", r)
        if isinstance(uncal, dict) and "auroc" in uncal:
            uncal["label"] = cond  # Override label for plot legend
            uncal_list.append(uncal)
        if "y_true" in r and "y_prob" in r:
            roc_dict[cond] = (r["y_true"], r["y_prob"])

    # Reliability diagram
    plot_reliability_diagram(uncal_list,
        os.path.join(results_dir, "reliability_diagram.png"),
        n_bins=cfg.evaluation.ece_n_bins)
    logger.info("  ✓ reliability_diagram.png")

    # ROC curves
    plot_roc_curves(roc_dict,
        os.path.join(results_dir, "roc_curves.png"))
    logger.info("  ✓ roc_curves.png")

    # Dissociation scatter
    plot_dissociation_scatter(uncal_list,
        os.path.join(results_dir, "dissociation_scatter.png"))
    logger.info("  ✓ dissociation_scatter.png")

    # LaTeX table
    generate_results_table(uncal_list,
        os.path.join(results_dir, "results_table.tex"))
    logger.info("  ✓ results_table.tex")

    # DeLong tests
    with open(os.path.join(results_dir, "delong_tests.txt"), "w") as f:
        f.write("\n".join(delong_results))
    logger.info("  ✓ delong_tests.txt")

    # JSON results (serialisable)
    json_results = {}
    for cond, r in all_results.items():
        jr = {}
        for key in ["uncalibrated", "calibrated"]:
            if key in r and r[key] is not None:
                d = r[key]
                jr[key] = {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in d.items()
                }
        json_results[cond] = jr

    # Add k-fold stability analysis
    json_results["kfold_shenzhen"] = kfold_summary

    # Add prevalence comparison (Section 2.2 label shift)
    json_results["prevalence_comparison"] = prevalence_summary

    # Add epistemic uncertainty comparison (Section 3.3)
    json_results["epistemic_uncertainty"] = uncertainty_summary

    # Add clinical threshold analysis (Section 2.3)
    json_results["clinical_thresholds"] = threshold_results

    # Add stage timing for reproducibility
    json_results["stage_timing_seconds"] = stage_times

    # Acknowledge limitations aligned with lit review
    json_results["limitations"] = {
        "deep_ensembles": "Ovadia et al. (2019) found deep ensembles offer partial "
                          "calibration robustness under shift. This study uses single "
                          "models due to computational constraints. Ensemble analysis "
                          "is a direction for future work.",
        "architecture": "DenseNet-121 belongs to the CNN generation Guo et al. (2017) "
                        "identified as most vulnerable to miscalibration. Minderer et al. "
                        "(2021) showed vision transformers are better calibrated. "
                        "Architecture comparison is beyond this study's scope.",
    }

    with open(os.path.join(results_dir, "results.json"), "w") as f:
        json.dump(json_results, f, indent=2, default=str)
    logger.info("  ✓ results.json")

    # Timing summary
    logger.info("\n" + "=" * 60)
    logger.info("STAGE TIMING SUMMARY")
    logger.info("=" * 60)
    total_time = sum(stage_times.values())
    for stage, t in stage_times.items():
        logger.info(f"  {stage:<40} {t:>8.1f}s")
    logger.info(f"  {'TOTAL':<40} {total_time:>8.1f}s")

    logger.info(f"\nAll outputs saved to: {results_dir}")
    logger.info("Experiment complete.")


if __name__ == "__main__":
    main()
