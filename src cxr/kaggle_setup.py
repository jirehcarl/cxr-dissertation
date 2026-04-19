"""
kaggle_setup.py — Prepares all three datasets for the CXR dissociation pipeline on Kaggle.

Handles three problems:
1. Kaggle paths differ from config.py defaults
2. VinDr-CXR competition CSV uses bounding-box format, not image-level labels
3. VinDr-CXR images are DICOM, need converting to PNG

Run this ONCE before main.py. It creates /kaggle/working/prepared/ with everything
the pipeline needs, then patches config.py to use those paths.

Usage:
    python kaggle_setup.py
"""

import os
import sys
import glob
import shutil
import logging
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
#  PATHS — exactly as they appear on YOUR Kaggle notebook
# ═══════════════════════════════════════════════════════════════
CHEXPERT_ROOT   = "/kaggle/input/datasets/ashery/chexpert"
VINDR_ROOT      = "/kaggle/input/competitions/vinbigdata-chest-xray-abnormalities-detection"
SHENZHEN_ROOT   = "/kaggle/working/shenzhen/images/images"

PREPARED        = "/kaggle/working/prepared"
RESULTS_DIR     = "/kaggle/working/results"


def prepare_chexpert():
    """
    CheXpert is already in the right format.
    Just verify the paths and return them.
    """
    logger.info("=== CheXpert ===")
    
    train_csv = os.path.join(CHEXPERT_ROOT, "train.csv")
    valid_csv = os.path.join(CHEXPERT_ROOT, "valid.csv")
    train_dir = os.path.join(CHEXPERT_ROOT, "train")
    valid_dir = os.path.join(CHEXPERT_ROOT, "valid")
    
    assert os.path.exists(train_csv), f"Missing: {train_csv}"
    assert os.path.exists(valid_csv), f"Missing: {valid_csv}"
    
    df = pd.read_csv(train_csv)
    logger.info(f"  Train CSV: {len(df)} rows")
    logger.info(f"  Columns: {list(df.columns)[:8]}...")
    
    return {
        "train_csv": train_csv,
        "valid_csv": valid_csv,
        "root": CHEXPERT_ROOT,
    }


def prepare_vindr():
    """
    VinDr-CXR on Kaggle has:
    - train.csv with bounding-box annotations (image_id, class_name, class_id, rad_id, x/y coords)
    - train/ folder with 15,000 DICOM files
    - test/ folder with 3,000 DICOM files (NO LABELS)
    
    We need to:
    1. Convert bounding-box CSV to image-level binary labels
    2. Since test set has no labels, split the 15,000 training images into:
       - adaptation_train (85% = 12,750 images for fine-tuning/distillation)
       - evaluation_test (15% = 2,250 images for testing with known labels)
    3. Convert DICOM images to PNG
    """
    logger.info("=== VinDr-CXR ===")
    
    vindr_prepared = os.path.join(PREPARED, "vindr")
    os.makedirs(vindr_prepared, exist_ok=True)
    
    # ── Step 1: Create image-level binary labels from bounding-box CSV ──
    logger.info("  Step 1: Converting bounding-box annotations to image-level labels")
    
    train_csv = os.path.join(VINDR_ROOT, "train.csv")
    df = pd.read_csv(train_csv)
    
    logger.info(f"  Raw CSV: {len(df)} rows, {df['image_id'].nunique()} unique images")
    
    # An image is ABNORMAL if ANY radiologist found ANY finding other than "No finding"
    # An image is NORMAL if ALL radiologists said "No finding"
    image_labels = []
    for image_id, group in df.groupby("image_id"):
        class_names = group["class_name"].unique()
        # If all annotations are "No finding", image is normal (0)
        # If any annotation is NOT "No finding", image is abnormal (1)
        is_abnormal = int(not all(c == "No finding" for c in class_names))
        image_labels.append({
            "image_id": image_id,
            "binary_label": is_abnormal,
            "n_radiologists": group["rad_id"].nunique(),
            "findings": ", ".join(sorted(set(c for c in class_names if c != "No finding"))) if is_abnormal else "None",
        })
    
    labels_df = pd.DataFrame(image_labels)
    n_normal = (labels_df["binary_label"] == 0).sum()
    n_abnormal = (labels_df["binary_label"] == 1).sum()
    logger.info(f"  Image-level labels: {n_normal} normal, {n_abnormal} abnormal ({n_abnormal/len(labels_df)*100:.1f}% prevalence)")
    
    # ── Step 2: Split into adaptation (85%) and evaluation (15%) ──
    logger.info("  Step 2: Splitting into adaptation (85%) and evaluation (15%)")
    
    np.random.seed(42)
    indices = np.random.permutation(len(labels_df))
    split_point = int(0.85 * len(labels_df))
    
    adapt_indices = indices[:split_point]
    eval_indices = indices[split_point:]
    
    adapt_df = labels_df.iloc[adapt_indices].reset_index(drop=True)
    eval_df = labels_df.iloc[eval_indices].reset_index(drop=True)
    
    logger.info(f"  Adaptation set: {len(adapt_df)} images (normal: {(adapt_df['binary_label']==0).sum()}, abnormal: {(adapt_df['binary_label']==1).sum()})")
    logger.info(f"  Evaluation set: {len(eval_df)} images (normal: {(eval_df['binary_label']==0).sum()}, abnormal: {(eval_df['binary_label']==1).sum()})")
    
    # Save CSVs
    adapt_csv = os.path.join(vindr_prepared, "vindr_adapt.csv")
    eval_csv = os.path.join(vindr_prepared, "vindr_eval.csv")
    adapt_df.to_csv(adapt_csv, index=False)
    eval_df.to_csv(eval_csv, index=False)
    logger.info(f"  Saved: {adapt_csv}")
    logger.info(f"  Saved: {eval_csv}")
    
    # ── Step 3: Convert DICOM to PNG ──
    logger.info("  Step 3: Converting DICOM to PNG (this takes 15-20 minutes)")
    
    png_dir = os.path.join(vindr_prepared, "images_png")
    os.makedirs(png_dir, exist_ok=True)
    
    # Check if already converted
    existing_pngs = len(glob.glob(os.path.join(png_dir, "*.png")))
    if existing_pngs >= 14000:
        logger.info(f"  Already converted: {existing_pngs} PNGs found. Skipping.")
    else:
        try:
            import pydicom
            from PIL import Image
        except ImportError:
            os.system("pip install pydicom Pillow --quiet")
            import pydicom
            from PIL import Image
        
        train_dicoms = glob.glob(os.path.join(VINDR_ROOT, "train", "*.dicom"))
        logger.info(f"  Found {len(train_dicoms)} DICOM files to convert")
        
        converted = 0
        failed = 0
        for i, dcm_path in enumerate(train_dicoms):
            try:
                image_id = os.path.splitext(os.path.basename(dcm_path))[0]
                out_path = os.path.join(png_dir, f"{image_id}.png")
                
                if os.path.exists(out_path):
                    converted += 1
                    continue
                
                ds = pydicom.dcmread(dcm_path)
                pixel_array = ds.pixel_array.astype(float)
                
                # Apply rescale
                slope = getattr(ds, "RescaleSlope", 1)
                intercept = getattr(ds, "RescaleIntercept", 0)
                pixel_array = pixel_array * slope + intercept
                
                # Handle photometric interpretation
                interp = getattr(ds, "PhotometricInterpretation", "MONOCHROME2")
                if interp == "MONOCHROME1":
                    pixel_array = pixel_array.max() - pixel_array
                
                # Normalise to 0-255
                pmin, pmax = pixel_array.min(), pixel_array.max()
                if pmax > pmin:
                    pixel_array = (pixel_array - pmin) / (pmax - pmin) * 255.0
                
                img = Image.fromarray(pixel_array.astype(np.uint8))
                img = img.resize((512, 512), Image.LANCZOS)
                img.save(out_path)
                converted += 1
                
                if (i + 1) % 1000 == 0:
                    logger.info(f"  Converted {i+1}/{len(train_dicoms)} ({converted} ok, {failed} failed)")
                    
            except Exception as e:
                failed += 1
                if failed <= 5:
                    logger.warning(f"  Failed: {os.path.basename(dcm_path)}: {e}")
        
        logger.info(f"  Conversion complete: {converted} converted, {failed} failed")
    
    return {
        "adapt_csv": adapt_csv,
        "eval_csv": eval_csv,
        "image_dir": png_dir,
    }


def prepare_shenzhen():
    """
    Shenzhen TB is already PNG. Labels are encoded in filenames:
    CHNCXR_XXXX_0.png = normal
    CHNCXR_XXXX_1.png = TB positive
    
    Create a CSV with image paths and binary labels.
    """
    logger.info("=== Shenzhen TB ===")
    
    shenzhen_prepared = os.path.join(PREPARED, "shenzhen")
    os.makedirs(shenzhen_prepared, exist_ok=True)
    
    files = sorted([f for f in os.listdir(SHENZHEN_ROOT) if f.endswith(".png")])
    logger.info(f"  Found {len(files)} PNG files")
    
    records = []
    for f in files:
        # CHNCXR_0001_0.png → label is the number before .png
        parts = f.replace(".png", "").split("_")
        label = int(parts[-1])  # 0 = normal, 1 = TB
        records.append({
            "filename": f,
            "filepath": os.path.join(SHENZHEN_ROOT, f),
            "binary_label": label,
            "patient_id": f"shenzhen_{parts[1]}",  # unique per patient
        })
    
    df = pd.DataFrame(records)
    n_normal = (df["binary_label"] == 0).sum()
    n_tb = (df["binary_label"] == 1).sum()
    logger.info(f"  Labels: {n_normal} normal, {n_tb} TB positive ({n_tb/len(df)*100:.1f}% prevalence)")
    
    csv_path = os.path.join(shenzhen_prepared, "shenzhen_labels.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"  Saved: {csv_path}")
    
    return {
        "csv": csv_path,
        "image_dir": SHENZHEN_ROOT,
    }


def write_kaggle_config(chexpert_info, vindr_info, shenzhen_info):
    """
    Write a Kaggle-specific config that the pipeline can import.
    """
    logger.info("=== Writing Kaggle Config ===")
    
    config_content = f'''"""
kaggle_paths.py — Kaggle-specific dataset paths.
Import this in main.py to override default config paths.
Auto-generated by kaggle_setup.py.
"""

# CheXpert (Source — United States)
CHEXPERT_TRAIN_CSV = "{chexpert_info['train_csv']}"
CHEXPERT_VALID_CSV = "{chexpert_info['valid_csv']}"
CHEXPERT_ROOT = "{chexpert_info['root']}"

# VinDr-CXR (Target 1 — Vietnam)
VINDR_ADAPT_CSV = "{vindr_info['adapt_csv']}"
VINDR_EVAL_CSV = "{vindr_info['eval_csv']}"
VINDR_IMAGE_DIR = "{vindr_info['image_dir']}"

# Shenzhen TB (Target 2 — China)
SHENZHEN_CSV = "{shenzhen_info['csv']}"
SHENZHEN_IMAGE_DIR = "{shenzhen_info['image_dir']}"

# Output
RESULTS_DIR = "{RESULTS_DIR}"
'''
    
    config_path = os.path.join("/kaggle/working/src", "kaggle_paths.py")
    with open(config_path, "w") as f:
        f.write(config_content)
    logger.info(f"  Saved: {config_path}")


def main():
    logger.info("=" * 60)
    logger.info("KAGGLE DATASET PREPARATION")
    logger.info("=" * 60)
    
    os.makedirs(PREPARED, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Prepare each dataset
    chexpert_info = prepare_chexpert()
    vindr_info = prepare_vindr()
    shenzhen_info = prepare_shenzhen()
    
    # Write Kaggle-specific config
    write_kaggle_config(chexpert_info, vindr_info, shenzhen_info)
    
    # Summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("ALL DATASETS PREPARED")
    logger.info("=" * 60)
    logger.info(f"  CheXpert:     {chexpert_info['root']}")
    logger.info(f"  VinDr-CXR:    {vindr_info['image_dir']} ({vindr_info['adapt_csv']})")
    logger.info(f"  Shenzhen TB:  {shenzhen_info['image_dir']} ({shenzhen_info['csv']})")
    logger.info(f"  Results:      {RESULTS_DIR}")
    logger.info("")
    logger.info("Next step: python main.py")


if __name__ == "__main__":
    main()
