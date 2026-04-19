"""
Convert VinDr-CXR DICOM images to PNG for the pipeline.

VinDr-CXR ships as DICOM files. This script converts them to PNG
with appropriate windowing for chest X-ray visualisation.

Usage:
    python convert_vindr_dicom.py --input_dir /path/to/vindr-cxr/train \
                                   --output_dir /path/to/vindr-cxr/train_png
"""

import os
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    import pydicom
except ImportError:
    print("Install pydicom: pip install pydicom")
    exit(1)


def dicom_to_png(dicom_path: str, output_path: str, image_size: int = 512):
    """
    Convert a single DICOM file to PNG with appropriate windowing.

    Applies VOI LUT or default chest X-ray window (WC=600, WW=1500)
    and saves as 8-bit grayscale PNG at specified resolution.
    """
    ds = pydicom.dcmread(dicom_path)
    pixel_array = ds.pixel_array.astype(float)

    # Apply rescale slope/intercept if present
    slope = getattr(ds, "RescaleSlope", 1.0)
    intercept = getattr(ds, "RescaleIntercept", 0.0)
    pixel_array = pixel_array * slope + intercept

    # Apply photometric interpretation (invert if MONOCHROME1)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        pixel_array = pixel_array.max() - pixel_array

    # Window/level: use DICOM values or default chest X-ray window
    wc = getattr(ds, "WindowCenter", 600)
    ww = getattr(ds, "WindowWidth", 1500)
    if isinstance(wc, pydicom.multival.MultiValue):
        wc = float(wc[0])
    if isinstance(ww, pydicom.multival.MultiValue):
        ww = float(ww[0])

    lower = wc - ww / 2
    upper = wc + ww / 2
    pixel_array = np.clip(pixel_array, lower, upper)

    # Normalise to 0–255
    pixel_array = ((pixel_array - lower) / (upper - lower) * 255).astype(np.uint8)

    # Save as PNG
    img = Image.fromarray(pixel_array)
    img = img.resize((image_size, image_size), Image.LANCZOS)
    img.save(output_path)


def main():
    parser = argparse.ArgumentParser(description="Convert VinDr-CXR DICOM to PNG")
    parser.add_argument("--input_dir", required=True, help="Directory containing DICOM files")
    parser.add_argument("--output_dir", required=True, help="Output directory for PNGs")
    parser.add_argument("--image_size", type=int, default=512, help="Output image size")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    dicom_files = []
    for root, _, files in os.walk(args.input_dir):
        for f in files:
            if f.endswith(".dicom") or f.endswith(".dcm") or not "." in f:
                dicom_files.append(os.path.join(root, f))

    print(f"Found {len(dicom_files)} DICOM files")

    for dcm_path in tqdm(dicom_files, desc="Converting"):
        fname = os.path.splitext(os.path.basename(dcm_path))[0]
        # Preserve subdirectory structure
        rel_path = os.path.relpath(os.path.dirname(dcm_path), args.input_dir)
        out_dir = os.path.join(args.output_dir, rel_path)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{fname}.png")

        try:
            dicom_to_png(dcm_path, out_path, args.image_size)
        except Exception as e:
            print(f"Failed: {dcm_path} — {e}")

    print(f"Conversion complete. Output: {args.output_dir}")


if __name__ == "__main__":
    main()
