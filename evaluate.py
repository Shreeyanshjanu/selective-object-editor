#!/usr/bin/env python
"""
Selective Object Editor - Evaluation Script

This script runs systematic comparisons of segmentation methods, color editing
approaches, and deployment options. It produces quantitative measurements
(runtimes, mask pixel counts, pixel differences) and generates before/after
image strips for visual inspection.

Usage:
    python evaluate.py

Output:
    - images/output/eval/ - all generated comparison images and CSV files
    - COMPARISON.md - markdown report with measured and TBD cells

The click points for each test image are defined in TEST_CONFIG below.
Adjust them if your test images change.
"""

import os
import sys
import time
import csv
from datetime import datetime
from typing import List, Tuple, Dict, Optional

# Force UTF-8 output to avoid Windows cp1252 encoding errors with Unicode chars
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

# Add project root to path so we can import src modules
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.segmenter import Segmenter
from src.mask_utils import adjust_mask, feather_mask
from src.recolor import recolor_hsv, recolor_lab, bgr_to_hsv_tuple
from src.blend import blend
from src.inpaint import inpaint_exposed_areas


# =============================================================================
# TEST CONFIGURATION
# =============================================================================

# Each entry: (image_file, foreground_click_xy, description)
# The click point should be clearly inside the object you want to select.
# Coordinates are (x, y) in the ORIGINAL image space.
TEST_CONFIG: List[Tuple[str, Tuple[int, int], str]] = [
    ("test_image_1.jpg", (180, 500), "Black water bottle (Iron Flask)"),
    ("test_image_2.jpg", (500, 450), "Blue water bottle"),
    ("test_image_3.jpg", (280, 550), "Ceramic mug"),
    ("your-test-image.jpg", (120, 180), "Small green water bottle"),
]

# Target color for recoloring tests (BGR tuple)
TARGET_COLOR_BGR = (0, 0, 255)  # Red in BGR

# Feather amount for blending (pixels)
FEATHER_SIGMA = 5.0

# Output directory for evaluation results
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "images", "output", "eval")


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def load_image(image_path: str) -> Optional[np.ndarray]:
    """
    Load an image from disk in BGR format.

    Args:
        image_path: Path to the image file

    Returns:
        BGR uint8 image array, or None if loading failed
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"  WARNING: Could not load {image_path}")
    return img


def segment_grabcut(image: np.ndarray, rect: Tuple[int, int, int, int]
                    ) -> Tuple[np.ndarray, float]:
    """
    Segment an object using GrabCut with a bounding box.

    GrabCut is an iterative graph-cut algorithm that separates foreground from
    background given a rough rectangle. It's faster than SAM but less accurate
    for complex shapes.

    Args:
        image: BGR uint8 image
        rect: (x, y, width, height) bounding box around the object

    Returns:
        (mask, runtime_seconds) where mask is boolean (True = foreground)
    """
    mask = np.zeros(image.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    start = time.perf_counter()
    cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    runtime = time.perf_counter() - start

    # Convert GrabCut output to boolean mask (GC_FGD and GC_PR_FGD are foreground)
    bool_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype(bool)
    return bool_mask, runtime


def segment_color_threshold(image: np.ndarray, target_bgr: Tuple[int, int, int],
                            tolerance: int = 40) -> Tuple[np.ndarray, float]:
    """
    Segment by simple color thresholding in HSV space.

    This finds pixels whose hue is within tolerance of the target color's hue.
    It's the simplest method but fails on objects with varied colors or low
    saturation (white/grey objects).

    Args:
        image: BGR uint8 image
        target_bgr: Target color to find
        tolerance: Hue tolerance in OpenCV units (0-179)

    Returns:
        (mask, runtime_seconds) where mask is boolean
    """
    start = time.perf_counter()

    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    target_h, target_s, _ = bgr_to_hsv_tuple(target_bgr)

    # Create mask for pixels within hue tolerance
    h_channel = hsv[:, :, 0]
    # Handle hue wraparound (red is near 0 and 179)
    if target_h < tolerance:
        mask1 = cv2.inRange(h_channel, 0, target_h + tolerance)
        mask2 = cv2.inRange(h_channel, 180 - (tolerance - target_h), 179)
        bool_mask = ((mask1 > 0) | (mask2 > 0)).astype(bool)
    else:
        lower = target_h - tolerance
        upper = target_h + tolerance
        mask = cv2.inRange(h_channel, lower, upper)
        bool_mask = (mask > 0).astype(bool)

    runtime = time.perf_counter() - start
    return bool_mask, runtime


def compute_max_outside_mask_diff(original: np.ndarray, result: np.ndarray,
                                  mask: np.ndarray) -> int:
    """
    Compute the largest pixel difference outside the mask.

    This verifies the "bit-exact outside mask" guarantee. Pixels outside the
    mask should be identical to the original (diff = 0). Small differences
    (1-2) can occur due to feathering at the mask boundary.

    Args:
        original: Original BGR image
        result: Edited BGR image
        mask: Boolean mask (True = object, False = background)

    Returns:
        Maximum absolute pixel difference outside the mask
    """
    outside = ~mask
    if not outside.any():
        return 0
    diff = np.abs(original.astype(np.int16) - result.astype(np.int16))
    max_diff = diff[outside].max()
    return int(max_diff)


def make_before_after_strip(original: np.ndarray, edited: np.ndarray,
                            mask: np.ndarray, title: str) -> np.ndarray:
    """
    Create a horizontal strip showing before, mask, and after side by side.

    Args:
        original: Original BGR image
        edited: Recolored BGR image
        mask: Boolean mask
        title: Label for the strip

    Returns:
        Combined image strip with labels
    """
    h, w = original.shape[:2]
    label_height = 30

    # Create mask visualization (white = foreground, black = background)
    mask_vis = (mask.astype(np.uint8) * 255)
    mask_vis = cv2.cvtColor(mask_vis, cv2.COLOR_GRAY2BGR)

    # Stack horizontally: original | mask | edited
    strip = np.hstack([original, mask_vis, edited])

    # Add labels at the top
    strip_with_labels = np.ones((h + label_height, w * 3, 3), dtype=np.uint8) * 240
    strip_with_labels[label_height:, :w] = original
    strip_with_labels[label_height:, w:2*w] = mask_vis
    strip_with_labels[label_height:, 2*w:] = edited

    # Draw text labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    cv2.putText(strip_with_labels, "BEFORE", (10, 20), font, font_scale, (0, 0, 0), thickness)
    cv2.putText(strip_with_labels, "MASK", (w + 10, 20), font, font_scale, (0, 0, 0), thickness)
    cv2.putText(strip_with_labels, "AFTER", (2*w + 10, 20), font, font_scale, (0, 0, 0), thickness)
    cv2.putText(strip_with_labels, title, (10, h + label_height - 5), font, 0.5, (100, 100, 100), 1)

    return strip_with_labels


def save_image(image: np.ndarray, path: str) -> None:
    """
    Save an image to disk, creating directories as needed.

    Args:
        image: BGR uint8 image
        path: Output file path
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, image)
    print(f"  Saved: {path}")


def write_csv(filename: str, headers: List[str], rows: List[List]) -> None:
    """
    Write data to a CSV file.

    Args:
        filename: Output CSV path
        headers: Column headers
        rows: List of data rows
    """
    path = os.path.join(OUTPUT_DIR, filename)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"  Saved CSV: {path}")


# =============================================================================
# SEGMENTATION COMPARISON
# =============================================================================


def compare_segmentation_methods(image: np.ndarray, image_name: str,
                                 fg_click: Tuple[int, int],
                                 segmenter: Segmenter
                                 ) -> Dict[str, dict]:
    """
    Compare SAM, GrabCut, and color thresholding segmentation methods.

    For SAM, uses a single foreground click. For GrabCut, estimates a bounding
    box around the click. For color thresholding, uses the target color.

    Args:
        image: BGR uint8 image
        image_name: Filename for labeling
        fg_click: (x, y) foreground click point
        segmenter: Initialized SAM segmenter

    Returns:
        Dictionary with method names as keys and dicts containing:
        - mask: boolean mask
        - runtime: seconds
        - pixel_count: number of foreground pixels
    """
    results = {}

    # --- SAM segmentation ---------------------------------------------------
    print("  SAM...", end=" ", flush=True)
    # SAM expects points shape (N, 2) and labels shape (N,)
    points = np.array([[fg_click[0], fg_click[1]]], dtype=np.float32)
    labels = np.array([1], dtype=np.int32)
    start = time.perf_counter()
    sam_mask, sam_score, _ = segmenter.predict_session(image, points, labels, None)
    sam_runtime = time.perf_counter() - start
    results["SAM"] = {
        "mask": sam_mask,
        "runtime": sam_runtime,
        "pixel_count": int(sam_mask.sum()),
        "score": sam_score,
    }
    print(f"{sam_runtime:.2f}s, {results['SAM']['pixel_count']} px")

    # --- GrabCut segmentation -----------------------------------------------
    # Estimate a 200x200 rectangle around the click point
    x, y = fg_click
    h, w = image.shape[:2]
    rect_x = max(0, x - 100)
    rect_y = max(0, y - 100)
    rect_w = min(200, w - rect_x)
    rect_h = min(200, h - rect_y)
    rect = (rect_x, rect_y, rect_w, rect_h)

    print("  GrabCut...", end=" ", flush=True)
    gc_mask, gc_runtime = segment_grabcut(image, rect)
    results["GrabCut"] = {
        "mask": gc_mask,
        "runtime": gc_runtime,
        "pixel_count": int(gc_mask.sum()),
    }
    print(f"{gc_runtime:.2f}s, {results['GrabCut']['pixel_count']} px")

    # --- Color thresholding -------------------------------------------------
    print("  Color threshold...", end=" ", flush=True)
    ct_mask, ct_runtime = segment_color_threshold(image, TARGET_COLOR_BGR, tolerance=30)
    results["Color threshold"] = {
        "mask": ct_mask,
        "runtime": ct_runtime,
        "pixel_count": int(ct_mask.sum()),
    }
    print(f"{ct_runtime:.2f}s, {results['Color threshold']['pixel_count']} px")

    return results


# =============================================================================
# COLOR METHOD COMPARISON
# =============================================================================


def compare_color_methods(image: np.ndarray, mask: np.ndarray,
                          image_name: str) -> Dict[str, dict]:
    """
    Compare HSV and LAB recoloring in flat and natural modes.

    Tests all four combinations:
    - HSV flat (absolute hue set)
    - HSV natural (relative hue shift)
    - LAB flat (constant strength)
    - LAB natural (chroma-scaled strength)

    Args:
        image: BGR uint8 image
        mask: Boolean mask from segmentation
        image_name: Filename for labeling

    Returns:
        Dictionary with method names as keys and dicts containing:
        - result: recolored BGR image
        - runtime: seconds
        - max_outside_diff: largest pixel change outside mask
    """
    results = {}
    target_hue, target_sat, _ = bgr_to_hsv_tuple(TARGET_COLOR_BGR)

    methods = [
        ("HSV flat", lambda img, m: recolor_hsv(img, m, target_hue, target_sat, natural=False)),
        ("HSV natural", lambda img, m: recolor_hsv(img, m, target_hue, target_sat, natural=True)),
        ("LAB flat", lambda img, m: recolor_lab(img, m, TARGET_COLOR_BGR, strength=0.7, natural=False)),
        ("LAB natural", lambda img, m: recolor_lab(img, m, TARGET_COLOR_BGR, strength=0.7, natural=True)),
    ]

    for method_name, recolor_fn in methods:
        print(f"  {method_name}...", end=" ", flush=True)
        start = time.perf_counter()
        edited = recolor_fn(image, mask)
        runtime = time.perf_counter() - start

        # Blend with feathered mask
        alpha = feather_mask(mask, FEATHER_SIGMA)
        blended = blend(image, edited, alpha)

        # Verify background preservation
        max_diff = compute_max_outside_mask_diff(image, blended, mask)

        results[method_name] = {
            "result": blended,
            "runtime": runtime,
            "max_outside_diff": max_diff,
        }
        print(f"{runtime:.3f}s, max_outside_diff={max_diff}")

    return results


# =============================================================================
# INPAINTING COMPARISON
# =============================================================================


def compare_inpainting_methods(image: np.ndarray, mask: np.ndarray,
                               image_name: str) -> Dict[str, dict]:
    """
    Compare Telea and Navier-Stokes inpainting methods.

    Simulates a shape change by dilating the mask, then inpaints the exposed
    area using both methods.

    Args:
        image: BGR uint8 image
        mask: Boolean mask
        image_name: Filename for labeling

    Returns:
        Dictionary with method names as keys and dicts containing:
        - result: inpainted image
        - runtime: seconds
    """
    results = {}

    # Simulate shape change: dilate mask by 10 pixels
    dilated_mask = adjust_mask(mask, amount=10)
    exposed = dilated_mask & ~mask

    if exposed.sum() == 0:
        print("  No exposed area for inpainting test")
        return results

    # Create a "modified" image where exposed area is black (simulating gap)
    modified = image.copy()
    modified[exposed] = 0

    methods = ["telea", "navier-stokes"]
    for method in methods:
        print(f"  Inpaint ({method})...", end=" ", flush=True)
        start = time.perf_counter()
        inpainted = inpaint_exposed_areas(image, modified, mask, dilated_mask, method=method)
        runtime = time.perf_counter() - start

        results[method] = {
            "result": inpainted,
            "runtime": runtime,
        }
        print(f"{runtime:.3f}s")

    return results


# =============================================================================
# MAIN EVALUATION LOOP
# =============================================================================


def main() -> None:
    """
    Run the full evaluation suite on all test images.

    This function:
    1. Initializes the SAM segmenter
    2. For each test image:
       - Runs segmentation comparison (SAM vs GrabCut vs color threshold)
       - Runs color method comparison (HSV/LAB flat/natural)
       - Runs inpainting comparison (Telea vs Navier-Stokes)
       - Saves before/after strips
    3. Generates CSV files with measured data
    4. Prints a summary of what was measured vs what needs manual filling
    """
    print("=" * 70)
    print("SELECTIVE OBJECT EDITOR - EVALUATION")
    print("=" * 70)
    print()

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Initialize SAM segmenter
    checkpoint_path = os.path.join(PROJECT_ROOT, "checkpoints", "sam_vit_b_01ec64.pth")
    if not os.path.exists(checkpoint_path):
        print(f"ERROR: SAM checkpoint not found at {checkpoint_path}")
        print("Run: python download_checkpoint.py")
        sys.exit(1)

    print("Loading SAM model...")
    segmenter = Segmenter(checkpoint_path)
    print()

    # Storage for all results
    all_segmentation_results = []
    all_color_results = []
    all_inpaint_results = []
    all_measured_results = []

    # Process each test image
    for image_file, fg_click, description in TEST_CONFIG:
        image_path = os.path.join(PROJECT_ROOT, "images", "input", image_file)
        image = load_image(image_path)
        if image is None:
            continue

        print(f"\n{'='*70}")
        print(f"Image: {image_file} ({description})")
        print(f"Dimensions: {image.shape[1]}x{image.shape[0]}")
        print(f"Foreground click: {fg_click}")
        print(f"{'='*70}")

        # --- Segmentation comparison ---
        print("\n[1/3] Segmentation methods:")
        seg_results = compare_segmentation_methods(image, image_file, fg_click, segmenter)

        # Use SAM mask for subsequent tests
        sam_mask = seg_results["SAM"]["mask"]
        sam_runtime = seg_results["SAM"]["runtime"]
        sam_pixels = seg_results["SAM"]["pixel_count"]

        # Store segmentation results
        for method_name, data in seg_results.items():
            all_segmentation_results.append([
                image_file,
                method_name,
                data["pixel_count"],
                f"{data['runtime']:.3f}",
            ])

        # --- Color method comparison ---
        print("\n[2/3] Color methods:")
        color_results = compare_color_methods(image, sam_mask, image_file)

        # Store color results
        for method_name, data in color_results.items():
            all_color_results.append([
                image_file,
                method_name,
                f"{data['runtime']:.3f}",
                data["max_outside_diff"],
            ])

        # --- Inpainting comparison ---
        print("\n[3/3] Inpainting methods:")
        inpaint_results = compare_inpainting_methods(image, sam_mask, image_file)

        # Store inpainting results
        for method_name, data in inpaint_results.items():
            all_inpaint_results.append([
                image_file,
                method_name,
                f"{data['runtime']:.3f}",
            ])

        # --- Save before/after strips ---
        print("\nSaving comparison strips...")

        # SAM vs GrabCut vs Color threshold
        sam_mask_vis = cv2.cvtColor((seg_results["SAM"]["mask"].astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)
        gc_mask_vis = cv2.cvtColor((seg_results["GrabCut"]["mask"].astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)
        ct_mask_vis = cv2.cvtColor((seg_results["Color threshold"]["mask"].astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)
        seg_strip = np.hstack([image, sam_mask_vis, gc_mask_vis, ct_mask_vis])
        save_image(seg_strip, os.path.join(OUTPUT_DIR, f"{image_file}_segmentation_comparison.jpg"))

        # Color methods comparison
        color_images = [image] + [data["result"] for data in color_results.values()]
        color_strip = np.hstack(color_images)
        save_image(color_strip, os.path.join(OUTPUT_DIR, f"{image_file}_color_comparison.jpg"))

        # Inpainting comparison
        if inpaint_results:
            inpaint_images = [image] + [data["result"] for data in inpaint_results.values()]
            inpaint_strip = np.hstack(inpaint_images)
            save_image(inpaint_strip, os.path.join(OUTPUT_DIR, f"{image_file}_inpaint_comparison.jpg"))

        # Before/after with SAM mask
        sam_edited = color_results["HSV flat"]["result"]
        ba_strip = make_before_after_strip(image, sam_edited, sam_mask, description)
        save_image(ba_strip, os.path.join(OUTPUT_DIR, f"{image_file}_before_after.jpg"))

        # Store measured results
        all_measured_results.append([
            image_file,
            sam_pixels,
            f"{sam_runtime:.3f}",
            f"{sum(d['runtime'] for d in color_results.values()) / len(color_results):.3f}",
            max(d["max_outside_diff"] for d in color_results.values()),
        ])

    # --- Write CSV files ---
    print(f"\n{'='*70}")
    print("Writing CSV files...")
    print(f"{'='*70}")

    write_csv("segmentation_comparison.csv",
              ["image", "method", "pixel_count", "runtime_seconds"],
              all_segmentation_results)

    write_csv("color_method_comparison.csv",
              ["image", "method", "runtime_seconds", "max_outside_mask_diff"],
              all_color_results)

    write_csv("inpainting_comparison.csv",
              ["image", "method", "runtime_seconds"],
              all_inpaint_results)

    write_csv("measured_results.csv",
              ["image", "sam_mask_pixels", "sam_runtime_seconds",
               "avg_recolor_runtime_seconds", "max_outside_mask_diff"],
              all_measured_results)

    # --- Print summary ---
    print(f"\n{'='*70}")
    print("EVALUATION SUMMARY")
    print(f"{'='*70}")
    print()
    print("MEASURED (automatically filled):")
    print("  - Segmentation runtime (SAM, GrabCut, color threshold)")
    print("  - Segmentation pixel count")
    print("  - Color method runtime (HSV/LAB flat/natural)")
    print("  - Maximum pixel difference outside mask (should be 0-2)")
    print("  - Inpainting runtime (Telea, Navier-Stokes)")
    print()
    print("TBD (needs manual filling in COMPARISON.md):")
    print("  - Edge quality rating (1-5) for segmentation methods")
    print("  - Subjective assessments:")
    print("    * Handles hand or occlusion")
    print("    * Keeps shading")
    print("    * Keeps texture")
    print("    * Works on white/grey/clear objects")
    print("    * Works on dark objects")
    print("    * Colour intensity")
    print("    * Setup difficulty")
    print("  - Qualitative comparisons:")
    print("    * Control over the result")
    print("    * Speed (subjective)")
    print("    * Hardware needed")
    print("    * Cost")
    print("    * Repeatability")
    print("    * Effort for the user")
    print("    * Who can use it")
    print()
    print(f"Results saved to: {OUTPUT_DIR}")
    print(f"Next: Review COMPARISON.md and fill in TBD cells")


if __name__ == "__main__":
    main()
