#!/usr/bin/env python
"""
Selective Object Editor - Phase 5: Saving & Polish

Load an image, click an object to segment it with SAM, recolor ONLY that
object in real time, and save the result. Every pixel outside the mask
stays identical to the original - no whole-image regeneration.

Pipeline (all processing at ORIGINAL resolution):
    clicks -> SAM mask -> adjust (erode/dilate) -> feather (soft alpha)
           -> recolor (HSV or LAB, inside mask only)
           -> blend(original, recolored, alpha) -> resize for display

Usage:
    python main.py --image images/input/your-photo.jpg
    python main.py --image photo.jpg --color green   # preset color name
    python main.py --image photo.jpg --color 60      # OpenCV hue (0-179)

Keyboard shortcuts:
    r       = reset all clicks
    c       = cycle preset target colors
    m       = toggle recolor mode (HSV for colored objects / LAB for white-grey)
    n       = toggle recolor style (flat / natural texture-preserving)
    d       = toggle optional detail re-injection (starts OFF)
    [ / ]   = decrease / increase hue (offset in natural HSV)
    b       = toggle before / after view
    - / =   = decrease / increase edge feather amount
    < / >   = erode / dilate mask (shrink / expand)
    a       = toggle alpha preview (grayscale)
    SPACE   = cycle view (after -> before -> mask debug)
    s       = save edited image + side-by-side + mask to images/output/
    q / ESC = quit

Left-click  = add foreground point (object exists here)
Right-click = add background point (object NOT here)

Author: Selective Object Editor v0.5
"""

import argparse
import os
import sys
from datetime import datetime
from typing import List, Tuple, Optional

import cv2
import numpy as np

# Import our modules
from src.ui import (UIData, PRESET_COLORS,
                    create_mask_preview_display, draw_clicks_on_display)
from src.segmenter import Segmenter
from src.mask_utils import adjust_mask, feather_mask
from src.recolor import recolor_hsv, recolor_lab, bgr_to_hsv_tuple, reinject_detail
from src.blend import blend

# Human-readable names parallel to ui.PRESET_COLORS (used in prints/status)
COLOR_NAMES = ['red', 'yellow', 'green', 'magenta', 'blue', 'orange']


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.

    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description="Selective Object Editor - click an object, recolor only it"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="images/output",
        help="Directory for saved outputs. Default: images/output/"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/sam_vit_b_01ec64.pth",
        help="Path to SAM checkpoint. Default: checkpoints/sam_vit_b_01ec64.pth"
    )
    parser.add_argument(
        "--color",
        type=str,
        default=None,
        help=f"Starting recolor target: a preset name ({', '.join(COLOR_NAMES)}) "
             "or an OpenCV hue value 0-179. Default: red"
    )

    return parser.parse_args()


def parse_color_arg(color_str: str) -> Tuple[Optional[int], int, int]:
    """
    Parse the --color command line argument into recolor settings.

    Accepts either:
    - A preset color name (e.g. "green") -> returns that preset's index plus
      the hue/saturation derived from the preset's BGR value
    - An OpenCV hue value as a number (0-179) -> no preset index, the hue
      itself, and a default saturation boost target of 200

    Args:
        color_str: Raw string from the --color argument

    Returns:
        (preset_index, target_hue, target_sat) where preset_index is None
        when a raw hue was given

    Raises:
        ValueError: If the string is neither a known preset name nor a valid
                    hue in 0-179 (message lists the valid options)
    """
    # Try preset name first (case-insensitive)
    lowered = color_str.strip().lower()
    if lowered in COLOR_NAMES:
        idx = COLOR_NAMES.index(lowered)
        h, s, _v = bgr_to_hsv_tuple(PRESET_COLORS[idx])
        return idx, h, s

    # Try numeric hue
    try:
        hue = int(lowered)
    except ValueError:
        raise ValueError(
            f"Invalid --color value '{color_str}'. Use a preset name "
            f"({', '.join(COLOR_NAMES)}) or an OpenCV hue value 0-179."
        )

    if not 0 <= hue <= 179:
        raise ValueError(
            f"Invalid hue {hue}. OpenCV hue range is 0-179 "
            "(0=red, 30=yellow, 60=green, 90=cyan, 120=blue, 150=magenta)."
        )

    # Raw hue: no preset selected, default saturation boost target
    return None, hue, 200


def load_image(image_path: str) -> Optional[np.ndarray]:
    """
    Load an image from disk.

    Args:
        image_path: Path to image file

    Returns:
        BGR uint8 image, or None if loading failed
    """
    # Check file exists
    if not os.path.exists(image_path):
        print(f"✗ Error: Image file not found: {image_path}")
        return None

    # Load image with OpenCV
    image = cv2.imread(image_path)

    if image is None:
        print(f"✗ Error: Failed to load image: {image_path}")
        return None

    print(f"✓ Image loaded: {image_path}")
    print(f"  Original shape: {image.shape[1]}x{image.shape[0]} (width x height)")
    print(f"  Dtype: {image.dtype}, Channels: {image.shape[2]}")

    return image


def convert_clicks_to_sam_format(clicks: List[Tuple[int, int, int]],
                                  uidata: UIData) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Convert UI clicks to SAM format (points and labels in ORIGINAL image space).

    This is the coordinate conversion wrapper - takes display-space clicks
    from ui.py and converts them to original-space coordinates that SAM expects.

    Args:
        clicks: List of (x, y, label) tuples in DISPLAY coordinates
        uidata: UIData instance with scale factors

    Returns:
        (points, labels) where:
            - points: Array of (x, y) in ORIGINAL image space, shape (N, 2)
            - labels: Array of labels, shape (N,), 1=foreground, 0=background
        Returns (None, None) if no clicks
    """
    if len(clicks) == 0:
        return None, None

    points_orig = []
    labels_orig = []

    for x_disp, y_disp, label in clicks:
        # Convert from DISPLAY space to ORIGINAL space
        x_orig, y_orig = uidata.display_to_original_coords(x_disp, y_disp)
        points_orig.append((x_orig, y_orig))
        labels_orig.append(label)

    points_np = np.array(points_orig, dtype=np.float32)
    labels_np = np.array(labels_orig, dtype=np.int32)

    return points_np, labels_np


def save_output(original_image: np.ndarray, composite: Optional[np.ndarray],
                mask: Optional[np.ndarray], output_dir: str,
                original_path: str) -> None:
    """
    Save the editing results to the output directory.

    Three files are written, all sharing one timestamp:
    - {name}_edited_{ts}.png     - the recolored result at ORIGINAL resolution.
                                   PNG (lossless) so pixels outside the mask
                                   stay bit-for-bit identical to the original.
    - {name}_sidebyside_{ts}.jpg - BEFORE | AFTER stacked horizontally with
                                   labels (JPG keeps the preview file small)
    - {name}_mask_{ts}.png       - the adjusted binary mask (255 = object)

    Args:
        original_image: Original BGR uint8 image, shape (H, W, 3)
        composite: Blended recolor result (same shape), or None if no mask yet
        mask: Adjusted boolean mask, shape (H, W), or None if no mask yet
        output_dir: Directory to write into (created if missing)
        original_path: Path of the input image (used to build file names)
    """
    # Nothing to save until a mask has been predicted
    if mask is None or composite is None:
        print("⚠ Nothing to save yet - click on an object first.")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Base name + one shared timestamp for all three files
    base_name = os.path.splitext(os.path.basename(original_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # --- 1. Edited image (lossless PNG at original resolution) -----------
    edited_path = os.path.join(output_dir, f"{base_name}_edited_{timestamp}.png")
    cv2.imwrite(edited_path, composite)
    print(f"✓ Edited image saved: {edited_path}")

    # --- 2. Side-by-side before/after ------------------------------------
    # Label both halves so the comparison is self-explanatory
    before_labeled = original_image.copy()
    after_labeled = composite.copy()
    cv2.putText(before_labeled, "BEFORE", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
    cv2.putText(after_labeled, "AFTER", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
    side_by_side = np.hstack([before_labeled, after_labeled])

    sidebyside_path = os.path.join(output_dir, f"{base_name}_sidebyside_{timestamp}.jpg")
    cv2.imwrite(sidebyside_path, side_by_side)
    print(f"✓ Side-by-side saved: {sidebyside_path}")

    # --- 3. Binary mask (PNG, lossless) ----------------------------------
    mask_uint8 = mask.astype(np.uint8) * 255
    mask_path = os.path.join(output_dir, f"{base_name}_mask_{timestamp}.png")
    cv2.imwrite(mask_path, mask_uint8)
    print(f"✓ Mask saved: {mask_path}")


def predict_mask_with_sam(uidata: UIData, segmenter: Segmenter) -> None:
    """
    Run SAM prediction on all current clicks and store the result.

    This function:
    1. Converts clicks from DISPLAY space to ORIGINAL space
    2. Calls segmenter.predict_masks()
    3. Stores the best-scoring mask in uidata.mask
    4. Prints score, pixel count, and number of points used

    If prediction fails, it catches the exception and prints the full error.

    Args:
        uidata: UIData instance with current clicks
        segmenter: Segmenter instance with loaded model
    """
    if len(uidata.clicks) == 0:
        print("  ℹ No clicks yet - cannot predict mask")
        return

    # Convert clicks from DISPLAY space to ORIGINAL space
    points, labels = convert_clicks_to_sam_format(uidata.clicks, uidata)

    try:
        # Run SAM prediction (returns (mask, score))
        result = segmenter.predict_masks(points, labels)
        if result is None:
            mask = None
            score = None
        else:
            mask, score = result

        if mask is not None:
            # Store the mask in uidata
            uidata.mask = mask

            # Print stats
            pixel_count = int(mask.sum())
            print(f"    Pixel count: {pixel_count}")
            print(f"    Points used: {len(uidata.clicks)}")
    except Exception as e:
        # Print full error if prediction fails
        print(f"  ✗ Prediction failed: {e}")
        import traceback
        traceback.print_exc()


def main() -> int:
    """
    Main entry point for the Selective Object Editor (Phase 4).

    Returns:
        Exit code (0 for success, 1 for error)
    """
    args = parse_args()

    # Allow ✓/⚠ symbols even when output is piped/redirected on Windows -
    # the default cp1252 console encoding can't encode them and print()
    # would crash with UnicodeEncodeError.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Load image
    image = load_image(args.image)
    if image is None:
        return 1

    # Initialize SAM segmenter
    try:
        segmenter = Segmenter(checkpoint_path=args.checkpoint)
        sam_ready = True
    except (ImportError, FileNotFoundError) as e:
        print(f"\n⚠ SAM not available: {e}")
        print("  Running in UI-only mode (no segmentation)")
        segmenter = None
        sam_ready = False

    # Initialize UI state
    # Default preview_mode 'overlay' is now the AFTER (recolored) view
    uidata = UIData(image)
    uidata.preview_mode = 'overlay'
    uidata.show_mask = True

    # Phase 3: mask processing settings
    feather_amount = 5.0        # Sigma for Gaussian blur (edge softness)
    adjust_amount = 0           # Pixels to erode (negative) / dilate (positive)
    show_alpha_preview = False  # Show feathered alpha mask as grayscale overlay

    # Phase 4: recolor settings
    recolor_mode = 'hsv'        # 'hsv' (colored objects) or 'lab' (white/grey objects)
    style_mode = 'flat'         # 'flat' (absolute hue) or 'natural' (texture-preserving)
    detail_enabled = False
    preset_index = 0            # Which PRESET_COLORS entry is the recolor target
    # Initialize target hue/saturation from the first preset color (red)
    _h0, _s0, _ = bgr_to_hsv_tuple(PRESET_COLORS[preset_index])
    target_hue = _h0            # OpenCV hue 0-179 (absolute value, not a shift)
    target_sat = _s0            # Saturation boost target for HSV mode

    # Phase 5: apply --color command line override, if given
    if args.color is not None:
        try:
            cli_preset, cli_hue, cli_sat = parse_color_arg(args.color)
        except ValueError as e:
            print(f"✗ {e}")
            return 1
        if cli_preset is not None:
            preset_index = cli_preset
        target_hue = cli_hue
        target_sat = cli_sat
        print(f"✓ Starting color from --color '{args.color}': "
              f"hue {target_hue}, sat {target_sat}")

    # Phase 4: full-resolution composite cache
    # Recoloring + blending a large image costs ~100ms on CPU, so we only
    # recompute when one of the inputs actually changes (see cache_key).
    mask_version = 0            # Incremented whenever a new mask is predicted/reset
    last_cache_key = None       # Inputs used for the currently cached results
    cached_composite = None     # Full-res blended result (uint8 BGR)
    cached_alpha = None         # Full-res feathered alpha (float32, [0,1])
    cached_processed = None     # Full-res adjusted binary mask (bool)

    # Create window
    window_name = "Selective Object Editor - Phase 4"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    # Set mouse callback
    def mouse_callback(event: int, x: int, y: int, flags: int, param: None = None) -> None:
        """
        Mouse callback for interactive point selection.

        After appending the point, it immediately calls SAM prediction
        and updates the display without requiring any extra key press.

        Args:
            event: OpenCV mouse event (e.g., cv2.EVENT_LBUTTONDOWN)
            x: X coordinate of mouse click (display space)
            y: Y coordinate of mouse click (display space)
            flags: Any pressed modifier keys
            param: Additional parameter (always None for us; OpenCV requires it)
        """
        nonlocal mask_version  # Bumped so the cached recolor composite refreshes

        # Left-click: add foreground point (label = 1)
        if event == cv2.EVENT_LBUTTONDOWN:
            uidata.clicks.append((x, y, 1))
            print(f"  Added foreground point at ({x}, {y})")

            # Immediately predict mask with SAM using ALL clicks so far
            if sam_ready:
                predict_mask_with_sam(uidata, segmenter)
                mask_version += 1  # New mask -> recolor cache must refresh

        # Right-click: add background point (label = 0)
        elif event == cv2.EVENT_RBUTTONDOWN:
            uidata.clicks.append((x, y, 0))
            print(f"  Added background point at ({x}, {y})")

            # Immediately predict mask with SAM using ALL clicks so far
            if sam_ready:
                predict_mask_with_sam(uidata, segmenter)
                mask_version += 1  # New mask -> recolor cache must refresh

    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n" + "=" * 60)
    print("Selective Object Editor - Phase 4 (Live Recoloring)")
    print("=" * 60)
    print("\nInstructions:")
    print("  Left-click  = add foreground point (object exists here)")
    print("  Right-click = add background point (object NOT here)")
    print("\nKeyboard shortcuts:")
    print("  --- Selection ---")
    print("  r       = reset all clicks")
    print("  < / >   = erode / dilate mask (shrink / expand)")
    print("  --- Recoloring (Phase 4) ---")
    print("  c       = cycle preset target colors")
    print("  m       = toggle recolor mode (HSV <-> LAB)")
    print("  n       = toggle recolor style (flat <-> natural, texture-preserving)")
    print("  d       = toggle optional detail re-injection (starts OFF)")
    print("  [ / ]   = decrease / increase hue (offset in natural HSV)")
    print("  b       = toggle before / after view")
    print("  --- Edges & debug ---")
    print("  - / =   = decrease / increase feather amount")
    print("  a       = toggle alpha preview (grayscale)")
    print("  SPACE   = cycle view (after -> before -> mask debug)")
    print("  s       = save edited + side-by-side + mask")
    print("  q / ESC = quit")

    # Process image with SAM
    if sam_ready:
        print(f"\nProcessing image with SAM on {segmenter.device}...")
        segmenter.set_image(image)
    else:
        print("\n  ℹ SAM not loaded - showing UI-only mode")

    print("\nWindow ready. Click on the object to begin.")

    # Human-readable view labels for the status bar
    view_labels = {'overlay': 'AFTER', 'original': 'BEFORE', 'mask': 'MASK'}

    # Main loop
    while True:
        # Status annotations must not accumulate on the cached original view.
        display_image = uidata.get_display_image().copy()

        if not sam_ready:
            # Show processing message if SAM not ready
            text = "Processing image... (this may take a few seconds on CPU)"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (text_w, text_h), baseline = cv2.getTextSize(text, font, 0.6, 2)

            # Semi-transparent background
            overlay = display_image.copy()
            cv2.rectangle(overlay, (0, 0), (display_image.shape[1], text_h + 40), (0, 0, 0), -1)
            display_image = cv2.addWeighted(overlay, 0.7, display_image, 0.3, 0)

            # White text centered
            text_x = (display_image.shape[1] - text_w) // 2
            cv2.putText(display_image, text, (text_x, text_h + 20), font, 0.6, (255, 255, 255), 2)

        elif uidata.mask is not None and uidata.show_mask:
            # We have a mask: run the Phase 3 + Phase 4 pipeline.
            #
            # Pipeline (all at ORIGINAL resolution to preserve detail):
            #   raw mask -> adjust_mask (erode/dilate) -> feather_mask (soft alpha)
            #   original -> recolor_hsv / recolor_lab (inside adjusted mask)
            #   blend(original, recolored, alpha) -> resize for display
            #
            # The expensive full-res steps are cached and only recomputed
            # when one of their inputs changes (see cache_key below).
            cache_key = (recolor_mode, style_mode, detail_enabled, target_hue,
                         target_sat, preset_index, adjust_amount, feather_amount, mask_version)

            if cache_key != last_cache_key:
                # Phase 3: adjust (shrink/expand) then feather the mask edges
                if adjust_amount != 0:
                    cached_processed = adjust_mask(uidata.mask, adjust_amount)
                else:
                    cached_processed = uidata.mask.copy()
                cached_alpha = feather_mask(cached_processed, feather_amount)

                # Phase 4: recolor a copy of the original inside the mask
                # style_mode picks flat (absolute/uniform) vs natural
                # (relative hue shift / chroma-scaled LAB) behavior
                natural = (style_mode == 'natural')
                if recolor_mode == 'hsv':
                    edited_full = recolor_hsv(uidata.original_image, cached_processed,
                                              target_hue, target_sat, natural=natural)
                else:
                    edited_full = recolor_lab(uidata.original_image, cached_processed,
                                              PRESET_COLORS[preset_index], natural=natural)

                # Detail is independent of style so comparisons isolate each effect.
                if detail_enabled:
                    edited_full = reinject_detail(uidata.original_image, edited_full,
                                                  cached_processed)

                # Composite: recolored inside the feathered alpha, original outside
                cached_composite = blend(uidata.original_image, edited_full, cached_alpha)
                # Fractional blending can round identical background inputs down by one.
                cached_composite[~cached_processed] = uidata.original_image[~cached_processed]
                last_cache_key = cache_key

            # --- Choose the view ----------------------------------------
            if uidata.preview_mode == 'overlay':
                # AFTER view: the live recolored result
                h_disp, w_disp = display_image.shape[:2]
                display_image = cv2.resize(cached_composite, (w_disp, h_disp),
                                           interpolation=cv2.INTER_LINEAR)

            elif uidata.preview_mode == 'mask':
                # Mask debug view: silhouette of the adjusted mask
                display_image = create_mask_preview_display(
                    cached_processed, PRESET_COLORS[preset_index], display_image)

            elif uidata.preview_mode == 'original':
                # BEFORE view: untouched original (display_image already is)
                pass

            # Optional: show the feathered alpha as a grayscale overlay
            if show_alpha_preview:
                h_disp, w_disp = display_image.shape[:2]
                alpha_display = np.zeros((h_disp, w_disp, 3), dtype=np.uint8)

                # Resize alpha mask to display size
                alpha_resized = cv2.resize((cached_alpha * 255).astype(np.uint8), (w_disp, h_disp),
                                           interpolation=cv2.INTER_NEAREST)

                # Set as grayscale (all channels same)
                alpha_display[:, :, 0] = alpha_resized
                alpha_display[:, :, 1] = alpha_resized
                alpha_display[:, :, 2] = alpha_resized

                # Blend with current view
                display_image = cv2.addWeighted(display_image, 0.5, alpha_display, 0.5, 0)

            # Draw clicks on top of any view
            if uidata.clicks:
                display_image = draw_clicks_on_display(display_image, uidata.clicks)

        else:
            # No mask yet, just show original with clicks
            if uidata.clicks:
                display_image = draw_clicks_on_display(display_image, uidata.clicks)

        # Separate status lines keep the comparison controls readable on portraits.
        status_text = (f"View: {view_labels[uidata.preview_mode]} | Mode: {recolor_mode.upper()} | "
                       f"Style: {style_mode}")
        cv2.putText(display_image, status_text, (5, display_image.shape[0] - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        hue_label = 'Hue offset' if style_mode == 'natural' and recolor_mode == 'hsv' else 'Hue'
        color_text = (f"{hue_label}: {target_hue} | "
                      f"Detail: {'ON' if detail_enabled else 'OFF'}")
        cv2.putText(display_image, color_text, (5, display_image.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        settings_text = (f"Feather: {feather_amount:.1f} | Adjust: {adjust_amount:+d}px | "
                         f"Alpha: {'ON' if show_alpha_preview else 'OFF'} | Clicks: {len(uidata.clicks)}")
        cv2.putText(display_image, settings_text, (5, display_image.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Display
        cv2.imshow(window_name, display_image)

        # Wait for key
        key = cv2.waitKey(30) & 0xFF

        # Process keys
        if key == ord('q') or key == 27:  # q or ESC = quit
            print("\nQuitting...")
            break

        elif key == ord('r'):  # Reset clicks
            uidata.reset_clicks()
            mask_version += 1  # Invalidate cached composite
            print("  Reset all clicks")

        elif key == ord('c'):  # Cycle preset target colors
            preset_index = (preset_index + 1) % len(PRESET_COLORS)
            # Preset color becomes the recolor target: pull hue + sat from it
            h, s, _v = bgr_to_hsv_tuple(PRESET_COLORS[preset_index])
            target_hue = h
            target_sat = s
            print(f"  Target color: {COLOR_NAMES[preset_index]} "
                  f"(hue {target_hue}, sat {target_sat}, mode {recolor_mode.upper()})")

        elif key == ord('m'):  # Toggle HSV <-> LAB recolor mode
            recolor_mode = 'lab' if recolor_mode == 'hsv' else 'hsv'
            print(f"  Recolor mode: {recolor_mode.upper()} (hue {target_hue})")

        elif key == ord('n'):  # Toggle flat <-> natural recolor style
            style_mode = 'natural' if style_mode == 'flat' else 'flat'
            if style_mode == 'natural':
                print(f"  Style: NATURAL (hue offset {target_hue} / chroma-scaled LAB)")
            else:
                print(f"  Style: FLAT (absolute hue {target_hue} / uniform LAB shift)")

        elif key == ord('d'):
            detail_enabled = not detail_enabled
            print(f"  Detail re-injection: {'ON' if detail_enabled else 'OFF'}")

        elif key == ord('b'):  # Toggle before / after view
            if uidata.preview_mode == 'overlay':
                uidata.preview_mode = 'original'
                print("  View: BEFORE (original)")
            else:
                uidata.preview_mode = 'overlay'
                print("  View: AFTER (recolored)")

        elif key == ord(']'):  # Increase target hue
            target_hue = (target_hue + 5) % 180
            note = "" if recolor_mode == 'hsv' else "  (no effect in LAB mode)"
            print(f"  Hue: {target_hue} | Mode: {recolor_mode.upper()}{note}")

        elif key == ord('['):  # Decrease target hue
            target_hue = (target_hue - 5) % 180
            note = "" if recolor_mode == 'hsv' else "  (no effect in LAB mode)"
            print(f"  Hue: {target_hue} | Mode: {recolor_mode.upper()}{note}")

        elif key == ord('=') or key == ord('+'):  # Increase feather amount
            feather_amount = min(feather_amount + 1.0, 50.0)
            print(f"  Feather: {feather_amount:.1f}")

        elif key == ord('-'):  # Decrease feather amount
            feather_amount = max(feather_amount - 1.0, 0.5)
            print(f"  Feather: {feather_amount:.1f}")

        elif key == ord('<'):  # Erode mask (shrink)
            adjust_amount -= 1
            print(f"  Adjust: {adjust_amount:+d}px (shrink)")

        elif key == ord('>'):  # Dilate mask (expand)
            adjust_amount += 1
            print(f"  Adjust: {adjust_amount:+d}px (expand)")

        elif key == ord('a'):  # Toggle alpha preview
            show_alpha_preview = not show_alpha_preview
            print(f"  Alpha preview: {'ON' if show_alpha_preview else 'OFF'}")

        elif key == 32:  # SPACE = cycle view modes (after -> before -> mask)
            uidata.cycle_preview()
            print(f"  View: {uidata.preview_mode}")

        elif key == ord('s'):  # Save edited image + side-by-side + mask
            save_output(uidata.original_image, cached_composite, cached_processed,
                        args.output_dir, args.image)

        elif key == ord('p'):  # Reprocess image embedding + re-predict
            if sam_ready:
                print("Re-processing image with SAM...")
                segmenter.set_image(image)
                if uidata.clicks:
                    predict_mask_with_sam(uidata, segmenter)
                    mask_version += 1

    # Cleanup
    cv2.destroyAllWindows()
    print("Done.")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
