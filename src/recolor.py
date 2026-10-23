"""
Color editing module - HSV and LAB recoloring for masked objects.

Two color spaces, each with two styles ("flat" and "natural"):

HSV (recolor_hsv):
- flat:    sets Hue to an absolute target and pulls Saturation toward a
           target value - every masked pixel gets the SAME hue, so internal
           color variation is repainted (bold, poster-like result)
- natural: shifts Hue relatively (offset with wraparound at 180) and scales
           Saturation by a factor - hue/saturation RELATIONSHIPS inside the
           object survive (a striped shirt stays striped, just re-hued;
           grey areas stay grey)

LAB (recolor_lab) - intended for white/grey/transparent objects:
- flat:    shifts a/b toward the target color with constant strength
- natural: same shift, but each pixel's strength is scaled by its ORIGINAL
           chroma - already-colorful details shift the most while
           near-neutral areas (e.g. white fabric) get only a gentle tint

Plus reinject_detail(): adds the original's high-frequency texture
(original - GaussianBlur(original)) back into the edited image inside the
mask, restoring fine detail that color-space round trips can soften.

In both color spaces and both styles, the brightness channel (V in HSV,
L in LAB) is left untouched so highlights, shadows and shading survive.

All functions only modify pixels inside the given boolean mask, never
modify their inputs, and work at whatever resolution they are given
(main.py calls them at ORIGINAL resolution).
"""

from typing import Tuple
import cv2
import numpy as np


def bgr_to_hsv_tuple(bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """
    Convert a single BGR color to its OpenCV HSV equivalent.

    OpenCV only converts whole images, so the color is wrapped in a
    1x1 pixel image, converted, and unpacked.

    Args:
        bgr: (B, G, R) tuple, each 0-255

    Returns:
        (H, S, V) tuple with OpenCV ranges: H 0-179, S 0-255, V 0-255
    """
    # Shape (1, 1, 3) - the smallest "image" cv2.cvtColor accepts
    pixel = np.uint8([[bgr]])
    hsv_pixel = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)

    # hsv_pixel[0, 0] is the converted (H, S, V) for our single pixel
    h, s, v = hsv_pixel[0, 0]
    return int(h), int(s), int(v)


def recolor_hsv(image: np.ndarray, mask: np.ndarray, target_hue: int,
                target_sat: int = 200, sat_strength: float = 0.6,
                natural: bool = False) -> np.ndarray:
    """
    Recolor masked pixels in HSV space while preserving Value (brightness).

    Two styles:

    natural=False ("flat"):
    - H := target_hue (absolute set - all masked pixels get the same hue)
    - S pulled toward target_sat by sat_strength, so low-saturation pixels
      pick up color instead of staying grey

    natural=True ("natural"):
    - H := (H + target_hue) % 180 - target_hue acts as a relative OFFSET
      with wraparound, so hue differences WITHIN the object are preserved
      (e.g. a red logo on a blue shirt shifts both colors, keeping the
      logo distinct from the shirt)
    - S := S * (target_sat / 128) - multiplicative scaling, so saturation
      ratios are preserved (grey pixels at S=0 stay grey, vivid pixels
      stay relatively more vivid than dull ones)

    Args:
        image: BGR uint8 image, shape (H, W, 3)
        mask: Boolean mask, shape (H, W) - True where the object is
        target_hue: Flat style: absolute hue (0-179, OpenCV range).
                    Natural style: hue offset added modulo 180.
                    Reference: 0=red, 30=yellow, 60=green, 90=cyan,
                    120=blue, 150=magenta
        target_sat: Flat style: saturation value to pull toward (0-255).
                    Natural style: saturation scale factor is
                    target_sat / 128 (255 -> ~2.0x boost)
        sat_strength: Flat style only: how strongly to pull saturation
                    toward target_sat (0 = keep original, 1 = force target)
        natural: False = flat style, True = texture-preserving style

    Returns:
        New BGR uint8 image, shape (H, W, 3), exactly unchanged outside mask.
    """
    # Offsets wrap in either direction; only absolute hues are clamped.
    target_hue = int(target_hue) % 180 if natural else int(np.clip(target_hue, 0, 179))

    # Locate masked pixels first so an empty mask is a cheap no-op
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return image.copy()

    # Convert the whole image once, then edit masked pixels in place
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    if natural:
        # --- Natural style: relative hue shift with wraparound ---------
        # uint8 can't hold negative/intermediate sums, so work in int16
        h_vals = hsv[ys, xs, 0].astype(np.int16)
        hsv[ys, xs, 0] = ((h_vals + target_hue) % 180).astype(np.uint8)

        # --- Natural style: multiplicative saturation scaling ----------
        # s_new = s * factor keeps saturation RATIOS: grey (s=0) stays
        # grey, dull pixels stay proportionally duller than vivid ones.
        sat_factor = float(target_sat) / 128.0
        s_vals = hsv[ys, xs, 1].astype(np.float32)
        hsv[ys, xs, 1] = np.clip(s_vals * sat_factor, 0, 255).astype(np.uint8)
    else:
        # --- Flat style: absolute hue set ------------------------------
        hsv[ys, xs, 0] = target_hue

        # --- Flat style: pull saturation toward a fixed target ---------
        # s_new = s + (target - s) * strength lifts grey pixels toward
        # target_sat while already-colorful pixels barely move.
        s_vals = hsv[ys, xs, 1].astype(np.float32)
        s_boosted = s_vals + (float(target_sat) - s_vals) * sat_strength
        hsv[ys, xs, 1] = np.clip(s_boosted, 0, 255).astype(np.uint8)

    # --- Value: intentionally untouched in both styles -----------------
    # V carries the shading; modifying it would flatten the object.

    # Copy only selected pixels to avoid conversion rounding outside the mask.
    result = image.copy()
    result[ys, xs] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[ys, xs]
    return result


def recolor_lab(image: np.ndarray, mask: np.ndarray,
                target_bgr: Tuple[int, int, int], strength: float = 0.7,
                natural: bool = False) -> np.ndarray:
    """
    Recolor masked pixels by shifting LAB a/b channels toward a target color.

    Why LAB: white/grey/transparent objects have near-zero saturation, so
    setting a hue in HSV barely changes them. In LAB space the color lives
    in the a (green<->red) and b (blue<->yellow) channels independently of
    lightness, so we can tint a neutral object while keeping its texture.

    Two styles:

    natural=False ("flat"):
    - Every masked pixel's a/b is pulled toward the target by the same
      constant strength - bold, uniform tint

    natural=True ("natural"):
    - Each pixel's strength is scaled by its ORIGINAL chroma (distance of
      (a, b) from the neutral point 128,128):
          eff_strength = strength * clip(chroma / 64, 0, 1)
      (64 ~= the chroma of a moderately saturated color, so anything at or
      above that shifts at full strength)
    - Consequence: near-neutral pixels (white/grey fabric) get a gentle
      tint, while already-colorful details (logos, trims, patterns) shift
      the most - the object's internal color character survives

    Args:
        image: BGR uint8 image, shape (H, W, 3)
        mask: Boolean mask, shape (H, W) - True where the object is
        target_bgr: (B, G, R) target color, each 0-255
        strength: How far to pull a/b toward the target (0.0 = no change,
                  1.0 = fully match the target color)
        natural: False = constant strength, True = chroma-scaled strength

    Returns:
        New BGR uint8 image, shape (H, W, 3), exactly unchanged outside mask.
        L is unchanged before BGR conversion; out-of-gamut colors may clip.
    """
    # Locate masked pixels first so an empty mask is a cheap no-op
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return image.copy()

    # Convert image and target color to LAB
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    target_pixel = np.uint8([[target_bgr]])  # 1x1 image trick (see bgr_to_hsv_tuple)
    target_lab = cv2.cvtColor(target_pixel, cv2.COLOR_BGR2LAB)[0, 0]
    a_target = float(target_lab[1])
    b_target = float(target_lab[2])

    # Current a/b values of the masked pixels (float for the shift math)
    a_vals = lab[ys, xs, 1].astype(np.float32)
    b_vals = lab[ys, xs, 2].astype(np.float32)

    if natural:
        # Per-pixel chroma: distance from the neutral point (128, 128)
        chroma = np.sqrt((a_vals - 128.0) ** 2 + (b_vals - 128.0) ** 2)
        # Scale strength by chroma: neutral pixels barely move, colorful
        # pixels (chroma >= 64) get the full strength
        eff_strength = strength * np.clip(chroma / 64.0, 0.0, 1.0)
    else:
        # Flat style: same strength for every masked pixel
        eff_strength = strength

    # --- a channel (green <-> red): pull toward target ------------------
    a_shifted = a_vals + (a_target - a_vals) * eff_strength
    lab[ys, xs, 1] = np.clip(a_shifted, 0, 255).astype(np.uint8)

    # --- b channel (blue <-> yellow): pull toward target ----------------
    b_shifted = b_vals + (b_target - b_vals) * eff_strength
    lab[ys, xs, 2] = np.clip(b_shifted, 0, 255).astype(np.uint8)

    # --- L channel: intentionally untouched in both styles -------------
    # L carries the shading; modifying it would flatten the object.

    # LAB-to-BGR gamut clipping can change measured lightness, despite fixed L.
    result = image.copy()
    result[ys, xs] = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[ys, xs]
    return result


def reinject_detail(original: np.ndarray, edited: np.ndarray, mask: np.ndarray,
                    blur_sigma: float = 3.0, strength: float = 1.0) -> np.ndarray:
    """
    Add the original's high-frequency detail back into the edited image.

    Why: color-space conversions and channel edits can subtly soften fine
    texture (fabric weave, grain, small print). The original's high
    frequencies are exactly the detail layer:

        high_freq = original - GaussianBlur(original)

    Adding that layer back inside the mask restores the original texture
    on top of the new color, without touching the recolored low frequencies.

    Args:
        original: Original BGR uint8 image, shape (H, W, 3)
        edited: Recolored BGR uint8 image (same shape)
        mask: Boolean mask, shape (H, W) - detail is only added inside
        blur_sigma: Positive Gaussian sigma; larger values include coarser
                    structures in the detail layer as well as fine texture.
        strength: How much of the detail layer to add (1.0 = full,
                  0.0 = off, >1.0 = sharpened look)

    Returns:
        New BGR uint8 image. Outside the mask it is pixel-for-pixel the
        edited input; inside, edited + high_freq * strength (clipped).
    """
    # Nothing to do: empty mask or zero strength
    ys, xs = np.where(mask)
    if len(ys) == 0 or strength == 0.0:
        return edited.copy()
    if not np.isfinite(blur_sigma) or blur_sigma <= 0:
        raise ValueError("blur_sigma must be finite and greater than zero")

    # Detail layer: signed difference, so it can be negative - all math in
    # float32 to avoid uint8 wraparound
    orig_f = original.astype(np.float32)
    low_freq = cv2.GaussianBlur(orig_f, (0, 0), blur_sigma)
    high_freq = orig_f - low_freq

    # Add detail only inside the mask; outside stays exactly `edited`
    result = edited.astype(np.float32)
    result[ys, xs] += high_freq[ys, xs] * strength

    return np.clip(result, 0, 255).astype(np.uint8)
