"""
Blending module - feathered alpha compositing (Phase 4).

Contains the single core compositing function used by the editor:

    result = alpha * edited + (1 - alpha) * original

The alpha mask comes from mask_utils.feather_mask(): float32 in [0, 1],
1.0 deep inside the object, 0.0 far outside it, with a smooth ramp at the
edges. Because the ramp is soft, the recolored object melts into the
original photo without a visible hard edge.
"""

import numpy as np


def blend(original: np.ndarray, edited: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """
    Composite an edited image over the original using a soft alpha mask.

    Formula per pixel, per channel:
        result = alpha * edited + (1 - alpha) * original

    Properties:
    - alpha is broadcast from (H, W) to (H, W, 3) so all three BGR
      channels get the same blend weight
    - All math is done in float32 to avoid uint8 overflow/wraparound,
      then clipped and converted back to uint8
    - HARD GUARANTEE: any pixel where alpha == 0 is copied verbatim from
      the original, so untouched areas are bit-for-bit identical to the
      input photo (this is the core promise of the selective editor)

    Args:
        original: Original BGR uint8 image, shape (H, W, 3)
        edited: Recolored BGR uint8 image, shape (H, W, 3) - must match
                original's shape exactly
        alpha: Soft mask, shape (H, W), values in [0.0, 1.0]
               (0 = keep original, 1 = take edited)

    Returns:
        Blended BGR uint8 image, shape (H, W, 3)

    Raises:
        ValueError: If image shapes differ or alpha shape doesn't match
    """
    # --- Validate shapes up front ----------------------------------------
    if original.shape != edited.shape:
        raise ValueError(
            f"original and edited shapes differ: {original.shape} vs {edited.shape}"
        )
    if alpha.shape != original.shape[:2]:
        raise ValueError(
            f"alpha shape {alpha.shape} does not match image shape {original.shape[:2]}"
        )

    # --- Float32 math (uint8 would overflow/wrap during the multiply) ----
    orig_f = original.astype(np.float32)
    edit_f = edited.astype(np.float32)

    # Clamp alpha into [0, 1] defensively, then broadcast (H, W) -> (H, W, 1)
    # NumPy's broadcasting expands the last axis across B, G and R.
    alpha_f = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    alpha_3ch = alpha_f[:, :, np.newaxis]

    # --- Core compositing formula ----------------------------------------
    out = alpha_3ch * edit_f + (1.0 - alpha_3ch) * orig_f

    # Clip any float overshoot and return to uint8 for OpenCV
    result = np.clip(out, 0, 255).astype(np.uint8)

    # --- Hard guarantee: alpha == 0 -> pixel EXACTLY as the original -----
    # The float formula already yields the original value at alpha == 0,
    # but we copy explicitly so the guarantee can't be broken by any
    # future change to the math above.
    zero_alpha = alpha_f == 0.0
    result[zero_alpha] = original[zero_alpha]

    return result
