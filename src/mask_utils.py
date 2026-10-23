"""
Mask utilities - preprocessing, morphological operations, feathering.

This module provides tools for cleaning up and refining segmentation masks:
- Morphological open/close to remove noise and fill holes
- Dilation/erotion for expanding or shrinking mask boundaries
- Gaussian feathering for soft alpha edges

All operations preserve the boolean nature of masks unless explicitly
returning float arrays for alpha blending.

Usage:
    from src.mask_utils import clean_mask, adjust_mask, feather_mask
    
    mask = clean_mask(mask, open_kernel=3, close_kernel=3)
    mask = adjust_mask(mask, amount=5)  # +5 dilates, -5 erodes
    alpha = feather_mask(mask, sigma=10.0)  # Soft edges in [0, 1]
"""

from typing import Tuple, Optional
import numpy as np
import cv2


def clean_mask(mask: np.ndarray, open_kernel: int = 3, close_kernel: int = 3) -> np.ndarray:
    """
    Remove small specks and fill small holes using morphological operations.
    
    This applies:
    1. Opening (erode + dilate) with open_kernel to remove small noise
    2. Closing (dilate + erode) with close_kernel to fill small holes
    
    Both operations preserve the overall shape of the mask while cleaning
    up small artifacts. Larger kernel sizes clean more aggressively.
    
    Args:
        mask: Boolean mask, shape (H, W)
        open_kernel: Size of kernel for opening (must be odd)
        close_kernel: Size of kernel for closing (must be odd)
    
    Returns:
        Cleaned boolean mask, shape (H, W)
    """
    if mask is None or mask.size == 0:
        return mask
    
    # Convert to uint8 for OpenCV
    mask_uint8 = mask.astype(np.uint8) * 255
    
    # Create kernels
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
    
    # Opening: remove small noise (erode then dilate)
    opened = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel_open)
    
    # Closing: fill small holes (dilate then erode)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close)
    
    # Convert back to boolean
    return (closed > 0).astype(bool)


def adjust_mask(mask: np.ndarray, amount: int = 0) -> np.ndarray:
    """
    Expand or shrink mask boundaries by specified amount.
    
    This applies morphological dilation (expansion) or erosion (shrinkage)
    by the specified pixel amount. Positive values expand the mask outward,
    negative values shrink it inward.
    
    Args:
        mask: Boolean mask, shape (H, W)
        amount: Pixel amount to adjust
                +5 = expand mask by 5 pixels (dilate)
                -5 = shrink mask by 5 pixels (erode)
                0  = no change
    
    Returns:
        Adjusted boolean mask, shape (H, W)
    """
    if mask is None or mask.size == 0 or amount == 0:
        return mask
    
    mask_uint8 = mask.astype(np.uint8) * 255
    
    if amount > 0:
        # Dilate: expand mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (amount, amount))
        adjusted = cv2.dilate(mask_uint8, kernel)
    else:
        # Erode: shrink mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (abs(amount), abs(amount)))
        adjusted = cv2.erode(mask_uint8, kernel)
    
    return (adjusted > 0).astype(bool)


def feather_mask(mask: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """
    Create a soft alpha mask using Gaussian blur.
    
    This converts a hard boolean mask into a float array in [0, 1] where
    edges are smoothly faded. This prevents hard edges in the final result.
    Larger sigma values create softer, more feathered edges.
    
    Args:
        mask: Boolean mask, shape (H, W)
        sigma: Gaussian blur standard deviation (larger = softer edges)
               Small values (1-3): Sharp edges with minimal blur
               Medium values (5-10): Soft, natural-looking edges
               Large values (15+): Very blurry, heavily feathered edges
    
    Returns:
        Float alpha mask, shape (H, W), values in [0, 1]
    """
    if mask is None or mask.size == 0:
        return mask
    
    # Convert to uint8
    mask_uint8 = mask.astype(np.uint8) * 255
    
    # Ensure sigma is valid (must be > 0 and odd for OpenCV)
    # If sigma is 0 or very small, use minimum valid value
    if sigma < 0.5:
        sigma = 0.5
    
    # Gaussian blur creates smooth transitions
    # Note: cv2.GaussianBlur requires kernel size to be odd and > 0
    # Using (0, 0) lets OpenCV auto-compute kernel size from sigma
    blurred = cv2.GaussianBlur(mask_uint8, (0, 0), sigma)
    
    # Normalize to [0, 1]
    alpha = blurred.astype(np.float32) / 255.0
    
    # Clip to ensure valid range
    return np.clip(alpha, 0.0, 1.0)


def compute_mask_stats(mask: np.ndarray) -> dict:
    """
    Compute statistics about a mask.
    
    Args:
        mask: Boolean mask, shape (H, W)
    
    Returns:
        Dictionary with mask statistics
    """
    if mask is None or mask.size == 0:
        return {"pixel_count": 0, "coverage_percent": 0.0}
    
    pixel_count = np.sum(mask)
    total_pixels = mask.size
    coverage = (pixel_count / total_pixels) * 100
    
    return {
        "pixel_count": int(pixel_count),
        "total_pixels": int(total_pixels),
        "coverage_percent": round(coverage, 2),
    }


def mask_to_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Compute bounding box of mask pixels.
    
    Args:
        mask: Boolean mask, shape (H, W)
    
    Returns:
        (x_min, y_min, x_max, y_max) or None if mask is empty
    """
    if mask is None or mask.size == 0:
        return None
    
    # Get indices of True pixels
    y_indices, x_indices = np.where(mask)
    
    if len(x_indices) == 0:
        return None
    
    x_min = int(np.min(x_indices))
    x_max = int(np.max(x_indices))
    y_min = int(np.min(y_indices))
    y_max = int(np.max(y_indices))
    
    return (x_min, y_min, x_max, y_max)
