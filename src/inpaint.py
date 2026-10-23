"""
Inpainting module - fill exposed areas after shape editing.

When you resize or rotate an object, it can expose new areas (e.g., 
expanding left exposes pixels on the right). This module fills those
areas using OpenCV's inpainting algorithms.

Two algorithms provided:
- Telea (cv2.INPAINT_TELEA): Faster, good for small gaps
- Navier-Stokes (cv2.INPAINT_NS): Slower, higher quality for large gaps
"""

from typing import Tuple, Optional
import numpy as np
import cv2


def inpaint_exposed_areas(original: np.ndarray, modified: np.ndarray,
                          original_mask: np.ndarray, modified_mask: np.ndarray,
                          method: str = "telea", dilate_pixels: int = 3
                          ) -> np.ndarray:
    """
    Fill exposed areas created when object shape changes.
    
    This compares the original mask with the modified mask to find
    newly-exposed pixels, then inpaints them using the surrounding
    context.
    
    Args:
        original: Original image (BGR, uint8)
        modified: Image after shape change (BGR, uint8)
        original_mask: Boolean mask before change
        modified_mask: Boolean mask after change
        method: "telea" or "navier-stokes"
        dilate_pixels: How many pixels to dilate mask before inpainting
    
    Returns:
        Image with exposed areas filled
    """
    # Compute which pixels are newly exposed
    exposed_mask = compute_exposed_mask(original_mask, modified_mask)
    
    if exposed_mask is None or exposed_mask.sum() == 0:
        # No exposed areas, return modified image
        return modified.copy()
    
    # Dilate mask to include surrounding context
    dilated_mask = dilate_binary_mask(exposed_mask, dilate_pixels)
    
    # Create inpaint mask (dilated but not original exposed)
    # We use the dilated mask so inpainting has context
    inpaint_mask = dilated_mask.astype(np.uint8) * 255
    
    # Choose method
    if method.lower() == "telea":
        flag = cv2.INPAINT_TELEA
    elif method.lower() == "navier-stokes":
        flag = cv2.INPAINT_NS
    else:
        raise ValueError(f"Unknown inpainting method: {method}")
    
    # Inpaint
    result = cv2.inpaint(modified, inpaint_mask, inpaintRadius=3, flags=flag)
    
    return result


def dilate_binary_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    """
    Dilate a binary mask by specified pixels.
    
    Args:
        mask: Boolean mask
        pixels: Number of pixels to dilate
    
    Returns:
        Dilated boolean mask
    """
    kernel_size = 2 * pixels + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    dilated = cv2.dilate(mask.astype(np.uint8), kernel)
    
    return (dilated > 0).astype(bool)


def compute_exposed_mask(old_mask: np.ndarray, new_mask: np.ndarray
                         ) -> Optional[np.ndarray]:
    """
    Find pixels that are in new_mask but not in old_mask.
    
    This tells us what areas were "exposed" by the shape change.
    
    Args:
        old_mask: Boolean mask before change
        new_mask: Boolean mask after change
    
    Returns:
        Boolean mask of exposed pixels, or None if shapes don't match
    """
    if old_mask.shape != new_mask.shape:
        print("Warning: Mask shapes don't match - cannot compute exposed mask")
        return None
    
    # New pixels = new_mask AND NOT old_mask
    exposed = new_mask & ~old_mask
    
    return exposed


def fill_holes_in_mask(mask: np.ndarray, method: str = "inpaint",
                       dilate_pixels: int = 3) -> np.ndarray:
    """
    Fill holes inside a mask (background pixels surrounded by foreground).
    
    This is useful when the mask has gaps that should be filled.
    
    Args:
        mask: Boolean mask
        method: "morphological" or "inpaint"
        dilate_pixels: How much to dilate for morphological method
    
    Returns:
       _MASK With holes filled
    """
    if method == "morphological":
        # Morphological closing
        kernel_size = 2 * dilate_pixels + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        return (closed > 0).astype(bool)
    
    elif method == "inpaint":
        # Inpaint-based (more sophisticated)
        # Find holes (background pixels)
        holes = ~mask
        
        # Dilate holes to get inpaint mask
        dilated_holes = dilate_binary_mask(holes, dilate_pixels)
        
        # Create dummy image for inpainting (use original mask as context)
        dummy = (mask * 255).astype(np.uint8)
        inpaint_mask = (dilated_holes & holes).astype(np.uint8) * 255
        
        if inpaint_mask.sum() == 0:
            return mask
        
        filled = cv2.inpaint(dummy, inpaint_mask, inpaintRadius=3, 
                            flags=cv2.INPAINT_TELEA)
        
        return (filled > 127).astype(bool)
    
    else:
        raise ValueError(f"Unknown method: {method}")


def inpaint_small_gaps(image: np.ndarray, mask: np.ndarray,
                       gap_size_pixels: int = 5) -> np.ndarray:
    """
    Fill small gaps in object mask using inpainting.
    
    This is useful when the segmentation has minor breaks that should
    be filled for clean editing.
    
    Args:
        image: Original BGR image
        mask: Boolean mask (may have small gaps)
        gap_size_pixels: Maximum gap size to fill
    
    Returns:
        Image mask with small gaps filled
    """
    # Find small gaps ( areas not in mask but surrounded by mask)
    # Use morphological opening to detect holes
    kernel_size = 2 * gap_size_pixels + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    # Closing fills small holes
    closed_mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    
    return (closed_mask > 0).astype(bool)
