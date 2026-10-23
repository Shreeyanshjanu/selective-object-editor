"""
Shape manipulation module - cropping, resizing, affine transforms.

This module provides tools for editing object shapes:
- Crop object via bounding box
- Resize with proper mask alignment
- Affine warp (scale, rotate) with mask tracking

Important: All transforms are applied to both image AND mask to keep
them perfectly aligned. A resized mask must correspond exactly to the
resized object, or blending will fail.
"""

from typing import Tuple, Optional
import numpy as np
import cv2


def crop_to_bounding_box(image: np.ndarray, mask: np.ndarray
                         ) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """
    Crop both image and mask to their bounding box.
    
    This extracts the minimal region containing the object, which is
    useful for editing or analysis.
    
    Args:
        image: BGR image, shape (H, W, 3)
        mask: Boolean mask, shape (H, W)
    
    Returns:
        - Cropped image
        - Cropped mask
        - Bounding box (x_min, y_min, x_max, y_max)
    """
    # Compute bounding box
    bbox = compute_mask_bbox(mask)
    if bbox is None:
        raise ValueError("Empty mask - no bounding box")
    
    x_min, y_min, x_max, y_max = bbox
    
    # Crop
    cropped_image = image[y_min:y_max+1, x_min:x_max+1]
    cropped_mask = mask[y_min:y_max+1, x_min:x_max+1]
    
    return cropped_image, cropped_mask, bbox


def resize_with_mask(image: np.ndarray, mask: np.ndarray, 
                     width: int, height: int,
                     interpolation: int = cv2.INTER_LINEAR
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resize image and mask by exact dimensions.
    
    Both are resized with the same interpolation to maintain alignment.
    The mask uses nearest-neighbor to preserve binary values.
    
    Args:
        image: BGR image, shape (H_old, W_old, 3)
        mask: Boolean mask, shape (H_old, W_old)
        width: Target width
        height: Target height
        interpolation: Image interpolation (cv2.INTER_LINEAR, cv2.INTER_CUBIC, etc.)
    
    Returns:
        - Resized image
        - Resized mask (still boolean)
    """
    # Resize image
    resized_image = cv2.resize(image, (width, height), interpolation=interpolation)
    
    # Resize mask with nearest-neighbor to keep binary values
    resized_mask = cv2.resize(mask.astype(np.uint8), (width, height), 
                              interpolation=cv2.INTER_NEAREST)
    
    return resized_image, (resized_mask > 0).astype(bool)


def scale_with_mask(image: np.ndarray, mask: np.ndarray,
                    scale_x: float, scale_y: float
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scale image and mask by scale factors.
    
    Args:
        image: BGR image
        mask: Boolean mask
        scale_x: Horizontal scale factor (1.0 = no change)
        scale_y: Vertical scale factor (1.0 = no change)
    
    Returns:
        Scaled image and mask
    """
    new_width = int(image.shape[1] * scale_x)
    new_height = int(image.shape[0] * scale_y)
    
    return resize_with_mask(image, mask, new_width, new_height)


def rotate_with_mask(image: np.ndarray, mask: np.ndarray,
                     angle_degrees: float,
                     center: Optional[Tuple[int, int]] = None,
                     scale: float = 1.0
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rotate image and mask by angle (clockwise).
    
    Args:
        image: BGR image
        mask: Boolean mask
        angle_degrees: Rotation angle in degrees (positive = clockwise)
        center: Rotation center (default = image center)
        scale: Optional scaling during rotation
    
    Returns:
        Rotated image and mask
    """
    # Get dimensions
    h, w = image.shape[:2]
    
    # Default center
    if center is None:
        center = (w // 2, h // 2)
    
    # Rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(center, -angle_degrees, scale)
    
    # Rotate image (use warpAffine)
    rotated_image = cv2.warpAffine(image, rotation_matrix, (w, h))
    
    # Rotate mask (nearest-neighbor to preserve binary)
    rotated_mask = cv2.warpAffine(mask.astype(np.uint8), rotation_matrix, (w, h),
                                  flags=cv2.INTER_NEAREST)
    
    return rotated_image, (rotated_mask > 0).astype(bool)


def compute_mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Compute bounding box of mask pixels.
    
    Args:
        mask: Boolean mask, shape (H, W)
    
    Returns:
        (x_min, y_min, x_max, y_max) or None if mask is empty
    """
    if mask is None or mask.size == 0:
        return None
    
    y_indices, x_indices = np.where(mask)
    
    if len(x_indices) == 0:
        return None
    
    x_min = int(np.min(x_indices))
    x_max = int(np.max(x_indices))
    y_min = int(np.min(y_indices))
    y_max = int(np.max(y_indices))
    
    return (x_min, y_min, x_max, y_max)


def apply_affine_with_mask(image: np.ndarray, mask: np.ndarray,
                           affine_matrix: np.ndarray
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply arbitrary affine transform to image and mask.
    
    Args:
        image: BGR image
        mask: Boolean mask
        affine_matrix: 2x3 affine transformation matrix
    
    Returns:
        Transformed image and mask
    """
    h, w = image.shape[:2]
    
    transformed_image = cv2.warpAffine(image, affine_matrix, (w, h))
    transformed_mask = cv2.warpAffine(mask.astype(np.uint8), affine_matrix, (w, h),
                                      flags=cv2.INTER_NEAREST)
    
    return transformed_image, (transformed_mask > 0).astype(bool)
