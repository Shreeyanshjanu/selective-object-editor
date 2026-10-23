"""
User interface utilities - helper functions for OpenCV UI.

This module contains UI helper functions:
- Coordinate conversion between display and original image space
- Drawing functions for clicks, masks, edges
- Overlay composition
"""

from typing import List, Tuple, Optional
import numpy as np
import cv2


class UIData:
    """
    Stores the interactive state for the OpenCV UI.
    
    This class manages:
    - The original high-resolution image (kept for processing)
    - The display image (scaled to fit screen)
    - Coordinate transformations between display and original space
    - Click tracking and mask visualization
    
    IMPORTANT: Click coordinates are stored in DISPLAY space for drawing,
    but converted to ORIGINAL space when calling SAM.
    
    Attributes:
        image: Original loaded image (BGR, uint8, H_orig x W_orig x 3)
        original_image: Reference to original image for resets
        clicks: List of (x, y, label) tuples in DISPLAY coordinates
        mask: Current segmentation mask (H_orig x W_orig boolean array) or None
        color_index: Index into PRESET_COLORS for mask visualization
        opacity: Mask overlay opacity (0.0 to 1.0)
        show_mask: Whether mask is currently visible
        preview_mode: 'original', 'mask', or 'overlay'
        display_width: Width of the display window
        display_height: Height of the display window
        scale_x: Scale factor from display to original (orig_x = display_x * scale_x)
        scale_y: Scale factor from display to original (orig_y = display_y * scale_y)
        _display_image: Cached scaled version of original image
    """
    
    def __init__(self, image: np.ndarray, display_width: int = 1280, display_height: int = 720):
        """
        Initialize UI state with an image.
        
        Args:
            image: BGR uint8 image, shape (H_orig, W_orig, 3) - original high resolution
            display_width: Target display width (keeps aspect ratio)
            display_height: Target display height
        """
        self.image = image.copy()
        self.original_image = image.copy()
        self.clicks: List[Tuple[int, int, int]] = []  # (x, y, label) in DISPLAY space
        self.mask: Optional[np.ndarray] = None  # Boolean array, shape (H_orig, W_orig)
        
        # Visualization settings
        self.color_index = 0
        self.opacity = 0.4
        self.show_mask = True
        
        # Display settings
        self.preview_modes = ['original', 'mask', 'overlay']
        self.preview_mode = 'overlay'
        self.display_width = display_width
        self.display_height = display_height
        
        # Compute display scaling
        self._display_image, self.scale_x, self.scale_y = self._compute_scaling()
    
    def _compute_scaling(self) -> Tuple[np.ndarray, float, float]:
        """
        Compute scaling to fit image on screen while preserving aspect ratio.
        
        Returns:
            - Scaled display image (BGR, uint8), shape (H_disp, W_disp, 3)
            - Scale factor x (display_x * scale_x = original_x)
            - Scale factor y (display_y * scale_y = original_y)
        """
        h_orig, w_orig = self.image.shape[:2]
        
        # Compute scale to fit within display area
        scale = min(self.display_width / w_orig, self.display_height / h_orig)
        
        # New dimensions
        new_w = int(w_orig * scale)
        new_h = int(h_orig * scale)
        
        # Resize image for display
        display_image = cv2.resize(self.image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Scale factors (convert from display coords to original coords)
        scale_x = w_orig / new_w
        scale_y = h_orig / new_h
        
        return display_image, scale_x, scale_y
    
    def get_display_image(self) -> np.ndarray:
        """Get current display image (scaled to fit window)."""
        return self._display_image
    
    def display_to_original_coords(self, x: int, y: int) -> Tuple[float, float]:
        """
        Convert display coordinates to original image coordinates.
        
        This is used to convert mouse clicks (in display space) to
        the coordinates expected by SAM (in original image space).
        
        Args:
            x: X coordinate in display space
            y: Y coordinate in display space
        
        Returns:
            (x_orig, y_orig) in original image space (floats for precision)
        """
        return x * self.scale_x, y * self.scale_y
    
    def original_to_display_coords(self, x: float, y: float) -> Tuple[int, int]:
        """
        Convert original image coordinates to display coordinates.
        
        Args:
            x: X coordinate in original space
            y: Y coordinate in original space
        
        Returns:
            (x_display, y_display) in display space (integers for drawing)
        """
        return int(x / self.scale_x), int(y / self.scale_y)
    
    def reset_clicks(self) -> None:
        """Clear all clicks and reset the mask."""
        self.clicks = []
        self.mask = None
    
    def cycle_color(self) -> None:
        """Cycle to the next preset mask color."""
        self.color_index = (self.color_index + 1) % len(PRESET_COLORS)
    
    def adjust_opacity(self, delta: float) -> None:
        """
        Adjust mask opacity by a delta value.
        
        Args:
            delta: Amount to change opacity (+ or -)
        """
        self.opacity = np.clip(self.opacity + delta, 0.0, 1.0)
    
    def toggle_mask(self) -> None:
        """Toggle mask visibility on/off."""
        self.show_mask = not self.show_mask
    
    def cycle_preview(self) -> None:
        """Cycle through preview modes: original -> mask -> overlay."""
        current_idx = self.preview_modes.index(self.preview_mode)
        self.preview_mode = self.preview_modes[(current_idx + 1) % len(self.preview_modes)]
    
    def get_current_color(self) -> Tuple[int, int, int]:
        """Get the current preset color (BGR format for OpenCV)."""
        return PRESET_COLORS[self.color_index]


# Preset colors for mask visualization (BGR format for OpenCV)
PRESET_COLORS = [
    (0, 0, 255),      # Red
    (0, 255, 255),    # Yellow
    (0, 255, 0),      # Green
    (255, 0, 255),    # Magenta
    (255, 0, 0),      # Blue
    (255, 128, 0),    # Orange
]


def overlay_mask_on_display(image: np.ndarray, mask: np.ndarray,
                            color: Tuple[int, int, int], opacity: float,
                            scale_x: float, scale_y: float) -> np.ndarray:
    """
    Overlay a binary mask onto a DISPLAY image with specified color and opacity.
    
    The mask is in ORIGINAL resolution, so we need to resize it to match
    the display image before compositing.
    
    Args:
        image: Display BGR image, uint8, shape (H_disp, W_disp, 3)
        mask: Original-resolution boolean mask, shape (H_orig, W_orig)
        color: BGR color tuple for the overlay
        opacity: Overlay opacity (0.0 to 1.0)
        scale_x: Scale factor from display to original
        scale_y: Scale factor from display to original
    
    Returns:
        Overlay image, uint8, shape (H_disp, W_disp, 3)
    """
    # Resize mask to match display image
    h_disp, w_disp = image.shape[:2]
    mask_resized = cv2.resize(mask.astype(np.uint8), (w_disp, h_disp),
                               interpolation=cv2.INTER_NEAREST)
    mask_bool = mask_resized > 0
    
    # Create overlay copy
    overlay = image.copy()
    
    # Find mask pixels in display space
    y_indices, x_indices = np.where(mask_bool)
    
    if len(x_indices) == 0:
        return overlay  # Empty mask, return unchanged
    
    # Apply color with opacity
    overlay[y_indices, x_indices, 0] = (
        opacity * color[0] + (1 - opacity) * image[y_indices, x_indices, 0]
    ).astype(np.uint8)
    overlay[y_indices, x_indices, 1] = (
        opacity * color[1] + (1 - opacity) * image[y_indices, x_indices, 1]
    ).astype(np.uint8)
    overlay[y_indices, x_indices, 2] = (
        opacity * color[2] + (1 - opacity) * image[y_indices, x_indices, 2]
    ).astype(np.uint8)
    
    return overlay


def create_mask_preview_display(mask: np.ndarray, color: Tuple[int, int, int],
                                display_image: np.ndarray) -> np.ndarray:
    """
    Create a pure mask preview (black background with colored object).
    
    The mask is resized to match the display image size.
    
    Args:
        mask: Original-resolution boolean mask, shape (H_orig, W_orig)
        color: BGR color for the mask
        display_image: Reference display image for dimensions
    
    Returns:
        Mask preview image, uint8, shape (H_disp, W_disp, 3)
    """
    # Get display dimensions
    h_disp, w_disp = display_image.shape[:2]
    
    # Resize mask to match display
    mask_resized = cv2.resize(mask.astype(np.uint8), (w_disp, h_disp),
                               interpolation=cv2.INTER_NEAREST)
    mask_bool = mask_resized > 0
    
    # Create black background
    preview = np.zeros_like(display_image)
    
    # Color the mask area
    y_indices, x_indices = np.where(mask_bool)
    preview[y_indices, x_indices] = color
    
    return preview


def draw_clicks_on_display(image: np.ndarray, clicks: List[Tuple[int, int, int]]) -> np.ndarray:
    """
    Draw clicks on DISPLAY image as colored circles.
    
    The clicks are already in display coordinates, so we draw directly.
    
    Args:
        image: BGR display image
        clicks: List of (x, y, label) tuples in DISPLAY coordinates
    
    Returns:
        Image copy with clicks drawn
    """
    result = image.copy()
    
    for x, y, label in clicks:
        if label == 1:  # Foreground (green circle)
            color = (0, 255, 0)
            label_text = "FG"
        else:  # Background (red circle)
            color = (0, 0, 255)
            label_text = "BG"
        
        # Draw circle
        cv2.circle(result, (x, y), 5, color, -1)
        
        # Draw label (smaller font)
        cv2.putText(result, label_text, (x - 15, y - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    return result


def draw_mask_edge(display_image: np.ndarray, mask: np.ndarray,
                   color: Tuple[int, int, int]) -> np.ndarray:
    """
    Draw an outline (edge) around the mask on the display image.
    
    The edge is computed in ORIGINAL resolution, then resized to display.
    
    Args:
        display_image: Display image to draw on
        mask: Original-resolution boolean mask
        color: Edge color (BGR)
    
    Returns:
        Image copy with mask edge drawn
    """
    result = display_image.copy()
    
    # Get original resolution dimensions
    h_orig, w_orig = mask.shape
    
    # Compute edge in original resolution
    kernel_size = 3
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    edge = mask.astype(np.uint8) - eroded
    edge_bool = edge > 0
    
    # Resize edge to display space
    h_disp, w_disp = result.shape[:2]
    edge_resized = cv2.resize(edge_bool.astype(np.uint8), (w_disp, h_disp),
                               interpolation=cv2.INTER_NEAREST)
    edge_display = edge_resized > 0
    
    # Draw edge on display image
    y_indices, x_indices = np.where(edge_display)
    result[y_indices, x_indices] = color
    
    return result


def draw_text_overlay(image: np.ndarray, text: str, position: Tuple[int, int] = (10, 30),
                      scale: float = 0.7, color: Tuple[int, int, int] = (255, 255, 255),
                      bg_color: Tuple[int, int, int] = (0, 0, 0), thickness: int = 2
                      ) -> np.ndarray:
    """
    Draw text with optional background on image.
    
    Args:
        image: BGR image to draw on
        text: Text string to draw
        position: (x, y) position
        scale: Font scale
        color: Text color (B, G, R)
        bg_color: Background color (B, G, R), None for transparent
        thickness: Font thickness
    
    Returns:
        Image copy with text drawn
    """
    result = image.copy()
    
    if bg_color is not None:
        # Compute text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        
        # Draw background rectangle
        bg_x = position[0] - 5
        bg_y = position[1] - text_height - 5
        bg_w = text_width + 10
        bg_h = text_height + 10
        
        cv2.rectangle(result, (bg_x, bg_y), (bg_x + bg_w, bg_y + bg_h),
                      bg_color, -1)
    
    # Draw text
    cv2.putText(result, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness)
    
    return result


def create_color_wheel_image(size: int = 200) -> np.ndarray:
    """
    Create a color wheel for UI visualization.
    
    Args:
        size: Image size in pixels (square)
    
    Returns:
        RGB color wheel image
    """
    # Create coordinate grid
    x = np.arange(size) - size // 2
    y = np.arange(size) - size // 2
    xx, yy = np.meshgrid(x, y)
    
    # Compute hue from angle
    angle = np.arctan2(yy, xx)
    hue = (angle + np.pi) / (2 * np.pi)  # Normalize to [0, 1]
    
    # Saturation increases with radius
    radius = np.sqrt(xx**2 + yy**2)
    radius_normalized = radius / (size // 2)
    saturation = np.clip(radius_normalized * 1.2, 0, 1)
    
    # Value (brightness) - higher in center
    value = np.clip(1.0 - radius_normalized * 0.3, 0.7, 1.0)
    
    # Convert HSV to BGR
    hsv = np.stack((hue * 179, saturation * 255, value * 255), axis=2).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    return bgr
