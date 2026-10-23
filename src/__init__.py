"""
Selective Object Editor - Core Modules

This package provides tools for pixel-perfect object selection and editing
using Segment Anything Model (SAM) with OpenCV.

Modules:
    segmenter: SAM-based object segmentation
    mask_utils: Mask preprocessing, morphological ops, feathering
    recolor: HSV and LAB color space editing
    reshape: Bounding box cropping and affine transforms
    inpaint: Telea and Navier-Stokes inpainting
    blend: Alpha compositing with feathered edges
    ui: OpenCV interactive UI
"""

__version__ = "0.1.0"
