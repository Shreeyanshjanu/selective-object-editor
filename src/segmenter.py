"""
Segmenter module - SAM-based object segmentation.

This module wraps SAM's SamPredictor to provide:
- One-time image embedding via set_image()
- Click-based object selection with foreground/background points
- Automatic mask selection from multimask output

Usage:
    from src.segmenter import Segmenter
    
    segmenter = Segmenter("checkpoints/sam_vit_b_01ec64.pth")
    segmenter.set_image(image)  # Run expensive embedding once
    mask = segmenter.predict_masks(points, labels)  # clicks
    
Note:
    - SamPredictor stores image embeddings after first set_image() call
    - Every click reuses embeddings, so switching clicks is instant
    - multimask_output returns 3 masks; we pick the one with highest score
    - All coordinates in predict_masks() are assumed to be in ORIGINAL image space
"""

import os
from typing import List, Tuple, Optional
import numpy as np
import cv2


class Segmenter:
    """
    Wrapper around SAM's SamPredictor for interactive object segmentation.
    
    The segmenter runs the expensive image embedding once via set_image(),
    then accepts clicks to predict masks. This makes iterative clicking
    fast since embeddings are reused.
    
    IMPORTANT:
    - Click coordinates passed to predict_masks() must be in ORIGINAL image space
    - The returned mask has ORIGINAL image resolution (H_orig, W_orig)
    - Display-space coordinate conversion is handled in ui.py, NOT here
    
    Attributes:
        checkpoint_path: Path to SAM checkpoint file
        model_type: One of "vit_b", "vit_l", "vit_h"
        device: Device where model runs ('cuda' or 'cpu')
        predictor: SamPredictor instance
    """
    
    def __init__(self, checkpoint_path: str, model_type: str = "vit_b"):
        """
        Initialize SAM segmenter and load model.
        
        Args:
            checkpoint_path: Path to SAM checkpoint (.pth file)
            model_type: One of "vit_b", "vit_l", "vit_h"
        
        Raises:
            FileNotFoundError: If checkpoint doesn't exist
            ImportError: If segment_anything not installed
        """
        self.checkpoint_path = checkpoint_path
        self.model_type = model_type
        self.device = None
        self.predictor = None
        
        # Import SAM (lazy import to avoid crashing if not installed)
        try:
            from segment_anything import sam_model_registry, SamPredictor
            self.sam_model_registry = sam_model_registry
            self.SamPredictor = SamPredictor
        except ImportError as e:
            raise ImportError(
                "segment-anything not installed. Run: "
                "pip install segment-anything @ git+https://github.com/facebookresearch/segment-anything.git"
            ) from e
        
        # Check checkpoint exists
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"SAM checkpoint not found: {checkpoint_path}\n"
                f"Download it with: python download_checkpoint.py\n"
                f"Or manually from: https://github.com/facebookresearch/segment-anything/blob/main/checkpoints.md"
            )
        
        # Auto-select device (CUDA if available, otherwise CPU)
        import torch
        if torch.cuda.is_available():
            self.device = "cuda"
            print("✓ Using CUDA (GPU)")
        else:
            self.device = "cpu"
            print("ℹ Using CPU (slower)")
        
        # Load model
        print(f"Loading SAM {model_type} from {checkpoint_path}...")
        sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        sam.to(device=self.device)
        
        self.predictor = SamPredictor(sam)
        print(f"✓ SAM model loaded on {self.device}")
    
    def set_image(self, image: np.ndarray) -> None:
        """
        Run feature embedding on the image (expensive, do once per image).
        
        This is the expensive step— SAM processes the entire image to build
        a feature pyramid. After this, every click is fast because it reuses
        the embeddings. The mask returned has the ORIGINAL image resolution.
        
        Args:
            image: BGR uint8 image, shape (H_orig, W_orig, 3) - ORIGINAL resolution
        """
        if self.predictor is None:
            raise RuntimeError("SAM not initialized. Call __init__() first.")
        
        print("  Computing image embeddings (this may take a few seconds on CPU)...")
        self.predictor.set_image(image)
        print("  ✓ Image embeddings computed")
    
    def predict_masks(self, points: np.ndarray, labels: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """
        Predict a binary mask based on points and labels.
        
        This uses multimask_output=True to get 3 mask candidates and
        returns the one with the highest score. All coordinates are assumed
        to be in ORIGINAL image space (display-space conversion is done in ui.py).
        
        Args:
            points: Array of (x, y) coordinates, shape (N, 2), in ORIGINAL image space
            labels: Array of labels, shape (N,), 1=foreground, 0=background
        
        Returns:
            Tuple of (mask, score) where:
            - mask: Boolean mask, shape (H_orig, W_orig), True where object predicted
            - score: Best mask score (float), or None if no points provided
            Returns (None, None) if no points provided
        """
        if self.predictor is None:
            raise RuntimeError("SAM not initialized.")
        
        if len(points) == 0:
            print("  ℹ No points provided - cannot predict mask")
            return None, None
        
        # Predict with multimask output (3 masks)
        masks, scores, _ = self.predictor.predict(
            point_coords=points,
            point_labels=labels,
            multimask_output=True
        )
        
        # Return best mask (highest score)
        best_idx = np.argmax(scores)
        best_mask = masks[best_idx]
        best_score = scores[best_idx]
        
        print(f"  ✓ Mask predicted (score: {best_score:.3f})")
        
        return best_mask, best_score
    
    def predict_session(self, image: np.ndarray, points: np.ndarray,
                        labels: np.ndarray, embedding: Optional[dict] = None
                        ) -> Tuple[np.ndarray, float, dict]:
        """Predict with a request-local predictor and a serializable CPU embedding cache."""
        import torch

        # ZeroGPU workers are not session-owned; share weights, never predictor state.
        predictor = self.SamPredictor(self.predictor.model)
        with torch.inference_mode():
            if embedding is None:
                predictor.set_image(image, image_format="BGR")
                embedding = {
                    "features": predictor.get_image_embedding().detach().cpu().numpy().copy(),
                    "input_size": predictor.input_size,
                    "original_size": predictor.original_size,
                }
                if not np.isfinite(embedding["features"]).all():
                    raise RuntimeError("SAM produced invalid image embeddings. Check the inference runtime.")
            else:
                # SAM has no public cache-import method; restore its four cache fields.
                predictor.features = torch.from_numpy(embedding["features"]).to(self.device)
                predictor.input_size = embedding["input_size"]
                predictor.original_size = embedding["original_size"]
                predictor.is_image_set = True

            masks, scores, _ = predictor.predict(
                point_coords=points, point_labels=labels, multimask_output=True
            )

        if not np.isfinite(scores).all():
            raise RuntimeError("SAM produced invalid mask scores. Check the inference runtime.")
        best_idx = int(np.argmax(scores))
        mask = masks[best_idx].copy()
        score = float(scores[best_idx])
        print(f"SAM device={self.device}, score={score:.3f}, mask_pixels={int(mask.sum())}")
        return mask, score, embedding

    def get_best_mask(self, masks: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """
        Select the best mask from multimask output.
        
        SAM can return multiple masks per prompt. We pick the one with
        the highest score (higher = more likely to be the true object).
        
        Args:
            masks: Array of masks, shape (N, H, W)
            scores: Array of mask quality scores, shape (N,)
        
        Returns:
            Boolean mask with highest score, shape (H, W)
        """
        best_idx = np.argmax(scores)
        return masks[best_idx]
    
    def clear_image(self) -> None:
        """
        Clear cached image embeddings and reset the predictor.

        SAM's official reset hook is reset_image(); passing None into
        set_image() is invalid and raises an AttributeError.
        """
        if self.predictor is not None:
            self.predictor.reset_image()
            print("  ℹ Image embeddings cleared")
