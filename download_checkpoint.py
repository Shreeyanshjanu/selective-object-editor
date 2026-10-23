#!/usr/bin/env python
"""
Download SAM checkpoint helper script.

Usage:
    python download_checkpoint.py --model vit_b --output checkpoints/sam_vit_b_01ec64.pth

This script downloads the SAM ViT-B checkpoint from Meta's official URL.
You can also run it without arguments to use the default vit_b checkpoint.
"""

import argparse
import urllib.request
import os
import sys


# Official SAM checkpoint URLs from Meta Research
SAM_CHECKPOINTS = {
    "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
    "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
    "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
}

# Checkpoint names used by the main application
CHECKPOINT_ALIASES = {
    "vit_b": "sam_vit_b_01ec64.pth",
    "vit_l": "sam_vit_l_0b3195.pth",
    "vit_h": "sam_vit_h_4b8939.pth",
}


def download_checkpoint(model_type: str = "vit_b", output_dir: str = "checkpoints") -> str:
    """
    Download a SAM checkpoint and save it locally.

    Args:
        model_type: One of "vit_b", "vit_l", or "vit_h"
        output_dir: Directory where the checkpoint will be saved

    Returns:
        Path to the downloaded checkpoint file

    Raises:
        ValueError: If an invalid model_type is provided
    """
    if model_type not in SAM_CHECKPOINTS:
        raise ValueError(
            f"Invalid model_type '{model_type}'. "
            f"Valid options are: {', '.join(SAM_CHECKPOINTS.keys())}"
        )

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    url = SAM_CHECKPOINTS[model_type]
    output_filename = CHECKPOINT_ALIASES[model_type]
    output_path = os.path.join(output_dir, output_filename)

    # Check if checkpoint already exists
    if os.path.exists(output_path):
        print(f"Checkpoint already exists at: {output_path}")
        confirm = input("Download again? (y/n): ").strip().lower()
        if confirm != "y":
            print("Aborted.")
            return output_path
        print(f"Downloading {model_type} checkpoint...")
    else:
        print(f"Downloading {model_type} checkpoint to {output_path}...")

    # Download with progress indicator
    try:
        urllib.request.urlretrieve(url, output_path)
        print(f"✓ Download complete: {output_path}")
        print(f"  File size: {os.path.getsize(output_path) / (1024 * 1024):.2f} MB")
    except Exception as e:
        print(f"✗ Download failed: {e}", file=sys.stderr)
        raise

    return output_path


def main() -> int:
    """Main entry point for the download script."""
    parser = argparse.ArgumentParser(
        description="Download SAM checkpoint for the Selective Object Editor"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="vit_b",
        choices=["vit_b", "vit_l", "vit_h"],
        help="Model type (vit_b=base, vit_l=large, vit_h=huge). Default: vit_b",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="checkpoints",
        help="Output directory for the checkpoint. Default: checkpoints/",
    )

    args = parser.parse_args()

    try:
        download_checkpoint(model_type=args.model, output_dir=args.output)
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
