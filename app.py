#!/usr/bin/env python
"""Gradio object editor with ZeroGPU inference and per-session CPU embedding caches."""

import os
import sys
import urllib.request

# Spaces must install its CUDA hooks before anything imports torch.
import spaces
import cv2
import gradio as gr
import numpy as np

from src.segmenter import Segmenter
from src.mask_utils import adjust_mask, feather_mask
from src.recolor import recolor_hsv, recolor_lab, bgr_to_hsv_tuple
from src.blend import blend
from src.ui import PRESET_COLORS

CHECKPOINT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "checkpoints", "sam_vit_b_01ec64.pth")
CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
COLOR_NAMES = ["red", "yellow", "green", "magenta", "blue", "orange"]
_segmenter = None


def ensure_checkpoint(checkpoint_path: str = CHECKPOINT_PATH,
                      url: str = CHECKPOINT_URL) -> str:
    """Download the SAM checkpoint before startup, publishing only a complete download."""
    if os.path.exists(checkpoint_path):
        return checkpoint_path

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    partial_path = checkpoint_path + ".part"
    print("Downloading SAM ViT-B checkpoint (about 375 MB)...", flush=True)
    try:
        urllib.request.urlretrieve(url, partial_path)
        os.replace(partial_path, checkpoint_path)
    except Exception as exc:
        if os.path.exists(partial_path):
            os.remove(partial_path)
        raise RuntimeError(f"Could not download SAM checkpoint from {url}: {exc}") from exc
    return checkpoint_path


@spaces.GPU(duration=60)
def run_segmentation(image_bgr: np.ndarray, points: np.ndarray,
                     labels: np.ndarray, embedding: dict | None
                     ) -> tuple[np.ndarray, float, dict]:
    """Run all SAM computation during a GPU lease and return only CPU-owned data."""
    if _segmenter is None:
        raise RuntimeError("SAM must be initialized before launching the web app.")
    return _segmenter.predict_session(image_bgr, points, labels, embedding)


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert the color picker's RGB hex value to an OpenCV BGR tuple."""
    color = hex_color.lstrip("#")
    return int(color[4:6], 16), int(color[2:4], 16), int(color[0:2], 16)


def new_session_state() -> dict:
    """Create independent image, click, mask, score and CPU embedding state."""
    return {"image_bgr": None, "clicks": [], "mask": None,
            "embedding": None, "score": None}


def draw_click_markers(image_bgr: np.ndarray, clicks: list) -> np.ndarray:
    """Draw foreground/background markers on a copy without modifying saved pixels."""
    result = image_bgr.copy()
    h, w = result.shape[:2]
    radius = max(4, min(h, w) // 150)
    thickness = max(2, radius // 3)
    for x, y, label in clicks:
        color = (0, 220, 0) if label == 1 else (0, 0, 220)
        center = (int(x), int(y))
        cv2.circle(result, center, radius, color, -1)
        cv2.circle(result, center, radius, (255, 255, 255), thickness)
    return result


def render_output(state: dict, preset: str, custom_hex: str, recolor_mode: str,
                  feather: float, adjust: int, view: str) -> tuple:
    """Render the cached mask on CPU; control changes never request a GPU."""
    image = state["image_bgr"]
    if image is None:
        return None, "Upload an image, then click on the object."

    if preset == "custom (picker)":
        target_bgr = hex_to_bgr(custom_hex)
        color_label = custom_hex
    else:
        target_bgr = PRESET_COLORS[COLOR_NAMES.index(preset)]
        color_label = preset
    hue, sat, _ = bgr_to_hsv_tuple(target_bgr)
    mask = state["mask"]
    clicks = state["clicks"]
    if mask is None:
        shown = image.copy()
        status = "Click inside one object using Foreground point to select it."
    else:
        processed = adjust_mask(mask, int(adjust)) if adjust != 0 else mask.copy()
        alpha = feather_mask(processed, float(feather))
        if recolor_mode == "HSV":
            edited = recolor_hsv(image, processed, hue, sat)
        else:
            edited = recolor_lab(image, processed, target_bgr)
        composite = blend(image, edited, alpha)
        # Fractional-alpha rounding must not change unselected original pixels.
        composite[~processed] = image[~processed]
        shown = image.copy() if view == "Before (original)" else composite
        pixels = int(processed.sum())
        status = (f"**Mode:** {recolor_mode} | **Color:** {color_label} (hue {hue}) | "
                  f"**Feather:** {feather:.1f} | **Adjust:** {int(adjust):+d}px | "
                  f"**Mask:** {pixels:,} px | **Clicks:** {len(clicks)}")
        if state["score"] is not None:
            status = f"**SAM score:** {state['score']:.3f} | " + status
        if pixels == 0:
            status += ("\n\n**No object selected.** Add a foreground point inside the object "
                       "or reset the clicks; set Mask adjust to 0. If it stays empty, "
                       "check the Space runtime logs for SAM errors.")

    if clicks:
        shown = draw_click_markers(shown, clicks)
    return cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), status


def on_upload(image_rgb: np.ndarray | None, state: dict) -> tuple:
    """Replace or clear the image and discard all previous session embeddings."""
    state = new_session_state()
    if image_rgb is None:
        return None, state, "Upload an image, then click on the object."
    state["image_bgr"] = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    h, w = image_rgb.shape[:2]
    return image_rgb, state, (
        f"Image loaded ({w}x{h}). Click inside one object. The first click computes "
        "its embedding; ZeroGPU requests may wait for a GPU, and local CPU inference is slower."
    )


def on_image_click(evt: gr.SelectData, state: dict, point_kind: str,
                   preset: str, custom_hex: str, recolor_mode: str,
                   feather: float, adjust: int, view: str) -> tuple:
    """Predict from all clicks, committing the returned CPU cache only after success."""
    image = state["image_bgr"]
    if image is None:
        return None, state, "Upload an image first."
    x, y = int(evt.index[0]), int(evt.index[1])
    h, w = image.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        raise gr.Error("Click inside the uploaded image.")
    label = 1 if point_kind == "Foreground point" else 0
    clicks = state["clicks"] + [[x, y, label]]
    if not any(click[2] == 1 for click in clicks):
        raise gr.Error("Start with a Foreground point inside the object.")
    points = np.array([[c[0], c[1]] for c in clicks], dtype=np.float32)
    labels = np.array([c[2] for c in clicks], dtype=np.int32)
    print(f"SAM click=({x}, {y}), label={label}, prompts={len(clicks)}, "
          f"cached={state['embedding'] is not None}", flush=True)
    # Worker mutations are not returned by ZeroGPU; pass the cache explicitly both ways.
    mask, score, embedding = run_segmentation(image, points, labels, state["embedding"])
    state = {**state, "clicks": clicks, "mask": mask,
             "score": score, "embedding": embedding}
    rgb, status = render_output(state, preset, custom_hex, recolor_mode, feather, adjust, view)
    return rgb, state, status


def on_controls_change(state: dict, preset: str, custom_hex: str,
                       recolor_mode: str, feather: float, adjust: int, view: str) -> tuple:
    """Recolor or change the view using the existing CPU mask."""
    return render_output(state, preset, custom_hex, recolor_mode, feather, adjust, view)


def on_reset(state: dict, preset: str, custom_hex: str, recolor_mode: str,
             feather: float, adjust: int, view: str) -> tuple:
    """Clear prompts and selection while retaining this image's CPU embedding."""
    state = {**state, "clicks": [], "mask": None, "score": None}
    rgb, _ = render_output(state, preset, custom_hex, recolor_mode, feather, adjust, view)
    return rgb, state, "Clicks cleared. Click inside the object to select it again."


def build_demo() -> gr.Blocks:
    """Build the web editor without loading SAM or downloading its checkpoint."""
    with gr.Blocks(title="Selective Object Editor") as demo:
        gr.Markdown(
            "# Selective Object Editor\n"
            "Upload a photo, click an object, and recolor **only that object**. "
            "Selection runs on ZeroGPU when hosted, or your local CPU/GPU."
        )
        state = gr.State(new_session_state)
        with gr.Row():
            with gr.Column():
                input_img = gr.Image(
                    label="1. Upload an image, then click on the object",
                    type="numpy", image_mode="RGB", format="png",
                    sources=["upload"], interactive=True
                )
            with gr.Column():
                output_img = gr.Image(label="Result", type="numpy", format="png", interactive=False)
                status = gr.Markdown("Upload an image, then click on the object.")
        with gr.Row():
            point_kind = gr.Radio(["Foreground point", "Background point"],
                                  value="Foreground point", label="Click type")
            recolor_mode = gr.Radio(["HSV", "LAB"], value="HSV",
                                    label="Recolor mode (LAB works better on white/grey objects)")
            view = gr.Radio(["After (edited)", "Before (original)"],
                            value="After (edited)", label="View")
            reset_btn = gr.Button("Reset clicks")
        with gr.Row():
            preset = gr.Radio(COLOR_NAMES + ["custom (picker)"], value="red", label="Preset target color")
            picker = gr.ColorPicker(value="#ff0000", label="Custom target color (used when preset = custom)")
        with gr.Row():
            feather = gr.Slider(0.5, 50.0, value=5.0, step=0.5, label="Feather (edge softness)")
            adjust = gr.Slider(-20, 20, value=0, step=1, label="Mask adjust (erode <-> dilate)")

        controls = [preset, picker, recolor_mode, feather, adjust, view]
        # A shared queue prevents an upload/reset from racing an in-flight click.
        events = {"concurrency_id": "editor", "concurrency_limit": 1}
        input_img.upload(on_upload, inputs=[input_img, state], outputs=[output_img, state, status], **events)
        input_img.clear(on_upload, inputs=[input_img, state], outputs=[output_img, state, status], **events)
        input_img.select(on_image_click, inputs=[state, point_kind] + controls,
                         outputs=[output_img, state, status], **events)
        for control in controls:
            control.change(on_controls_change, inputs=[state] + controls, outputs=[output_img, status], **events)
        reset_btn.click(on_reset, inputs=[state] + controls, outputs=[output_img, state, status], **events)
    return demo


def main() -> None:
    """Load model weights before ZeroGPU worker startup, then launch the queued editor."""
    global _segmenter
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _segmenter = Segmenter(checkpoint_path=ensure_checkpoint())
    zero_gpu = os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")
    if zero_gpu and _segmenter.device != "cuda":
        raise RuntimeError("ZeroGPU requires CUDA-enabled PyTorch. Upload the ZeroGPU requirements.txt.")
    print(f"SAM ready on {_segmenter.device}; ZeroGPU={zero_gpu}", flush=True)
    demo = build_demo()
    demo.queue(default_concurrency_limit=1)
    demo.launch(show_error=True)


if __name__ == "__main__":
    main()
