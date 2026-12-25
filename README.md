# Selective Object Editor

**[Try the live demo on Hugging Face](https://huggingface.co/spaces/shreeyanshJanu/selective-object-editor-2)** · [Open full screen](https://shreeyanshjanu-selective-object-editor-2.hf.space) · [Run locally](#run-locally)

Click an object in a photo to change its color without repainting the whole scene. Meta's Segment Anything Model (SAM) selects the object, and OpenCV changes its color while keeping the original shading and texture visible.

![A ceramic mug on books, its white silhouette on a black mask, and the mug tinted violet using the blue LAB preset](images/examples/mug-recolor.png)

Left to right: the [original photo](images/input/test_image_3.jpg), the SAM mask, and the result using the **blue** preset in **LAB** mode. One click at `(280, 550)` selected 47,383 pixels in the full-size photo. No pixels outside the mask changed.

## Try it in your browser

1. Upload the sample photo or one of your own. Leave **Foreground point** selected and click inside the object. The first click may take longer while the Space waits for a GPU and SAM processes the image.
2. If the handle is missing, add a foreground point on it. If the selection includes the gap inside the handle, switch to **Background point** and click the gap.
3. For the mug, choose **LAB** and the **blue** preset. For an object that already has a strong color, try **HSV** instead. Choose **custom (picker)** to use your own color.
4. Use **Mask adjust** to shrink or expand the selection and **Feather** to soften its edge. Switch between **Before (original)** and **After (edited)** to check the result.

**Reset clicks** clears the selection without discarding the photo. The web preview shows your click markers. For a clean PNG, a separate mask, and a side-by-side comparison, use the [desktop editor](#desktop-editor).

## How it works

- **Selection:** [SAM ViT-B](src/segmenter.py) predicts several masks from your foreground and background points. The editor uses the highest-scoring mask and reuses the image embedding for later clicks.
- **Edges:** [Mask processing](src/mask_utils.py) shrinks or expands the selection, then applies a Gaussian blur to control how strongly the edit blends into the original at the boundary.
- **Color:** The [recoloring functions](src/recolor.py) adjust hue and saturation in HSV, or shift the color channels in LAB while keeping lightness fixed. LAB is useful for white or gray objects. The target acts as a tint, so highlights and shadows can look different from the color swatch.
- **Output:** Both editors [blend the edit](src/blend.py) at the original image resolution, then copy the original pixels back outside the adjusted mask. The quality of the selection determines which pixels are protected.

The [Gradio app](app.py) uses Hugging Face ZeroGPU for segmentation and keeps a separate CPU cache for each browser session. Changing colors, feathering, or the preview uses the existing mask without requesting another GPU.

## Run locally

Use Git and Python 3.12 or 3.13. A CPU is enough; the editor uses CUDA when available. In Windows PowerShell:

```powershell
git clone https://github.com/Shreeyanshjanu/selective-object-editor.git
cd selective-object-editor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The [local requirements](requirements.txt) include PyTorch, OpenCV, NumPy, Gradio, Spaces, and [Segment Anything](https://github.com/facebookresearch/segment-anything). Git is needed because pip installs SAM from its repository.

### Local web app

```powershell
python app.py
```

Open the local URL printed by Gradio, usually `http://127.0.0.1:7860`. On first launch, the app downloads the SAM ViT-B checkpoint (about 375 MB) to `checkpoints/`.

### Desktop editor

If you haven't run the web app yet, run `python download_checkpoint.py` once. Both editors use the same `checkpoints/sam_vit_b_01ec64.pth` file.

```powershell
python main.py --image images/input/test_image_3.jpg --color blue
```

Left-click the mug and press `m` to switch from HSV to LAB. Press `s` to save three timestamped files in `images/output/`: a full-resolution edited PNG, a binary mask PNG, and a before/after JPEG.

| Control | Action |
| --- | --- |
| Left-click / right-click | Include a point / exclude a point |
| `c` / `m` | Cycle preset colors / switch between HSV and LAB |
| `n` / `d` | Switch between flat and natural styles / toggle detail enhancement |
| `[` / `]` | Decrease / increase HSV hue (a relative shift in natural mode) |
| `<` / `>` | Shrink / expand the mask |
| `-` / `=` | Decrease / increase feathering |
| `b` / `Space` | Compare before and after / cycle through the original, mask, and edit |
| `a` | Toggle the grayscale alpha preview |
| `r` / `s` | Reset clicks / save results |
| `q` or `Esc` | Quit |

The [desktop command](main.py) accepts a preset name or an OpenCV hue from `0` to `179` for `--color`. Use `--output-dir` to change the save folder or `--checkpoint` to point to an existing ViT-B checkpoint.

## Tests and evaluation

- **Web regression tests:** Run `python -m unittest -v test_zero_gpu` to check session isolation, cached predictions, error handling, and background preservation. The [tests](test_zero_gpu.py) use a simulated predictor, so no checkpoint or GPU is needed.
- **Image comparisons:** With the checkpoint installed, run `python evaluate.py` to compare SAM, GrabCut, and color thresholding on the [four sample photos](images/input). The [evaluation script](evaluate.py) also compares recoloring and inpainting methods and writes image strips and CSV files to `images/output/eval/`. See the [comparison report](COMPARISON.md) for recorded measurements.

<details>
<summary>Deploy a copy on Hugging Face Spaces</summary>

Create a Gradio Space with ZeroGPU hardware. Copy [app.py](app.py) and [src/](src) to the Space root, and use [requirements-spaces.txt](requirements-spaces.txt) as the Space's `requirements.txt`. This deployment profile pins CUDA-enabled PyTorch and headless OpenCV.

Use the YAML header from the [deployed Space's README](https://huggingface.co/spaces/shreeyanshJanu/selective-object-editor-2/blob/main/README.md) at the top of the Space's own `README.md`. It sets `app_file: app.py`, Gradio 6.30.0, and Python 3.12.12. The app downloads the model weights at startup.

</details>

## License

Released under the [Apache License 2.0](LICENSE).
