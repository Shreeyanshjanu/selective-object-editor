---
title: Selective Object Editor
emoji: 🎨
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 6.30.0
python_version: "3.12.12"
app_file: app.py
pinned: false
---

# Selective Object Editor

A Windows desktop app that lets you load a photo, click on one object, and
recolor **only that object** — every other pixel stays bit-for-bit identical
to the original. No whole-image regeneration, no AI hallucination.

![before/after placeholder](images/screenshots/before_after.jpg)
*(screenshot coming soon — press `s` in the app and the side-by-side it saves
is exactly what belongs here)*

## How It Works

The pipeline runs at **original image resolution**; the display window is
only a scaled-down view:

1. **SAM segmentation** (`src/segmenter.py`) — Meta's Segment Anything Model
   (ViT-B) computes image embeddings once via `set_image()`. Every left-click
   adds a foreground point, every right-click a background point, and SAM
   returns the best-scoring mask instantly (embeddings are reused).
2. **Mask cleanup** (`src/mask_utils.py`) — the raw mask can be eroded or
   dilated (`<` / `>`) to tighten or expand the selection.
3. **Feathering** (`src/mask_utils.py`) — a Gaussian blur turns the binary
   mask into a soft alpha (0 → 1 ramp at the edges) so the edit melts in
   without a hard seam.
4. **Recoloring** (`src/recolor.py`) — two modes:
   - **HSV mode**: sets the Hue to a target value and boosts Saturation,
     while leaving Value untouched — highlights and shadows survive.
   - **LAB mode**: shifts the a/b color channels toward the target while
     leaving L untouched — tints white/grey objects that have no hue to grab.
5. **Blending** (`src/blend.py`) — `result = alpha * edited + (1 - alpha) * original`.
   Pixels where alpha == 0 are copied verbatim from the original, so
   untouched areas are guaranteed identical.

## Windows Setup

Requires Python 3.10 or 3.11.

```bash
# 1. Create and activate a virtual environment
cd C:\path\to\object-editor
python -m venv venv
venv\Scripts\activate

# 2. Install PyTorch (CPU build works; use the cu121 index URL for NVIDIA GPUs)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Install the rest
pip install -r requirements.txt
pip install segment-anything @ git+https://github.com/facebookresearch/segment-anything.git

# 4. Download the SAM checkpoint into checkpoints/
python download_checkpoint.py
# (or place sam_vit_b_01ec64.pth in checkpoints/ manually)
```

## Usage

### Web demo (Gradio)

```bash
pip install -r requirements.txt
python app.py        # then open http://127.0.0.1:7860
```

Upload an image, pick Foreground/Background, and click on the object. The
first click computes the image embedding; subsequent clicks reuse its CPU
cache. Each browser session owns its own cache. Color controls run on CPU
without requesting a GPU. The SAM checkpoint downloads automatically at startup.

**Hugging Face ZeroGPU deploy**: upload the contents of the sibling
`object-editor-spaces/` folder at the Space repository root, including its
`app.py`, `src/`, `README.md`, and `requirements.txt`. Keep **ZeroGPU** hardware.
The real SAM inference helper uses `@spaces.GPU(duration=60)`; do not add a
placeholder GPU function. Upload all updated files together, replacing old versions.

`requirements-spaces.txt` is the source deployment dependency list; the bundle
copies it as `requirements.txt`. It uses CUDA-enabled torch 2.13.0, torchvision
0.28.0, Spaces 0.51.3 and headless OpenCV. Do not use the CPU-only torch index
on ZeroGPU. The README header selects Python 3.12.12 and Gradio 6.30.0.

After the rebuild, refresh, upload a photo, and place one foreground point
inside an object. Expect a SAM score and a nonzero Mask pixel count. GPU
availability and daily quotas can delay or reject requests. The runtime logs
show device, cache reuse, prompt count, SAM score and mask size. Local execution
still supports CPU torch; no hosted GPU is required to run locally.

### Desktop app

```bash
python main.py --image images/input/your-photo.jpg

# Start with a specific recolor target
python main.py --image photo.jpg --color green    # preset name
python main.py --image photo.jpg --color 60       # OpenCV hue (0-179)
```

Preset color names: `red`, `yellow`, `green`, `magenta`, `blue`, `orange`.

Workflow: left-click the object → it recolors live → refine with the keys
below → press `s` to save.

### Key Bindings

| Key | Action |
|---|---|
| Left-click | Add foreground point (object is here) |
| Right-click | Add background point (object is NOT here) |
| `c` | Cycle preset target colors |
| `m` | Toggle recolor mode (HSV ↔ LAB) |
| `[` / `]` | Decrease / increase target hue |
| `b` | Toggle before / after view |
| `-` / `=` | Decrease / increase edge feather amount |
| `<` / `>` | Erode / dilate mask (shrink / expand) |
| `a` | Toggle alpha preview (grayscale) |
| `SPACE` | Cycle view (after → before → mask debug) |
| `r` | Reset all clicks |
| `s` | Save edited image + side-by-side + mask |
| `q` / `ESC` | Quit |

### Saved Files

Pressing `s` writes three timestamped files to `images/output/`:

- `{name}_edited_{ts}.png` — recolored result at original resolution
  (lossless PNG, so outside-mask pixels stay identical)
- `{name}_sidebyside_{ts}.jpg` — labeled BEFORE | AFTER comparison
- `{name}_mask_{ts}.png` — the binary mask used for the edit

## Project Structure

```
object-editor/
├── app.py                   # Gradio web demo (same pipeline as main.py)
├── main.py                  # desktop app entry: UI loop, orchestration only
├── requirements.txt         # local Windows deps
├── requirements-spaces.txt  # Hugging Face ZeroGPU deps (CUDA torch)
├── download_checkpoint.py   # downloads the SAM ViT-B checkpoint
├── checkpoints/             # sam_vit_b_01ec64.pth goes here
├── images/
│   ├── input/               # your photos
│   └── output/              # saved results
└── src/
    ├── segmenter.py         # SAM wrapper (embed once, predict per click)
    ├── mask_utils.py        # clean / adjust / feather the mask
    ├── recolor.py           # HSV and LAB recoloring
    ├── blend.py             # feathered alpha compositing
    ├── ui.py                # display scaling, coordinate conversion, drawing
    ├── reshape.py           # (stretch goal) shape editing
    └── inpaint.py           # (stretch goal) hole filling
```

## Troubleshooting

- **"SAM checkpoint not found"** — run `python download_checkpoint.py` or place
  `sam_vit_b_01ec64.pth` inside `checkpoints/`.
- **Mask is wrong** — add more left-clicks on the object and right-clicks on
  the background around it.
- **White/grey object won't recolor** — press `m` to switch to LAB mode; HSV
  hue has nothing to grab onto when saturation is near zero.
- **Slow first click** — the one-time image embedding takes a few seconds on
  CPU; every click after that is fast.

## License

MIT
