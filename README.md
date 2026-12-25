<h1 align="center">
  <img src="images/readme/mark.svg" width="42" height="42" align="middle" alt="">
  Selective Object Editor
</h1>

<p align="center">
  Click an object to change its color. Keep the texture, shadows, and surrounding scene.
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/shreeyanshJanu/selective-object-editor-2"><img src="images/readme/open-space.svg" alt="Launch the live demo on Hugging Face" width="224" height="46"></a>
  &nbsp;
  <a href="https://shreeyanshjanu-selective-object-editor-2.hf.space"><img src="images/readme/fullscreen.svg" alt="Open the editor in full screen" width="154" height="46"></a>
</p>

<p align="center">
  <a href="#try-it">Try it</a> &nbsp;·&nbsp;
  <a href="#compare-edits">Compare edits</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#cpu-timings">CPU timings</a> &nbsp;·&nbsp;
  <a href="#run-locally">Run locally</a>
</p>

![Original ceramic mug on books, its SAM mask, and the result with the blue LAB preset](images/examples/mug-recolor.png)

<p align="center">
  <strong>Original &nbsp; / &nbsp; SAM mask &nbsp; / &nbsp; LAB edit</strong><br>
  A single click selected 47,383 pixels on the mug. No pixels outside the mask changed.
</p>

## Try it

![Upload a photo, select the object, recolor it, and compare the before and after views](images/readme/workflow.svg)

1. **Start with the mug.** Save the [sample photo](images/input/test_image_3.jpg) and upload it to the [live editor](https://huggingface.co/spaces/shreeyanshJanu/selective-object-editor-2). With **Foreground point** selected, click the center of the mug. The example uses `(280, 550)` in the full-size image.
2. **Refine the selection.** Click the handle if SAM missed it. If the space inside the handle also changes color, choose **Background point** and click inside the gap.
3. **Choose a color.** Select **LAB** and the **blue** preset to reproduce the example. Try **HSV** for a more saturated finish, or choose **custom (picker)** to use a hex color.
4. **Check the edges.** Use **Mask adjust** to shrink or expand the selection and **Feather** to soften the transition. Switch between **Before (original)** and **After (edited)** to inspect the result.

**Reset clicks** clears the selection but keeps the photo. The browser preview includes click markers. Use the [desktop editor](#desktop-editor) to save a clean PNG, mask, and side-by-side comparison.

## Compare edits

Open a comparison to see what each control changes. All three use the same photo and selection mask.

<details>
<summary><strong>Color picker: teal, terracotta, or berry?</strong></summary>

![Three LAB edits of the mug in teal, terracotta, and berry with their hex colors](images/readme/palette.png)

Choose **LAB** and **custom (picker)**. Try `#0B827B` for teal, `#CB502C` for terracotta, or `#A43371` for berry. The tint follows the mug's highlights and shadows, so it won't look like a flat swatch.

</details>

<details>
<summary><strong>Color mode: how do HSV and LAB differ?</strong></summary>

![The original mug, a vivid HSV edit and a softer LAB edit, both targeting the same teal](images/readme/modes.png)

Both edits target `#0B827B`. **HSV** changes hue and saturation while keeping value fixed. **LAB** adjusts the color channels while keeping lightness fixed. Notice how much of the bright reflection on the left survives in LAB.

</details>

<details>
<summary><strong>Feather: what happens around the handle?</strong></summary>

![Close-up of the mug handle at feather values 0.5, 5, and 20](images/readme/feather.png)

At **0.5**, the transition is sharp. At **5**, the rim softens. At **20**, more of the original ceramic shows through the thin handle. If the wrong area is selected, correct the points or mask size first.

</details>

## How it works

<p align="center">
  <a href="main.py"><img src="images/readme/python.svg" alt="Python: desktop editor" height="36"></a>
  <a href="src/segmenter.py"><img src="images/readme/pytorch.svg" alt="PyTorch: SAM inference" height="36"></a>
  <a href="src/recolor.py"><img src="images/readme/opencv.svg" alt="OpenCV: color transforms" height="36"></a>
  <a href="src/blend.py"><img src="images/readme/numpy.svg" alt="NumPy: pixel blending" height="36"></a>
  <a href="app.py"><img src="images/readme/gradio.svg" alt="Gradio: web interface" height="36"></a>
</p>

The [Gradio app](app.py) uses Meta's [Segment Anything Model](https://github.com/facebookresearch/segment-anything) (SAM ViT-B) to predict a mask from your clicks. OpenCV and NumPy change the selected pixels rather than generating a new image. Select a logo to inspect the corresponding code.

![On the hosted app, points trigger SAM on ZeroGPU, while color and edge changes use the cached mask. Both paths lead to CPU blending and a preview.](images/readme/pipeline.svg)

<details>
<summary><strong>What gets cached, and when does the GPU run?</strong></summary>

- **First click:** [SAM](src/segmenter.py) encodes the uploaded image and picks the highest-scoring mask. The Space may need to wait for a GPU.
- **More points:** The browser session keeps its own image embedding on the server's CPU. SAM reuses it on the next GPU request to predict a new mask from all the points.
- **Color and edge changes:** The CPU [adjusts and feathers the mask](src/mask_utils.py), [recolors the selection](src/recolor.py), and [blends the result](src/blend.py) at the original resolution. The editor restores the original pixels outside the adjusted mask.
- **Reset or replace:** Resetting clicks keeps the embedding. Clearing the image or uploading another one discards it.

</details>

## CPU timings

For the mug photo, the first selection took **16.59 seconds**. Once the mask was ready, the recoloring step averaged **20 milliseconds** across four methods.

[![Two bar charts with separate scales: SAM selection took 13.57 to 16.59 seconds, while recoloring averaged 9 to 97 milliseconds across the four sample photos.](images/readme/timings.svg)](COMPARISON.md)

These are local CPU measurements from the [comparison report](COMPARISON.md), not live Space latency. The [evaluation script](evaluate.py) times recoloring separately from feathering, blending, and display.

<details>
<summary><strong>View the measurements and open the sample photos</strong></summary>

| Sample | Selected pixels | First selection | Average recolor |
| :--- | ---: | ---: | ---: |
| [Black bottle](images/input/test_image_1.jpg) | 19,657 | 14.48 s | 97 ms |
| [Blue bottle](images/input/test_image_2.jpg) | 2,289 | 13.57 s | 12 ms |
| [Ceramic mug](images/input/test_image_3.jpg) | 47,383 | 16.59 s | 20 ms |
| [Outdoor portrait](images/input/your-test-image.jpg) | 36,391 | 15.82 s | 9 ms |

The pixel count measures the area selected, not segmentation accuracy. With the checkpoint installed, run `python evaluate.py` to compare SAM, GrabCut, and color thresholding and generate image strips and CSV files in `images/output/eval/`.

</details>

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

<details>
<summary><strong>Keyboard shortcuts and command-line options</strong></summary>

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

</details>

## Testing and deployment

<details>
<summary><strong>Run the web regression tests</strong></summary>

```powershell
python -m unittest -v test_zero_gpu
```

The [tests](test_zero_gpu.py) cover session isolation, cached predictions, background preservation, and error handling. They use a simulated predictor, so no checkpoint or GPU is needed.

</details>

<details>
<summary><strong>Deploy a copy on Hugging Face Spaces</strong></summary>

Create a Gradio Space with ZeroGPU hardware. Copy [app.py](app.py) and [src/](src) to the Space root, and use [requirements-spaces.txt](requirements-spaces.txt) as the Space's `requirements.txt`. This deployment profile pins CUDA-enabled PyTorch and headless OpenCV.

Use the YAML header from the [deployed Space's README](https://huggingface.co/spaces/shreeyanshJanu/selective-object-editor-2/blob/main/README.md) at the top of the Space's own `README.md`. It sets `app_file: app.py`, Gradio 6.30.0, and Python 3.12.12. The app downloads the model weights at startup.

</details>

## License

Released under the [Apache License 2.0](LICENSE). Technology logos are from [Simple Icons](https://simpleicons.org/).
