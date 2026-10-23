"""CPU regression tests for ZeroGPU payloads, session isolation and web controls."""

import ast
import os
import pickle
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import app
import gradio as gr
import numpy as np
import torch
from src.segmenter import Segmenter


class FakePredictor:
    """Exercise SAM cache restoration without loading model weights."""

    embeddings = 0

    def __init__(self, model: object) -> None:
        """Start with no image state, matching a new SAM predictor."""
        self.model = model
        self.features = None
        self.is_image_set = False

    def set_image(self, image: np.ndarray, image_format: str) -> None:
        """Encode a distinguishing image pixel into a tiny CPU embedding."""
        if image_format != "BGR":
            raise AssertionError("SAM must be told that the input is BGR")
        type(self).embeddings += 1
        self.original_size = image.shape[:2]
        self.input_size = image.shape[:2]
        self.features = torch.tensor([float(image[0, 0, 0])])
        self.is_image_set = True

    def get_image_embedding(self) -> torch.Tensor:
        """Expose the encoded feature tensor with SAM's return type."""
        return self.features

    def predict(self, point_coords: np.ndarray, point_labels: np.ndarray,
                multimask_output: bool) -> tuple:
        """Produce masks identifying the restored image rather than the last caller."""
        if not self.is_image_set or self.features is None:
            raise AssertionError("Embedding state was not restored")
        masks = np.zeros((3, *self.original_size), dtype=bool)
        x, y = point_coords[-1].astype(int)
        masks[1, y, x] = True
        masks[1, 0, 0] = self.features.item() > 1
        return masks, np.array([0.1, 0.95, 0.2]), np.zeros((3, 256, 256))


class WebZeroGPUTests(unittest.TestCase):
    """Verify parent-side state and worker-safe inference on local CPU."""

    def setUp(self) -> None:
        """Build isolated images and a SAM wrapper with a fake predictor."""
        self.image = np.full((32, 48, 3), 80, dtype=np.uint8)
        self.controls = ["red", "#ff0000", "HSV", 5.0, 0, "After (edited)"]
        self.segmenter = Segmenter.__new__(Segmenter)
        self.segmenter.device = "cpu"
        self.segmenter.predictor = SimpleNamespace(model=object(), untouched=True)
        self.segmenter.SamPredictor = FakePredictor
        FakePredictor.embeddings = 0

    def click(self, state: dict, kind: str = "Foreground point") -> tuple:
        """Invoke the actual click callback with an image-space coordinate."""
        event = gr.SelectData(None, {"index": [20, 16], "value": None})
        return app.on_image_click(event, state, kind, *self.controls)

    def test_session_cache_is_serializable_and_isolated(self) -> None:
        """Interleaved sessions must recover their own image, including after serialization."""
        points = np.array([[20, 16]], dtype=np.float32)
        labels = np.array([1], dtype=np.int32)
        a = np.full((32, 48, 3), 1, dtype=np.uint8)
        b = np.full((24, 40, 3), 2, dtype=np.uint8)
        mask_a, _, cache_a = self.segmenter.predict_session(a, points, labels)
        mask_b, _, cache_b = self.segmenter.predict_session(b, points, labels)
        cache_a = pickle.loads(pickle.dumps(cache_a))
        again, _, returned = self.segmenter.predict_session(a, points, labels, cache_a)
        np.testing.assert_array_equal(mask_a, again)
        self.assertEqual(mask_a.sum(), 1)
        self.assertEqual(mask_b.sum(), 2)
        self.assertEqual(FakePredictor.embeddings, 2)
        self.assertIsInstance(returned["features"], np.ndarray)
        self.assertEqual(cache_b["original_size"], (24, 40))
        self.assertTrue(self.segmenter.predictor.untouched)
        self.assertFalse(hasattr(self.segmenter.predictor, "features"))

    def test_real_decorated_helper_supports_local_cpu(self) -> None:
        """The installed Spaces decorator must run normally outside ZeroGPU."""
        with patch.object(app, "_segmenter", self.segmenter):
            _, initial, _ = app.on_upload(self.image, app.new_session_state())
            output, state, status = self.click(initial)
            self.assertEqual(initial["clicks"], [])
            self.assertIsNone(initial["embedding"])
            self.assertEqual(len(state["clicks"]), 1)
            self.assertIn("SAM score:", status)
            self.assertEqual(output.shape, self.image.shape)
            _, updated, _ = self.click(pickle.loads(pickle.dumps(state)))
            self.assertEqual(len(updated["clicks"]), 2)
            self.assertEqual(FakePredictor.embeddings, 1)

    def test_failed_gpu_request_does_not_commit_clicks(self) -> None:
        """GPU allocation errors must not corrupt the previously successful selection."""
        _, state, _ = app.on_upload(self.image, app.new_session_state())
        with patch.object(app, "run_segmentation", side_effect=RuntimeError("GPU quota exceeded")):
            with self.assertRaisesRegex(RuntimeError, "GPU quota"):
                self.click(state)
        self.assertEqual(state["clicks"], [])
        self.assertIsNone(state["mask"])
        self.assertIsNone(state["embedding"])

    def test_controls_do_not_request_gpu_and_preserve_background(self) -> None:
        """Recoloring is CPU-only and leaves every unselected pixel unchanged."""
        _, state, _ = app.on_upload(self.image, app.new_session_state())
        state["mask"] = np.zeros(self.image.shape[:2], dtype=bool)
        state["mask"][8:24, 12:36] = True
        state["score"] = 0.95
        with patch.object(app, "run_segmentation") as inference:
            for mode in ("HSV", "LAB"):
                output, status = app.on_controls_change(state, "red", "#ff0000", mode, 5.0, 0, "After (edited)")
                np.testing.assert_array_equal(output[~state["mask"]], self.image[~state["mask"]])
                self.assertTrue(np.any(output[state["mask"]] != self.image[state["mask"]]))
                self.assertIn("0.950", status)
            before, _ = app.render_output(state, *self.controls[:-1], "Before (original)")
            np.testing.assert_array_equal(before, self.image)
            inference.assert_not_called()

    def test_reset_retains_cache_but_upload_and_clear_discard_it(self) -> None:
        """Only prompts are reset; replacing or clearing an image invalidates its cache."""
        with patch.object(app, "_segmenter", self.segmenter):
            _, state, _ = app.on_upload(self.image, app.new_session_state())
            _, state, _ = self.click(state)
            _, reset, _ = app.on_reset(state, *self.controls)
            self.assertIs(reset["embedding"], state["embedding"])
            self.assertIsNone(reset["mask"])
            self.assertIsNone(reset["score"])
            self.assertEqual(reset["clicks"], [])
            self.click(reset)
            self.assertEqual(FakePredictor.embeddings, 1)
            _, replaced, _ = app.on_upload(self.image, state)
            self.assertIsNone(replaced["embedding"])
            output, cleared, _ = app.on_upload(None, state)
            self.assertIsNone(output)
            self.assertEqual(cleared, app.new_session_state())

    def test_empty_mask_is_reported(self) -> None:
        """An empty prediction must display an actionable warning, not silent dots."""
        _, state, _ = app.on_upload(self.image, app.new_session_state())
        state["mask"] = np.zeros(self.image.shape[:2], dtype=bool)
        output, status = app.render_output(state, *self.controls)
        self.assertIn("No object selected", status)
        self.assertIn("0 px", status)
        np.testing.assert_array_equal(output, self.image)

    def test_invalid_clicks_do_not_request_gpu(self) -> None:
        """Reject background-only and out-of-image prompts before requesting inference."""
        _, state, _ = app.on_upload(self.image, app.new_session_state())
        with patch.object(app, "run_segmentation") as inference:
            with self.assertRaises(gr.Error):
                self.click(state, "Background point")
            event = gr.SelectData(None, {"index": [1000, 1000], "value": None})
            with self.assertRaises(gr.Error):
                app.on_image_click(event, state, "Foreground point", *self.controls)
            inference.assert_not_called()

    def test_all_events_share_queue_and_real_inference_is_decorated(self) -> None:
        """Check serialization across event functions and the actual GPU allocation boundary."""
        demo = app.build_demo()
        callbacks = (app.on_upload, app.on_image_click, app.on_controls_change, app.on_reset)
        handlers = [fn for fn in demo.fns.values() if fn.fn in callbacks]
        self.assertEqual(len(handlers), 10)
        self.assertTrue(all(fn.concurrency_id == "editor" for fn in handlers))
        self.assertTrue(all(fn.concurrency_limit == 1 for fn in handlers))
        tree = ast.parse(Path(app.__file__).read_text(encoding="utf-8"))
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_segmentation")
        self.assertEqual(ast.unparse(fn.decorator_list[0]), "spaces.GPU(duration=60)")
        self.assertNotIn("_gpu_placeholder", Path(app.__file__).read_text(encoding="utf-8"))

    def test_uninitialized_model_fails_before_prediction(self) -> None:
        """Prevent lazy initialization of model weights in a GPU worker."""
        with patch.object(app, "_segmenter", None):
            with self.assertRaisesRegex(RuntimeError, "initialized"):
                app.run_segmentation(self.image, np.array([[1, 1]]), np.array([1]), None)


if __name__ == "__main__":
    unittest.main()
