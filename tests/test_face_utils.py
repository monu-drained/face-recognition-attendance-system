"""
test_face_utils.py
Unit tests for image preprocessing and drawing utilities.
"""

import unittest
import numpy as np
import cv2
from utils.face_utils import preprocess_frame, align_face, draw_bounding_box


class TestPreprocessFrame(unittest.TestCase):

    def _make_frame(self, h=240, w=320):
        """Create a random BGR frame."""
        return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    def test_returns_grayscale(self):
        frame = self._make_frame()
        result = preprocess_frame(frame)
        self.assertEqual(len(result.shape), 2, "Output should be 2-D (grayscale)")

    def test_output_shape_matches_input_spatial(self):
        frame = self._make_frame(180, 240)
        result = preprocess_frame(frame)
        self.assertEqual(result.shape, (180, 240))

    def test_output_dtype_uint8(self):
        frame = self._make_frame()
        result = preprocess_frame(frame)
        self.assertEqual(result.dtype, np.uint8)


class TestAlignFace(unittest.TestCase):

    def test_resize_to_target(self):
        face = np.zeros((80, 60), dtype=np.uint8)
        result = align_face(face, target_size=(200, 200))
        self.assertEqual(result.shape, (200, 200))

    def test_custom_target_size(self):
        face = np.zeros((50, 50), dtype=np.uint8)
        result = align_face(face, target_size=(128, 128))
        self.assertEqual(result.shape, (128, 128))


class TestDrawBoundingBox(unittest.TestCase):

    def test_does_not_raise(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        try:
            draw_bounding_box(frame, 100, 100, 80, 80, "Test Person")
        except Exception as exc:
            self.fail(f"draw_bounding_box raised an exception: {exc}")

    def test_frame_modified(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        original = frame.copy()
        draw_bounding_box(frame, 100, 100, 80, 80, "Alice")
        self.assertFalse(np.array_equal(frame, original), "Frame should be modified")


if __name__ == "__main__":
    unittest.main()
