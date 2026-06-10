"""
face_utils.py
Image preprocessing and drawing helpers.
"""

import cv2
import numpy as np


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Convert a BGR frame to a normalised grayscale image ready for detection.

    Steps
    -----
    1. Convert BGR → Grayscale
    2. Apply histogram equalisation to improve contrast under variable lighting
    3. Gaussian blur to reduce noise
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    equalised = cv2.equalizeHist(gray)
    denoised = cv2.GaussianBlur(equalised, (3, 3), 0)
    return denoised


def draw_bounding_box(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    label: str,
    color: tuple = (0, 255, 0),
    thickness: int = 2,
):
    """Draw a labelled rectangle around a detected face."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

    # Background pill for the label
    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x, y - text_h - baseline - 8), (x + text_w + 4, y), color, -1)
    cv2.putText(
        frame,
        label,
        (x + 2, y - baseline - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def align_face(face_roi: np.ndarray, target_size: tuple = (200, 200)) -> np.ndarray:
    """Resize a face ROI to a standard size for the recogniser."""
    return cv2.resize(face_roi, target_size, interpolation=cv2.INTER_AREA)
