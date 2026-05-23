from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessedImage:
    name: str
    image: np.ndarray
    notes: str


def _upscale(image: np.ndarray, factor: int = 2) -> np.ndarray:
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def preprocess_variants(image: np.ndarray) -> list[PreprocessedImage]:
    variants: list[PreprocessedImage] = []
    upscaled = _upscale(image, 2)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, 12, 7, 21)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(denoised)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(clahe, -1, sharpen_kernel)
    adaptive = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    variants.append(PreprocessedImage("gray_clahe_sharp", sharpened, "2x grayscale, denoise, CLAHE, sharpen"))
    variants.append(PreprocessedImage("adaptive_threshold", adaptive, "Arabic-friendly adaptive threshold"))
    return variants
