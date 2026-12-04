"""Halation: the orange-red glow film without an anti-halation layer puts around lights.

On CineStill 800T (Kodak Vision3 500T with its anti-halation backing removed), light
that went through the emulsion reflects off the back of the base and exposes the
red-sensitive layer again, a little further out: bright lights get an orange-red
fringe.  A ``.cube`` or a Camera Raw profile maps one colour to another and cannot
draw it; it is added to the rendered picture instead (preview, image export).

Model, in linear light: the brightest part of the picture (``drive``) is blurred by
two Gaussians whose widths are fractions of the picture's long side, so the glow has
the same reach at every resolution, then added in :data:`HALO_COLOUR`.  Amount 1 is
the halation measured on CineStill 800T pictures (``ARCHITECTURE.md`` §6): around
white lights the Oklab chroma it adds is about 0.020, 0.022, 0.014 and 0.005 at 2, 4,
8 and 16 px on a 1000 px picture, hue about 55°.  The constants were fitted by adding
the glow to 98 film and digital pictures without halation and matching that profile
(RMS 0.0023 on the a, b offsets at 1 to 24 px).
"""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from stealzalut.core.colorspace import linear_to_srgb, srgb_to_linear

#: Linear luminance from which a pixel starts to spread light (white lights only).
KNEE = 0.6
#: Widths of the two Gaussians, as fractions of the picture's long side.
SIGMAS = (0.0045, 0.017)
#: Weight of each Gaussian at amount 1.
WEIGHTS = (0.6, 0.5)
#: Colour of the glow, linear RGB (an orange red, the red layer exposed again).
HALO_COLOUR = (1.0, 0.48, 0.14)
#: Upper bound of the amount slider (1 = CineStill 800T as measured).
MAX_AMOUNT = 2.0

#: Linear light of each 8-bit sRGB value.
_DECODE: NDArray[np.float32] = srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)


def halation_glow(rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Linear-light glow ``(H, W, 3)`` that amount 1 adds to *rgb* (sRGB uint8)."""
    linear = _DECODE[rgb]
    luminance = linear @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    drive = np.clip((luminance - KNEE) / (1.0 - KNEE), 0.0, 1.0).astype(np.float32)
    long_side = max(rgb.shape[0], rgb.shape[1])
    glow = np.zeros_like(drive)
    for sigma, weight in zip(SIGMAS, WEIGHTS, strict=True):
        glow += weight * cv2.GaussianBlur(drive, (0, 0), sigmaX=max(sigma * long_side, 0.5))
    colour = np.array(HALO_COLOUR, dtype=np.float32)
    return cast("NDArray[np.float32]", glow[..., None] * colour)


def add_halation(rgb: NDArray[np.uint8], amount: float) -> NDArray[np.uint8]:
    """*rgb* (sRGB uint8, ``(H, W, 3)``) with halation of strength *amount* added.

    Amount 0 returns the picture unchanged (same object).
    """
    if amount <= 0.0:
        return rgb
    linear = _DECODE[rgb] + np.float32(amount) * halation_glow(rgb)
    out = linear_to_srgb(np.clip(linear, 0.0, 1.0).astype(np.float64))
    return cast("NDArray[np.uint8]", (out * 255.0 + 0.5).astype(np.uint8))
