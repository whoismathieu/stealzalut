"""Tests for core/halation.py: the orange-red glow drawn around lights."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from stealzalut.core.halation import MAX_AMOUNT, add_halation, halation_glow


def _light(size: int, radius_fraction: float = 0.02, background: int = 20) -> np.ndarray:
    """A dark square picture with a white disc in its centre."""
    rgb = np.full((size, size, 3), background, dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    centre = (size - 1) / 2.0
    disc = np.hypot(yy - centre, xx - centre) <= radius_fraction * size
    rgb[disc] = 255
    return rgb


def test_zero_amount_returns_same_object() -> None:
    rgb = _light(200)
    assert add_halation(rgb, 0.0) is rgb


def test_picture_without_lights_is_unchanged() -> None:
    rng = np.random.default_rng(3)
    # Nothing above the knee: every value at most 180 (linear ~0.46)
    rgb = rng.integers(0, 181, size=(120, 160, 3), dtype=np.uint8)
    assert not halation_glow(rgb).any()
    np.testing.assert_array_equal(add_halation(rgb, MAX_AMOUNT), rgb)


def test_reach_follows_picture_size() -> None:
    """The same scene at 500 and 1000 px gets the same glow at the same place."""
    small = halation_glow(_light(500))[..., 0]
    large = halation_glow(_light(1000))[..., 0]
    halved = cv2.resize(large, (500, 500), interpolation=cv2.INTER_AREA)
    assert small.max() > 0.0
    # Away from the disc's pixelated edge the two glows agree
    yy, xx = np.mgrid[0:500, 0:500]
    outside = np.hypot(yy - 249.5, xx - 249.5) > 0.03 * 500
    np.testing.assert_allclose(halved[outside], small[outside], atol=0.05 * small.max())
    assert abs(halved.sum() / small.sum() - 1.0) < 0.05


def test_glow_around_a_white_light_is_orange_red() -> None:
    """Oracle: around a white light, red rises more than green, green more than blue."""
    rgb = _light(400)
    out = add_halation(rgb, 1.0).astype(int)
    ring = out[200, 200 + 10 : 200 + 16]  # just outside the disc (radius 8 px)
    added = ring - rgb[200, 200 + 10 : 200 + 16].astype(int)
    added = added[added[:, 0] >= 4]  # where the glow is not lost in rounding
    assert len(added) >= 2
    assert np.all(added[:, 0] > added[:, 1])
    assert np.all(added[:, 1] >= added[:, 2])
    assert added[:, 0].min() > 0
    # Far away from the light nothing is added
    np.testing.assert_array_equal(out[10, 10], rgb[10, 10])


def test_more_amount_more_glow() -> None:
    rgb = _light(300)
    totals = [int(add_halation(rgb, a).astype(np.int64).sum()) for a in (0.0, 0.5, 1.0, 2.0)]
    assert totals == sorted(totals) and len(set(totals)) == 4


@pytest.mark.parametrize("amount", [1.0, MAX_AMOUNT])
def test_output_shape_and_type(amount: float) -> None:
    rgb = _light(64)[:, :50]
    out = add_halation(rgb, amount)
    assert out.shape == rgb.shape and out.dtype == np.uint8
