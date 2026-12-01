"""Tests for the « Auto » corrections (core/auto.py)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from stealzalut.core.auto import (
    AMBIANCE,
    CLIP_SHARE,
    LOCALITY,
    LUMINANCE,
    PLAUSIBLE_MOVE,
    SAME_SCENE_STRUCTURE,
    SKIN,
    SKIN_PROTECTION,
    clipping_excess,
    displacement,
    move_size,
    structure,
    suggest,
)
from stealzalut.core.colorspace import oklab_to_srgb, oklch_to_oklab, srgb_to_oklab
from stealzalut.core.grading import GradingParams
from stealzalut.core.look import LookTransferModel, fit_look
from stealzalut.core.palette import analysis_oklab

U8 = np.ndarray


def _lch_rgb(lightness: float, chroma: float, hue: float) -> U8:
    lab = oklch_to_oklab(np.array([[lightness, chroma, hue]]))
    return np.clip(oklab_to_srgb(lab)[0] * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _blocks(seed: int, colours: list[tuple[float, float, float]], size: int = 8) -> U8:
    """A picture of random blocks of the given Oklch colours, with fine noise."""
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, len(colours), (16, 20))
    palette = np.array([_lch_rgb(*c) for c in colours], dtype=np.float64)
    img = palette[cells].repeat(size, axis=0).repeat(size, axis=1)
    img += rng.normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _grade(img: U8) -> U8:
    """A mild known grade: a little contrast and a warm cast."""
    lab = srgb_to_oklab(img.reshape(-1, 3) / 255.0)
    lab[:, 0] = 0.5 + 1.1 * (lab[:, 0] - 0.5)
    lab[:, 1:] += (0.01, 0.015)
    rgb = np.clip(oklab_to_srgb(lab) * 255.0 + 0.5, 0, 255)
    return rgb.astype(np.uint8).reshape(img.shape)


#: Muted street colours.
STREET = [(0.35, 0.02, 250.0), (0.55, 0.03, 160.0), (0.7, 0.04, 200.0), (0.25, 0.01, 0.0)]
#: Unrelated, strongly coloured scene.
MEADOW = [(0.6, 0.18, 140.0), (0.75, 0.2, 330.0), (0.45, 0.15, 30.0), (0.85, 0.1, 100.0)]
#: Skin tones.
SKIN_TONES = [(0.72, 0.08, 55.0), (0.6, 0.07, 50.0), (0.5, 0.06, 45.0)]
#: Deep blue night.
BLUE_NIGHT = [(0.3, 0.12, 260.0), (0.45, 0.14, 250.0), (0.2, 0.08, 270.0), (0.6, 0.1, 240.0)]
#: One single purple hue.
PURPLE = [(0.3, 0.12, 310.0), (0.45, 0.15, 305.0), (0.6, 0.13, 315.0), (0.2, 0.08, 310.0)]


@pytest.fixture(scope="module")
def street() -> U8:
    return _blocks(1, STREET)


def test_structure_tells_a_grade_from_another_scene(street: U8) -> None:
    lab, h, w = analysis_oklab(street)
    graded, gh, gw = analysis_oklab(_grade(street))
    other, oh, ow = analysis_oklab(_blocks(7, MEADOW))
    assert structure(lab, (h, w), graded, (gh, gw)) >= SAME_SCENE_STRUCTURE
    assert structure(lab, (h, w), other, (oh, ow)) < SAME_SCENE_STRUCTURE


def test_structure_of_a_flat_picture_is_zero(street: U8) -> None:
    lab, h, w = analysis_oklab(street)
    flat = np.full_like(street, 128)
    flat_lab, fh, fw = analysis_oklab(flat)
    assert structure(lab, (h, w), flat_lab, (fh, fw)) == pytest.approx(0.0)


def test_same_scene_asks_for_no_fidelity(street: U8) -> None:
    reference = _grade(street)
    report = suggest(street, reference, fit_look(street, reference))
    assert report.same_scene
    assert LOCALITY not in {s.key for s in report.suggestions}
    assert any("Même scène" in note for note in report.notes)


def test_another_scene_gets_the_lowest_plausible_fidelity(street: U8) -> None:
    reference = _blocks(7, MEADOW)
    model = fit_look(street, reference)
    report = suggest(street, reference, model)
    assert not report.same_scene
    assert report.move > PLAUSIBLE_MOVE
    locality = next(s for s in report.suggestions if s.key == LOCALITY)
    assert 0.0 < locality.value <= 1.0
    assert locality.confident
    lab = analysis_oklab(street)[0]
    params = GradingParams()
    if locality.value < 1.0:
        assert move_size(displacement(lab, model.with_locality(locality.value), params)) <= (
            PLAUSIBLE_MOVE
        )
        # The value just below is still implausible: it is the lowest
        below = max(0.0, locality.value - 0.05)
        assert move_size(displacement(lab, model.with_locality(below), params)) > PLAUSIBLE_MOVE


def test_fidelity_already_high_enough_is_left_alone(street: U8) -> None:
    reference = _blocks(7, MEADOW)
    report = suggest(street, reference, fit_look(street, reference), locality=1.0)
    assert LOCALITY not in {s.key for s in report.suggestions}


def test_the_sliders_count_in_the_moves(street: U8) -> None:
    """A mix at zero moves nothing: no Fidélité is needed."""
    reference = _blocks(7, MEADOW)
    report = suggest(street, reference, fit_look(street, reference), GradingParams(mix=0.0))
    assert report.move == pytest.approx(0.0)
    assert not report.suggestions or LOCALITY not in {s.key for s in report.suggestions}


def _brightening(model: LookTransferModel, gain: float) -> LookTransferModel:
    """*model* with no colour move and a tone curve that pushes whites out."""
    return replace(
        model,
        tone_y=np.minimum(model.tone_x * gain, 1.2),
        cast=np.zeros_like(model.cast),
        stretch=np.zeros_like(model.stretch),
        pivot=np.zeros_like(model.pivot),
        field=np.zeros_like(model.field),
    )


def test_clipping_made_by_the_look_lowers_the_luminance(street: U8) -> None:
    reference = _grade(street)
    model = _brightening(fit_look(street, reference), 1.6)
    report = suggest(street, reference, model)
    luminance = next(s for s in report.suggestions if s.key == LUMINANCE)
    assert luminance.value < 1.0
    assert "blancs purs" in luminance.reason
    lab = analysis_oklab(street)[0]
    reference_lab = analysis_oklab(reference)[0]
    params = GradingParams(luminance_strength=luminance.value)
    assert max(clipping_excess(lab, displacement(lab, model, params), reference_lab)) <= CLIP_SHARE


def test_clipping_the_reference_shows_is_the_look(street: U8) -> None:
    """Whites the reference has too are not a defect of the LUT."""
    lab = analysis_oklab(street)[0]
    delta = np.zeros_like(lab)
    delta[:, 0] = 1.0 - lab[:, 0]  # everything to white
    white_reference = np.tile([1.0, 0.0, 0.0], (len(lab), 1))
    assert clipping_excess(lab, delta, white_reference) == (0.0, 0.0)
    grey_reference = np.tile([0.5, 0.0, 0.0], (len(lab), 1))
    assert clipping_excess(lab, delta, grey_reference)[0] == pytest.approx(1.0)


def test_skin_moved_by_the_look_is_offered_unticked() -> None:
    source = _blocks(3, SKIN_TONES)
    reference = _blocks(9, BLUE_NIGHT)
    report = suggest(source, reference, fit_look(source, reference))
    skin = next(s for s in report.suggestions if s.key == SKIN)
    assert skin.value == SKIN_PROTECTION
    assert not skin.confident
    assert "%" in skin.reason


def test_skin_already_protected_is_left_alone() -> None:
    source = _blocks(3, SKIN_TONES)
    reference = _blocks(9, BLUE_NIGHT)
    params = GradingParams(skin_protection=SKIN_PROTECTION)
    report = suggest(source, reference, fit_look(source, reference), params)
    assert SKIN not in {s.key for s in report.suggestions}


def test_no_skin_no_skin_suggestion(street: U8) -> None:
    reference = _blocks(9, BLUE_NIGHT)
    report = suggest(street, reference, fit_look(street, reference))
    assert SKIN not in {s.key for s in report.suggestions}


def test_single_colour_reference_proposes_ambiance(street: U8) -> None:
    reference = _blocks(5, PURPLE)
    report = suggest(street, reference, fit_look(street, reference))
    ambiance = next(s for s in report.suggestions if s.key == AMBIANCE)
    assert not ambiance.confident
    assert "Méthode" in ambiance.reason


def test_ambiance_is_not_proposed_twice(street: U8) -> None:
    reference = _blocks(5, PURPLE)
    report = suggest(street, reference, fit_look(street, reference), method="ambiance")
    assert AMBIANCE not in {s.key for s in report.suggestions}


def test_varied_reference_does_not_propose_ambiance(street: U8) -> None:
    reference = _blocks(7, MEADOW)
    report = suggest(street, reference, fit_look(street, reference))
    assert AMBIANCE not in {s.key for s in report.suggestions}


def test_every_suggestion_has_a_reason(street: U8) -> None:
    reference = _blocks(5, PURPLE)
    report = suggest(street, reference, fit_look(street, reference))
    assert report.suggestions
    for suggestion in report.suggestions:
        assert suggestion.title and len(suggestion.reason) > 20
