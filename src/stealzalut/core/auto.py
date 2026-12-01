"""The « Auto » button: corrections a pair asks for, each with its reason.

Nothing here changes a setting.  :func:`suggest` reads the source, the
reference and the current Rendu, and returns the corrections it can
justify by a measurement:

* **Implausible moves → Fidélité.**  A grade moves every colour a little;
  two different scenes ask for large moves (the subject of the reference is
  copied).  The lowest locality that brings the large moves back to the
  size of a grade is proposed.  Skipped when the reference is a grade of the
  source itself (same scene, recognised by its edges).
* **Clipping made by the LUT → Intensité luminance.**  Pixels pushed to pure
  white or pure black that were not so in the source, beyond what the
  reference itself shows.
* **Skin → Protection peau.**  Source colours in the skin window that the
  look moves noticeably.  The window is wide (wood, sand, orange lamps fall
  in it too): this suggestion is offered unticked.
* **Single-colour reference → Ambiance.**  A reference of one dominant hue
  read as a palette would act as a uniform filter.

Every threshold below was set on the tuning lot of the known-truth bench
and checked on the control lot (see ``ARCHITECTURE.md`` §6).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from stealzalut.core.colorspace import oklab_to_oklch
from stealzalut.core.grading import GradingParams, adjust_displacement, skin_mask
from stealzalut.core.look import LOCALITY_RANGE, LookTransferModel
from stealzalut.core.palette import analysis_oklab, colour_stats

F64 = NDArray[np.float64]

# ── Same scene ───────────────────────────────────────────────────────────────

#: Side of the grid the lightness gradients are compared on.
STRUCTURE_GRID = 48
#: Correlation of gradients above which the reference is the same scene.
#: Measured on the bench: same scene 0.95 or more, other scenes -0.09 to 0.22.
SAME_SCENE_STRUCTURE = 0.6

# ── Implausible moves ────────────────────────────────────────────────────────

#: Percentile of the source's displacement (Oklab distance) that is watched.
MOVE_PERCENTILE = 95.0
#: Largest value of that percentile a grade gives.  The 8 grades of the
#: known-truth bench reach 0.177 on the tuning lot: above 0.18 no grade of
#: the bench, on either lot, is taken for a copied subject.
PLAUSIBLE_MOVE = 0.18
#: Locality values tried, in this order; the first that is plausible wins.
LOCALITY_LADDER: tuple[float, ...] = tuple(round(x, 2) for x in np.linspace(0.0, 1.0, 21))

# ── Clipping ─────────────────────────────────────────────────────────────────

#: Oklab lightness at or above which a pixel counts as pure white.
WHITE_L = 0.99
#: Oklab lightness at or below which a pixel counts as pure black.
BLACK_L = 0.02
#: Share of the picture newly clipped (beyond the reference's own) that is flagged.
CLIP_SHARE = 0.01
#: Lowest luminance strength proposed.
MIN_LUMINANCE_STRENGTH = 0.4
LUMINANCE_STEP = 0.05

# ── Skin ─────────────────────────────────────────────────────────────────────

#: Weight of the skin window above which a pixel counts as skin.
SKIN_WEIGHT = 0.5
#: Share of the picture in the skin window below which skin is ignored.
SKIN_SHARE = 0.05
#: Mean chroma move (Oklab) of those pixels above which protection is offered.
SKIN_SHIFT = 0.02
#: Protection proposed.
SKIN_PROTECTION = 0.7

# ── Result ───────────────────────────────────────────────────────────────────

#: Keys of :class:`Suggestion`.
LOCALITY = "locality"
LUMINANCE = "luminance_strength"
SKIN = "skin_protection"
AMBIANCE = "ambiance"


@dataclass(frozen=True, slots=True)
class Suggestion:
    """One correction, for the user to accept or not.

    Attributes:
        key: What it changes (:data:`LOCALITY`, :data:`LUMINANCE`,
            :data:`SKIN`, :data:`AMBIANCE`).
        value: The value proposed (unused for :data:`AMBIANCE`).
        title: Short French label.
        reason: French sentence: what was measured, and why this value.
        confident: Offered ticked; ``False`` when the measurement cannot
            tell a real problem from a look (skin window, change of method).
    """

    key: str
    value: float
    title: str
    reason: str
    confident: bool = True


@dataclass(frozen=True, slots=True)
class AutoReport:
    """What :func:`suggest` measured and proposes.

    Attributes:
        suggestions: Corrections, most important first.
        same_scene: The reference is a grade of the source itself.
        structure: Correlation of lightness gradients (1 = same edges).
        move: :data:`MOVE_PERCENTILE` of the displacement with the current settings.
        notes: French sentences on what was checked and found fine.
    """

    suggestions: tuple[Suggestion, ...]
    same_scene: bool
    structure: float
    move: float
    notes: tuple[str, ...]


# ── Measurements ─────────────────────────────────────────────────────────────


def _gradient_signature(lab: F64, height: int, width: int) -> F64:
    rows = np.linspace(0, height - 1, STRUCTURE_GRID).astype(int)
    cols = np.linspace(0, width - 1, STRUCTURE_GRID).astype(int)
    lightness = lab[:, 0].reshape(height, width)[rows][:, cols]
    grad_y, grad_x = np.gradient(lightness)
    magnitude = np.hypot(grad_x, grad_y).ravel()
    spread = float(magnitude.std())
    if spread < 1e-9:
        return np.zeros_like(magnitude)
    centred: F64 = (magnitude - magnitude.mean()) / spread
    return centred


def structure(
    source: F64, source_shape: tuple[int, int], reference: F64, reference_shape: tuple[int, int]
) -> float:
    """Correlation of lightness gradients on a coarse grid, in ``[-1, 1]``.

    A grade keeps the edges of the picture it is applied to; another scene
    does not.  Both pictures are sampled on the same grid whatever their size.
    """
    a = _gradient_signature(source, *source_shape)
    b = _gradient_signature(reference, *reference_shape)
    return float(np.mean(a * b))


def displacement(lab: F64, model: LookTransferModel, params: GradingParams) -> F64:
    """Oklab displacement ``(N, 3)`` the look and the sliders give *lab*."""
    return adjust_displacement(lab, model.apply_lab(lab), params)


def move_size(delta: F64) -> float:
    """:data:`MOVE_PERCENTILE` of the length of a displacement."""
    return float(np.percentile(np.sqrt((delta**2).sum(axis=1)), MOVE_PERCENTILE))


def plausible_locality(
    lab: F64, model: LookTransferModel, params: GradingParams
) -> tuple[float, float] | None:
    """Lowest locality whose moves are the size of a grade.

    Returns:
        ``(locality, move)``, or ``None`` when even the highest locality
        moves the source by more than :data:`PLAUSIBLE_MOVE` (the sliders
        then hold it).
    """
    for locality in LOCALITY_LADDER:
        move = move_size(displacement(lab, model.with_locality(locality), params))
        if move <= PLAUSIBLE_MOVE:
            return locality, move
    return None


def clipped_share(lightness: F64) -> tuple[float, float]:
    """Shares of pixels at pure white and at pure black."""
    return float(np.mean(lightness >= WHITE_L)), float(np.mean(lightness <= BLACK_L))


def clipping_excess(lab: F64, delta: F64, reference_lab: F64) -> tuple[float, float]:
    """Share of the picture clipped by the look, beyond the source's and the reference's.

    Returns:
        ``(white, black)`` excess shares.
    """
    out = clipped_share(lab[:, 0] + delta[:, 0])
    own = clipped_share(lab[:, 0])
    ref = clipped_share(reference_lab[:, 0])
    return (
        max(0.0, out[0] - max(own[0], ref[0])),
        max(0.0, out[1] - max(own[1], ref[1])),
    )


# ── Suggestions ──────────────────────────────────────────────────────────────


def _percent(value: float) -> str:
    return f"{round(value * 100)} %"


def _num(value: float, digits: int) -> str:
    """A number written the French way (decimal comma)."""
    return f"{value:.{digits}f}".replace(".", ",")


def _share(value: float) -> str:
    return f"{_num(value * 100, 1)} %"


def _locality_suggestion(
    lab: F64, model: LookTransferModel, params: GradingParams, current: float
) -> tuple[Suggestion | None, str | None]:
    move_now = move_size(displacement(lab, model.with_locality(current), params))
    if move_now <= PLAUSIBLE_MOVE:
        return None, (
            f"Déplacements : 95 % des couleurs bougent de moins de {_num(move_now, 3)} "
            f"(un étalonnage reste sous {_num(PLAUSIBLE_MOVE, 2)}) ; la Fidélité peut rester "
            f"à {_percent(current)}."
        )
    found = plausible_locality(lab, model, params)
    if found is None:
        target, move = (
            LOCALITY_RANGE[1],
            move_size(displacement(lab, model.with_locality(LOCALITY_RANGE[1]), params)),
        )
        tail = f"Même à 100 %, elles bougent encore de {_num(move, 3)}."
    else:
        target, move = found
        tail = f"À {_percent(target)}, elles bougent de {_num(move, 3)} au plus."
    if target <= current:
        return None, None
    reason = (
        f"5 % des couleurs de ta photo bougent de plus de {_num(move_now, 3)}, bien plus qu'un "
        f"étalonnage (moins de {_num(PLAUSIBLE_MOVE, 2)}) : le rendu copie le sujet de la "
        f"référence. {tail}"
    )
    return Suggestion(LOCALITY, target, f"Fidélité à ma photo : {_percent(target)}", reason), None


def _luminance_suggestion(
    lab: F64, model: LookTransferModel, params: GradingParams, reference_lab: F64
) -> tuple[Suggestion | None, str | None]:
    white, black = clipping_excess(lab, displacement(lab, model, params), reference_lab)
    if max(white, black) <= CLIP_SHARE:
        return None, (
            "Écrêtage : le rendu ne crée presque pas de blancs ni de noirs purs "
            f"({_share(white)} / {_share(black)} de l'image en plus de la référence)."
        )
    which = "blancs purs" if white >= black else "noirs bouchés"
    worst = max(white, black)
    strength = params.luminance_strength
    while strength - LUMINANCE_STEP >= MIN_LUMINANCE_STRENGTH - 1e-9:
        strength = round(strength - LUMINANCE_STEP, 2)
        trial = replace(params, luminance_strength=strength)
        if max(clipping_excess(lab, displacement(lab, model, trial), reference_lab)) <= CLIP_SHARE:
            break
    if strength >= params.luminance_strength:
        return None, None
    after = max(
        clipping_excess(
            lab,
            displacement(lab, model, replace(params, luminance_strength=strength)),
            reference_lab,
        )
    )
    reason = (
        f"Le rendu pousse {_share(worst)} de l'image en {which}, plus que la référence "
        f"n'en montre. À {_percent(strength)} d'intensité luminance, il en reste {_share(after)}."
    )
    return Suggestion(
        LUMINANCE, strength, f"Intensité luminance : {_percent(strength)}", reason
    ), None


def _skin_suggestion(
    lab: F64, model: LookTransferModel, params: GradingParams
) -> tuple[Suggestion | None, str | None]:
    skin = skin_mask(oklab_to_oklch(lab)) >= SKIN_WEIGHT
    share = float(skin.mean())
    if share < SKIN_SHARE:
        return None, None
    if params.skin_protection >= SKIN_PROTECTION:
        return None, None
    delta = displacement(lab[skin], model, params)
    shift = float(np.hypot(delta[:, 1], delta[:, 2]).mean())
    if shift < SKIN_SHIFT:
        return None, (
            f"Peau : {_share(share)} de l'image a des teintes de peau ; le rendu les "
            f"déplace peu ({_num(shift, 3)})."
        )
    reason = (
        f"{_share(share)} de l'image a des teintes de peau, que le rendu déplace de "
        f"{_num(shift, 3)} en moyenne. La fenêtre est large (bois, sable et lampes orangées "
        "y tombent aussi) : à cocher s'il y a vraiment quelqu'un sur la photo."
    )
    return (
        Suggestion(
            SKIN,
            SKIN_PROTECTION,
            f"Protection peau : {_percent(SKIN_PROTECTION)}",
            reason,
            confident=False,
        ),
        None,
    )


def suggest(
    source: NDArray[np.uint8],
    reference: NDArray[np.uint8],
    model: LookTransferModel,
    params: GradingParams | None = None,
    locality: float = 0.0,
    method: str = "look",
) -> AutoReport:
    """Corrections the pair asks for, under the current settings.

    Args:
        source: Source picture (RGB uint8, or a ``WideImage``).
        reference: Reference picture.
        model: The Rendu in use, with its separation and vivid protection
            (its own locality is ignored: *locality* is the current one).
        params: Current sliders.
        locality: Current « Fidélité à ma photo ».
        method: Current method; Ambiance is not proposed when already used.

    Returns:
        The report.  Nothing is changed.
    """
    params = params or GradingParams()
    lab, h, w = analysis_oklab(source)
    reference_lab, rh, rw = analysis_oklab(reference)
    current = model.with_locality(locality)
    found: list[Suggestion] = []
    notes: list[str] = []

    def keep(result: tuple[Suggestion | None, str | None]) -> None:
        suggestion, note = result
        if suggestion is not None:
            found.append(suggestion)
        if note is not None:
            notes.append(note)

    score = structure(lab, (h, w), reference_lab, (rh, rw))
    same = score >= SAME_SCENE_STRUCTURE
    if method != "ambiance":
        if same:
            notes.append(
                "Même scène : la référence est un étalonnage de ta photo, le rendu peut "
                "la suivre jusqu'au bout (Fidélité inutile)."
            )
        else:
            keep(_locality_suggestion(lab, model, params, locality))
    # The other checks see the Fidélité proposed, as it would be applied
    chosen = next((s.value for s in found if s.key == LOCALITY), locality)
    adjusted = model.with_locality(chosen)
    keep(_luminance_suggestion(lab, adjusted, params, reference_lab))
    keep(_skin_suggestion(lab, adjusted, params))
    stats = colour_stats(reference)
    if stats.is_monochrome and method != "ambiance":
        found.append(
            Suggestion(
                AMBIANCE,
                0.0,
                "Passer en mode Ambiance",
                "La référence n'a qu'une couleur dominante (concentration des teintes "
                f"{_num(stats.concentration, 2)}) : lue comme une palette, elle teinterait tout "
                "de la même couleur. Ambiance en prend une dominante par ton et garde les "
                "couleurs vives de ta photo. Change de méthode : se défait par le menu "
                "Méthode, pas par Annuler.",
                confident=False,
            )
        )
    move = move_size(displacement(lab, current, params))
    return AutoReport(tuple(found), same, score, move, tuple(notes))
