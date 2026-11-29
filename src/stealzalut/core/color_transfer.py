"""Fitted colour transfers between a source and a reference image.

:func:`fit_transfer` reads the two images once and returns a
:class:`TransferModel` that maps arbitrary colours (a 3D LUT grid of any
size, in any number of chunks).  The live preview and the ``.cube`` export
both go through the same model, so the preview shows exactly what is
exported.

The window offers the three methods of :data:`SUPPORTED_METHODS`: « Rendu »
(``look``), « Zones » and « Ambiance ».  ``oklab``, the plain affine transfer
in Oklab, is not offered: it is the global part of the zones and ambiance
methods and the baseline of the known-truth bench.

The classic global methods of the ``color-matcher`` library (``mkl``,
``reinhard``, ``hm``, ``mvgd`` and their hybrids) were removed: on the
known-truth bench they recovered a grade 3 to 6 times less precisely than
« Rendu », and did no better on pictures of other content.

.. note::
    All public functions expect **RGB** images.  Convert from BGR
    (OpenCV's default) with :func:`stealzalut.utils.image_io.bgr_to_rgb`
    before calling.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from stealzalut.core.colorspace import gamut_compress, oklab_to_srgb, srgb_to_oklab
from stealzalut.core.lut_engine import generate_neutral_grid

# ── Method definitions ───────────────────────────────────────────────────────

#: Methods offered in the window, in the order of the method menu.
SUPPORTED_METHODS: tuple[str, ...] = ("look", "zones", "ambiance")

#: Every method :func:`fit_transfer` accepts: the offered ones and ``oklab``.
FIT_METHODS: tuple[str, ...] = (*SUPPORTED_METHODS, "oklab")

METHOD_LABELS: dict[str, str] = {
    "look": "Rendu (tons et couleurs de la référence)",
    "zones": "Zones (correspondances par zone de couleur)",
    "ambiance": "Ambiance (dominante par tons, références monochromes)",
}

#: Bounds on the per-axis scaling of the Oklab transfer.  Without them a
#: nearly uniform image (tiny variance) makes the transform explode.
OKLAB_SCALE_LIMITS: tuple[float, float] = (0.5, 2.0)

#: Pixels used to fit the Oklab statistics (deterministic stride subsample).
OKLAB_FIT_MAX_PIXELS = 1_000_000


# ── Engine ───────────────────────────────────────────────────────────────────


def _check_method(method: str) -> str:
    chosen = method.lower()
    if chosen not in FIT_METHODS:
        raise ValueError(
            f"Unsupported color transfer method '{method}'. "
            f"Supported: {', '.join(FIT_METHODS)}"
        )
    return chosen


class ColorTransferEngine:
    """Fits a transfer method and bakes it onto 3D LUT grids.

    Usage::

        engine = ColorTransferEngine(method="look")

        # Preview — returns a transferred image
        preview = engine.transfer_image(source_rgb, reference_rgb)

        # LUT baking — bake the method onto a neutral 3D grid
        baked_grid = engine.bake_grid(neutral_grid, source_rgb, reference_rgb)
    """

    def __init__(self, method: str = "look") -> None:
        self.method: str = _check_method(method)

    def transfer_image(
        self,
        source: NDArray[np.uint8],
        reference: NDArray[np.uint8],
        method: str | None = None,
    ) -> NDArray[np.uint8]:
        """Apply the transfer so *source* takes the rendering of *reference*.

        Args:
            source: Source image, **RGB** uint8, shape ``(H, W, 3)``.
            reference: Reference image, **RGB** uint8, shape ``(H, W, 3)``.
            method: Transfer method name. If None, uses the engine's method.

        Returns:
            Transferred image, **RGB** uint8, shape ``(H, W, 3)``.
        """
        model = self.fit(source, reference, method=method)
        flat = model.apply(source.reshape(-1, 3).astype(np.float64) / 255.0)
        return cast(
            "NDArray[np.uint8]",
            (flat * 255.0 + 0.5).astype(np.uint8).reshape(source.shape),
        )

    def bake_grid(
        self,
        grid: NDArray[np.float64],
        source: NDArray[np.uint8],
        reference: NDArray[np.uint8],
        method: str | None = None,
    ) -> NDArray[np.float64]:
        """Bake the chosen transfer method onto a neutral 3D LUT grid.

        Args:
            grid: Neutral grid of shape ``(N, 3)`` in [0.0, 1.0].
            source: Source image, **RGB** uint8, shape ``(H, W, 3)``.
            reference: Reference image, **RGB** uint8, shape ``(H, W, 3)``.
            method: Transfer method name. If None, uses the engine's method.

        Returns:
            Baked grid of shape ``(N, 3)`` in [0.0, 1.0], clamped.
        """
        return self.fit(source, reference, method=method).apply(grid)

    def fit(
        self,
        source: NDArray[np.uint8],
        reference: NDArray[np.uint8],
        method: str | None = None,
    ) -> TransferModel:
        """Fit a reusable :class:`TransferModel` (see :func:`fit_transfer`).

        Prefer this over :meth:`bake_grid` when the same transfer is applied
        several times (chunked export, preview + export): the image
        statistics are computed only once.
        """
        return fit_transfer(source, reference, method=method or self.method)


# ── Private helpers ──────────────────────────────────────────────────────────


def _matrix_sqrt(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Principal square root of a symmetric positive semi-definite matrix.

    Uses eigen-decomposition:  ``M^{1/2} = V diag(√λ) Vᵀ``.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    # Clamp negative eigenvalues arising from numerical noise
    eigenvalues = np.maximum(eigenvalues, 0.0)
    res = eigenvectors @ np.diag(np.sqrt(eigenvalues)) @ eigenvectors.T
    return cast("NDArray[np.float64]", res)


def _matrix_sqrt_inv(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Inverse square root of a symmetric positive-definite matrix.

    Uses eigen-decomposition:  ``M^{-1/2} = V diag(1/√λ) Vᵀ``.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    # Guard against near-zero eigenvalues
    eigenvalues = np.maximum(eigenvalues, 1e-12)
    res = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    return cast("NDArray[np.float64]", res)


def _compute_mkl_matrix(
    cov_s: NDArray[np.float64],
    cov_r: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""Compute the Monge–Kantorovitch linear transport matrix.

    Closed-form solution for Gaussian optimal transport:

    .. math::

        T = \Sigma_s^{-1/2}
            \bigl(\Sigma_s^{1/2}\,\Sigma_r\,\Sigma_s^{1/2}\bigr)^{1/2}
            \Sigma_s^{-1/2}

    Args:
        cov_s: Source covariance matrix ``(3, 3)``.
        cov_r: Reference covariance matrix ``(3, 3)``.

    Returns:
        Transport matrix ``(3, 3)``.
    """
    sqrt_s = _matrix_sqrt(cov_s)
    sqrt_s_inv = _matrix_sqrt_inv(cov_s)

    # Inner product:  Σ_s^{1/2} · Σ_r · Σ_s^{1/2}
    inner = sqrt_s @ cov_r @ sqrt_s
    sqrt_inner = _matrix_sqrt(inner)

    return sqrt_s_inv @ sqrt_inner @ sqrt_s_inv


# ── Fitted transfer models ───────────────────────────────────────────────────
#
# A model holds everything derived from the two images.  It is fitted once
# (the expensive part: statistics over every pixel) and can then be applied
# to any set of colours — a LUT grid of any size, in as many chunks as needed.


class TransferModel(ABC):
    """A colour transfer fitted on a source/reference pair."""

    __slots__ = ()

    @property
    @abstractmethod
    def method(self) -> str:
        """Name of the transfer method this model implements."""

    @abstractmethod
    def apply(self, colors: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map colours ``(N, 3)`` in [0, 1] to transferred colours, clamped."""

    def apply_lab(self, lab: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map Oklab colours ``(N, 3)`` to Oklab, also outside the sRGB gamut.

        :meth:`apply` only knows sRGB.  A grid made for a wider space (Display
        P3, ProPhoto…) holds colours sRGB cannot encode; by default such a
        colour takes the displacement of the nearest sRGB colour of the same
        hue and lightness.  Models that work natively in Oklab override this.
        """
        inside = gamut_compress(lab)
        moved = srgb_to_oklab(self.apply(oklab_to_srgb(inside)))
        return lab + (moved - inside)

    def transfer_lab(self, lab: NDArray[np.float64]) -> NDArray[np.float64]:
        """:meth:`apply_lab` without the manual retouch of :meth:`retouch_lab`.

        The global adjustments (strengths, protections, mix, smoothing) dose
        this part only.
        """
        return self.apply_lab(lab)

    def retouch_lab(
        self, lab_in: NDArray[np.float64], lab_now: NDArray[np.float64]
    ) -> NDArray[np.float64] | None:
        """Manual retouch to add to *lab_now*, the adjusted transfer of *lab_in*.

        ``None`` (the default) when the model has none.  What the user sets
        by hand is applied after the global adjustments and is not dosed by
        them.
        """
        return None

    def fold_reference(self) -> TransferModel:
        """Model whose own folds are accepted as-is when regularising a grid.

        Folds present in this reference are not "fixed" by smoothing (they
        belong to the transfer itself); only folds added on top of it are.
        A plain transfer is its own reference; a blended one (zones) points
        to its global transfer.
        """
        return self

    def bake(self, size: int) -> NDArray[np.float64]:
        """Bake the model onto a neutral grid of *size*³ points."""
        return self.apply(generate_neutral_grid(size))


@dataclass(frozen=True, slots=True)
class OklabTransferModel(TransferModel):
    """Decoupled transfer in Oklab: lightness and chroma are matched separately.

    * Lightness:  ``L' = μr_L + κ · (L − μs_L)`` with ``κ = σr_L / σs_L``
      (bounded by :data:`OKLAB_SCALE_LIMITS`).
    * Chroma:     ``ab' = μr_ab + T_ab · (ab − μs_ab)`` where ``T_ab`` is the
      2×2 Monge–Kantorovitch map between the chroma covariances, with its
      eigenvalues bounded by :data:`OKLAB_SCALE_LIMITS`.

    Splitting the two lets the user dose "borrow the colours" and "borrow
    the contrast" independently (see :mod:`stealzalut.core.grading`).
    """

    src_mean: NDArray[np.float64]  # (3,) Oklab
    ref_mean: NDArray[np.float64]  # (3,) Oklab
    lightness_scale: float
    chroma_matrix: NDArray[np.float64]  # (2, 2)

    @property
    def method(self) -> str:
        return "oklab"

    def apply(self, colors: NDArray[np.float64]) -> NDArray[np.float64]:
        return oklab_to_srgb(gamut_compress(self.apply_lab(srgb_to_oklab(colors))))

    def apply_lab(self, lab: NDArray[np.float64]) -> NDArray[np.float64]:
        # Affine in Oklab: valid for any colour, inside sRGB or not
        out = np.empty_like(lab)
        out[:, 0] = self.ref_mean[0] + self.lightness_scale * (lab[:, 0] - self.src_mean[0])
        out[:, 1:] = self.ref_mean[1:] + (lab[:, 1:] - self.src_mean[1:]) @ self.chroma_matrix.T
        return out


# ── Fitting ──────────────────────────────────────────────────────────────────


def _oklab_pixels(image: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Oklab values of (a deterministic subsample of) an image's pixels.

    A picture that carries its unclipped colours
    (:class:`~stealzalut.utils.image_io.WideImage`) gives those, at the
    resolution of the analysis copy.
    """
    wide = getattr(image, "analysis_lab", None)
    if wide is not None:
        return np.asarray(wide, dtype=np.float64).reshape(-1, 3)
    flat = image.reshape(-1, 3)
    stride = max(1, -(-flat.shape[0] // OKLAB_FIT_MAX_PIXELS))  # ceil division
    return srgb_to_oklab(flat[::stride].astype(np.float64) / 255.0)


def _bound_symmetric(matrix: NDArray[np.float64], lo: float, hi: float) -> NDArray[np.float64]:
    """Clip the eigenvalues of a symmetric matrix to ``[lo, hi]``."""
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    res = eigenvectors @ np.diag(np.clip(eigenvalues, lo, hi)) @ eigenvectors.T
    return cast("NDArray[np.float64]", res)


def _fit_oklab(
    source: NDArray[np.uint8],
    reference: NDArray[np.uint8],
) -> OklabTransferModel:
    lab_s = _oklab_pixels(source)
    lab_r = _oklab_pixels(reference)
    lo, hi = OKLAB_SCALE_LIMITS

    sigma_s = float(np.std(lab_s[:, 0]))
    sigma_r = float(np.std(lab_r[:, 0]))
    lightness_scale = float(np.clip(sigma_r / max(sigma_s, 1e-6), lo, hi))

    reg = 1e-8 * np.eye(2)
    cov_s = np.asarray(np.cov(lab_s[:, 1:], rowvar=False), dtype=np.float64) + reg
    cov_r = np.asarray(np.cov(lab_r[:, 1:], rowvar=False), dtype=np.float64) + reg
    chroma_matrix = _bound_symmetric(_compute_mkl_matrix(cov_s, cov_r), lo, hi)

    return OklabTransferModel(
        src_mean=lab_s.mean(axis=0),
        ref_mean=lab_r.mean(axis=0),
        lightness_scale=lightness_scale,
        chroma_matrix=chroma_matrix,
    )


def fit_transfer(
    source: NDArray[np.uint8],
    reference: NDArray[np.uint8],
    method: str = "look",
) -> TransferModel:
    """Fit a colour transfer model on a source/reference pair.

    This is the only step that reads the images.  The returned model can be
    applied to any colours (typically a LUT grid) without re-reading them.

    Args:
        source: Source image, **RGB** uint8, shape ``(H, W, 3)``.
        reference: Reference image, **RGB** uint8, shape ``(H, W, 3)``.
        method: One of :data:`FIT_METHODS`.

    Returns:
        The fitted :class:`TransferModel`.

    Raises:
        ValueError: If *method* is not supported.
    """
    chosen = _check_method(method)
    if chosen == "oklab":
        return _fit_oklab(source, reference)

    if chosen == "look":
        from stealzalut.core.look import fit_look  # avoids an import cycle

        return fit_look(source, reference)

    if chosen == "zones":
        from stealzalut.core.zone_transfer import fit_zone_transfer  # avoids an import cycle

        return fit_zone_transfer(source, reference)

    from stealzalut.core.ambiance import fit_ambiance  # avoids an import cycle

    return fit_ambiance(source, reference)
