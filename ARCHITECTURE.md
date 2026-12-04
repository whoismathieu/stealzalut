# StealZaLut — Technical Architecture & Reference Context

> **Single source of truth.** This document and `README.md` are the **only context files** of the project, with `AGENTS.md`, a one-page entry point that says which section of this document to open for a given task (start there). They replace and consolidate all earlier notes (`CONTEXT.md`, `docs/approach-v3/*`, `docs/audit/*`), which remain available in the Git history.

---

## 1. Engineering Rules & Guardrails (Non-Negotiable)

Every developer or AI assistant working on this repository must follow these rules:

1. **One set of documents (no bloat).** Never create secondary `.md` files (status logs, sub-plans, session notes) to iterate. Every architectural update goes into `ARCHITECTURE.md` and `README.md` only; `AGENTS.md` holds no architecture, only the rules, a map of these documents and the current state of the project.
2. **No AI attribution.** Never write `Co-Authored-By`, `Generated with…` or the name of an AI model in commits, comments, docstrings or any file of the repository.
3. **Git and network safety.**
   - **Never** run `git remote -v` or `git config --list`, and never read `.git/config`: the remote URL contains a token in clear text. `git push` only when the user explicitly asks for it, each time.
   - The application is **offline**: no AI API call, no key, no telemetry, no update check. One exception, asked for by the user: `gui/incoming_image.download` fetches the address of a picture **the user dropped or pasted** (`http` / `https` only, 12 s timeout, 80 MB at most, a generic user agent, nothing about the user or the project in the request). Nothing else may open a connection.
4. **Disk space.** The local drive is nearly full (over 95 %). Never write test images, `.npy` files or comparison plates in the repository. Use a temporary folder outside the repository (`mktemp -d`) and delete it right after use.
5. **Languages and validation.**
   - Interface texts and user-facing error messages are in **French**. Code, identifiers, docstrings, commit messages (`feat:`, `fix:`, `docs:`) and these two documents are in **English**.
   - Before every commit, the three commands below must pass with no error and no warning:

     ```bash
     .venv/Scripts/python.exe -m pytest -q
     .venv/Scripts/python.exe -m ruff check src tests
     .venv/Scripts/python.exe -m mypy src
     ```

---

## 2. Layers & Source Tree

The application follows a strictly decoupled **Model → Workers → View** pattern:

- **`src/stealzalut/core/`**: pure mathematics, colour science and serialisation. **Importing `PySide6` here is forbidden.**
- **`src/stealzalut/workers/`**: computations wrapped in `QThread` (`PySide6.QtCore` only), reporting to the interface through `Signal`.
- **`src/stealzalut/gui/`**: `PySide6.QtWidgets` presentation layer and immutable undo history.

```text
src/stealzalut/
├── main.py                     # QApplication entry point, applies the chosen theme
├── config.py                   # .env -> frozen Settings dataclass (default: method="look")
├── core/                       # PURE LOGIC (no Qt dependency)
│   ├── colorspace.py           # sRGB <-> linear RGB <-> Oklab <-> Oklch, gamut_compress
│   ├── rgb_spaces.py           # RGBSpace (Bradford D50->D65), CUBE_SPACES (sRGB, P3, Adobe RGB, Rec.709)
│   ├── color_transfer.py       # Abstract TransferModel, fit_transfer, SUPPORTED_METHODS (3), oklab
│   ├── look.py                 # Default "look" engine (monotone tone curve + per-band chroma transport)
│   ├── palette.py              # Deterministic Oklab k-means (256 px), ColourStats, analysis_id
│   ├── matching.py             # Entropic optimal matching (Sinkhorn) between ZonePalettes
│   ├── correspondence.py       # Immutable CorrespondenceTable, Link, Retouch, Intent, pure edit operations
│   ├── zone_transfer.py        # "zones" engine, soft Mahalanobis blend, per-zone retouch, Bhattacharyya conflicts
│   ├── ambiance.py             # "ambiance" engine (tint curve along L for monochrome references)
│   ├── grading.py              # GradingParams, masks (neutrals/skin/vivid), unified build_grid
│   ├── auto.py                 # « Auto… »: measured corrections (Fidélité, luminance, skin, Ambiance), never applied
│   ├── regularize.py           # Separable 3D Gaussian blur (smooth_field), fold measure (fold_fraction)
│   ├── finishing.py            # Finishing: 3 Bernstein wheels, PCHIP curve, 8 HSL bands, sat/vibrance, halo amount
│   ├── halation.py             # CineStill 800T halo around lights, drawn on the rendered picture (never in the grid)
│   ├── lut_engine.py           # Neutral grid [0,1]^3 (R fastest, G, B slowest), VALID_LUT_SIZES={17,33,64}, GRID_SIZES adds 32
│   ├── lut_apply.py            # Trilinear interpolation (apply_lut, apply_lut_colors, render_lut)
│   ├── lut_export.py           # Reads and writes the standard Iridas .cube format
│   ├── camera_raw_profile.py   # Camera Raw / Lightroom profile (.xmp) holding the grid as an RGB table
│   ├── recipe.py               # Parser and serialiser of .szl v2 recipes (look, zones, ambiance)
│   ├── look_pack.py            # AI pack of the "look" mode (with 3_current_render.jpg and the gap table)
│   └── ai_pack.py              # AI pack of the "zones" mode (isolated zone plates and overviews)
├── workers/                    # ASYNCHRONOUS THREADS (QtCore)
│   ├── transfer_worker.py      # Fits the model, bakes the preview grid, renders a WideImage
│   └── export_worker.py        # Bakes at the target size and writes the .cube file
├── gui/                        # PRESENTATION (QtWidgets)
│   ├── main_window.py          # UI orchestration, model cache (_model_cache), stale workers
│   ├── history.py              # Immutable undo/redo stack (EditState, 1.0 s merge window)
│   ├── overlay.py              # Highlights and outlines zones on the thumbnails
│   ├── zone_text.py            # French labels for intents, origins and dominant colours
│   ├── theming.py              # Themes: template + palette files -> stylesheet (apply_theme)
│   ├── incoming_image.py       # Pictures dragged from a browser or pasted: mime data -> local file (the only network access)
│   ├── preferences.py          # Interface choices kept between sessions (theme, image backdrop)
│   ├── styles/theme.qss        # The one stylesheet, written with @tokens (font sizes in px)
│   ├── styles/themes/*.json    # One palette per theme: graphite (default), noir, darkroom
│   └── widgets/                # image_drop_zone, preview_panel, correspondence_view, zone_inspector,
│                               # adjustments_panel, finishing_panel, paste_recipe_dialog, auto_dialog,
│                               # image_view (zoom and pan), responsive (wrapping toolbars, folding sections)
├── utils/
│   ├── image_io.py             # WideImage, native ICC decoding, neutral RAW/DNG development (rawpy), HEIC
│   ├── camera_profile.py       # Adobe .dcp profiles: reading, white point, matrices, HSV tables (DNG SDK colour steps)
│   └── paths.py                # Path resolution compatible with PyInstaller (sys._MEIPASS)
└── devtools/
    ├── ground_truth.py         # Known-truth bench in Display P3 (not imported by the application)
    └── smoke_gui.py            # Captures the real window on one pair, in "look" or "zones" mode, and the Auto dialog
```

---

## 3. Wide-Gamut Colour Pipeline (`WideImage` → Oklab → `.cube`)

### 3.1. The three colour spaces

1. **Reading space (`utils/image_io.py:WideImage`)**
   - `load_image_rgb` returns a `WideImage`, a `uint8` subclass of `np.ndarray`.
   - The `uint8` array itself is the 8-bit sRGB reduction, used only for display in Qt.
   - When the file carries a wide-gamut ICC profile recognised by substring (`Display P3`, `Adobe RGB` / `ClayRGB` / `opRGB`, `ProPhoto` / `ROMM`), `WideImage` carries two more things:
     - `analysis_lab`: an `(h, w, 3)` `float64` array of the **unclipped Oklab** colours of the analysis copy (256 px), computed from the file's own values with the exact matrices of `core/rgb_spaces.py`.
     - `native` and `native_space`: the full-size pixels as encoded in the file, and their `RGBSpace`.
   - **RAW / DNG files (`develop_raw_pixels`).** They are developed here, with fixed operations that never look at the picture's histogram. Two paths:
     - **With Adobe's profile of the camera (`rendering = "adobe-profile"`).** For a DNG that stores `UniqueCameraModel` and `AsShotNeutral`, `camera_profile.find_adobe_standard` looks for the « Adobe Standard » `.dcp` Adobe installed on the machine (`adobe_profile_folders()`; the file whose name ends with the model and whose own `UniqueCameraModel` matches). `plan_development` resolves it for the shot, `develop_with_profile` applies it, in the order of the DNG SDK:
       1. `rawpy.postprocess(output_color=raw, user_wb=[1, 1, 1, 1], gamma=(1, 1), no_auto_bright=True, adjust_maximum_thr=0, output_bps=16)`: the camera's own channels, linear;
       2. camera → ProPhoto: `XYZ_D50_TO_PROPHOTO @ ForwardMatrix @ diag(1 / reference neutral) @ inv(AnalogBalance)`. The two matrices of the profile are mixed linearly in 1 / T for the temperature of the white point, itself found by iterating `xy → T → ColorMatrix → xy` from the file's neutral (DNG specification, chapter 6). The temperature found is the one Lightroom shows for « As Shot » (5433 K against 5450, 6361 against 6350);
       3. `ProfileHueSatMap` (`apply_hsv_table`, HSV of linear ProPhoto, hue wrapping, trilinear), the two tables mixed like the matrices;
       4. exposure `2 ** (BaselineExposure + BaselineExposureOffset)` clipped at white, then `RAW_BLACK_POINT = 0.0043` taken off **each channel**;
       5. `ProfileLookTable`;
       6. the tone curve (the profile's `ProfileToneCurve`, else `base_curve`) with the DNG rule: largest and smallest channel through the curve, the middle one at the same relative position.
     - **Without it (`rendering = "neutral-raw"`).** `rawpy.postprocess(use_camera_wb=True, output_color=ProPhoto, …)`, i.e. the file's own matrices as LibRaw reads them, then `exposure_curve`, the black point taken off the largest channel (the two others scaled alike) and `base_curve`. No table.
     - **`adjust_maximum_thr=0` is not optional.** By default LibRaw moves the white level to the brightest value of the picture when that value is above 75 % of the nominal one: every photo got a gain of its own (× 1.16, that is 0.21 EV, on a file peaking at 86 %; × 1.00 on the file the development had been calibrated on, which is why it went unnoticed).
     - **Threads.** Bands of 256 rows are developed on up to 8 threads (numpy releases the interpreter lock). Matrix products go through `_transform`, not `@`: called from several threads at once, the linear-algebra library's own pool stalled for minutes. A 12 MP file takes about 6.5 s with the profile, 3 s without.
     - A profile without `ForwardMatrix`, a calibration light of unknown temperature, or a DNG whose white balance is not stored as `AsShotNeutral`, falls back on the second path. `CameraCalibration` matrices are not applied.
     - The array is the sRGB reduction, `native` is the same development encoded in `DISPLAY_P3`, and `analysis_lab` is the average of the **developed** pixels, reduced band by band in a cube-root encoding. Developing a picture already reduced to 256 px averages the light before the curve: on a night scene a lamp lifts its dark neighbours and the analysis reads 0.013 of lightness more than the pixels the LUT is applied to (0.0004 with the present order).
     - A `ProfileGainTableMap` (Apple ProRAW) is deliberately **not** applied: it belongs to the file's own profile, not to Adobe Standard.
     - Fallbacks, in order: the JPEG embedded by the camera when it is at least 1024 px (`rendering = "camera-preview"`, also what `auto_develop_raw=False` asks for), then Pillow. `MainWindow._update_source_hint` words its banner on `rendering`.
     - **Measured against Lightroom, on two files of one camera.** iPhone 15 Pro Max ProRAW night scenes (`BaselineExposure` +1.615 and +2.428 EV), Lightroom Classic 15.6, Adobe Standard, process 15.4, every slider at zero, 16-bit TIFF in Display P3, 400 000 pixels compared in Oklab. File A against its plain export; file B against its export through a « look » profile made from a 64-point `.cube` in Display P3, the development going through the same `.cube` (trilinear):

       | Development | File | RMS ΔE | Median ΔE | Mean ΔL | Chroma ratio by band (L 0–0.25 … 0.8–1) |
       | :--- | :--- | :---: | :---: | :---: | :--- |
       | **Adobe's profile (current)** | A | **0.0161** | 0.0052 | −0.0006 | 1.01 1.03 1.02 1.02 1.04 |
       | | B → cube | **0.0157** | 0.0056 | +0.0037 | 0.95 1.07 1.05 1.02 0.86 |
       | File's own matrices, white level fixed | A | 0.0221 | 0.0054 | +0.0006 | 0.93 1.05 1.08 1.11 1.60 |
       | | B → cube | 0.0166 | 0.0065 | +0.0013 | 1.10 1.28 1.07 1.03 0.87 |
       | Same, white level moved by LibRaw (before) | B → cube | 0.0677 | 0.0515 | +0.0547 | 1.34 1.65 1.20 1.04 0.74 |
       | Profile matrices only, no table | A | 0.0209 | 0.0089 | +0.0006 | 0.58 0.66 0.68 0.70 0.84 |
       | Profile without its look table | B → cube | 0.0182 | 0.0105 | −0.0003 | 1.16 1.34 1.09 1.02 0.85 |
       | Gain table map applied (earlier trial) | A | 0.218 | | +0.198 | |
       | The JPEG embedded by the phone | A | 0.0768 | 0.039 | +0.007 | |

       - Adobe's matrices are not the file's: without the profile's tables the picture is a third less saturated than Lightroom's. Matrices and tables only make sense together.
       - The black point holds on both files as a share of the **exposed** range: fitted on B through the cube it comes out at 0.0043 again (0.0008 before an exposure of × 5.38), with no exposure offset.
       - The gain table map is **not** applied by Lightroom outside Apple's own profile.
       - About 0.014 of what remains cannot be removed by any function of the pixel alone (the reference varies that much between pixels of the same raw colour: sharpening, noise reduction, local handling of the highlights).
       - **One camera.** Other makers, and RAW files that are not DNG, have not been measured.
   - **`WideImage` invariant.** Any slicing, copy or resize (`create_thumbnail`, `np.asarray`, indexing) goes through `__array_finalize__` and resets `analysis_lab` and `native` to `None`. The engine's single entry point for reading the analysis is `core/palette.py:analysis_oklab(image)`.
2. **Engine space (`core/colorspace.py`)**
   - The whole engine works in **unbounded Oklab**. The conversion to LMS uses a signed cube root (`np.cbrt(lms)`), so coordinates outside the sRGB gamut are kept without clipping.
   - Every Oklab model (`LookTransferModel`, `ZoneTransferModel`, `AmbianceTransferModel`, `OklabTransferModel`) implements `apply_lab(self, lab: F64) -> F64` natively, without going through sRGB.
3. **Export and LUT application space (`core/rgb_spaces.py`, `core/lut_apply.py`)**
   - Spaces available in `CUBE_SPACES`: `SRGB`, `DISPLAY_P3`, `ADOBE_RGB` (gamma 563/256), `REC709` (gamma 2.4).
   - `PROPHOTO_RGB` (adapted from D50 to D65 with a Bradford matrix) is defined for reading files but **excluded from `CUBE_SPACES`**: its imaginary primaries put corners of the `[0, 1]³` cube where LMS responses are negative, which breaks the monotonicity of `L` (0.6 % of folds on the identity grid alone).
   - In `render_lut`, the source's `native` pixels are converted to the space chosen for the `.cube`, interpolated trilinearly in the 3D grid of that space, and only then converted and gamut-compressed to 8-bit sRGB for the screen or the image export.

### 3.2. Unified baking chain (`core/grading.py:build_grid`)

For a size `N` in {17, 33, 64} (32 for a Camera Raw profile, §5.1) and a target `space: RGBSpace`, there is one sequence:

1. **Input.** The neutral grid `[0, 1]³`, shape `(N³, 3)`, is converted to Oklab: `lab_in = space.to_oklab(grid)`.
2. **Raw transfer.** `lab_raw = model.apply_lab(lab_in)`.
3. **Strength and masks (`adjust_displacement`).** On the displacement field `Δ = lab_raw − lab_in`:
   - `ΔL` and `Δab` are scaled separately (`luminance_strength`, `chroma_strength`).
   - `Δab` only is attenuated (never `ΔL`, to avoid folds) by three `smoothstep` masks evaluated in Oklch on the input:
     - `neutral_mask` protects greys (C from 0.02 to 0.06);
     - `skin_mask` is a window on hue 27.5°–87.5° (centre 57.5°, full weight on 37.5°–77.5°), C from 0.010 to 0.22, L from 0.12 to 0.98 (widened towards dark and less saturated tones, so dark brown and black skin are covered). It protects chroma only: holding skin lightness with a global mask folds 1.6 to 5 % of the grid on 3 real pairs out of 8, even after the strongest automatic smoothing. A skin that came out too dark is lifted per zone (`keep_tone`, `exposure`);
     - `vivid_mask` protects saturated colours (C from 0.04 to 0.12).
   - The whole displacement is multiplied by `mix`.
4. **Regularisation and fold control (`core/regularize.py`).**
   - Separable 3D Gaussian blur `smooth_field`, with a radius in cells of `smoothing × (N − 1) / 32`.
   - `fold_fraction` measures the share of grid edges along which `L` drops by more than 0.001 while R, G or B increases. If the settings add more than 0.5 % of folds (`MAX_EXTRA_FOLDS`) over `model.fold_reference()`, the smoothing is doubled automatically (starting at 0.5, up to 3 steps).
5. **Manual retouch (`model.retouch_lab`).** A model may carry a retouch set by hand (the per-zone sliders of the zones method). It is added here, after the adjustments and the fold control: strengths, protections and mix never dose it, and it never raises the automatic smoothing. It is smoothed once, lightly (`RETOUCH_SMOOTHING = 0.5`, or the user's smoothing when larger). `model.transfer_lab` is the part steps 2 to 4 work on; `apply_lab` is both.
6. **Finishing (`core/finishing.py:apply_finishing`).**
   - Monotone cubic tone curve on `L` (Fritsch–Carlson / PCHIP, no SciPy dependency).
   - 3 colour wheels (shadows, midtones, highlights) weighted by the Bernstein basis `(1−L)²`, `2L(1−L)`, `L²`.
   - 8 Gaussian colour bands (σ = 22°, weighted by `smoothstep(C, 0.01, 0.04)` so greys are ignored), plus global saturation and vibrance.
   - `Finishing.halo` is **not** part of the grid. `Finishing.colour_is_identity` (everything but the halo is neutral) decides whether `build_grid` and `apply_finishing` have anything to do; `Finishing.is_identity` also needs `halo == 0` and decides whether a recipe writes the finishing at all. The halo is drawn by `core/halation.py:add_halation` on the rendered sRGB picture, after `render_lut`: in the preview (`workers/transfer_worker.py`) and in « Exporter l'image… » (`gui/main_window.py`), never in a `.cube` or a Camera Raw profile.
7. **Output and gamut.** Gamut compression at constant hue and lightness, by bisection (12 iterations) towards the linear cube of the target space (`gamut_compress(lab_out, to_linear=space.oklab_to_linear)`), then encoding with `space.from_oklab`.

---

## 4. Mathematics of the Transfer Engines

### 4.1. `look` engine (« Rendu » in the interface — `core/look.py`)

Designed to reproduce the behaviour of an analog print without tonal inversions and without losing saturation at the gamut boundary.

1. **Monotone tone curve `T(L)`**
   - Matches the lightness quantiles of the source and of the reference (weighted by `reference_weights`) at levels 0.01, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85 (the bulk of the scene) and at 0.999 (the white point).
   - The jump from 85 % to 99.9 % matters: it aligns the level of light sources (signs, neons) without forcing them to cover the same area as in the reference.
   - The slope between two consecutive knots is bounded to [0.35, 3.0] (`TONE_SLOPE`), then the curve is interpolated by a monotone cubic on 129 samples.
2. **Tone-conditional chroma transport (12 bands)**
   - For each band `m` in 0…11, centred on the source quantile `ℓ_m` and sent to the output tone `ℓ'_m = T(ℓ_m)`, 3 000 points `(a, b)` are drawn in a Gaussian window around `ℓ_m` (source) and around `ℓ'_m` (reference).
   - The source cloud `P` is carried onto the target cloud `Q` by **sliced optimal transport** (`sliced_transport`, 48 directions following the golden-ratio sequence), weighted by the trust `trust_m = min(1, share_m / 0.004)²`.
   - The displacement `D = trust_m · (moved − P)` is split into three terms:

     ```math
     \Delta ab(L, a, b) = \mathrm{cast}(L) + \mathrm{separation} \cdot \Big( \big(ab - c(L)\big)\,\mathrm{stretch}(L)^\top + \mathrm{field}(L, p_a, p_b) \Big)
     ```

     - **`cast_m`**: the mean displacement of the band (the colour cast).
     - **`stretch_m`**: a 2×2 linear map `B` fitted by ridge least squares (`STRETCH_PRIOR = 0.005`) on the displacement minus its mean, with the singular values of `I + B` bounded to [0.5, 2.0]. It carries a saturation gain or a hue rotation exactly, even outside the support of the source.
     - **`field_m`**: the non-linear residual, splatted bilinearly on a 49×49 lattice in companded coordinates `p = ab / (‖ab‖ + 0.05)`, combining a fine blur (σ = 1.5 cells) and a far field (σ = 6 cells, weight 2.0).
3. **Hue-selective protection (`protect_hue`)**
   - If the reference is detected as monochrome (`concentration >= 0.85`), `protect_vivid` is set to 0.8 automatically, but only for source hues more than 15° to 45° (`PROTECT_HUE_RANGE`) away from the dominant hue of the reference.
4. **Locality (« Fidélité à ma photo » in the interface; `locality` in [0, 1])**
   - The slider value `t` in (0, 1] becomes a maximum reach `r = 0.30 · (0.02 / 0.30)^t` for chroma and `r_L = 2r` for tone. At `t = 0` there is no limit.
   - A soft limit is applied with a hyperbolic tangent, without refitting anything:

     ```math
     L_{\mathrm{out}} = L + r_L \tanh\!\left(\frac{T(L) - L}{r_L}\right), \qquad \Delta ab_{\mathrm{out}} = \Delta ab \cdot \frac{\tanh\left(\lVert \Delta ab \rVert / r\right)}{\lVert \Delta ab \rVert / r}
     ```

   - The derivative of `L_out` stays between 1 and `T'(L)`, so the curve remains increasing: no fold is possible.

### 4.2. `zones` engine (`core/palette.py`, `matching.py`, `zone_transfer.py`)

- **Segmentation.** `cv2.kmeans` (K = 8, RNG seed fixed to 0) on the 256 px Oklab copy. Zones under 1 % of the area are merged; zones are sorted by increasing `L` (1…K).
- **Sinkhorn matching.** Entropic regularisation ε = 0.05 in the log domain, with the cost matrix:

  ```math
  C_{ij} = 2.0\,(\ell_i - \ell_j)^2 + 0.5\,\frac{\lVert ab_i - ab_j \rVert^2}{s_{ab}^2}
  ```

- **Global component: the Rendu.** `fit_zone_transfer` fits a `LookTransferModel` (`fit_look`, with the reference weights of « Référence ▾ ») and the zones are built on it. In the window, its separation, vivid protection and locality are applied to it as in the look method (`_prepare_model`, `ZoneTransferModel.with_global`); `ZoneTransferModel.look` gives it back.
- **Two kinds of link (`Link.follow`).**
  - A link that **follows** (every automatic link) gives its zone the Rendu's chroma displacement times `strength × chroma_strength`. With every link following at strength 1, the displacement is the Rendu's exactly (softmax weights sum to 1): zones only change what is changed. Measured on a Tokyo street / CineStill 800T pair: zones and Rendu differ by 1e-15 on a 33³ grid, through `build_grid` too.
  - A link sent to chosen targets (`retarget`, `link_without_target`, `set_target_weight`, or a recipe that names `targets`) has `follow = False` and gets a 2×2 MKL map in chroma towards the blend of its targets, dosed the same way.
  - `strength` is in `STRENGTH_RANGE = (0, 1.5)`. In both kinds, lightness follows the Rendu's monotone tone curve unless the link opts in with `luminance_strength`: zones dosed differently keep the same tone mapping, so no fold appears.
- **Blending.** Zones are blended with soft weights (Mahalanobis distance regularised by σ₀ = 0.02, temperature τ, area prior β = 0.3, global fallback logit −4.5). A zone at 0 % keeps about 7 % of the Rendu's move on its own colours (the weights are soft); a zone at 150 % gets about 1.46 times it.
- **Refit for another weighting of the reference.** « Référence ▾ » refits the Rendu under the zones (the model cache key holds the focus). The zones themselves are identical (same images, same count, same `analysis_id`), so `_setup_zone_editor` keeps the user's table and undo history.
- **Manual retouch of a zone (`zone_retouch`, `Link.keep_tone`, `Link.retouch`).** A second displacement, separate from the transfer:
  - `keep_tone` (0 to 1) brings the zone's lightness back towards the one it has in the source;
  - `retouch.exposure` (−1 to 1) bends lightness with a power curve `L ** (0.55 ** e)`: nothing at black and white, up to ±0.217 in between, always increasing with `L`; a lift fades out under L = 0.06, and a dark colour that is lifted gets half of its `C / L` back;
  - `retouch.saturation` scales chroma from ×0.3 to ×1.8, `retouch.warmth` shifts it by up to 0.08 along the warm axis, `retouch.tint` by up to 0.06 on `a`.
  - The retouch of each zone is blended with the same soft weights **without the area prior**, so a zone covering 3 % of the picture owns its colours as frankly as a large one.
  - The discrete levels of `Intent` (`-large` … `+large`, recipes written before the sliders) keep their exact effect and add up with the retouch; the inspector shows them on the sliders (`retouch_from_intent`) and replaces a level when its slider is moved.
- **Conflicts.** `find_conflicts` reports pairs of zones whose Bhattacharyya coefficient exceeds 0.3 and whose displacements differ by more than 0.05. `harmonize_conflicts` merges the targets of conflicting `"auto"` links when the pair is loaded.

### 4.3. « Auto… » (`core/auto.py`, `gui/widgets/auto_dialog.py`)

`suggest(source, reference, model, params, locality, method)` changes nothing: it returns an `AutoReport` with `Suggestion`s (key, value, French title and reason, `confident` = offered ticked) and notes on what was checked and found fine. Measurements are made on the analysis copies (256 px, unclipped Oklab), with `displacement = adjust_displacement(lab, model.apply_lab(lab), params)`, so the sliders count (a mix at 0 moves nothing).

1. **Same scene.** Lightness gradients sampled on a 48×48 grid of each picture, standardised, correlated. ≥ 0.6 (`SAME_SCENE_STRUCTURE`) = the reference is a grade of the source: no Fidélité is proposed. Bench: same scene 0.95 or more, other scenes −0.09 to 0.22.
2. **Fidélité.** `move_size` = 95th percentile of `‖Δ‖`. When it exceeds `PLAUSIBLE_MOVE = 0.18` at the current locality, the lowest locality of a 0.05 ladder that brings it under is proposed (100 % if none does). The threshold is what a grade does: the 8 grades of the bench reach 0.177 on the tuning lot.
3. **Intensité luminance.** Shares of pixels at `L ≥ 0.99` and `L ≤ 0.02` after the look, minus the larger of the source's and the reference's own shares (crushed blacks the reference shows are the look). Above 1 % (`CLIP_SHARE`), the strength is lowered by steps of 0.05 until it is under, not below 0.4. Clipping is measured on Oklab lightness only; channel clipping of saturated colours is left to the gamut compression.
4. **Protection peau.** Share of source pixels with `skin_mask ≥ 0.5` over 5 % and a mean chroma move of those pixels over 0.02 → 70 %, unticked.
5. **Ambiance.** `colour_stats(reference).is_monochrome` → offered, unticked.

The window takes the cached model (`model.look` under the zones), prepared with the user's separation and vivid protection; the dialog applies the ticked corrections as one `EditState` pushed to the history (Ctrl+Z undoes them together). A switch to Ambiance goes through the method combo first, as an Ambiance recipe does.

---

## 5. Offline AI Bridge & `.szl` Format (v2)

- **Tolerant extraction (`core/recipe.py:extract_json`).** Takes the **last** fenced `json` code block of a free-text answer, so the AI can reason before concluding.
- **Invariants of `parse_recipe` and `apply_recipe`.**
  - Supports `RECIPE_MODES = ("zones", "ambiance", "look")`.
  - In `"look"` mode, the `"links"` block is ignored silently, even when present or malformed.
  - If `recipe.analysis_id` differs from the SHA-256 fingerprint of the loaded pair: in `"look"` mode every setting (`separation`, `protect_vivid`, `locality`, `global`, `finishing`) is applied **except `look.focus`** (the ids `R1..Rn` no longer name the same regions), with a note in the status bar.
  - `merge_finishing` only overwrites the keys explicitly present in `recipe.finishing_keys`, so the user's wheels and curve survive when the AI only adjusts `vibrance` or `saturation`.
- **Follow and strength in a recipe.** A link may say `"follow": true` (take the Rendu) or `false` (go to its `targets`). When it does not say, a link that names `targets` goes to them (older recipes keep their meaning) and one that does not keeps the current link's choice. `strength` accepts a number from 0 to 1.5 or a word (`off` … `full`). `recipe_to_dict` always writes `follow`.
- **Zone retouch in a recipe.** A link may carry `"keep_tone"` (0 to 1) and `"retouch": {"exposure", "saturation", "warmth", "tint"}` (−1 to 1 each). `"intent"` with levels is still read and keeps its effect; both may be given together.
- **Zones pack (`core/ai_pack.py`).** When a render is on screen, `write_pack` adds `7_current_render.jpg` and, in `analysis.json` and in the prompt, one row per source zone: lightness and chroma in the source, in the current render and in its target, plus the current settings of its link (`zone_measures`). The prompt asks the AI to correct that render and explains `keep_tone`, `retouch` and the per-link `luminance_strength`.
- **Prompt guardrails (`core/look_pack.py`, `core/ai_pack.py`).**
  - Never advise the AI to lower `luminance_strength` or `chroma_strength` out of caution: the strengths multiply (`strength × chroma_strength × mix`).
  - The JSON example generated in `_PROMPT` (`example_recipe`) must always be checked by a unit test through `parse_recipe`.

---

### 5.1. Camera Raw profiles (`core/camera_raw_profile.py`)

« Profil… » writes what Camera Raw's « Créer un profil » window writes when given a `.cube`. The format was read from two profiles the user made with Camera Raw 18.7 from the same `.cube`, once declared sRGB and once Display P3. The two files differ in one byte of the table, the primaries code.

- **File.** A `crs:PresetType="Look"` XMP. `crs:RGBTable` holds the MD5 of the table bytes. `crs:Table_<MD5>` holds the table as text: a `uint32` length, then a zlib stream (level 6), written as base 85 with the DNG SDK's alphabet, four bytes to five characters, least significant digit first.
- **Table bytes.**
  - Header: `uint32` 1, 1, 3, 32 (kind, version, dimensions, points per axis).
  - Samples: 32³ samples of three `uint16`, red index slowest, blue fastest. Each is stored as the output minus the identity `round(i · 65535 / 31)`, modulo 2¹⁶.
  - Tail: `uint32` primaries (0 sRGB, 3 Display P3), `uint32` curve (1, sRGB), `uint32` gamut (0, Écrêtage), then `float64` 0.0 and 2.0 (the 0–200 % amount slider).
- **Size.** Camera Raw keeps 32 points per axis. It brought a 64-point `.cube` down to 32 by **tetrahedral** interpolation: 82.6 % of values exact, the rest within 2 / 65 535; trilinear interpolation is off by up to 2 525. So the profile is baked at 32 points directly by `build_grid` (`GRID_SIZES`), not resampled from the `.cube`.
- **Check.** Rebuilt from their own decoded tables, both Adobe files come out **byte for byte identical**, text and attribute order included.
- **Not known yet.** The codes for Adobe RGB (and its 2.2 curve), ProPhoto and Rec. 2020, so the button is offered for sRGB and Display P3 only. Where « Intensité de mappage de la tonalité » is stored, if anywhere: the two files were made with the same value. The user applied a profile written by StealZaLut in Lightroom Classic and confirmed it works, by eye; no Lightroom export of it has been measured.

The same files showed how presets carry masks (`crs:MaskGroupBasedCorrections`: colour and luminance ranges, AI masks such as Ciel by `MaskSubType` / `MaskSubCategoryID`). Nothing writes masks yet.

## 6. Known-Truth Bench & Measured Findings

The module `src/stealzalut/devtools/ground_truth.py` evaluates the methods on 8 known synthetic grades `G` by measuring the **residual**:

```math
\mathrm{residual} = \frac{\lVert \mathrm{LUT}_{Q \to G(P)}(Q) - G(Q) \rVert_{\mathrm{Oklab}}}{\lVert Q - G(Q) \rVert_{\mathrm{Oklab}}}
```

0 means the grade is recovered exactly, 1 means no better than doing nothing, above 1 means worse than doing nothing.

Measured on 25 neutral photographs, 33³ LUT in Display P3. Each cell gives the range over the two lots (tuning and control).

| Regime | `look` (default) | `zones` | `oklab` | Finding |
|---|---|---|---|---|
| **Same content** (`Q = P`) | **0.06 – 0.07** | **0.06 – 0.07** | 0.18 – 0.20 | `look` recovers the tone curve and the chroma stretches almost exactly, with no fold on any pair. `zones` left automatic is `look` exactly. |
| **Other content** (`Q ≠ P`), locality 0 % | 4.1 – 6.3 | 4.1 – 6.3 | 4.2 – 5.8 | Two unrelated photographs differ about 3 times more from each other (0.156 Oklab) than the grade moves colours (0.056). Any alignment of distributions therefore copies the subject. |
| **Other content** (`Q ≠ P`), locality 100 % | **1.45 – 1.60** | — | — | The soft limit (`with_locality`) divides the over-transfer of the subject by 3 to 4, with no computing cost and no fold. |

**Zones on the Rendu.** Measured on the 25 pictures of `benchmark_photos_source`, before and after building the zones on the Rendu (1 791 cases): `zones`, same content, went from 0.12 / 0.08 (tuning / control; worst 0.75 / 0.50) to 0.07 / 0.06 (worst 0.39 / 0.44), the numbers of `look` to the hundredth; other content, from 4.11 / 6.28 to 4.13 / 6.28. `look` and `oklab` did not move. The bench measures automatic zones only: what a zone dosed or retargeted by hand gives is not measured.

**Threshold of « Auto… ».** Measured on the 25 pictures of `benchmark_photos_source` (597 cases, same grades and pairs as the bench, 33³ in Display P3, localities 0 to 100 % by 10 %). The grade itself moves the 95th percentile of the source's colours by 0.069 (median) to 0.177 (largest, tuning lot); the Rendu fitted on a same-scene reference moves it by 0.067 to 0.177. With the threshold at 0.18, no same-scene case (tuning or control) is flagged, and on other scenes the proposed Fidélité (median 20 % / 50 %) lowers the residual from 4.13 / 6.28 (tuning / control, 0 %) to 3.16 / 3.89 (medians 2.41 / 3.60 → 2.08 / 2.48). Fidélité at 100 % for every other scene would give 1.43 / 1.59, with a much weaker look: a lower threshold scores better on this bench only because its grades are mild (mean move 0.056), and the bench does not measure taste. On the user's pair (`IMG_6295.DNG` and a Tokyo night street), the Rendu moves 95 % of the colours by less than 0.104: no Fidélité is proposed. The luminance and skin thresholds are not measured on the bench (it has no clipping grade and no portraits).

**Matching zones by meaning: measured, not kept.** Tried in two steps, then removed (code, tests and patch kept outside the repository, in `D:\models\sam3\stealzalut_attempt`). Truth: same-scene pairs of `benchmark_photos_source`, the reference graded by each bench grade, flipped and cropped (15 % on one side, 10 % at the bottom); a source zone's true partner is the reference zone it overlaps most; score = area-weighted share of its targets that overlap it.

- *Hand-made cues* (height in the frame, texture rank, share of skin window, share of small bright spots) added to the Sinkhorn cost: 0.705 → 0.738 (tuning) and 0.683 → 0.720 (control), levelling off at weights (2, 1, 2, 1). On 8 pairs of different scenes (the user's DNG, Greg Girard 2026 pictures, bench and film scans), one zone was redirected in all, and wrongly. Zones are colour clusters scattered over the frame: their height and texture carry little meaning.
- *SAM 3* (Meta, ONNX export `CardAnvilModels/sam3-ONNX`, its `semantic_seg` output, 14 phrases grouped into 9 meanings), composition of each zone added to the cost, pictures at 1024 px: 0.618 → 0.674 (tuning) and 0.590 → 0.652 (control) with the hand-made cues and a composition weight of 32. Segmentation itself was good on night streets and film scans (people, signs, cars, trees, sky; dark or hazy skies weaker). Redirections (match share ≥ 0.9 and the Rendu's colour ≥ 0.08 away from the partner's): 2 zones of 832 on the tuning lot (1 right), none of 752 on the control lot; on the 8 different-scene pairs, one picture changed (a pink dusk sky sent to the reference's navy sky, mean change 8/255). The Rendu already gives most zones the colour of their meaningful partner (gaps 0.005 to 0.07), and in night city scenes every colour cluster is about half « building ».
- *Cost.* 1.7 GB of model (fp16), `onnxruntime-gpu` with 2.4 GB of NVIDIA libraries (`onnxruntime-directml` refused the graphs; cuDNN had to be pinned to 9.10, 9.28 failed on the detector's convolutions), about 5.5 s per picture on an RTX 3050 Laptop with the three graphs loaded one after the other and GPU memory given back after each picture (without it, 15 s from the second picture; on the CPU, 33 to 175 s). Judged not worth it for the matching: a `.cube` maps colour to colour, so meaning can only choose colours, which the Rendu mostly does already. Leads not measured: SAM 3 skin instead of the skin window in « Auto… », automatic « Référence ▾ » weighting, zone names.

**Halo (CineStill 800T halation).** Measured outside the repository (scripts in `D:\image_dumpsilm\_tools`: `halo_measure.py`, `halo_cool.py`, `halo_calibrate.py`; profiles in `halo2.json`). Around white lights (Oklab `L > 0.90`, `C < 0.06`), on pictures brought to 1000 px on the long side, the mean Oklab colour of each 1 px ring out to 40 px, minus the background taken in rings 32 to 40.

- *CineStill 800T*, Instagram dumps without duplicates, 476 usable pictures, median chroma added: 0.0125 / 0.020 / 0.022 / 0.014 / 0.005 / 0.002 at 1 / 2 / 4 / 8 / 16 / 24 px, hue about 55° (orange red) at 4 px. The 8 CineStill 800T scans of `benchmark_photos_analog` give the same order of magnitude (0.043 at 2 px).
- *Cool surroundings only* (the halo is not hidden by a warm scene): CineStill 800T (63 pictures) 0.037 / 0.026 / 0.015 / 0.005 at 2 / 4 / 8 / 16 px; Portra, Ektar and Velvia (15 pictures) 0.004 / 0.003 / 0.002 / 0.000; digital night (3 pictures only) 0.016 to 0.022, flat, with no decay.
- *Calibration of `core/halation.py`.* The glow was added at amount 1 to the 98 pictures without halation (Portra, Ektar, Velvia dumps and digital night test pictures) that have white lights, and the median ring profile compared with the CineStill 800T one (RMS of the `a, b` offsets at 1, 2, 4, 8, 16 and 24 px). Three grids, 72 settings: the minimum, inside the last grid, is `SIGMAS = (0.0045, 0.017)` of the long side, `WEIGHTS = (0.6, 0.5)`, `HALO_COLOUR = (1.0, 0.48, 0.14)` linear, RMS 0.0023 (first provisional constants: 0.0069). It gives 0.020 / 0.022 / 0.015 / 0.006 at 2 / 4 / 8 / 16 px, against 0.020 / 0.022 / 0.014 / 0.005 measured, hue 57° to 59° against 53° to 65°.
- *Not measured.* The digital sample is too small to say how much halo a digital night picture already has. Kodak Vision3 500T (n° 17 of the analog folder, the same emulsion with its anti-halation layer) has no light in cool surroundings, so the direct comparison with and without the layer is not made. The fit is on the profile around isolated white lights: on a scene full of lights the glows add up (on the user's `IMG_6295.DNG` with the Tokyo reference, amount 1 raises red by 13/255 on average over the whole picture, and 27 % of the pixels move by more than 20/255); that whole-picture effect was not compared with real CineStill 800T scenes.

**Classic methods, removed.** The seven methods of the `color-matcher` library were measured once more before being removed, on the 25 pictures of `benchmark_photos_source` (control lot, 12 pictures, 2 850 cases; the tuning lot was not kept). Same content, mean / worst residual: `look` 0.06 / 0.44, `zones` 0.08 / 0.50, `oklab` 0.18 / 0.93, `hm` 0.20 / 1.15, `hm-mkl-hm` and `hm-mvgd-hm` 0.28 / 3.37, `mkl`, `mvgd` and `default` 0.37 / 3.40 (the last three gave identical numbers). `reinhard` overflowed to NaN on these pictures. Other content, every method stayed between 5.8 and 6.4. `oklab` stays in the code (`FIT_METHODS`): it is the global part of `zones` and `ambiance` and the baseline of the bench, but it is not offered in the window.

> **Calibration rule.** Never retune the internal constants of `core/look.py` to lower the "other content" score at zero locality: it is a fundamental limit of statistical identifiability, not a defect of the constants. Any algorithmic change in `core/` must keep the "same content" residual and satisfy the oracles of `tests/test_look.py`.

---

## 7. Technical Pitfalls & Code Invariants

1. **Method lists.** `SUPPORTED_METHODS` is `("look", "zones", "ambiance")`, the method combo shows exactly these three in this order, and `METHOD_LABELS` has the same keys (`tests/test_color_transfer.py`, `tests/test_gui.py`). `FIT_METHODS` adds `oklab`, accepted by `fit_transfer` and the bench only. A method name that is not in `FIT_METHODS` raises `ValueError`.
2. **Positional constructor of `EditState` (`gui/history.py`).** `EditState` is built positionally in several places. Any new field must be **added at the end, with a default value**.
3. **Qt warning `QFont::setPointSize <= 0`.** `theme.qss` sets font sizes in `px`. Never use `QPushButton.setMenu()` or `QFont.setPointSizeF()` without checking `pointSizeF() > 0`; open each `QMenu` by hand with `menu.popup(...)`, as done for `importRecipeButton`, `focusButton` and `lookRecipeButton`.
4. **The local `.env` file takes precedence.** `load_settings()` loads `.env`, which overrides the default in the code (`COLOR_TRANSFER_METHOD`). Interface tests that depend on a given algorithm must select it explicitly.
5. **Lifetime of `QThread` objects (`MainWindow._retire_transfer_worker`).** A `TransferWorker` replaced by a new request while it is running must never be destroyed by Python's garbage collector before it finishes (fatal Qt crash). Its signals are disconnected and a reference is kept in `_stale_transfer_workers` until the `finished` signal.
6. **A dark colour holds little chroma.** At L ≈ 0.25 a display shows a chroma of about 0.06 on skin hues. A saturation or warmth retouch on a dark zone is computed in full by the engine and then reduced by the final gamut compression: lift the zone first (`keep_tone`, `exposure`) to give its colour room.
7. **The window is narrower than its toolbars.** `MainWindow.setMinimumSize(900, 680)` is explicit, so Qt lets the window shrink under what its layouts ask for and squeezes the controls onto each other instead. Each toolbar is therefore a `ResponsiveRow` (`gui/widgets/responsive.py`) that puts its two groups on two rows under the width it needs, the combo boxes are allowed to shrink (`_make_flexible`; `theme.qss` gives every `QComboBox` a `min-width` that has to be lowered per object name), and the bottom panels sit in scroll areas. `tests/test_window_layout.py` checks that no control overlaps another from 900 to 1600 px and that the controls row stays on one line at 1280 px.
8. **Images are painted by `ImageView`, not by `QLabel.setPixmap`.** Source, reference and preview zoom with the wheel (1× to 16×, around the pointer), pan with a drag and come back with a click on the wheel; source and preview are kept on the same area. A right click opens `ImageView.context_menu()` (whole image, backdrop). The backdrop is one of the six greys of `BACKDROPS` (levels 255, 211, 129, 62, 34, 0, read off Lightroom's swatches), set as a stylesheet of the widget itself, which wins over the theme; the view only emits `backdrop_chosen`, and `MainWindow._set_image_backdrop` gives it to the three views and stores it. A refreshed image of the same size keeps the view, so moving a slider does not lose the zoom. The drop zones display a 1280 px copy, the size the preview is rendered at (`PREVIEW_RENDER_MAX_SIZE`). On a drop zone a click opens the file dialog only when it was not a drag.
9. **Colours live in the theme files, not in `theme.qss` nor in the code.** `theme.qss` is a template: every colour and radius is a token (`@bg`, `@surface`, `@accent`, `@radius`…) that `theming.build_stylesheet` replaces with the values of a theme. A theme is `gui/styles/themes/<key>.json` (`{"name", "tokens"}`), or the same file in the user's folder (`theming.user_theme_folder()`), which replaces a shipped theme of the same key. Rules to keep:
   - a theme lists only the tokens it changes; the others come from `DEFAULT_THEME` (`graphite`), which therefore must define **every** token of the template: a token added to `theme.qss` is added to `graphite.json` in the same change (`tests/test_theming.py` builds every shipped theme and fails otherwise);
   - a token value is a colour (`#rrggbb`, `#aarrggbb`), `transparent` or a length in `px`; anything else makes the file ignored with a warning, so a theme file cannot inject stylesheet rules;
   - the arrows of the combos and the tick of the checkboxes are SVG files written at each `apply_theme` in the system's temporary folder, in the theme's colours (a Qt stylesheet only takes images from files);
   - the theme is chosen in this order: the user's choice (`Preferences`, key `appearance/theme`), else `Settings.app_theme` (`APP_THEME`), else the default; an unknown key gives the default. A `MainWindow` built without `preferences` keeps its choices in memory only, so tests never touch the user's settings;
   - the central widget needs a background of its own (`QMainWindow > QWidget`): with `QWidget { background: transparent }` alone, the areas outside the panels were left unpainted (black on screen);
   - `CorrespondenceView`, the colour wheels and the tone curve paint with hard-coded dark colours: a light theme needs them reworked first.
10. **The progress bar is a 2 px line that only exists while a task runs.** Always go through `MainWindow._set_progress`, which hides it at 0 and 100; it keeps its place when hidden (`setRetainSizeWhenHidden`), so the rows above do not move.
11. **The values to enter in Camera Raw are written in one place.** `main_window.camera_raw_profile_settings(space, wide_source)` names every field of the « Créer un profil » window (base profile, tone map strength, look table, colour table: space, gamut, samples, min / amount / max). It feeds the banner of a RAW source (second line, refreshed when « Espace du .cube » changes) and the message shown when an export ends. It refuses to name a space Camera Raw does not list (`_CAMERA_RAW_SPACES`; Rec.709 gamma 2.4 is not one) and advises Display P3 when the source is wide gamut and the cube is not.
12. **A picture from a browser is not a file.** A drop or a paste carries, depending on the browser and the gesture, the decoded picture, its address, or HTML whose `<img>` holds the address or the picture as a `data:` URL; Chrome's drag gives the address only. `incoming_image.read_offer` copies what is useful out of the mime data during the event (it is not valid afterwards) and `fetch` makes a local file of it, in this order: a file already on disk, embedded bytes, the address (original bytes, hence the ICC profile), the decoded picture saved as PNG. Rules to keep:
    - the engine and `WideImage` read **files**: never feed them a `QImage` directly, write the bytes and go through `ImageDropZone.load_from_path`;
    - the extension comes from the first bytes (`sniff_extension`), never from the address or the server: a login page served instead of a picture is refused, not handed to a decoder;
    - the `<img>` address wins over the plain URL of the drag, which is often the link around the picture;
    - a drop from the web is processed after the event returns (`QTimer.singleShot(0, …)`): the download would otherwise freeze the browser the drag comes from;
    - temporary files live in `incoming_image.incoming_folder()`; each zone deletes those it wrote in `discard_fetched()` when the window closes, and never a file of the user;
    - failures are French sentences carried by `IncomingImageError` to `ImageDropZone.load_failed`, shown in the status bar.
