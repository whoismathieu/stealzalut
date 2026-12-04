"""Main application window.

Orchestrates the GUI layout and connects user interactions to the
background workers.  The window never performs heavy computation
directly — all matrix operations run in QThread workers.
"""

from __future__ import annotations

import html
import logging
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPoint, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QColor,
    QCursor,
    QDesktopServices,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from stealzalut.config import Settings
from stealzalut.core.ai_pack import build_prompt, write_pack, zone_measures
from stealzalut.core.auto import AMBIANCE as AUTO_AMBIANCE
from stealzalut.core.auto import LOCALITY as AUTO_LOCALITY
from stealzalut.core.auto import LUMINANCE as AUTO_LUMINANCE
from stealzalut.core.auto import SKIN as AUTO_SKIN
from stealzalut.core.auto import AutoReport, Suggestion
from stealzalut.core.auto import suggest as suggest_corrections
from stealzalut.core.camera_raw_profile import PROFILE_SPACES, camera_raw_settings_dir
from stealzalut.core.color_transfer import METHOD_LABELS, TransferModel
from stealzalut.core.correspondence import CorrespondenceTable, Link
from stealzalut.core.grading import GridResult, build_grid
from stealzalut.core.halation import add_halation
from stealzalut.core.look import (
    LOCALITY_RANGE,
    SEPARATION_RANGE,
    LookDiagnostics,
    LookTransferModel,
    look_diagnostics,
    zone_weights,
)
from stealzalut.core.look_pack import write_look_pack
from stealzalut.core.lut_apply import render_lut, source_pixels
from stealzalut.core.lut_engine import VALID_LUT_SIZES
from stealzalut.core.palette import (
    DEFAULT_ZONE_COUNT,
    MAX_ZONE_COUNT,
    MIN_ZONE_COUNT,
    ColourStats,
    ZonePalette,
    analysis_id,
    analyze_zones,
    colour_stats,
)
from stealzalut.core.recipe import (
    LOW_COLOUR_DOSE,
    RECIPE_SUFFIX,
    Recipe,
    RecipeError,
    apply_global,
    apply_recipe,
    colour_dose,
    dump_recipe,
    full_dose,
    look_focus,
    look_recipe_to_dict,
    merge_finishing,
    parse_recipe,
    recipe_to_dict,
)
from stealzalut.core.rgb_spaces import ADOBE_RGB, CUBE_SPACES, DISPLAY_P3, SRGB, RGBSpace
from stealzalut.core.zone_transfer import (
    Conflict,
    ZoneBakeParams,
    ZoneTransferModel,
    find_conflicts,
)
from stealzalut.gui.history import EditState, History
from stealzalut.gui.preferences import IMAGE_BACKDROP, THEME, Preferences
from stealzalut.gui.theming import DEFAULT_THEME, apply_theme, available_themes
from stealzalut.gui.widgets.adjustments_panel import AdjustmentsPanel
from stealzalut.gui.widgets.auto_dialog import AutoDialog
from stealzalut.gui.widgets.correspondence_view import SOURCE, CorrespondenceView
from stealzalut.gui.widgets.finishing_panel import FinishingPanel
from stealzalut.gui.widgets.image_drop_zone import ImageDropZone
from stealzalut.gui.widgets.image_view import (
    DEFAULT_BACKDROP,
    ImageView,
    add_backdrop_actions,
)
from stealzalut.gui.widgets.paste_recipe_dialog import PasteRecipeDialog
from stealzalut.gui.widgets.preview_panel import PreviewPanel
from stealzalut.gui.widgets.responsive import ResponsiveRow, SplitterSection, collapse_button
from stealzalut.gui.widgets.zone_inspector import ZoneInspector
from stealzalut.gui.zone_text import dominant_colour_name, pct
from stealzalut.utils.image_io import (
    RAW_EXTENSIONS,
    RENDERING_ADOBE_PROFILE,
    RENDERING_FILE,
    RENDERING_NEUTRAL_RAW,
)
from stealzalut.workers.export_worker import ExportWorker
from stealzalut.workers.transfer_worker import TransferWorker

logger = logging.getLogger(__name__)

#: Delay between a correspondence edit and the preview refresh.
EDIT_DEBOUNCE_MS = 75
_TAU_STEPS = 100  # slider units per τ unit
_SEPARATION_STEPS = 100  # slider units per separation unit
_LOCALITY_STEPS = 100  # slider units for a locality of 1
_JPEG = (".jpg", ".jpeg")
#: Choices of the focus menu: label, weight of the reference zone.
_FOCUS_CHOICES: tuple[tuple[str, float], ...] = (
    ("Poids normal", 1.0),
    ("Ignorer cette zone pour le rendu", 0.0),
    ("Privilégier cette zone pour le rendu", 2.0),
)
_IDLE_MESSAGE = "Charge une source et une référence pour voir leurs zones."
_ANALYSING_MESSAGE = "Analyse des zones de couleur…"


#: Shown when the RAW source was developed here (see ``image_io.develop_raw_linear``).
_RAW_DEVELOPED_HINT = (
    "Source RAW développée sur une base neutre, faute de profil Adobe Standard installé "
    "pour cet appareil : proche de Lightroom sur Adobe Standard, curseurs à zéro (hautes "
    "lumières plus saturées ici). Pour un .cube exact, utilise comme source un export de "
    "ton logiciel. Survole ce message pour le détail."
)
_RAW_DEVELOPED_DETAIL = (
    "Développement : exposition de base du fichier, point noir et courbe de base d'Adobe, "
    "sans aucun réglage automatique.\n"
    "Comparé à Lightroom Classic sur Adobe Standard, curseurs à zéro : même luminosité "
    "dans les ombres et les tons moyens ; les hautes lumières s'en écartent davantage, "
    "Lightroom les retient et les désature zone par zone.\n"
    "Mesuré sur un seul fichier (ProRAW d'iPhone) : pour un autre appareil, ou pour un "
    ".cube exact, exporte la photo depuis ton logiciel sur ce profil neutre (JPEG ou TIFF, "
    "Display P3) et utilise cet export comme source."
)
#: Shown when the RAW source was developed with Adobe's own profile of the camera.
_RAW_ADOBE_HINT = (
    "Source RAW développée avec le profil Adobe Standard de ton appareil, celui de "
    "Lightroom : mêmes couleurs et même luminosité que Lightroom sur Adobe Standard, "
    "curseurs à zéro, à la netteté et au bruit près. Survole pour le détail."
)
_RAW_ADOBE_DETAIL = (
    "Développement : profil Adobe Standard lu dans l'installation d'Adobe sur cette machine "
    "(matrices et tables de couleur), balance des blancs de la prise de vue, exposition de "
    "base du fichier, point noir et courbe de base d'Adobe.\n"
    "Comparé à Lightroom Classic sur Adobe Standard, curseurs à zéro, sur deux ProRAW "
    "d'iPhone 15 Pro Max : même luminosité, saturation égale à 4 % près, écart typique "
    "de 0,005 (ΔE Oklab).\n"
    "Ce qui reste vient de la netteté, de la réduction du bruit et du traitement local des "
    "hautes lumières de Lightroom, qu'un .cube ne peut pas reproduire. Autres appareils : "
    "non mesurés."
)
#: Shown when the RAW source could only be read through the camera's embedded JPEG.
_RAW_PREVIEW_HINT = (
    "RAW non développé : l'aperçu utilise le JPEG intégré par l'appareil, avec son rendu "
    "propre, ce qui faussera les couleurs du .cube. Utilise plutôt comme source un export "
    "de ton logiciel. Survole ce message pour le détail."
)
_RAW_PREVIEW_DETAIL = (
    "L'application n'a pas pu développer ce fichier RAW.\n"
    "Pour un résultat exact : dans ton logiciel, passe sur un profil neutre (ex. Adobe "
    "Standard) avec les curseurs à zéro, exporte la photo (JPEG ou TIFF) et utilise cet "
    "export ici."
)


#: Spaces the « Créer un profil » window of Camera Raw offers for a colour table.
_CAMERA_RAW_SPACES = (SRGB, DISPLAY_P3, ADOBE_RGB)


def camera_raw_profile_settings(space: RGBSpace, wide_source: bool = False) -> str:
    """What to enter in Camera Raw's « Créer un profil » window for a .cube in *space*.

    Rich text, with the values to pick in bold.  Every field of the window is
    named, so that none is left to chance: the space must be the cube's, the
    others are the values with which the profile renders the cube as exported.

    Args:
        space: Space the .cube is exported in.
        wide_source: The source holds colours outside sRGB (a developed RAW,
            a Display P3 file): a sRGB cube would bring them back into sRGB.
    """
    if space not in _CAMERA_RAW_SPACES:
        return (
            f"<b>Profil Camera Raw :</b> sa fenêtre « Créer un profil » ne propose pas "
            f"{space.label}. Choisis ici <b>Display P3</b> dans « Espace du .cube » avant "
            "d'exporter."
        )
    text = (
        "<b>Profil Camera Raw</b> (fenêtre « Créer un profil ») : photo sur le profil "
        "<b>Adobe Standard</b>, curseurs à zéro · aucune case cochée dans la liste du haut · "
        "Intensité de mappage de la tonalité <b>Faible (normal)</b> · Table de correspondance "
        "<b>décochée</b> · Table de recherche des couleurs <b>cochée</b> avec ton .cube : "
        f"Espace <b>{space.host_name}</b>, Gamut <b>Écrêtage</b>, Échantillons <b>32</b>, "
        "Min <b>0</b> %, Niveau <b>100</b> %, Max <b>200</b> %."
    )
    if wide_source and not space.wide:
        text += (
            " Pour garder les couleurs vives de cette source, choisis plutôt "
            "<b>Display P3</b> dans « Espace du .cube » ici, et le même espace dans Camera Raw."
        )
    if space.key in PROFILE_SPACES:
        text += (
            " Plus direct : le bouton <b>Profil…</b> écrit ce même profil sans "
            "passer par cette fenêtre."
        )
    return text


_CAMERA_RAW_DETAIL = (
    "Ouvrir la fenêtre : dans Camera Raw, onglet Paramètres prédéfinis, Alt + clic sur "
    "« Créer un paramètre prédéfini ».\n"
    "Espace : celui dans lequel le .cube a été exporté ici (« Espace du .cube »), sinon les "
    "couleurs ne sont pas celles de l'aperçu.\n"
    "Gamut « Écrêtage » : les couleurs hors de cet espace y sont ramenées avant la table, "
    "comme dans l'aperçu.\n"
    "Échantillons 32 : le maximum, la table n'est pas appauvrie.\n"
    "Niveau 100 % : le .cube tel qu'il a été exporté. Min et Max sont les bornes du curseur "
    "« Gain » du profil dans Lightroom (0 % = sans effet, 200 % = effet doublé).\n"
    "Intensité « Faible (normal) » : l'autre valeur est réservée aux images HDR."
)


def _make_flexible(combo: QComboBox, min_chars: int, max_width: int) -> None:
    """Let *combo* shrink to *min_chars* characters before the row overflows.

    By default a combo is as wide as its longest entry and never gives way.
    """
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(min_chars)
    combo.setMaximumWidth(max_width)
    combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)


def _scrolling(panel: QWidget) -> QScrollArea:
    """*panel* in a scroll area, so that its section can be made smaller than it."""
    area = QScrollArea()
    area.setObjectName("panelScroll")
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidget(panel)
    return area


class MainWindow(QMainWindow):
    """StealZaLut main application window.

    Layout::

        ┌──────────────────────────────────────────────────┐
        │  Source Image  │  Reference Image  │   Preview   │
        │  (drop zone)   │  (drop zone)      │   (result)  │
        ├──────────────────────────────────────────────────┤
        │  Correspondances (zones method only)             │
        │  S1 ═══▶ R2   …            │  Zone inspector     │
        ├──────────────────────────────────────────────────┤
        │  Ajustements (sliders)                           │
        ├──────────────────────────────────────────────────┤
        │  Algorithm │ LUT Size │ Undo/Redo │ [Export]     │
        ├──────────────────────────────────────────────────┤
        │  ████████████████░░░░░░░░  45%                   │
        └──────────────────────────────────────────────────┘
    """

    def __init__(
        self, settings: Settings, parent: Any = None, preferences: Preferences | None = None
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        # Interface choices; kept in memory only when none are given
        self._preferences = preferences if preferences is not None else Preferences()
        self._transfer_worker: TransferWorker | None = None
        self._export_worker: ExportWorker | None = None
        # Superseded preview workers still running; kept alive until they end.
        self._stale_transfer_workers: list[TransferWorker] = []
        # Fitted model reused while images and method are unchanged:
        # (source, reference, method, model).  Moving a slider or changing the
        # LUT size then only rebuilds the grid instead of re-reading the images.
        self._model_cache: tuple[Any, Any, str, TransferModel] | None = None
        self._pending_model_key: tuple[Any, Any, str] | None = None
        self._last_grid_result: GridResult | None = None
        self._last_render: NDArray[np.uint8] | None = None
        # Zones method: raw fitted model shown in the editor (auto table)
        self._zone_model: ZoneTransferModel | None = None
        self._zone_count = DEFAULT_ZONE_COUNT
        # Recipe waiting for a re-analysis with its zone count
        self._pending_recipe: Recipe | None = None
        # Colour variety of the reference (suggests the ambiance mode)
        self._reference_colours: ColourStats | None = None
        self._mode_hint_dismissed = False
        # Known limits of the look method on the current pair
        self._look_diagnostics: LookDiagnostics | None = None
        # Space of the .cube being exported (shown when the export ends)
        self._exported_space: RGBSpace = SRGB
        # Zones of the reference, analysed when the focus menu first needs them
        self._reference_palette: ZonePalette | None = None
        # Message kept in the status bar when the next preview arrives
        self._status_note = ""

        self.setWindowTitle("StealZaLut")
        self.setMinimumSize(900, 680)
        self.resize(1280, 940)

        self._build_ui()
        self._history = History(EditState(None, self._adjustments.params(), self._tau()))
        self._current_method = str(self._algo_combo.currentData())

        # Correspondence edits refresh the preview once the user pauses
        self._edit_timer = QTimer(self)
        self._edit_timer.setSingleShot(True)
        self._edit_timer.setInterval(EDIT_DEBOUNCE_MS)
        self._edit_timer.timeout.connect(self._refresh_preview_if_ready)

        self._connect_signals()
        self._update_zone_panel_visibility()
        self._update_export_button_state()
        self._update_undo_buttons()
        self._update_ai_buttons()

        logger.info("MainWindow initialized")

    # ── UI Construction ──────────────────────────────────────────────────

    def _build_ui(self) -> None:
        """Build the complete widget tree."""
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(8)

        # ── Top: Image panels (source | reference | preview) ─────────
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Source drop zone
        source_group = QGroupBox("Source")
        source_layout = QVBoxLayout(source_group)
        self._source_zone = ImageDropZone(
            label_text="Dépose la photo à étalonner\nou clique pour la choisir",
            max_preview=self._settings.preview_max_size,
        )
        source_layout.addWidget(self._source_zone)
        splitter.addWidget(source_group)

        # Reference drop zone
        ref_group = QGroupBox("Référence")
        ref_layout = QVBoxLayout(ref_group)
        self._reference_zone = ImageDropZone(
            label_text="Dépose la photo dont tu veux le rendu\nou clique pour la choisir",
            max_preview=self._settings.preview_max_size,
        )
        ref_layout.addWidget(self._reference_zone)
        splitter.addWidget(ref_group)

        # Preview panel
        preview_group = QGroupBox("Aperçu")
        preview_layout = QVBoxLayout(preview_group)
        self._preview = PreviewPanel(title="")
        preview_layout.addWidget(self._preview)
        splitter.addWidget(preview_group)

        # Equal widths
        splitter.setSizes([350, 350, 350])

        # Images on top, correspondence editor below (resizable)
        self._main_splitter = QSplitter(Qt.Orientation.Vertical)
        self._main_splitter.setChildrenCollapsible(False)
        self._main_splitter.addWidget(splitter)
        self._corr_group = self._build_correspondence_panel()
        self._main_splitter.addWidget(self._corr_group)

        # ── Adjustments and finishing tools, in tabs ─────────────────
        self._bottom_tabs = QTabWidget()
        self._bottom_tabs.setObjectName("bottomTabs")
        self._adjustments = AdjustmentsPanel()
        self._bottom_tabs.addTab(_scrolling(self._adjustments), "Ajustements")
        self._finishing_panel = FinishingPanel()
        self._bottom_tabs.addTab(_scrolling(self._finishing_panel), "Finition")
        self._bottom_tabs.setTabToolTip(
            1, "Roues couleur, courbe de luminosité, réglages par couleur (après le transfert)"
        )
        self._main_splitter.addWidget(self._bottom_tabs)
        self._main_splitter.setSizes([300, 360, 250])

        # Each section under the images folds down to its header
        self._corr_section = SplitterSection(
            self._main_splitter,
            self._corr_group,
            self._corr_body,
            self._corr_collapse_btn,
            self._corr_header_height,
        )
        self._tabs_collapse_btn = collapse_button(
            "Replier ou déplier les ajustements et la finition"
        )
        self._bottom_tabs.setCornerWidget(self._tabs_collapse_btn, Qt.Corner.TopRightCorner)
        tab_pages = self._bottom_tabs.findChild(QStackedWidget)
        assert tab_pages is not None
        self._tabs_section = SplitterSection(
            self._main_splitter,
            self._bottom_tabs,
            tab_pages,
            self._tabs_collapse_btn,
            lambda: self._bottom_tabs.tabBar().sizeHint().height(),
        )
        # Choosing a tab opens the section it belongs to
        self._bottom_tabs.tabBarClicked.connect(lambda _: self._tabs_section.set_collapsed(False))

        # Source and preview show the same area when one of them is zoomed
        self._source_zone.view.view_changed.connect(self._preview.view.set_view)
        self._preview.view.view_changed.connect(self._source_zone.view.set_view)
        self._mode_hint = self._build_mode_hint()
        root_layout.addWidget(self._mode_hint)
        self._source_hint = self._build_source_hint()
        root_layout.addWidget(self._source_hint)
        root_layout.addWidget(self._main_splitter, stretch=1)

        # ── Middle: Controls (Algorithm + LUT size + Export button) ─
        # Selectors on the left, actions on the right; on two rows when narrow
        self._controls_row = ResponsiveRow(spacing=12)
        controls_layout = self._controls_row.left
        actions_layout = self._controls_row.right
        # Settings of the look method, on their own row (the bottom row is full)
        look_layout = QHBoxLayout()
        look_layout.setSpacing(12)

        # Algorithm selector
        algo_label = QLabel("Méthode :")
        algo_label.setObjectName("controlLabel")
        controls_layout.addWidget(algo_label)

        self._algo_combo = QComboBox()
        self._algo_combo.setObjectName("algoCombo")
        for method_key, method_name in METHOD_LABELS.items():
            self._algo_combo.addItem(method_name, userData=method_key)
        default_algo_idx = self._algo_combo.findData(self._settings.color_transfer_method)
        if default_algo_idx >= 0:
            self._algo_combo.setCurrentIndex(default_algo_idx)
        _make_flexible(self._algo_combo, min_chars=14, max_width=420)
        controls_layout.addWidget(self._algo_combo, stretch=200)

        # Separation of the look method (hidden for the other methods)
        separation_tooltip = (
            "Écarte les couleurs proches du gris vers les couleurs de la référence.\n"
            "0 : seulement la dominante de chaque ton. 1 : ce que montre la référence. "
            "Au-delà : accentué."
        )
        self._separation_label = QLabel("Séparation :")
        self._separation_label.setObjectName("controlLabel")
        self._separation_label.setToolTip(separation_tooltip)
        look_layout.addWidget(self._separation_label)
        self._separation_slider = QSlider(Qt.Orientation.Horizontal)
        self._separation_slider.setObjectName("separationSlider")
        self._separation_slider.setRange(
            round(SEPARATION_RANGE[0] * _SEPARATION_STEPS),
            round(SEPARATION_RANGE[1] * _SEPARATION_STEPS),
        )
        self._separation_slider.setValue(_SEPARATION_STEPS)
        self._separation_slider.setMinimumWidth(70)
        self._separation_slider.setMaximumWidth(140)
        self._separation_slider.setToolTip(separation_tooltip)
        look_layout.addWidget(self._separation_slider)
        self._separation_value = QLabel()
        self._separation_value.setObjectName("adjustValue")
        self._separation_value.setMinimumWidth(36)
        look_layout.addWidget(self._separation_value)
        self._refresh_separation_label()

        # Locality of the look method: how far a colour may be moved
        locality_tooltip = (
            "Limite de combien chaque couleur peut être déplacée.\n"
            "0 % : le rendu va jusqu'au bout vers la référence, quitte à donner à ton sujet\n"
            "les couleurs du sujet de la référence (un ciel qui prend la couleur d'une pelouse).\n"
            "Plus haut : ta photo garde ses couleurs et sa luminosité propres et ne prend\n"
            "de la référence que les écarts modérés. À monter quand le rendu déforme le sujet."
        )
        self._locality_label = QLabel("Fidélité à ma photo :")
        self._locality_label.setObjectName("controlLabel")
        self._locality_label.setToolTip(locality_tooltip)
        look_layout.addWidget(self._locality_label)
        self._locality_slider = QSlider(Qt.Orientation.Horizontal)
        self._locality_slider.setObjectName("localitySlider")
        self._locality_slider.setRange(
            round(LOCALITY_RANGE[0] * _LOCALITY_STEPS), round(LOCALITY_RANGE[1] * _LOCALITY_STEPS)
        )
        self._locality_slider.setValue(0)
        self._locality_slider.setMinimumWidth(70)
        self._locality_slider.setMaximumWidth(140)
        self._locality_slider.setToolTip(locality_tooltip)
        look_layout.addWidget(self._locality_slider)
        self._locality_value = QLabel()
        self._locality_value.setObjectName("adjustValue")
        self._locality_value.setMinimumWidth(40)
        look_layout.addWidget(self._locality_value)
        self._refresh_locality_label()

        # Corrections the pair asks for, measured, each accepted by hand
        self._auto_btn = QPushButton("Auto…")
        self._auto_btn.setObjectName("autoButton")
        self._auto_btn.setToolTip(
            "Analyse la paire et propose des corrections justifiées, chacune avec sa raison :\n"
            "Fidélité quand le rendu copie le sujet de la référence, intensité luminance\n"
            "quand il écrête, protection de la peau, mode Ambiance pour une référence\n"
            "d'une seule couleur. Rien ne s'applique sans ton accord."
        )
        self._auto_btn.clicked.connect(self._run_auto)
        look_layout.addWidget(self._auto_btn)

        # What the look method reads in the reference (hidden for other methods).
        # The menu is popped up by hand, like the import menu (Qt font warning).
        self._focus_btn = QPushButton("Référence ▾")  # the history does not exist yet
        self._focus_btn.setObjectName("focusButton")
        self._focus_btn.setToolTip(
            "Choisir les zones de la référence dont le rendu s'inspire :\n"
            "ignorer un cadre ou un sujet hors propos, privilégier un ciel…"
        )
        self._focus_menu = QMenu(self)
        self._focus_btn.clicked.connect(self._open_focus_menu)
        look_layout.addWidget(self._focus_btn)

        # Recipes of the look method (the zones method has its own toolbar)
        self._look_recipe_btn = QPushButton("Recette ▾")
        self._look_recipe_btn.setObjectName("lookRecipeButton")
        self._look_recipe_btn.setToolTip(
            "Appliquer la réponse de ton IA ou une recette enregistrée, ou enregistrer "
            "les réglages actuels du mode Rendu"
        )
        self._look_recipe_menu = QMenu(self)
        self._look_pack_action = self._look_recipe_menu.addAction("Préparer pour mon IA…")
        self._look_recipe_menu.addSeparator()
        self._look_paste_action = self._look_recipe_menu.addAction("Coller la réponse de l'IA…")
        self._look_open_action = self._look_recipe_menu.addAction("Ouvrir une recette (.szl)…")
        self._look_save_action = self._look_recipe_menu.addAction("Enregistrer la recette…")
        self._look_recipe_btn.clicked.connect(
            lambda: self._look_recipe_menu.popup(
                self._look_recipe_btn.mapToGlobal(self._look_recipe_btn.rect().topLeft())
            )
        )
        look_layout.addWidget(self._look_recipe_btn)

        # LUT size selector
        size_label = QLabel("Taille :")
        size_label.setObjectName("controlLabel")
        controls_layout.addWidget(size_label)

        self._size_combo = QComboBox()
        self._size_combo.setObjectName("lutSizeCombo")
        for size in sorted(VALID_LUT_SIZES):
            label = f"{size}  ({size**3:,} points)"
            self._size_combo.addItem(label, userData=size)
        # Set default from settings
        default_idx = self._size_combo.findData(self._settings.lut_default_size)
        if default_idx >= 0:
            self._size_combo.setCurrentIndex(default_idx)
        _make_flexible(self._size_combo, min_chars=4, max_width=190)
        controls_layout.addWidget(self._size_combo, stretch=100)

        # Colour space the exported .cube is made for; the preview applies it there too
        space_label = QLabel("Espace du .cube :")
        space_label.setObjectName("controlLabel")
        controls_layout.addWidget(space_label)
        self._space_combo = QComboBox()
        self._space_combo.setObjectName("cubeSpaceCombo")
        for space in CUBE_SPACES:
            self._space_combo.addItem(space.label, userData=space.key)
        space_tooltip = (
            "L'espace couleur dans lequel le .cube sera appliqué : le même que celui\n"
            "choisi dans ton logiciel (fenêtre de profil de Camera Raw / Lightroom,\n"
            "espace de la timeline dans Resolve).\n"
            "L'aperçu applique la LUT dans cet espace, puis l'affiche en sRGB : un\n"
            "espace plus large garde des couleurs vives que l'écran ne montre pas toutes."
        )
        space_label.setToolTip(space_tooltip)
        self._space_combo.setToolTip(space_tooltip)
        _make_flexible(self._space_combo, min_chars=6, max_width=190)
        controls_layout.addWidget(self._space_combo, stretch=100)

        controls_layout.addStretch(1)

        # Undo / redo (correspondences and sliders)
        self._undo_btn = QPushButton("↶ Annuler")
        self._undo_btn.setObjectName("undoButton")
        self._undo_btn.setToolTip("Annuler la dernière modification (Ctrl+Z)")
        actions_layout.addWidget(self._undo_btn)
        self._redo_btn = QPushButton("↷ Rétablir")
        self._redo_btn.setObjectName("redoButton")
        self._redo_btn.setToolTip("Rétablir la modification annulée (Ctrl+Y)")
        actions_layout.addWidget(self._redo_btn)

        # Clear button
        self._clear_btn = QPushButton("Tout effacer")
        self._clear_btn.setObjectName("clearButton")
        actions_layout.addWidget(self._clear_btn)

        # Export button (.cube)
        self._export_btn = QPushButton("Exporter le .cube")
        self._export_btn.setObjectName("exportButton")
        self._export_btn.setEnabled(False)
        self._export_btn.setToolTip("Exporter le fichier 3D LUT (.cube)")
        actions_layout.addWidget(self._export_btn)

        self._export_profile_btn = QPushButton("Profil…")
        self._export_profile_btn.setObjectName("exportProfileButton")
        self._export_profile_btn.setEnabled(False)
        self._export_profile_btn.setToolTip(
            "Enregistrer ce rendu comme profil Lightroom / Camera Raw (.xmp),\n"
            "sans passer par la fenêtre « Créer un profil » de Camera Raw."
        )
        actions_layout.addWidget(self._export_profile_btn)

        self._export_image_btn = QPushButton("Exporter l'image…")
        self._export_image_btn.setObjectName("exportImageButton")
        self._export_image_btn.setEnabled(False)
        self._export_image_btn.setToolTip(
            "Enregistrer la photo source avec ce rendu, en pleine résolution :\n"
            "exactement ce que montre l'aperçu, sans dépendre d'un autre logiciel."
        )
        actions_layout.addWidget(self._export_image_btn)

        look_layout.addStretch()
        root_layout.addLayout(look_layout)
        root_layout.addWidget(self._controls_row)

        # ── Bottom: Progress bar ─────────────────────────────────────
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setObjectName("mainProgressBar")
        # Hidden when idle, without the rows above moving
        policy = self._progress_bar.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self._progress_bar.setSizePolicy(policy)
        self._set_progress(0)
        root_layout.addWidget(self._progress_bar)

        # Status bar
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._appearance_btn = QToolButton()
        self._appearance_btn.setText("Apparence ▾")
        self._appearance_btn.setObjectName("appearanceButton")
        self._appearance_btn.setToolTip("Thème de l'application et fond des images")
        self._appearance_btn.clicked.connect(self._open_appearance_menu)
        self._status_bar.addPermanentWidget(self._appearance_btn)
        self._status_bar.setSizeGripEnabled(False)
        for view in self._image_views():
            view.backdrop_chosen.connect(self._set_image_backdrop)
        self._set_image_backdrop(self._preferences.get(IMAGE_BACKDROP, DEFAULT_BACKDROP))
        self._status_bar.showMessage(
            "Dépose une image source et une image de référence pour commencer."
        )

    def paste_image(self) -> None:
        """Ctrl+V: the clipboard's picture goes to the zone under the pointer.

        Away from both zones it goes to the first empty one, source first,
        and replaces the source when both are filled.
        """
        zones = (self._source_zone, self._reference_zone)
        pointer = QCursor.pos()
        target = next(
            (zone for zone in zones if zone.rect().contains(zone.mapFromGlobal(pointer))), None
        )
        if target is None:
            target = next((zone for zone in zones if not zone.has_image), self._source_zone)
        target.paste_from_clipboard()

    def _set_progress(self, percent: int) -> None:
        """Show the progress of a running task; the bar disappears at 0 and at 100."""
        self._progress_bar.setValue(percent)
        self._progress_bar.setVisible(0 < percent < 100)

    # ── Appearance: theme and image backdrop ─────────────────────────────

    def _image_views(self) -> list[ImageView]:
        return [self._source_zone.view, self._reference_zone.view, self._preview.view]

    def _set_image_backdrop(self, key: str) -> None:
        """Put the same grey behind the three images, and remember it."""
        for view in self._image_views():
            view.set_backdrop(key)
        self._preferences.set(IMAGE_BACKDROP, self._source_zone.view.backdrop)

    def _set_theme(self, key: str) -> None:
        app = QApplication.instance()
        if isinstance(app, QApplication) and apply_theme(app, key) is not None:
            self._preferences.set(THEME, key)

    def _appearance_menu(self) -> QMenu:
        """Themes found on disk, then the greys behind the images."""
        menu = QMenu(self)
        title = menu.addAction("Thème")
        title.setEnabled(False)
        current = self._preferences.get(THEME, self._settings.app_theme)
        try:
            themes = available_themes()
        except ValueError:
            themes = {}
        if current not in themes:
            current = DEFAULT_THEME
        for key, theme in themes.items():
            action = menu.addAction(theme.name)
            action.setCheckable(True)
            action.setChecked(key == current)
            action.setData(key)
            action.triggered.connect(lambda _checked=False, k=key: self._set_theme(k))
        menu.addSeparator()
        add_backdrop_actions(menu, self._source_zone.view.backdrop, self._set_image_backdrop)
        return menu

    def _open_appearance_menu(self) -> None:
        # Popped up by hand, like the other menus (Qt font warning with setMenu)
        menu = self._appearance_menu()
        height = menu.sizeHint().height()
        menu.exec(
            self._appearance_btn.mapToGlobal(self._appearance_btn.rect().topLeft())
            - QPoint(0, height)
        )

    def _build_correspondence_panel(self) -> QGroupBox:
        """Correspondence editor: toolbar, conflict banner, view and inspector."""
        group = QGroupBox("Correspondances entre zones")
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        self._zones_row = ResponsiveRow(spacing=8)
        toolbar = self._zones_row.left
        zone_actions = self._zones_row.right
        self._corr_collapse_btn = collapse_button("Replier ou déplier les correspondances")
        toolbar.addWidget(self._corr_collapse_btn)
        zones_label = QLabel("Zones :")
        zones_label.setObjectName("controlLabel")
        toolbar.addWidget(zones_label)
        self._zone_count_spin = QSpinBox()
        self._zone_count_spin.setObjectName("zoneCountSpin")
        self._zone_count_spin.setRange(MIN_ZONE_COUNT, MAX_ZONE_COUNT)
        self._zone_count_spin.setValue(DEFAULT_ZONE_COUNT)
        self._zone_count_spin.setKeyboardTracking(False)
        self._zone_count_spin.setToolTip(
            "Nombre de zones de couleur par image.\n"
            "Plus de zones = réglage plus fin, mais plus de liens à vérifier.\n"
            "Changer ce nombre relance l'analyse."
        )
        toolbar.addWidget(self._zone_count_spin)

        tau_tooltip = (
            "Comment les zones se fondent entre elles dans la LUT.\n"
            "À gauche : chaque zone garde nettement sa propre couleur.\n"
            "À droite : transitions plus douces entre zones voisines."
        )
        tau_label = QLabel("Transitions :")
        tau_label.setObjectName("controlLabel")
        tau_label.setToolTip(tau_tooltip)
        toolbar.addWidget(tau_label)
        self._tau_slider = QSlider(Qt.Orientation.Horizontal)
        self._tau_slider.setObjectName("tauSlider")
        self._tau_slider.setRange(25, 300)
        self._tau_slider.setValue(round(ZoneBakeParams().tau * _TAU_STEPS))
        self._tau_slider.setMinimumWidth(70)
        self._tau_slider.setMaximumWidth(160)
        self._tau_slider.setToolTip(tau_tooltip)
        toolbar.addWidget(self._tau_slider)
        self._tau_value = QLabel()
        self._tau_value.setObjectName("adjustValue")
        self._tau_value.setMinimumWidth(36)
        toolbar.addWidget(self._tau_value)
        self._refresh_tau_label()

        toolbar.addStretch()

        # Bridge with the user's own AI (no network: files and clipboard only)
        self._ai_pack_btn = QPushButton("Préparer pour mon IA…")
        self._ai_pack_btn.setObjectName("aiPackButton")
        self._ai_pack_btn.setToolTip(
            "Crée un dossier à donner à ton IA (Claude, ChatGPT, Gemini…) :\n"
            "les zones en images, leurs mesures et le prompt à coller.\n"
            "Son conseil revient ensuite par « Importer »."
        )
        zone_actions.addWidget(self._ai_pack_btn)

        self._import_btn = QPushButton("Importer ▾")
        self._import_btn.setObjectName("importRecipeButton")
        self._import_btn.setToolTip("Appliquer la réponse de ton IA ou une recette enregistrée")
        # Popped up by hand: QPushButton.setMenu() makes Qt warn about a
        # negative point size with the stylesheet (fonts are sized in px).
        self._import_menu = QMenu(self)
        self._paste_action = self._import_menu.addAction("Coller la réponse de l'IA…")
        self._open_recipe_action = self._import_menu.addAction("Ouvrir une recette (.szl)…")
        self._import_btn.clicked.connect(
            lambda: self._import_menu.popup(
                self._import_btn.mapToGlobal(self._import_btn.rect().bottomLeft())
            )
        )
        zone_actions.addWidget(self._import_btn)

        self._export_recipe_btn = QPushButton("Exporter la recette…")
        self._export_recipe_btn.setObjectName("exportRecipeButton")
        self._export_recipe_btn.setToolTip(
            "Enregistre tes correspondances et réglages dans un fichier .szl\n"
            "(pour les reprendre plus tard ou les partager)."
        )
        zone_actions.addWidget(self._export_recipe_btn)

        self._all_auto_btn = QPushButton("Tout remettre en auto")
        self._all_auto_btn.setObjectName("allAutoButton")
        self._all_auto_btn.setToolTip("Revenir à l'appariement automatique pour toutes les zones")
        zone_actions.addWidget(self._all_auto_btn)
        layout.addWidget(self._zones_row)

        # Everything under the toolbar disappears when the section is folded
        self._corr_body = QWidget()
        body_layout = QVBoxLayout(self._corr_body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(6)

        self._conflict_banner = QLabel()
        self._conflict_banner.setObjectName("conflictBanner")
        self._conflict_banner.setWordWrap(True)
        self._conflict_banner.hide()
        body_layout.addWidget(self._conflict_banner)

        body = QHBoxLayout()
        body.setSpacing(8)
        self._corr_view = CorrespondenceView()
        self._corr_view.clear(_IDLE_MESSAGE)
        view_scroll = QScrollArea()
        view_scroll.setObjectName("correspondenceScroll")
        view_scroll.setWidgetResizable(True)
        view_scroll.setFrameShape(QFrame.Shape.NoFrame)
        view_scroll.setWidget(self._corr_view)
        body.addWidget(view_scroll, stretch=1)

        self._inspector = ZoneInspector()
        inspector_scroll = QScrollArea()
        inspector_scroll.setObjectName("inspectorScroll")
        inspector_scroll.setWidgetResizable(True)
        inspector_scroll.setFrameShape(QFrame.Shape.NoFrame)
        inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inspector_scroll.setWidget(self._inspector)
        inspector_scroll.setFixedWidth(370)
        body.addWidget(inspector_scroll)
        body_layout.addLayout(body, stretch=1)
        layout.addWidget(self._corr_body, stretch=1)
        return group

    def _corr_header_height(self) -> int:
        """Height of the correspondence section once folded (title and toolbar)."""
        layout = self._corr_group.layout()
        assert layout is not None
        layout.activate()
        return self._corr_group.minimumSizeHint().height()

    # ── Signal wiring ────────────────────────────────────────────────────

    def _connect_signals(self) -> None:
        """Wire up all signal-slot connections."""
        # Image loading → auto-preview
        self._source_zone.image_loaded.connect(self._on_image_changed)
        # Before _on_image_changed: the focus of the previous reference must be
        # dropped before the preview of the new one starts
        self._reference_zone.image_loaded.connect(self._on_reference_loaded)
        self._reference_zone.image_loaded.connect(self._on_image_changed)

        # Image cleared
        self._source_zone.image_cleared.connect(self._on_image_cleared)
        self._reference_zone.image_cleared.connect(self._on_image_cleared)

        # Buttons
        self._export_btn.clicked.connect(self._on_export_clicked)
        self._export_profile_btn.clicked.connect(self._on_export_profile_clicked)
        self._export_image_btn.clicked.connect(self._on_export_image_clicked)
        self._source_zone.image_loaded.connect(self._update_source_hint)
        self._source_zone.image_cleared.connect(self._update_source_hint)
        self._clear_btn.clicked.connect(self._on_clear_all)

        # Algorithm or LUT size changed → the previewed grid changes too
        self._algo_combo.currentIndexChanged.connect(self._on_algo_changed)
        self._size_combo.currentIndexChanged.connect(self._on_size_changed)
        self._space_combo.currentIndexChanged.connect(self._on_size_changed)
        self._space_combo.currentIndexChanged.connect(self._update_source_hint)

        # Slider moved (debounced by the panel) → rebuild the grid
        self._adjustments.params_changed.connect(self._on_params_changed)
        self._finishing_panel.finishing_changed.connect(self._on_finishing_changed)

        # Correspondence editor
        self._corr_view.table_changed.connect(self._on_table_edited)
        self._corr_view.zone_selected.connect(self._on_zone_selected)
        self._corr_view.zone_hovered.connect(self._on_zone_hovered)
        self._inspector.link_changed.connect(self._on_link_edited)
        self._zone_count_spin.valueChanged.connect(self._on_zone_count_changed)
        self._tau_slider.valueChanged.connect(self._on_tau_changed)
        self._separation_slider.valueChanged.connect(self._on_separation_changed)
        self._locality_slider.valueChanged.connect(self._on_locality_changed)
        self._look_pack_action.triggered.connect(self._on_prepare_look_pack)
        self._look_paste_action.triggered.connect(self._on_paste_recipe)
        self._look_open_action.triggered.connect(self._on_open_recipe)
        self._look_save_action.triggered.connect(self._on_export_recipe)
        self._all_auto_btn.clicked.connect(self._on_all_auto)
        self._ai_pack_btn.clicked.connect(self._on_prepare_ai_pack)
        self._paste_action.triggered.connect(self._on_paste_recipe)
        self._open_recipe_action.triggered.connect(self._on_open_recipe)
        self._export_recipe_btn.clicked.connect(self._on_export_recipe)

        # Undo / redo
        self._undo_btn.clicked.connect(self.undo)
        self._redo_btn.clicked.connect(self.redo)
        QShortcut(QKeySequence.StandardKey.Undo, self, self.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, self.redo)
        QShortcut(QKeySequence("Ctrl+Y"), self, self.redo)
        QShortcut(QKeySequence.StandardKey.Paste, self, self.paste_image)
        for zone in (self._source_zone, self._reference_zone):
            zone.load_failed.connect(self._status_bar.showMessage)

    # ── Slots ────────────────────────────────────────────────────────────

    def _on_algo_changed(self, _index: int) -> None:
        """Called when the user changes the algorithm."""
        method = str(self._algo_combo.currentData())
        if method == self._current_method:
            return
        if not self._confirm_discard_edits("Changer de méthode"):
            self._algo_combo.blockSignals(True)
            self._algo_combo.setCurrentIndex(self._algo_combo.findData(self._current_method))
            self._algo_combo.blockSignals(False)
            return
        self._current_method = method
        self._look_diagnostics = None
        self._drop_zone_editor()
        self._update_zone_panel_visibility()
        self._update_mode_hint()
        self._refresh_preview_if_ready()

    def _on_size_changed(self, _index: int) -> None:
        """Called when the user changes the LUT size."""
        self._refresh_preview_if_ready()

    def _on_params_changed(self, params: Any) -> None:
        """Called (debounced) when an adjustment slider moves."""
        changed = self._history.push(replace(self._history.current, params=params), "params")
        self._update_undo_buttons()
        if changed:
            self._refresh_preview_if_ready()

    def _on_finishing_changed(self, finishing: Any, merge_key: str) -> None:
        """Called on every finishing edit (the preview refresh is debounced)."""
        state = replace(self._history.current, finishing=finishing)
        if self._history.push(state, merge_key or None):
            self._edit_timer.start()
        self._update_undo_buttons()

    def _on_image_changed(self, _image: Any) -> None:
        """Called when either source or reference image is loaded."""
        self._model_cache = None
        self._look_diagnostics = None
        self._mode_hint_dismissed = False
        self._drop_zone_editor()
        self._update_export_button_state()
        self._refresh_preview_if_ready()

    def _on_image_cleared(self) -> None:
        """Called when an image is removed."""
        self._look_diagnostics = None
        if not self._reference_zone.has_image:
            self._drop_focus()
        self._update_mode_hint()
        self._model_cache = None
        self._drop_zone_editor()
        self._update_export_button_state()
        self._preview.clear()
        self._set_progress(0)

    def _on_clear_all(self) -> None:
        """Clear both images and the preview."""
        self._source_zone.clear_image()
        self._reference_zone.clear_image()
        self._preview.clear()
        self._set_progress(0)
        self._status_bar.showMessage("Tout est effacé.")

    def _on_export_clicked(self) -> None:
        """Open a save dialog and start the .cube export worker."""
        if not self._source_zone.has_image or not self._reference_zone.has_image:
            return

        # Determine default filename
        default_name = "stealzalut_export.cube"
        if self._source_zone.image_path and self._reference_zone.image_path:
            src_stem = self._source_zone.image_path.stem
            ref_stem = self._reference_zone.image_path.stem
            default_name = f"{src_stem}_x_{ref_stem}{self._cube_suffix()}.cube"

        default_dir = str(self._settings.lut_output_dir)
        default_path = str(Path(default_dir) / default_name)

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export 3D LUT (.cube)",
            default_path,
            "Cube LUT (*.cube)",
        )
        if not path:
            return

        self._run_export(Path(path))

    def _on_export_profile_clicked(self) -> None:
        """Open a save dialog and export the look as a Camera Raw profile (.xmp)."""
        if not self._source_zone.has_image or not self._reference_zone.has_image:
            return
        space = self._cube_space()
        if space.key not in PROFILE_SPACES:
            QMessageBox.information(
                self,
                "Profil Camera Raw",
                f"Un profil ne peut pas encore être écrit en {space.label}. Choisis "
                "<b>Display P3</b> (ou sRGB) dans « Espace du .cube », puis recommence.",
            )
            return
        name = "StealZaLut"
        if self._source_zone.image_path and self._reference_zone.image_path:
            name = f"{self._source_zone.image_path.stem} x {self._reference_zone.image_path.stem}"
        folder = camera_raw_settings_dir() or Path(self._settings.lut_output_dir)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Exporter le profil Camera Raw (.xmp)",
            str(folder / f"{name}.xmp"),
            "Profil Camera Raw (*.xmp)",
        )
        if not path:
            return
        self._run_export(Path(path))

    def _on_export_image_clicked(self) -> None:
        """Save the source graded at full resolution (what the preview shows)."""
        source, reference = self._source_zone.image_rgb, self._reference_zone.image_rgb
        if source is None or reference is None:
            return
        raw_model = self._cached_model(source, reference, self._method_key())
        if raw_model is None:
            QMessageBox.information(
                self,
                "Rendu pas encore prêt",
                "Attends que l'aperçu soit calculé, puis réessaie.",
            )
            return
        default = Path(self._settings.lut_output_dir) / f"{self._base_name()}.jpg"
        path, chosen = QFileDialog.getSaveFileName(
            self,
            "Exporter l'image",
            str(default),
            "JPEG (*.jpg);;TIFF (*.tif);;PNG (*.png)",
        )
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() not in (".jpg", ".jpeg", ".tif", ".tiff", ".png"):
            target = target.with_suffix({"T": ".tif", "P": ".png"}.get(chosen[:1], ".jpg"))
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            lut_size: int = self._size_combo.currentData()
            result = build_grid(
                self._effective_model(raw_model),
                lut_size,
                self._adjustments.params(),
                self._history.current.finishing,
                self._cube_space(),
            )
            pixels, pixel_space = source_pixels(source)
            graded = render_lut(pixels, pixel_space, result.grid, lut_size, self._cube_space())
            graded = add_halation(graded, self._history.current.finishing.halo)
            options = [cv2.IMWRITE_JPEG_QUALITY, 95] if target.suffix.lower() in _JPEG else []
            ok, data = cv2.imencode(
                target.suffix.lower(), cv2.cvtColor(graded, cv2.COLOR_RGB2BGR), options
            )
            if not ok:
                raise OSError(f"encodage {target.suffix} impossible")
            target.write_bytes(data.tobytes())
        except OSError as exc:
            QMessageBox.critical(self, "Image non enregistrée", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._status_bar.showMessage(f"Image enregistrée : {target}")

    # ── Source hint: what a RAW source looks like here, and how far to trust it ──

    def _build_source_hint(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("modeHintBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 6, 6, 6)
        texts = QVBoxLayout()
        texts.setSpacing(4)
        self._source_hint_label = QLabel()
        self._source_hint_label.setObjectName("modeHintLabel")
        self._source_hint_label.setWordWrap(True)
        texts.addWidget(self._source_hint_label)
        # What to enter in Camera Raw for the .cube of this source
        self._host_hint_label = QLabel()
        self._host_hint_label.setObjectName("hostHintLabel")
        self._host_hint_label.setTextFormat(Qt.TextFormat.RichText)
        self._host_hint_label.setWordWrap(True)
        self._host_hint_label.setToolTip(_CAMERA_RAW_DETAIL)
        texts.addWidget(self._host_hint_label)
        layout.addLayout(texts, stretch=1)
        close = QToolButton()
        close.setText("×")
        close.setObjectName("modeHintClose")
        close.setToolTip("Masquer")
        close.clicked.connect(bar.hide)
        layout.addWidget(close)
        bar.hide()
        return bar

    def _update_source_hint(self, _image: Any = None) -> None:
        path = self._source_zone.image_path
        is_raw = (
            self._source_zone.has_image
            and path is not None
            and path.suffix.lower() in RAW_EXTENSIONS
        )
        rendering = getattr(self._source_zone.image_rgb, "rendering", RENDERING_FILE)
        if is_raw:
            hint, detail = {
                RENDERING_ADOBE_PROFILE: (_RAW_ADOBE_HINT, _RAW_ADOBE_DETAIL),
                RENDERING_NEUTRAL_RAW: (_RAW_DEVELOPED_HINT, _RAW_DEVELOPED_DETAIL),
            }.get(rendering, (_RAW_PREVIEW_HINT, _RAW_PREVIEW_DETAIL))
            self._source_hint_label.setText(hint)
            self._source_hint_label.setToolTip(detail)
            wide = getattr(self._source_zone.image_rgb, "native", None) is not None
            self._host_hint_label.setText(camera_raw_profile_settings(self._cube_space(), wide))
        self._source_hint.setVisible(is_raw)

    # ── Correspondence editor ────────────────────────────────────────────

    def _on_table_edited(self, table: CorrespondenceTable, merge_key: str = "") -> None:
        """A table edit from the view or the inspector."""
        if self._zone_model is None:
            return
        state = replace(self._history.current, table=table)
        if self._history.push(state, merge_key or None):
            self._show_editor_state()
            self._edit_timer.start()
        self._update_undo_buttons()

    def _on_link_edited(self, link: Link, merge_key: str) -> None:
        table = self._history.current.table
        if table is not None:
            self._on_table_edited(table.with_link(link), merge_key)

    # ── Bridge with the user's AI and recipe files ───────────────────────

    def _on_prepare_ai_pack(self) -> None:
        """Write the analysis pack and copy the prompt to the clipboard."""
        model = self._zone_model
        source, reference = self._source_zone.image_rgb, self._reference_zone.image_rgb
        if model is None or source is None or reference is None:
            return
        destination = QFileDialog.getExistingDirectory(
            self, "Dossier où créer le pack pour ton IA", str(self._settings.lut_output_dir)
        )
        if not destination:
            return
        # With a render on screen the pack shows it, so the AI corrects it
        render = self._last_render if self._preview.image_rgb is not None else None
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            table = self._history.current.table or model.table
            folder = write_pack(
                Path(destination),
                self._base_name(),
                source,
                reference,
                model,
                self._zone_count,
                render,
                table,
            )
            measures = None if render is None else zone_measures(model, table, render)
        except OSError as exc:
            QMessageBox.critical(self, "Pack non créé", f"Impossible d'écrire le pack :\n{exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()

        QGuiApplication.clipboard().setText(build_prompt(model, measures))
        self._status_bar.showMessage(f"Pack pour ton IA créé : {folder}")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("Pack prêt pour ton IA")
        box.setText(f"Pack créé dans :\n{folder}\n(et une copie .zip à côté)")
        box.setInformativeText(
            "1. Ouvre ton IA (Claude, ChatGPT, Gemini…).\n"
            "2. Joins les images et analysis.json (ou le .zip) : les deux premières sont\n"
            "   tes photos telles quelles, et 7_current_render.jpg est ton rendu actuel,\n"
            "   pour que l'IA corrige ce que tu vois.\n"
            "3. Colle le prompt : il est déjà dans ton presse-papiers (copie dans PROMPT.md).\n"
            "4. Copie toute sa réponse, puis ici : Importer › Coller la réponse de l'IA."
        )
        open_btn = box.addButton("Ouvrir le dossier", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _on_prepare_look_pack(self) -> None:
        """Write the look pack (with the current render) and copy its prompt."""
        source, reference = self._source_zone.image_rgb, self._reference_zone.image_rgb
        render = self._last_render if self._preview.image_rgb is not None else None
        cache = self._model_cache
        model = None if cache is None else self._effective_model(cache[3])
        palette = self._reference_zones()
        pair_id = self._look_analysis_id()
        if (
            source is None
            or reference is None
            or render is None
            or palette is None
            or pair_id is None
            or not isinstance(model, LookTransferModel)
        ):
            QMessageBox.information(
                self,
                "Rendu pas encore prêt",
                "Charge une source et une référence et attends l'aperçu : le pack "
                "montre à ton IA le rendu actuel.",
            )
            return
        destination = QFileDialog.getExistingDirectory(
            self, "Dossier où créer le pack pour ton IA", str(self._settings.lut_output_dir)
        )
        if not destination:
            return
        state = self._history.current
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            folder, prompt = write_look_pack(
                Path(destination),
                self._base_name(),
                source,
                reference,
                render,
                palette,
                pair_id,
                state.separation,
                model.protect_vivid,
                state.focus,
                state.locality,
            )
        except OSError as exc:
            QMessageBox.critical(self, "Pack non créé", f"Impossible d'écrire le pack :\n{exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()

        QGuiApplication.clipboard().setText(prompt)
        self._status_bar.showMessage(f"Pack pour ton IA créé : {folder}")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("Pack prêt pour ton IA")
        box.setText(f"Pack créé dans :\n{folder}\n(et une copie .zip à côté)")
        box.setInformativeText(
            "1. Ouvre ton IA (Claude, ChatGPT, Gemini…).\n"
            "2. Joins les 5 images et analysis.json (ou le .zip) : la troisième image\n"
            "   est le rendu actuel, celui que l'IA doit comparer à la référence.\n"
            "3. Colle le prompt : il est déjà dans ton presse-papiers (copie dans PROMPT.md).\n"
            "4. Copie toute sa réponse, puis ici : Recette › Coller la réponse de l'IA.\n"
            "5. Pas encore ça ? Refais un pack : l'IA verra le nouveau rendu."
        )
        open_btn = box.addButton("Ouvrir le dossier", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _on_paste_recipe(self) -> None:
        if not self._require_zones():
            return
        dialog = PasteRecipeDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.recipe is not None:
            self.apply_recipe(dialog.recipe)

    def _on_open_recipe(self) -> None:
        if not self._require_zones():
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Ouvrir une recette",
            str(self._settings.lut_output_dir),
            f"Recette StealZaLut (*{RECIPE_SUFFIX});;JSON (*.json);;Tous les fichiers (*.*)",
        )
        if not path:
            return
        try:
            recipe = parse_recipe(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, RecipeError) as exc:
            QMessageBox.critical(self, "Recette illisible", str(exc))
            return
        self.apply_recipe(recipe)

    def _on_export_recipe(self) -> None:
        if self._current_method == "look":
            self._export_look_recipe()
            return
        model, table = self._zone_model, self._history.current.table
        if model is None or table is None:
            return
        default = Path(self._settings.lut_output_dir) / f"{self._base_name()}{RECIPE_SUFFIX}"
        path, _ = QFileDialog.getSaveFileName(
            self, "Exporter la recette", str(default), f"Recette StealZaLut (*{RECIPE_SUFFIX})"
        )
        if not path:
            return
        state = self._history.current
        data = recipe_to_dict(
            table,
            state.params,
            state.tau,
            model.analysis_id,
            self._zone_count,
            name=Path(path).stem,
            finishing=state.finishing,
        )
        try:
            Path(path).write_text(dump_recipe(data), encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "Recette non enregistrée", str(exc))
            return
        self._status_bar.showMessage(f"Recette enregistrée : {path}")

    def apply_recipe(self, recipe: Recipe, check_analysis: bool = True) -> bool:
        """Apply *recipe* to the current zones (one undo step).

        Returns:
            ``True`` if applied (or scheduled after a re-analysis).
        """
        if recipe.mode == "ambiance":
            return self._apply_ambiance_recipe(recipe)
        # In the look method a recipe without a mode sets what it can there
        if recipe.mode == "look" or (recipe.mode is None and self._current_method == "look"):
            return self._apply_look_recipe(recipe)
        model = self._zone_model
        if model is None:
            if self._current_method == "look":
                QMessageBox.information(
                    self,
                    "Recette pour la méthode Zones",
                    "Cette recette règle des correspondances entre zones : choisis la "
                    "méthode « Zones » pour l'appliquer.",
                )
            return False
        if check_analysis and recipe.analysis_id and recipe.analysis_id != model.analysis_id:
            choice = self._ask_other_analysis(recipe)
            if choice == "cancel":
                return False
            if choice == "recompute" and recipe.zone_count is not None:
                self._pending_recipe = recipe
                self._zone_count_spin.setValue(recipe.zone_count)
                if self._zone_count != recipe.zone_count:  # change refused
                    self._pending_recipe = None
                    return False
                return True
        try:
            table = apply_recipe(recipe, model.table, model.reference.ids)
        except RecipeError as exc:
            QMessageBox.critical(self, "Recette non applicable", str(exc))
            return False
        params, tau = apply_global(recipe, self._history.current.params, self._history.current.tau)
        # Only the finishing settings the recipe gives replace the current ones
        # (an AI sets saturation / vibrance, the user's wheels and curve stay)
        finishing = merge_finishing(recipe, self._history.current.finishing)
        separation = self._history.current.separation
        state = EditState(table, params, tau, finishing, separation)
        if self._history.push(state):
            self._restore(state)
        title = f"« {recipe.name} »" if recipe.name else "importée"
        note = f"Recette {title} appliquée : {len(recipe.links)} zone(s) réglée(s)."
        boosts = [
            f"{label} {round(getattr(finishing, key) * 100):+d} %"
            for key, label in (("vibrance", "vibrance"), ("saturation", "saturation"))
            if key in recipe.finishing_keys and getattr(finishing, key) != 0.0
        ]
        if boosts and recipe.finishing_keys <= {"saturation", "vibrance"}:
            note += f" Finition : {', '.join(boosts)}."

        # Doses multiply: a recipe cautious everywhere barely changes anything
        areas = {zone.id: zone.area for zone in model.source.zones}
        dose = colour_dose(table, params, areas)
        if dose < LOW_COLOUR_DOSE and self._ask_low_dose(dose, table, params):
            full_table, full_params = full_dose(table, params)
            boosted = EditState(full_table, full_params, tau, finishing, separation)
            if self._history.push(boosted):  # its own undo step: Ctrl+Z = recipe dose
                self._restore(boosted)
            note += " Dosée à 100 % (Ctrl+Z pour revenir au dosage de la recette)."

        # Shown now and again when the re-baked preview arrives (not overwritten by it)
        self._status_note = f"{note} {recipe.description}".strip()
        self._status_bar.showMessage(self._status_note)
        return True

    def _apply_ambiance_recipe(self, recipe: Recipe) -> bool:
        """A recipe asking for the ambiance mode: switch, then apply its settings."""
        self._algo_combo.setCurrentIndex(self._algo_combo.findData("ambiance"))
        if self._current_method != "ambiance":  # switch refused (hand-edited links)
            return False
        current = self._history.current
        params, tau = apply_global(recipe, current.params, current.tau)
        finishing = merge_finishing(recipe, current.finishing)
        state = EditState(None, params, tau, finishing, current.separation)
        if self._history.push(state):
            self._restore(state)
        title = f"« {recipe.name} »" if recipe.name else "importée"
        note = (
            f"Recette {title} appliquée en mode Ambiance : la référence est lue comme une "
            "dominante par tons, les couleurs vives de la photo sont gardées."
        )
        self._status_note = f"{note} {recipe.description}".strip()
        self._status_bar.showMessage(self._status_note)
        return True

    def _look_analysis_id(self) -> str | None:
        """Fingerprint of the pair, which the reference's zone ids depend on."""
        source, reference = self._source_zone.image_rgb, self._reference_zone.image_rgb
        if source is None or reference is None:
            return None
        return analysis_id(source, reference, DEFAULT_ZONE_COUNT)

    def _apply_look_recipe(self, recipe: Recipe) -> bool:
        """A recipe for the look method: switch to it, then apply its settings."""
        self._algo_combo.setCurrentIndex(self._algo_combo.findData("look"))
        if self._current_method != "look":  # switch refused (hand-edited links)
            return False
        current = self._history.current
        focus = current.focus
        notes: list[str] = []
        if recipe.focus:
            palette = self._reference_zones()
            if palette is None:
                QMessageBox.information(
                    self,
                    "Référence manquante",
                    "Charge d'abord une image de référence : la recette règle ses zones.",
                )
                return False
            if recipe.analysis_id and recipe.analysis_id != self._look_analysis_id():
                notes.append(
                    "Poids des zones de référence non repris : la recette a été écrite "
                    "pour d'autres images."
                )
            else:
                try:
                    focus = look_focus(recipe, palette.ids)
                except RecipeError as exc:
                    QMessageBox.critical(self, "Recette non applicable", str(exc))
                    return False
        params, tau = apply_global(recipe, current.params, current.tau)
        state = replace(
            current,
            table=None,
            params=params,
            tau=tau,
            finishing=merge_finishing(recipe, current.finishing),
            separation=current.separation if recipe.separation is None else recipe.separation,
            protect_vivid=(
                current.protect_vivid if recipe.protect_vivid is None else recipe.protect_vivid
            ),
            locality=current.locality if recipe.locality is None else recipe.locality,
            focus=focus,
        )
        if self._history.push(state):
            self._restore(state)
        title = f"« {recipe.name} »" if recipe.name else "importée"
        note = " ".join([f"Recette {title} appliquée en mode Rendu.", *notes])
        self._status_note = f"{note} {recipe.description}".strip()
        self._status_bar.showMessage(self._status_note)
        return True

    def _export_look_recipe(self) -> None:
        default = Path(self._settings.lut_output_dir) / f"{self._base_name()}{RECIPE_SUFFIX}"
        path, _ = QFileDialog.getSaveFileName(
            self, "Exporter la recette", str(default), f"Recette StealZaLut (*{RECIPE_SUFFIX})"
        )
        if not path:
            return
        state = self._history.current
        data = look_recipe_to_dict(
            state.params,
            state.separation,
            state.protect_vivid,
            state.focus,
            self._look_analysis_id(),
            name=Path(path).stem,
            finishing=state.finishing,
            locality=state.locality,
        )
        try:
            Path(path).write_text(dump_recipe(data), encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "Recette non enregistrée", str(exc))
            return
        self._status_bar.showMessage(f"Recette enregistrée : {path}")

    # ── Monochrome reference hint ────────────────────────────────────────

    def _build_mode_hint(self) -> QFrame:
        """Banner suggesting the ambiance mode for a one-colour reference."""
        bar = QFrame()
        bar.setObjectName("modeHintBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 6, 6, 6)
        self._mode_hint_label = QLabel()
        self._mode_hint_label.setObjectName("modeHintLabel")
        self._mode_hint_label.setWordWrap(True)
        layout.addWidget(self._mode_hint_label, stretch=1)
        self._mode_hint_btn = QPushButton("Passer en Ambiance")
        self._mode_hint_btn.setObjectName("modeHintButton")
        self._mode_hint_btn.clicked.connect(
            lambda: self._algo_combo.setCurrentIndex(self._algo_combo.findData("ambiance"))
        )
        layout.addWidget(self._mode_hint_btn)
        close = QToolButton()
        close.setText("×")
        close.setObjectName("modeHintClose")
        close.setToolTip("Masquer")
        close.clicked.connect(self._dismiss_mode_hint)
        layout.addWidget(close)
        bar.hide()
        return bar

    def _on_reference_loaded(self, image: Any) -> None:
        self._drop_focus()
        self._reference_colours = colour_stats(image)
        self._mode_hint_dismissed = False
        self._update_mode_hint()

    def _dismiss_mode_hint(self) -> None:
        self._mode_hint_dismissed = True
        self._update_mode_hint()

    def _look_hint_text(self) -> str:
        """The limit of the look method worth telling the user, if any."""
        diagnostics = self._look_diagnostics
        if diagnostics is None:
            return ""
        if diagnostics.low_colour:
            return "La photo a peu de couleurs : la séparation aura peu d'effet."
        if diagnostics.weak_bands:
            return (
                "La référence ne montre presque rien dans certains tons : "
                "ils gardent leurs couleurs."
            )
        return ""

    def _update_mode_hint(self) -> None:
        if self._current_method == "look":
            # The look method protects vivid colours itself: no ambiance hint,
            # only its own limits.
            text = self._look_hint_text()
            self._mode_hint_btn.hide()
            self._mode_hint_label.setText(text)
            self._mode_hint.setVisible(bool(text) and not self._mode_hint_dismissed)
            return
        self._mode_hint_btn.show()
        stats = self._reference_colours if self._reference_zone.has_image else None
        show = (
            stats is not None
            and stats.is_monochrome
            and self._current_method != "ambiance"
            and not self._mode_hint_dismissed
        )
        if show and stats is not None:
            self._mode_hint_label.setText(
                f"La référence est dominée par une seule couleur ({dominant_colour_name(stats.hue)}"
                "). Le mode Ambiance l'ajoute comme une dominante par tons et garde la couleur "
                "des néons, enseignes et lumières."
            )
        self._mode_hint.setVisible(show)

    def _ask_low_dose(self, dose: float, table: CorrespondenceTable, params: Any) -> bool:
        """Offer to raise a weak recipe to full dose; ``True`` = raise it."""
        unlocked = [link for link in table.links if not link.locked and link.targets]
        strengths = sorted({round(link.strength * 100) for link in unlocked})
        causes = [f"force par zone {', '.join(f'{s} %' for s in strengths)}"]
        if params.chroma_strength < 1.0:
            causes.append(f"intensité couleur {round(params.chroma_strength * 100)} %")
        if params.mix < 1.0:
            causes.append(f"mix {round(params.mix * 100)} %")
        if params.preserve_neutrals > 0.0:
            causes.append(
                f"préserver les neutres {round(params.preserve_neutrals * 100)} % "
                "(bride encore les tons peu saturés)"
            )
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Recette très peu dosée")
        box.setText(
            f"Avec cette recette, la couleur de la référence n'est appliquée qu'à "
            f"{round(dose * 100)} % en moyenne : ses réglages se multiplient\n"
            f"({' × '.join(causes)})."
        )
        box.setInformativeText(
            "« Doser à 100 % » garde les correspondances, les intentions et les zones "
            "protégées de la recette, et met les forces, l'intensité couleur et le mix à "
            "100 % (préserver les neutres à 0 %).\nCtrl+Z revient au dosage de la recette."
        )
        boost = box.addButton("Doser à 100 %", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Garder la recette", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(boost)
        box.exec()
        return box.clickedButton() is boost

    def _ask_other_analysis(self, recipe: Recipe) -> str:
        """``"apply"``, ``"recompute"`` or ``"cancel"`` for a recipe of other zones."""
        assert self._zone_model is not None
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Recette d'une autre analyse")
        text = (
            "Cette recette a été écrite pour d'autres zones "
            f"(analyse {recipe.analysis_id}, ici {self._zone_model.analysis_id}).\n"
            "Les numéros de zones ne désignent peut-être plus les mêmes choses."
        )
        recompute = None
        k = recipe.zone_count
        if k is not None and k != self._zone_count and MIN_ZONE_COUNT <= k <= MAX_ZONE_COUNT:
            text += f"\n\nElle a été faite avec {k} zones (ici {self._zone_count})."
            recompute = box.addButton(
                f"Recalculer avec {k} zones", QMessageBox.ButtonRole.AcceptRole
            )
        box.setText(text)
        apply_btn = box.addButton("Appliquer quand même", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        clicked = box.clickedButton()
        if recompute is not None and clicked is recompute:
            return "recompute"
        if clicked is apply_btn:
            return "apply"
        return "cancel"

    def _require_zones(self) -> bool:
        if self._current_method == "look" or self._zone_model is not None:
            return True
        QMessageBox.information(
            self,
            "Zones pas encore prêtes",
            "Choisis la méthode « Zones » et charge une source et une référence : "
            "la recette s'applique à leurs zones.",
        )
        return False

    def _update_ai_buttons(self) -> None:
        ready = self._zone_model is not None
        for button in (self._ai_pack_btn, self._import_btn, self._export_recipe_btn):
            button.setEnabled(ready)

    def _base_name(self) -> str:
        """``<source>_x_<reference>`` for default file names."""
        src, ref = self._source_zone.image_path, self._reference_zone.image_path
        if src is not None and ref is not None:
            return f"{src.stem}_x_{ref.stem}"
        return "stealzalut"

    def _on_all_auto(self) -> None:
        if self._zone_model is not None:
            self._on_table_edited(self._zone_model.table)

    def _on_zone_selected(self, _zone_id: int) -> None:
        self._refresh_inspector()

    def _on_zone_hovered(self, side: str, zone_id: int) -> None:
        """Highlight the hovered zone on the matching images."""
        model = self._zone_model
        source_mask = reference_mask = None
        if model is not None and zone_id:
            if side == SOURCE:
                source_mask = model.source.labels == zone_id
            else:
                reference_mask = model.reference.labels == zone_id
        self._source_zone.set_highlight(source_mask)
        self._preview.set_highlight(source_mask)
        self._reference_zone.set_highlight(reference_mask)

    def _on_zone_count_changed(self, value: int) -> None:
        if value == self._zone_count:
            return
        if not self._confirm_discard_edits("Changer le nombre de zones"):
            self._zone_count_spin.blockSignals(True)
            self._zone_count_spin.setValue(self._zone_count)
            self._zone_count_spin.blockSignals(False)
            return
        self._zone_count = value
        self._drop_zone_editor()
        self._refresh_preview_if_ready()

    def _on_tau_changed(self, _value: int) -> None:
        self._refresh_tau_label()
        if self._history.push(replace(self._history.current, tau=self._tau()), "tau"):
            self._update_conflicts()
            self._edit_timer.start()
        self._update_undo_buttons()

    def _on_separation_changed(self, _value: int) -> None:
        self._refresh_separation_label()
        state = replace(self._history.current, separation=self._separation())
        if self._history.push(state, "separation"):
            self._edit_timer.start()
        self._update_undo_buttons()

    def _on_locality_changed(self, _value: int) -> None:
        self._refresh_locality_label()
        state = replace(self._history.current, locality=self._locality())
        if self._history.push(state, "locality"):
            self._edit_timer.start()
        self._update_undo_buttons()

    # ── Auto: corrections measured on the pair ────────────────────────────

    def _auto_report(self) -> AutoReport | None:
        """Corrections for the current pair and settings, or ``None`` before a preview."""
        source, reference = self._source_zone.image_rgb, self._reference_zone.image_rgb
        if source is None or reference is None:
            return None
        raw = self._cached_model(source, reference, self._method_key())
        look = raw.look if isinstance(raw, ZoneTransferModel) else raw
        if not isinstance(look, LookTransferModel):
            return None
        state = self._history.current
        prepared = _prepare_model(state.tau, state.separation, state.protect_vivid, 0.0, look)
        assert isinstance(prepared, LookTransferModel)
        return suggest_corrections(
            source,
            reference,
            prepared,
            self._adjustments.params(),
            state.locality,
            self._current_method,
        )

    def _run_auto(self) -> None:
        report = self._auto_report()
        if report is None:
            self._status_bar.showMessage("Auto : attends que l'aperçu soit prêt.")
            return
        dialog = AutoDialog(report, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._apply_auto(dialog.chosen())

    def _apply_auto(self, chosen: list[Suggestion]) -> None:
        """Apply the corrections the user kept, as one undo step."""
        if not chosen:
            return
        values = {suggestion.key: suggestion.value for suggestion in chosen}
        if AUTO_AMBIANCE in values:
            self._algo_combo.setCurrentIndex(self._algo_combo.findData("ambiance"))
            if self._current_method != "ambiance":  # switch refused (hand-edited links)
                return
        state = self._history.current
        params = state.params
        if AUTO_LUMINANCE in values:
            params = replace(params, luminance_strength=values[AUTO_LUMINANCE])
        if AUTO_SKIN in values:
            params = replace(params, skin_protection=values[AUTO_SKIN])
        new_state = replace(
            state, params=params, locality=values.get(AUTO_LOCALITY, state.locality)
        )
        if self._history.push(new_state):
            self._restore(new_state)
        titles = ", ".join(suggestion.title for suggestion in chosen)
        self._status_note = f"Auto appliqué : {titles} (Ctrl+Z pour revenir)."
        self._status_bar.showMessage(self._status_note)

    def undo(self) -> None:
        """Undo the last correspondence or slider change."""
        state = self._history.undo()
        if state is not None:
            self._restore(state)

    def redo(self) -> None:
        """Redo the last undone change."""
        state = self._history.redo()
        if state is not None:
            self._restore(state)

    def _restore(self, state: EditState) -> None:
        """Show *state* everywhere (after undo/redo)."""
        # The panel re-emits these params later; the history ignores them (no change)
        self._adjustments.set_params(state.params)
        self._finishing_panel.set_finishing(state.finishing)
        self._tau_slider.blockSignals(True)
        self._tau_slider.setValue(round(state.tau * _TAU_STEPS))
        self._tau_slider.blockSignals(False)
        self._refresh_tau_label()
        self._separation_slider.blockSignals(True)
        self._separation_slider.setValue(round(state.separation * _SEPARATION_STEPS))
        self._separation_slider.blockSignals(False)
        self._refresh_separation_label()
        self._locality_slider.blockSignals(True)
        self._locality_slider.setValue(round(state.locality * _LOCALITY_STEPS))
        self._locality_slider.blockSignals(False)
        self._refresh_locality_label()
        self._refresh_focus_button()
        self._show_editor_state()
        self._update_undo_buttons()
        self._edit_timer.start()

    def _show_editor_state(self) -> None:
        """Push the current table to the view, inspector and conflict banner."""
        table = self._history.current.table
        if self._zone_model is None or table is None:
            return
        self._corr_view.set_table(table)
        self._refresh_inspector()
        self._update_conflicts()

    def _refresh_inspector(self) -> None:
        model, table = self._zone_model, self._history.current.table
        zone_id = self._corr_view.selected_zone
        if model is None or table is None or not zone_id:
            self._inspector.set_zone(None, None, None, None)
            return
        self._inspector.set_zone(
            table.link(zone_id),
            model.source.zone(zone_id),
            model.reference,
            model.table.link(zone_id),
        )

    def _update_conflicts(self) -> None:
        if self._zone_model is None:
            self._show_conflicts([])
            return
        model = self._effective_model(self._zone_model)
        assert isinstance(model, ZoneTransferModel)
        self._show_conflicts(find_conflicts(model))

    def _show_conflicts(self, conflicts: list[Conflict]) -> None:
        self._corr_view.set_conflicts(conflicts)
        if not conflicts:
            self._conflict_banner.hide()
            return
        pairs = ", ".join(f"S{c.zone_a} et S{c.zone_b}" for c in conflicts)
        if len(conflicts) == 1:
            text = (
                f"⚠ Les zones {pairs} ont des couleurs trop proches pour être traitées "
                "différemment : la LUT va les mélanger."
            )
        else:
            text = (
                "⚠ Ces zones ont des couleurs trop proches pour être traitées différemment "
                f"(la LUT va les mélanger) : {pairs}."
            )
        text += " Donne-leur la même cible, ou verrouille l'une des deux."
        self._conflict_banner.setText(text)
        self._conflict_banner.show()

    def _setup_zone_editor(self, model: ZoneTransferModel) -> None:
        """Show the zones of a freshly fitted model, with its automatic table.

        When only the Rendu under the zones was refitted (same images and zone
        count, another weighting of the reference), the user's table is kept.
        """
        previous, table = self._zone_model, self._history.current.table
        if (
            previous is not None
            and previous.analysis_id == model.analysis_id
            and table is not None
            and table.is_compatible(model.source.ids, model.reference.ids)
        ):
            self._zone_model = model
            self._corr_view.set_data(model.source, model.reference, table, model.table)
            self._refresh_inspector()
            self._update_conflicts()
            return
        self._zone_model = model
        self._history.reset(replace(self._history.current, table=model.table))
        self._corr_view.set_data(model.source, model.reference, model.table, model.table)
        self._refresh_inspector()
        self._update_conflicts()
        self._update_undo_buttons()
        self._update_ai_buttons()
        pending, self._pending_recipe = self._pending_recipe, None
        if pending is not None:
            self.apply_recipe(pending, check_analysis=False)

    def _drop_zone_editor(self) -> None:
        """Forget the zones (images, method or zone count changed)."""
        self._zone_model = None
        self._corr_view.clear(_ANALYSING_MESSAGE if self._has_both_images() else _IDLE_MESSAGE)
        self._inspector.set_zone(None, None, None, None)
        self._show_conflicts([])
        self._on_zone_hovered("", 0)
        if self._history.current.table is not None:
            self._history.reset(replace(self._history.current, table=None))
        self._update_undo_buttons()
        self._update_ai_buttons()

    def _confirm_discard_edits(self, action: str) -> bool:
        """Ask before losing correspondences edited by hand."""
        table = self._history.current.table
        if table is None or not table.has_manual_links:
            return True
        answer = QMessageBox.question(
            self,
            "Correspondances modifiées",
            f"{action} relance l'analyse des zones : les correspondances que tu as "
            "modifiées seront perdues.\n\nContinuer ?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _effective_model(self, model: TransferModel) -> TransferModel:
        """*model* with the user's correspondences and separation settings."""
        state = self._history.current
        if isinstance(model, LookTransferModel):
            return _prepare_model(
                state.tau, state.separation, state.protect_vivid, state.locality, model
            )
        if not isinstance(model, ZoneTransferModel):
            return model
        table = state.table
        if table is None or not table.is_compatible(model.source.ids, model.reference.ids):
            table = model.table
        prepared = _prepare_model(
            state.tau, state.separation, state.protect_vivid, state.locality, model
        )
        assert isinstance(prepared, ZoneTransferModel)
        return prepared.with_table(table)

    def _tau(self) -> float:
        return self._tau_slider.value() / _TAU_STEPS

    def _refresh_tau_label(self) -> None:
        self._tau_value.setText(f"{self._tau():.2f}")

    # ── Focus: what the look method reads in the reference ───────────────

    def _reference_zones(self) -> ZonePalette | None:
        """Zones of the reference, analysed once per reference."""
        reference = self._reference_zone.image_rgb
        if reference is None:
            return None
        if self._reference_palette is None:
            self._reference_palette = analyze_zones(reference, DEFAULT_ZONE_COUNT)
        return self._reference_palette

    def _reference_weights(self) -> NDArray[np.float64] | None:
        """Per-pixel weights of the reference for the current focus."""
        focus = self._history.current.focus
        palette = self._reference_zones() if focus else None
        if palette is None:
            return None
        return zone_weights(palette.labels, dict(focus))

    def _drop_focus(self) -> None:
        """Forget the zones and the focus of the previous reference."""
        self._reference_palette = None
        if self._history.current.focus:
            self._history.reset(replace(self._history.current, focus=()))
            self._update_undo_buttons()
        self._refresh_focus_button()

    def _refresh_focus_button(self) -> None:
        count = len(self._history.current.focus)
        self._focus_btn.setText(f"Référence ({count}) ▾" if count else "Référence ▾")

    def _open_focus_menu(self) -> None:
        menu = self._focus_menu
        menu.clear()
        palette = self._reference_zones()
        if palette is None:
            menu.addAction("Charge d'abord une image de référence").setEnabled(False)
        else:
            focus = dict(self._history.current.focus)
            for zone in palette.zones:
                weight = focus.get(zone.id, 1.0)
                state = {1.0: "", 0.0: " · ignorée"}.get(weight, " · privilégiée")
                swatch = QPixmap(14, 14)
                swatch.fill(QColor(zone.hex))
                sub = menu.addMenu(
                    QIcon(swatch), f"R{zone.id} — {pct(zone.area)} de l'image{state}"
                )
                for label, value in _FOCUS_CHOICES:
                    action = sub.addAction(label)
                    action.setCheckable(True)
                    action.setChecked(weight == value)
                    action.triggered.connect(partial(self._set_focus, zone.id, value))
            menu.addSeparator()
            reset = menu.addAction("Tout remettre au poids normal")
            reset.setEnabled(bool(focus))
            reset.triggered.connect(self._clear_focus)
        menu.popup(self._focus_btn.mapToGlobal(self._focus_btn.rect().topLeft()))

    def _set_focus(self, zone_id: int, weight: float, _checked: bool = False) -> None:
        focus = dict(self._history.current.focus)
        if weight == 1.0:
            focus.pop(zone_id, None)
        else:
            focus[zone_id] = weight
        self._push_focus(tuple(sorted(focus.items())))

    def _clear_focus(self, _checked: bool = False) -> None:
        self._push_focus(())

    def _push_focus(self, focus: tuple[tuple[int, float], ...]) -> None:
        if self._history.push(replace(self._history.current, focus=focus)):
            self._edit_timer.start()
        self._refresh_focus_button()
        self._update_undo_buttons()

    def _cube_space(self) -> RGBSpace:
        """Colour space chosen for the exported .cube."""
        key = self._space_combo.currentData()
        return next((space for space in CUBE_SPACES if space.key == key), SRGB)

    def _cube_suffix(self) -> str:
        """File name suffix naming the space, so cubes of two spaces don't get mixed up."""
        space = self._cube_space()
        return "" if space is SRGB else f"_{space.key}"

    def _separation(self) -> float:
        return self._separation_slider.value() / _SEPARATION_STEPS

    def _refresh_separation_label(self) -> None:
        self._separation_value.setText(f"{self._separation():.2f}")

    def _locality(self) -> float:
        return self._locality_slider.value() / _LOCALITY_STEPS

    def _refresh_locality_label(self) -> None:
        self._locality_value.setText(f"{round(self._locality() * 100)} %")

    def _update_zone_panel_visibility(self) -> None:
        self._corr_group.setVisible(self._current_method == "zones")
        is_look = self._current_method == "look"
        # Zones are built on the Rendu: its own settings apply there too
        on_look = self._current_method in ("look", "zones")
        for widget in (
            self._separation_label,
            self._separation_slider,
            self._separation_value,
            self._locality_label,
            self._locality_slider,
            self._locality_value,
            self._auto_btn,
            self._focus_btn,
        ):
            widget.setVisible(on_look)
        self._look_recipe_btn.setVisible(is_look)

    def _update_undo_buttons(self) -> None:
        self._undo_btn.setEnabled(self._history.can_undo)
        self._redo_btn.setEnabled(self._history.can_redo)

    def _method_key(self) -> str:
        """Model cache key: the method, plus the zone count for zones."""
        method = str(self._algo_combo.currentData())
        if method == "zones":
            return f"zones:{self._zone_count}:{self._history.current.focus}"
        if method == "look":
            return f"look:{self._history.current.focus}"
        return method

    def _has_both_images(self) -> bool:
        return self._source_zone.has_image and self._reference_zone.has_image

    def _refresh_preview_if_ready(self) -> None:
        if self._has_both_images():
            self._run_transfer_preview()

    # ── Transfer preview ─────────────────────────────────────────────────

    def _run_transfer_preview(self) -> None:
        """Launch the TransferWorker for a live preview."""
        source = self._source_zone.image_rgb
        reference = self._reference_zone.image_rgb
        if source is None or reference is None:
            return

        method: str = str(self._algo_combo.currentData())
        lut_size: int = self._size_combo.currentData()

        # A newer request supersedes any preview still being computed
        self._retire_transfer_worker()

        self._status_bar.showMessage(f"Calcul de l'aperçu ({method})…")
        self._set_progress(0)

        key = self._method_key()
        raw_model = self._cached_model(source, reference, key)
        self._pending_model_key = (source, reference, key)
        model = None if raw_model is None else self._effective_model(raw_model)

        self._transfer_worker = TransferWorker(
            source,
            reference,
            method=method,
            lut_size=lut_size,
            params=self._adjustments.params(),
            finishing=self._history.current.finishing,
            model=model,
            zone_count=self._zone_count,
            prepare=partial(
                _prepare_model,
                self._history.current.tau,
                self._history.current.separation,
                self._history.current.protect_vivid,
                self._history.current.locality,
            ),
            reference_weights=self._reference_weights(),
            space=self._cube_space(),
        )
        self._transfer_worker.progress.connect(self._on_transfer_progress)
        self._transfer_worker.model_ready.connect(self._on_model_ready)
        self._transfer_worker.grid_ready.connect(self._on_grid_ready)
        self._transfer_worker.result_ready.connect(self._on_transfer_result)
        self._transfer_worker.error.connect(self._on_worker_error)
        self._transfer_worker.start()

    def _retire_transfer_worker(self) -> None:
        """Detach the current preview worker without blocking the GUI.

        Its signals are disconnected so a stale result can never overwrite
        a newer preview.  If it is still running, it stays referenced until
        it finishes: a ``QThread`` garbage-collected while running aborts
        the whole application ("QThread: Destroyed while thread is still
        running").
        """
        old = self._transfer_worker
        self._transfer_worker = None
        if old is None:
            return

        old.progress.disconnect(self._on_transfer_progress)
        old.model_ready.disconnect(self._on_model_ready)
        old.grid_ready.disconnect(self._on_grid_ready)
        old.result_ready.disconnect(self._on_transfer_result)
        old.error.disconnect(self._on_worker_error)

        if old.isRunning():
            self._stale_transfer_workers.append(old)
            old.finished.connect(partial(self._forget_stale_worker, old))

    def _forget_stale_worker(self, worker: TransferWorker) -> None:
        """Release a superseded preview worker once its thread has ended."""
        worker.wait()  # ``finished`` fires just before the thread fully exits
        if worker in self._stale_transfer_workers:
            self._stale_transfer_workers.remove(worker)

    def _cached_model(self, source: Any, reference: Any, method: str) -> TransferModel | None:
        """The fitted model for these exact images and method, if cached."""
        cache = self._model_cache
        if cache is None:
            return None
        c_source, c_reference, c_method, model = cache
        if c_source is source and c_reference is reference and c_method == method:
            return model
        return None

    def _on_model_ready(self, model: TransferModel) -> None:
        """Cache the model fitted by the current preview worker."""
        if self._pending_model_key is not None:
            self._model_cache = (*self._pending_model_key, model)
        if isinstance(model, ZoneTransferModel):
            self._setup_zone_editor(model)
        source = self._source_zone.image_rgb
        look = model.look if isinstance(model, ZoneTransferModel) else model
        if isinstance(look, LookTransferModel) and source is not None:
            self._look_diagnostics = look_diagnostics(look, source)
            self._update_mode_hint()

    def _on_grid_ready(self, result: GridResult) -> None:
        self._last_grid_result = result

    def _on_transfer_progress(self, pct: int) -> None:
        self._set_progress(pct)

    def _on_transfer_result(self, result: NDArray[np.uint8]) -> None:
        self._last_render = result  # as emitted: may carry its unclipped colours
        self._preview.set_image(result)
        self._set_progress(100)
        grid_result = self._last_grid_result
        if grid_result is not None and grid_result.auto_smoothed:
            self._status_bar.showMessage(
                f"Aperçu prêt — lissage relevé automatiquement à "
                f"{grid_result.smoothing_used:.2f} pour éviter des inversions de luminosité."
            )
        elif self._status_note:
            self._status_bar.showMessage(self._status_note)
        else:
            self._status_bar.showMessage("Aperçu prêt.")
        self._status_note = ""
        logger.info("Transfer preview displayed")

    # ── Export ────────────────────────────────────────────────────────────

    def _run_export(self, output_path: Path) -> None:
        """Launch the ExportWorker to generate the .cube file."""
        source = self._source_zone.image_rgb
        reference = self._reference_zone.image_rgb
        if source is None or reference is None:
            return

        lut_size: int = self._size_combo.currentData()
        method: str = str(self._algo_combo.currentData())
        raw_model = self._cached_model(source, reference, self._method_key())

        # Disable export during processing
        self._export_btn.setEnabled(False)
        self._export_profile_btn.setEnabled(False)
        self._status_bar.showMessage(f"Exporting 3D LUT ({method}) to {output_path.name}…")
        self._set_progress(0)

        title = output_path.stem
        self._exported_space = self._cube_space()
        self._export_worker = ExportWorker(
            source_rgb=source,
            reference_rgb=reference,
            lut_size=lut_size,
            output_path=output_path,
            title=title,
            method=method,
            params=self._adjustments.params(),
            finishing=self._history.current.finishing,
            model=None if raw_model is None else self._effective_model(raw_model),
            space=self._cube_space(),
        )
        self._export_worker.progress.connect(self._on_export_progress)
        self._export_worker.result_ready.connect(self._on_export_result)
        self._export_worker.error.connect(self._on_worker_error)
        self._export_worker.finished.connect(self._on_export_finished)
        self._export_worker.start()

    def _on_export_progress(self, pct: int) -> None:
        self._set_progress(pct)

    def _on_export_result(self, path_str: str) -> None:
        self._set_progress(100)
        path = Path(path_str)
        space = self._exported_space
        self._status_bar.showMessage(f"Exporté ({space.label}) : {path.name}")
        logger.info("Exported to %s", path)
        if path.suffix.lower() == ".xmp":
            QMessageBox.information(self, "Export terminé", self._profile_export_message(path))
            return

        msg = (
            f"<p>LUT 3D enregistrée :<br>{html.escape(str(path))}</p>"
            f"<p>Ce .cube attend une image en {space.label} déjà développée, et rend "
            f"du {space.label}. Dans un autre espace, les couleurs ne seront pas celles "
            "de l'aperçu.</p>"
            f"<p>{camera_raw_profile_settings(space)}</p>"
            f"<p><b>DaVinci Resolve, Premiere :</b> applique-le sur une image en "
            f"{space.host_name} (après la conversion d'espace, pas sur du log ou du brut).</p>"
        )
        if space.wide:
            msg += (
                "<p>Cet espace est plus large que sRGB : le .cube garde des couleurs "
                "vives que l'aperçu, en sRGB, ne montre pas.</p>"
            )

        QMessageBox.information(
            self,
            "Export terminé",
            msg,
        )

    @staticmethod
    def _profile_export_message(path: Path) -> str:
        """What to do with an exported profile: where it must be, how to apply it."""
        settings = camera_raw_settings_dir()
        msg = f"<p>Profil Camera Raw enregistré :<br>{html.escape(str(path))}</p>"
        if settings is None or path.parent.resolve() != settings.resolve():
            default = r"%APPDATA%\Adobe\CameraRaw\Settings"
            where = html.escape(str(settings)) if settings else default
            msg += f"<p>Copie-le dans <b>{where}</b> pour que Lightroom le trouve.</p>"
        msg += (
            "<p>Relance Lightroom Classic (ou rouvre Camera Raw) : le profil apparaît "
            f"sous le nom <b>{html.escape(path.stem)}</b> dans le navigateur de profils. "
            "Applique-le sur une photo réglée sur <b>Adobe Standard</b>, curseurs à zéro, "
            "comme un profil créé depuis le .cube.</p>"
        )
        return msg

    def _on_export_finished(self) -> None:
        """Re-enable the export button when the worker finishes."""
        self._update_export_button_state()

    # ── Error handling ───────────────────────────────────────────────────

    def _on_worker_error(self, message: str) -> None:
        """Display an error message from a worker."""
        self._set_progress(0)
        self._status_bar.showMessage(f"Erreur : {message}")
        logger.error("Worker error: %s", message)

        QMessageBox.critical(self, "Error", message)
        self._update_export_button_state()

    # ── Helpers ──────────────────────────────────────────────────────────

    def _update_export_button_state(self) -> None:
        """Enable the export button only when both images are loaded."""
        both_loaded = self._source_zone.has_image and self._reference_zone.has_image
        not_exporting = self._export_worker is None or not self._export_worker.isRunning()
        is_enabled = both_loaded and not_exporting
        self._export_btn.setEnabled(is_enabled)
        self._export_profile_btn.setEnabled(is_enabled)
        self._export_image_btn.setEnabled(both_loaded)

    def stop_workers(self, timeout_ms: int = 3000) -> None:
        """Wait for any running background workers to finish."""
        workers = [self._transfer_worker, self._export_worker, *self._stale_transfer_workers]
        for worker in workers:
            if worker is not None and worker.isRunning():
                worker.wait(timeout_ms)

    def closeEvent(self, event: Any) -> None:
        """Ensure background threads are safely terminated before closing."""
        self.stop_workers()
        for zone in (self._source_zone, self._reference_zone):
            zone.discard_fetched()
        super().closeEvent(event)


def _prepare_model(
    tau: float,
    separation: float,
    protect_vivid: float | None,
    locality: float,
    model: TransferModel,
) -> TransferModel:
    """Apply the user's separation settings to a freshly fitted model.

    The zones are built on a « Rendu » transfer: its separation, vivid
    protection and locality apply under the zones as well.
    """
    if isinstance(model, ZoneTransferModel):
        look = model.look
        if look is not None:
            model = model.with_global(
                _prepare_model(tau, separation, protect_vivid, locality, look)
            )
        return model.with_params(ZoneBakeParams(tau=tau))
    if isinstance(model, LookTransferModel):
        model = model.with_separation(separation).with_locality(locality)
        return model if protect_vivid is None else model.with_protect_vivid(protect_vivid)
    return model
