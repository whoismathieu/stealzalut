"""Dialog of the « Auto » button: the corrections proposed, each with its reason.

Each correction is a check box; the user keeps the ones they want and
applies them together (one undo step).  Nothing is applied on « Annuler ».
"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QVBoxLayout,
)

from stealzalut.core.auto import AutoReport, Suggestion


class AutoDialog(QDialog):
    """Show an :class:`AutoReport`; :meth:`chosen` lists the ticked corrections."""

    def __init__(self, report: AutoReport, parent: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Auto : corrections proposées")
        self.setObjectName("autoDialog")
        self.setMinimumWidth(520)
        self._report = report
        self._boxes: list[tuple[QCheckBox, Suggestion]] = []

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        if report.suggestions:
            intro = QLabel("Coche les corrections à appliquer. Elles s'annulent ensemble (Ctrl+Z).")
        else:
            intro = QLabel("Rien à corriger sur cette paire avec les réglages actuels.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        for suggestion in report.suggestions:
            box = QCheckBox(suggestion.title)
            box.setObjectName("autoSuggestion")
            box.setChecked(suggestion.confident)
            layout.addWidget(box)
            reason = QLabel(suggestion.reason)
            reason.setObjectName("autoReason")
            reason.setWordWrap(True)
            reason.setContentsMargins(24, 0, 0, 4)
            layout.addWidget(reason)
            self._boxes.append((box, suggestion))

        if report.notes:
            lines = "\n".join(f"• {note}" for note in report.notes)
            checked = QLabel(f"Vérifié, rien à changer :\n{lines}")
            checked.setObjectName("autoNotes")
            checked.setWordWrap(True)
            layout.addWidget(checked)

        if report.suggestions:
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
            )
            ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
            if ok is not None:
                ok.setText("Appliquer")
            cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
            if cancel is not None:
                cancel.setText("Annuler")
        else:
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            close = buttons.button(QDialogButtonBox.StandardButton.Close)
            if close is not None:
                close.setText("Fermer")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def report(self) -> AutoReport:
        return self._report

    def set_checked(self, key: str, checked: bool) -> None:
        """Tick or untick the correction *key* (tests)."""
        for box, suggestion in self._boxes:
            if suggestion.key == key:
                box.setChecked(checked)

    def chosen(self) -> list[Suggestion]:
        """The ticked corrections."""
        return [suggestion for box, suggestion in self._boxes if box.isChecked()]
