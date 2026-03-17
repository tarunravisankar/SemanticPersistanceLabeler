"""
TrackPanel: sidebar panel showing all tracks with status indicators,
and controls for creating, selecting, merging, splitting, deleting tracks.
"""

from __future__ import annotations
from typing import Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QPushButton, QLabel, QLineEdit, QComboBox, QFrame, QSizePolicy,
    QScrollArea, QGroupBox, QToolButton, QMenu, QDialog, QDialogButtonBox,
)
from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap, QFont

from annotator.core.models import ObjectTrack, ObservationClass

TRACK_COLORS = [
    "#FF5050", "#50C850", "#5082FF", "#FFC832",
    "#C850FF", "#32DCDC", "#FF8C00", "#B4FF64",
]


def make_color_swatch(hex_color: str, size: int = 14) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(QColor(hex_color))
    return pm


class TrackListItem(QListWidgetItem):
    def __init__(self, track: ObjectTrack, color: str):
        super().__init__()
        self.track_id = track.track_id
        self.setData(Qt.UserRole, track.track_id)
        self._update(track, color)

    def _update(self, track: ObjectTrack, color: str):
        label = track.label or f"Track {track.track_id[:6]}"
        n_pos = sum(
            1 for o in track.observations
            if o.obs_class == ObservationClass.POSITIVE
        )
        n_nv = sum(
            1 for o in track.observations
            if o.obs_class == ObservationClass.NOT_VISIBLE
        )
        ts_str = ""
        if track.first_observed_ms:
            ts_str = f"  [{track.first_observed_ms // 1000}s → "
            ts_str += f"{track.last_observed_ms // 1000}s]" if track.last_observed_ms else "…]"
        self.setText(f"  {label}\n  ✓{n_pos}  ?{n_nv}{ts_str}")
        self.setIcon(QIcon(make_color_swatch(color)))
        font = QFont("Courier New", 9)
        self.setFont(font)


class MergePicker(QDialog):
    """Dialog to pick another track to merge into the selected one."""

    def __init__(self, tracks: list[ObjectTrack], exclude_id: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Merge Track")
        self.setModal(True)
        self.chosen_id: Optional[str] = None

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select the track to merge WITH the selected track:"))

        self._list = QListWidget()
        for track in tracks:
            if track.track_id == exclude_id:
                continue
            label = track.label or f"Track {track.track_id[:6]}"
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, track.track_id)
            self._list.addItem(item)
        layout.addWidget(self._list)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_ok(self):
        item = self._list.currentItem()
        if item:
            self.chosen_id = item.data(Qt.UserRole)
        self.accept()


class TrackInfoPanel(QFrame):
    """Compact info card for the selected track's 4 key timestamps."""

    timestamp_mark_requested = Signal(str)  # "last_before" | "first_after"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setSpacing(3)

        def ts_row(label: str, signal_key: str) -> tuple[QLabel, QToolButton]:
            row = QHBoxLayout()
            lbl = QLabel(f"{label}: —")
            lbl.setStyleSheet("color: #aaa; font-size: 10px;")
            btn = QToolButton()
            btn.setText("📍")
            btn.setToolTip(f"Mark current frame as '{label}'")
            btn.clicked.connect(lambda: self.timestamp_mark_requested.emit(signal_key))
            row.addWidget(lbl)
            row.addStretch()
            row.addWidget(btn)
            layout.addLayout(row)
            return lbl, btn

        self._lbl_first_obs = QLabel("First observed: —")
        self._lbl_first_obs.setStyleSheet("font-weight: bold; font-size: 10px;")
        layout.addWidget(self._lbl_first_obs)

        self._lbl_last_obs = QLabel("Last observed: —")
        self._lbl_last_obs.setStyleSheet("font-weight: bold; font-size: 10px;")
        layout.addWidget(self._lbl_last_obs)

        self._lbl_last_before, _ = ts_row("Last absent before", "last_before")
        self._lbl_first_after, _ = ts_row("First absent after", "first_after")

    def update_track(self, track: Optional[ObjectTrack]):
        def fmt(ms):
            return f"{ms // 1000}s ({ms} ms)" if ms is not None else "—"

        if not track:
            self._lbl_first_obs.setText("First observed: —")
            self._lbl_last_obs.setText("Last observed: —")
            self._lbl_last_before.setText("Last absent before: —")
            self._lbl_first_after.setText("First absent after: —")
            return

        self._lbl_first_obs.setText(f"First observed: {fmt(track.first_observed_ms)}")
        self._lbl_last_obs.setText(f"Last observed: {fmt(track.last_observed_ms)}")
        self._lbl_last_before.setText(
            f"Last absent before: {fmt(track.last_not_present_before_ms)}"
        )
        self._lbl_first_after.setText(
            f"First absent after: {fmt(track.first_not_present_after_ms)}"
        )


class TrackPanel(QWidget):
    """
    Sidebar containing the track list and all track management controls.

    Signals:
        track_selected(track_id)
        create_track_requested()
        delete_track_requested(track_id)
        merge_tracks_requested(id_a, id_b)
        split_track_requested(track_id)
        label_changed(track_id, new_label)
        timestamp_mark_requested(str)   - "last_before" | "first_after"
    """

    track_selected = Signal(str)
    create_track_requested = Signal()
    delete_track_requested = Signal(str)
    merge_tracks_requested = Signal(str, str)
    split_track_requested = Signal(str)
    label_changed = Signal(str, str)
    timestamp_mark_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(260)
        self.setMaximumWidth(340)

        self._tracks: list[ObjectTrack] = []
        self._selected_id: Optional[str] = None

        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        layout.setContentsMargins(6, 6, 6, 6)

        # Header
        hdr = QLabel("TRACKS")
        hdr.setStyleSheet(
            "font-family: 'Courier New'; font-weight: bold; "
            "font-size: 11px; color: #888; letter-spacing: 2px;"
        )
        layout.addWidget(hdr)

        # Track list
        self._list = QListWidget()
        self._list.setStyleSheet("""
            QListWidget {
                background: #13131a;
                border: 1px solid #2a2a3a;
                border-radius: 4px;
            }
            QListWidget::item { padding: 4px 2px; border-bottom: 1px solid #1e1e2e; }
            QListWidget::item:selected { background: #1e2d4a; }
            QListWidget::item:hover { background: #1a1a2a; }
        """)
        self._list.currentItemChanged.connect(self._on_selection_changed)
        layout.addWidget(self._list, stretch=1)

        # Label editor
        label_row = QHBoxLayout()
        label_row.addWidget(QLabel("Label:"))
        self._label_edit = QLineEdit()
        self._label_edit.setPlaceholderText("e.g. chair, box, bag…")
        self._label_edit.returnPressed.connect(self._on_label_changed)
        self._label_edit.editingFinished.connect(self._on_label_changed)
        label_row.addWidget(self._label_edit)
        layout.addLayout(label_row)

        # Track action buttons
        btn_row1 = QHBoxLayout()
        self._btn_new = QPushButton("＋ New Track")
        self._btn_new.clicked.connect(self.create_track_requested)
        self._btn_delete = QPushButton("✕ Delete")
        self._btn_delete.clicked.connect(self._on_delete)
        btn_row1.addWidget(self._btn_new)
        btn_row1.addWidget(self._btn_delete)
        layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        self._btn_merge = QPushButton("⊕ Merge…")
        self._btn_merge.setToolTip("Merge selected track with another")
        self._btn_merge.clicked.connect(self._on_merge)
        self._btn_split = QPushButton("⊘ Split here")
        self._btn_split.setToolTip("Split selected track at current frame")
        self._btn_split.clicked.connect(self._on_split)
        btn_row2.addWidget(self._btn_merge)
        btn_row2.addWidget(self._btn_split)
        layout.addLayout(btn_row2)

        # Divider
        line = QFrame()
        line.setFrameStyle(QFrame.HLine | QFrame.Sunken)
        layout.addWidget(line)

        # Timestamp info panel
        self._info_panel = TrackInfoPanel()
        self._info_panel.timestamp_mark_requested.connect(self.timestamp_mark_requested)
        layout.addWidget(self._info_panel)

        self._set_buttons_enabled(False)
        self._apply_style()

    def _apply_style(self):
        self.setStyleSheet("""
            QWidget { background: #0f0f18; color: #d0d0e0; }
            QPushButton {
                background: #1a1a2a; border: 1px solid #333355;
                border-radius: 3px; padding: 4px 8px;
                font-size: 11px; color: #c0c0d8;
            }
            QPushButton:hover { background: #252538; border-color: #5050aa; }
            QPushButton:pressed { background: #1e1e38; }
            QLineEdit {
                background: #13131f; border: 1px solid #2a2a40;
                border-radius: 3px; padding: 3px; color: #d0d0e0;
            }
            QLabel { color: #a0a0b8; font-size: 11px; }
        """)

    def refresh(self, tracks: list[ObjectTrack], selected_id: Optional[str]):
        self._tracks = tracks
        self._selected_id = selected_id
        self._list.blockSignals(True)
        self._list.clear()
        for i, track in enumerate(tracks):
            item = TrackListItem(track, TRACK_COLORS[i % len(TRACK_COLORS)])
            self._list.addItem(item)
            if track.track_id == selected_id:
                self._list.setCurrentItem(item)
        self._list.blockSignals(False)

        selected_track = next((t for t in tracks if t.track_id == selected_id), None)
        self._info_panel.update_track(selected_track)
        if selected_track:
            self._label_edit.setText(selected_track.label)
        self._set_buttons_enabled(selected_id is not None)

    def _on_selection_changed(self, current: QListWidgetItem, _):
        if current:
            tid = current.data(Qt.UserRole)
            self._selected_id = tid
            self.track_selected.emit(tid)
            track = next((t for t in self._tracks if t.track_id == tid), None)
            if track:
                self._label_edit.setText(track.label)
                self._info_panel.update_track(track)
            self._set_buttons_enabled(True)

    def _on_label_changed(self):
        if self._selected_id:
            self.label_changed.emit(self._selected_id, self._label_edit.text().strip())

    def _on_delete(self):
        if self._selected_id:
            self.delete_track_requested.emit(self._selected_id)

    def _on_merge(self):
        if not self._selected_id or len(self._tracks) < 2:
            return
        dlg = MergePicker(self._tracks, self._selected_id, self)
        if dlg.exec() == QDialog.Accepted and dlg.chosen_id:
            self.merge_tracks_requested.emit(self._selected_id, dlg.chosen_id)

    def _on_split(self):
        if self._selected_id:
            self.split_track_requested.emit(self._selected_id)

    def _set_buttons_enabled(self, enabled: bool):
        self._btn_delete.setEnabled(enabled)
        self._btn_merge.setEnabled(enabled)
        self._btn_split.setEnabled(enabled)
        self._label_edit.setEnabled(enabled)
