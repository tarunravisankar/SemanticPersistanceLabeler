"""
ControlBar: bottom toolbar with frame navigation, playback, and observation controls.
"""

from __future__ import annotations
from typing import Optional

from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QSlider,
    QLabel, QSpinBox, QToolButton, QFrame, QSizePolicy, QButtonGroup
)
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QFont, QKeySequence, QShortcut


class ControlBar(QWidget):
    """
    Bottom control bar.

    Signals:
        frame_requested(int)             - user wants to jump to frame index
        playback_toggled(bool)           - play/pause
        add_positive_requested()
        add_not_visible_requested()
        remove_observation_requested()
        prompt_mode_changed(str)         - "point_fg" | "point_bg" | "text" | "none"
        propagate_requested()
        cycle_mask_requested(int)        - +1 or -1
        accept_mask_requested()
        save_requested()
    """

    frame_requested = Signal(int)
    playback_toggled = Signal(bool)
    add_positive_requested = Signal()
    add_not_visible_requested = Signal()
    remove_observation_requested = Signal()
    prompt_mode_changed = Signal(str)
    propagate_requested = Signal()
    cycle_mask_requested = Signal(int)
    accept_mask_requested = Signal()
    save_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(100)
        self._total_frames = 0
        self._playing = False

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(100)   # ~10 fps default
        self._play_timer.timeout.connect(self._on_timer_tick)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 4, 8, 4)
        root.setSpacing(4)

        # Row 1: Scrubber
        scrub_row = QHBoxLayout()
        self._frame_label = QLabel("Frame: 0 / 0")
        self._frame_label.setFixedWidth(130)
        self._frame_label.setStyleSheet("font-family: 'Courier New'; font-size: 10px; color: #888;")

        self._slider = QSlider(Qt.Horizontal)
        self._slider.setMinimum(0)
        self._slider.setMaximum(0)
        self._slider.valueChanged.connect(self._on_slider_changed)

        self._ts_label = QLabel("0 ms")
        self._ts_label.setFixedWidth(120)
        self._ts_label.setAlignment(Qt.AlignRight)
        self._ts_label.setStyleSheet("font-family: 'Courier New'; font-size: 10px; color: #666;")

        scrub_row.addWidget(self._frame_label)
        scrub_row.addWidget(self._slider)
        scrub_row.addWidget(self._ts_label)
        root.addLayout(scrub_row)

        # Row 2: Playback + Observation + SAM3
        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)

        # Playback
        self._btn_prev = self._make_btn("◀◀", "Previous frame (←)", w=36)
        self._btn_prev.clicked.connect(lambda: self.frame_requested.emit(
            max(0, self._slider.value() - 1)
        ))
        self._btn_play = self._make_btn("▶", "Play / Pause (Space)", w=44)
        self._btn_play.setCheckable(True)
        self._btn_play.clicked.connect(self._on_play_clicked)
        self._btn_next = self._make_btn("▶▶", "Next frame (→)", w=36)
        self._btn_next.clicked.connect(lambda: self.frame_requested.emit(
            min(self._total_frames - 1, self._slider.value() + 1)
        ))

        btn_row.addWidget(self._btn_prev)
        btn_row.addWidget(self._btn_play)
        btn_row.addWidget(self._btn_next)
        btn_row.addWidget(self._vsep())

        # Observation actions
        self._btn_pos = self._make_btn("✓ Positive", "Mark current frame as POSITIVE (P)")
        self._btn_pos.clicked.connect(self.add_positive_requested)
        self._btn_nv = self._make_btn("? Not Visible", "Mark as NOT VISIBLE (N)")
        self._btn_nv.clicked.connect(self.add_not_visible_requested)
        self._btn_rm = self._make_btn("✕ Remove obs", "Remove observation from frame (Del)")
        self._btn_rm.clicked.connect(self.remove_observation_requested)

        btn_row.addWidget(self._btn_pos)
        btn_row.addWidget(self._btn_nv)
        btn_row.addWidget(self._btn_rm)
        btn_row.addWidget(self._vsep())

        # SAM3 / prompting
        self._btn_prompt_fg = self._make_btn("🖱 Click FG", "Click to prompt foreground", checkable=True)
        self._btn_prompt_bg = self._make_btn("🖱 Click BG", "Click to prompt background", checkable=True)
        self._prompt_group = QButtonGroup(self)
        self._prompt_group.setExclusive(False)
        self._prompt_group.addButton(self._btn_prompt_fg)
        self._prompt_group.addButton(self._btn_prompt_bg)
        self._btn_prompt_fg.clicked.connect(lambda c: self._on_prompt_mode("point_fg", c))
        self._btn_prompt_bg.clicked.connect(lambda c: self._on_prompt_mode("point_bg", c))

        self._btn_cycle_prev = self._make_btn("◁ Mask", "Cycle to previous mask granularity", w=60)
        self._btn_cycle_prev.clicked.connect(lambda: self.cycle_mask_requested.emit(-1))
        self._btn_cycle_next = self._make_btn("Mask ▷", "Cycle to next mask granularity", w=60)
        self._btn_cycle_next.clicked.connect(lambda: self.cycle_mask_requested.emit(1))
        self._btn_accept = self._make_btn("✔ Accept", "Accept current mask and add as POSITIVE (A)")
        self._btn_accept.clicked.connect(self.accept_mask_requested)
        self._btn_propagate = self._make_btn("⟳ Propagate", "Propagate masks through sequence")
        self._btn_propagate.clicked.connect(self.propagate_requested)

        btn_row.addWidget(self._btn_prompt_fg)
        btn_row.addWidget(self._btn_prompt_bg)
        btn_row.addWidget(self._btn_cycle_prev)
        btn_row.addWidget(self._btn_cycle_next)
        btn_row.addWidget(self._btn_accept)
        btn_row.addWidget(self._btn_propagate)
        btn_row.addWidget(self._vsep())

        # Save
        self._btn_save = self._make_btn("💾 Save", "Save annotations (Ctrl+S)")
        self._btn_save.clicked.connect(self.save_requested)
        btn_row.addWidget(self._btn_save)
        btn_row.addStretch()

        root.addLayout(btn_row)
        self._apply_style()

    def _make_btn(self, text, tooltip="", w=None, checkable=False):
        btn = QPushButton(text)
        btn.setToolTip(tooltip)
        btn.setCheckable(checkable)
        if w:
            btn.setFixedWidth(w)
        btn.setFixedHeight(26)
        return btn

    def _vsep(self):
        sep = QFrame()
        sep.setFrameStyle(QFrame.VLine | QFrame.Sunken)
        sep.setFixedWidth(6)
        return sep

    def _apply_style(self):
        self.setStyleSheet("""
            QWidget { background: #0c0c14; color: #c0c0d8; }
            QPushButton {
                background: #181828; border: 1px solid #2a2a45;
                border-radius: 3px; padding: 2px 6px;
                font-size: 10px; color: #b0b0cc;
            }
            QPushButton:hover { background: #202035; border-color: #4040aa; }
            QPushButton:checked { background: #1a2a4a; border-color: #5588ff; color: #88aaff; }
            QPushButton:pressed { background: #141428; }
            QSlider::groove:horizontal { height: 4px; background: #1e1e30; border-radius: 2px; }
            QSlider::handle:horizontal {
                width: 12px; height: 12px; margin: -4px 0;
                background: #5566cc; border-radius: 6px;
            }
            QSlider::sub-page:horizontal { background: #3344aa; border-radius: 2px; }
        """)

    def set_frame_count(self, total: int):
        self._total_frames = total
        self._slider.setMaximum(max(0, total - 1))

    def set_current_frame(self, index: int, timestamp_ms: int):
        self._slider.blockSignals(True)
        self._slider.setValue(index)
        self._slider.blockSignals(False)
        self._frame_label.setText(f"Frame: {index + 1} / {self._total_frames}")
        self._ts_label.setText(f"{timestamp_ms:,} ms")

    def set_sam3_available(self, available: bool):
        for btn in [self._btn_prompt_fg, self._btn_prompt_bg,
                    self._btn_cycle_prev, self._btn_cycle_next,
                    self._btn_accept, self._btn_propagate]:
            btn.setEnabled(available)
        if not available:
            for btn in [self._btn_prompt_fg, self._btn_prompt_bg]:
                btn.setChecked(False)

    def _on_slider_changed(self, value: int):
        self.frame_requested.emit(value)

    def _on_play_clicked(self, checked: bool):
        self._playing = checked
        self._btn_play.setText("⏸" if checked else "▶")
        if checked:
            self._play_timer.start()
        else:
            self._play_timer.stop()
        self.playback_toggled.emit(checked)

    def _on_timer_tick(self):
        next_idx = self._slider.value() + 1
        if next_idx >= self._total_frames:
            self._btn_play.setChecked(False)
            self._on_play_clicked(False)
            return
        self.frame_requested.emit(next_idx)

    def _on_prompt_mode(self, mode: str, checked: bool):
        if not checked:
            self.prompt_mode_changed.emit("none")
            return
        # Uncheck the other
        other = self._btn_prompt_bg if mode == "point_fg" else self._btn_prompt_fg
        other.setChecked(False)
        self.prompt_mode_changed.emit(mode)

    @property
    def prompt_mode(self) -> str:
        if self._btn_prompt_fg.isChecked():
            return "point_fg"
        if self._btn_prompt_bg.isChecked():
            return "point_bg"
        return "none"
