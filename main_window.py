"""
MainWindow: top-level window wiring canvas, track panel, control bar,
and the AnnotationController together.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QStatusBar, QMenuBar, QMenu, QMessageBox, QInputDialog,
    QLabel, QSplitter, QFrame
)
from PySide6.QtCore import Qt, QThread, Signal, QObject
from PySide6.QtGui import QKeySequence, QShortcut, QAction

from annotator.core.controller import AnnotationController
from annotator.core.models import ObservationClass
from annotator.ui.canvas import ImageCanvas
from annotator.ui.track_panel import TrackPanel
from annotator.ui.control_bar import ControlBar
from annotator.ui.project_dialog import ProjectDialog


# ---------------------------------------------------------------------------
# Worker thread for SAM3 propagation (avoid freezing UI)
# ---------------------------------------------------------------------------

class PropagateWorker(QObject):
    finished = Signal(dict)   # frame_index -> mask

    def __init__(self, controller: AnnotationController):
        super().__init__()
        self._controller = controller

    def run(self):
        result = self._controller.propagate_current_track()
        self.finished.emit(result)


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Static Object Annotator")
        self.resize(1400, 860)

        self.controller = AnnotationController(self)
        self._prompt_mode = "none"   # "point_fg" | "point_bg" | "text" | "none"

        self._build_menu()
        self._build_ui()
        self._connect_signals()
        self._apply_style()

        # Keyboard shortcuts
        QShortcut(QKeySequence(Qt.Key_Right),  self, self.controller.next_frame)
        QShortcut(QKeySequence(Qt.Key_Left),   self, self.controller.prev_frame)
        QShortcut(QKeySequence("P"),           self, self._on_add_positive)
        QShortcut(QKeySequence("N"),           self, self._on_add_not_visible)
        QShortcut(QKeySequence("Delete"),      self, self.controller.remove_observation_from_selected)
        QShortcut(QKeySequence("A"),           self, self._on_accept_mask)
        QShortcut(QKeySequence("Ctrl+S"),      self, self.controller.save)
        QShortcut(QKeySequence("Ctrl+N"),      self, self._new_track_shortcut)
        QShortcut(QKeySequence("Space"),       self, self._toggle_play)
        # Mask cycling: [ and ]
        QShortcut(QKeySequence("["),           self, lambda: self._cycle_mask(-1))
        QShortcut(QKeySequence("]"),           self, lambda: self._cycle_mask(1))

    def _build_menu(self):
        mb = self.menuBar()

        file_menu = mb.addMenu("&File")
        open_act = QAction("&Open Project…", self)
        open_act.setShortcut("Ctrl+O")
        open_act.triggered.connect(self._open_project)
        save_act = QAction("&Save", self)
        save_act.setShortcut("Ctrl+S")
        save_act.triggered.connect(self.controller.save)
        file_menu.addAction(open_act)
        file_menu.addAction(save_act)

        sam_menu = mb.addMenu("&SAM3")
        load_sam_act = QAction("Load SAM3 Model", self)
        load_sam_act.triggered.connect(self._load_sam3)
        sam_menu.addAction(load_sam_act)

        track_menu = mb.addMenu("&Tracks")
        new_track_act = QAction("New Track (Ctrl+N)", self)
        new_track_act.triggered.connect(self.controller.create_track)
        track_menu.addAction(new_track_act)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Splitter: track panel | main area
        splitter = QSplitter(Qt.Horizontal)

        # Track panel (left)
        self.track_panel = TrackPanel()
        splitter.addWidget(self.track_panel)

        # Main area (canvas + control bar)
        main_area = QWidget()
        main_layout = QVBoxLayout(main_area)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # SAM3 status badge
        self._sam3_badge = QLabel("SAM3: not loaded")
        self._sam3_badge.setAlignment(Qt.AlignRight)
        self._sam3_badge.setStyleSheet(
            "background: #1a0a0a; color: #aa4444; "
            "padding: 2px 8px; font-size: 10px; font-family: 'Courier New';"
        )
        main_layout.addWidget(self._sam3_badge)

        self.canvas = ImageCanvas()
        main_layout.addWidget(self.canvas, stretch=1)

        self.control_bar = ControlBar()
        main_layout.addWidget(self.control_bar)

        splitter.addWidget(main_area)
        splitter.setSizes([280, 1100])

        root.addWidget(splitter)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Open a project to begin (File → Open Project)")

    def _connect_signals(self):
        ctrl = self.controller

        # Controller → UI
        ctrl.frame_changed.connect(self._on_frame_changed)
        ctrl.tracks_changed.connect(self._on_tracks_changed)
        ctrl.track_selected.connect(self._on_track_selected)
        ctrl.masks_ready.connect(self._on_masks_ready)
        ctrl.status_message.connect(self.status_bar.showMessage)
        ctrl.sam3_status_changed.connect(self._on_sam3_status)

        # Canvas → controller
        self.canvas.clicked.connect(self._on_canvas_click)

        # Control bar → controller
        self.control_bar.frame_requested.connect(ctrl.go_to_frame)
        self.control_bar.add_positive_requested.connect(self._on_add_positive)
        self.control_bar.add_not_visible_requested.connect(self._on_add_not_visible)
        self.control_bar.remove_observation_requested.connect(
            ctrl.remove_observation_from_selected
        )
        self.control_bar.prompt_mode_changed.connect(self._on_prompt_mode_changed)
        self.control_bar.propagate_requested.connect(self._on_propagate)
        self.control_bar.cycle_mask_requested.connect(self._cycle_mask)
        self.control_bar.accept_mask_requested.connect(self._on_accept_mask)
        self.control_bar.save_requested.connect(ctrl.save)

        # Track panel → controller
        self.track_panel.track_selected.connect(ctrl.select_track)
        self.track_panel.create_track_requested.connect(ctrl.create_track)
        self.track_panel.delete_track_requested.connect(ctrl.delete_track)
        self.track_panel.merge_tracks_requested.connect(ctrl.merge_tracks)
        self.track_panel.split_track_requested.connect(ctrl.split_track)
        self.track_panel.label_changed.connect(ctrl.set_track_label)
        self.track_panel.timestamp_mark_requested.connect(self._on_timestamp_mark)

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow { background: #0a0a12; }
            QMenuBar { background: #0c0c18; color: #c0c0d8; border-bottom: 1px solid #1e1e30; }
            QMenuBar::item:selected { background: #1e1e38; }
            QMenu { background: #0f0f1e; color: #c0c0d8; border: 1px solid #2a2a40; }
            QMenu::item:selected { background: #1e2a4a; }
            QStatusBar { background: #090912; color: #666688; font-size: 10px; font-family: Courier New; }
            QSplitter::handle { background: #1a1a28; width: 2px; }
        """)

    # ------------------------------------------------------------------ #
    # Controller callbacks                                                 #
    # ------------------------------------------------------------------ #

    def _on_frame_changed(self, frame_info, frame_index: int):
        self.canvas.load_frame(frame_info.path, frame_info.timestamp_ms)
        self.control_bar.set_current_frame(frame_index, frame_info.timestamp_ms)
        self._refresh_canvas_tracks()
        self._refresh_status_strip()

    def _on_tracks_changed(self):
        ann = self.controller.annotation_set
        tracks = ann.tracks if ann else []
        self.track_panel.refresh(tracks, self.controller.selected_track_id)
        self._refresh_canvas_tracks()
        self._refresh_status_strip()

    def _on_track_selected(self, track_id):
        ann = self.controller.annotation_set
        tracks = ann.tracks if ann else []
        self.track_panel.refresh(tracks, track_id)
        self._refresh_canvas_tracks()
        self._refresh_status_strip()

    def _on_masks_ready(self, frame_index: int, masks: list):
        mask = self.controller.current_candidate_mask()
        self.canvas.set_candidate_mask(mask)

    def _on_sam3_status(self, available: bool):
        if available:
            self._sam3_badge.setText("SAM3: ✓ active")
            self._sam3_badge.setStyleSheet(
                "background: #0a1a0a; color: #44cc44; "
                "padding: 2px 8px; font-size: 10px; font-family: 'Courier New';"
            )
        else:
            self._sam3_badge.setText("SAM3: not loaded")
            self._sam3_badge.setStyleSheet(
                "background: #1a0a0a; color: #aa4444; "
                "padding: 2px 8px; font-size: 10px; font-family: 'Courier New';"
            )
        self.control_bar.set_sam3_available(available)

    # ------------------------------------------------------------------ #
    # Canvas click → SAM3 prompting                                        #
    # ------------------------------------------------------------------ #

    def _on_canvas_click(self, x: int, y: int, button):
        if self._prompt_mode in ("point_fg", "point_bg"):
            if not self.controller.selected_track_id:
                self.status_bar.showMessage(
                    "Select or create a track first before prompting."
                )
                return
            fg = self._prompt_mode == "point_fg"
            seq_idx = self.controller.current_frame_index_in_sequence()
            self.controller.prompt_point(seq_idx, x, y, fg)

    # ------------------------------------------------------------------ #
    # Observation actions                                                  #
    # ------------------------------------------------------------------ #

    def _on_add_positive(self):
        mask = self.controller.current_candidate_mask()
        self.controller.add_positive_observation(mask)
        # Clear candidate after accepting
        self.canvas.set_candidate_mask(None)

    def _on_add_not_visible(self):
        self.controller.add_not_visible_observation()

    def _on_accept_mask(self):
        mask = self.controller.current_candidate_mask()
        if mask is not None:
            self.controller.add_positive_observation(mask)
            self.canvas.set_candidate_mask(None)
        else:
            self.status_bar.showMessage("No candidate mask to accept. Prompt first.")

    def _cycle_mask(self, direction: int):
        mask = self.controller.cycle_candidate_mask(direction)
        self.canvas.set_candidate_mask(mask)

    # ------------------------------------------------------------------ #
    # Propagation                                                          #
    # ------------------------------------------------------------------ #

    def _on_propagate(self):
        if not self.controller.selected_track_id:
            self.status_bar.showMessage("Select a track before propagating.")
            return
        if not self.controller.sam3_session:
            self.status_bar.showMessage("SAM3 not active. Load model first.")
            return
        # Run in thread to avoid freezing UI
        self._prop_thread = QThread()
        self._prop_worker = PropagateWorker(self.controller)
        self._prop_worker.moveToThread(self._prop_thread)
        self._prop_thread.started.connect(self._prop_worker.run)
        self._prop_worker.finished.connect(self._on_propagation_done)
        self._prop_worker.finished.connect(self._prop_thread.quit)
        self._prop_thread.start()
        self.status_bar.showMessage("Propagating… (see console for progress)")

    def _on_propagation_done(self, result: dict):
        if not result:
            self.status_bar.showMessage("Propagation returned no masks.")
            return
        frame = self.controller.current_frame
        if not frame:
            return
        # Find current sequence frames
        seq = next(
            (s for s in self.controller.sequences if s.sequence_id == frame.sequence_id),
            None
        )
        if seq:
            self.controller.bulk_add_propagated_masks(
                self.controller.selected_track_id,
                result,
                frame.sequence_id,
                seq.frames,
            )

    # ------------------------------------------------------------------ #
    # Timestamp marks                                                      #
    # ------------------------------------------------------------------ #

    def _on_timestamp_mark(self, key: str):
        if key == "last_before":
            self.controller.mark_last_not_present_before()
            self.status_bar.showMessage("Marked: last time location was absent BEFORE object.")
        elif key == "first_after":
            self.controller.mark_first_not_present_after()
            self.status_bar.showMessage("Marked: first time location was absent AFTER object.")

    # ------------------------------------------------------------------ #
    # Misc                                                                 #
    # ------------------------------------------------------------------ #

    def _on_prompt_mode_changed(self, mode: str):
        self._prompt_mode = mode
        if mode == "none":
            self.status_bar.showMessage("Prompt mode off.")
        elif mode == "point_fg":
            self.status_bar.showMessage("Click on the object to prompt foreground.")
        elif mode == "point_bg":
            self.status_bar.showMessage("Click background to help refine the mask.")

    def _new_track_shortcut(self):
        self.controller.create_track()

    def _toggle_play(self):
        # Simulate clicking the play button
        btn = self.control_bar._btn_play
        btn.setChecked(not btn.isChecked())
        self.control_bar._on_play_clicked(btn.isChecked())

    def _load_sam3(self):
        self.status_bar.showMessage("Loading SAM3 model… (this may take 30s+)")
        ok = self.controller.load_sam3()
        if not ok:
            QMessageBox.warning(
                self, "SAM3 Load Failed",
                "Could not load SAM3. Make sure:\n"
                "1. SAM3 is installed: git clone https://github.com/facebookresearch/sam3\n"
                "   cd sam3 && pip install -e .\n"
                "2. You have HuggingFace access: hf auth login\n"
                "3. CUDA is available (requires GPU)\n\n"
                "The annotator still works without SAM3 for manual annotation."
            )

    def _open_project(self):
        dlg = ProjectDialog(self)
        if dlg.exec() == ProjectDialog.Accepted:
            self.controller.open_project(
                dlg.root_dir, dlg.location_tag, dlg.sequence_ids
            )
            self.control_bar.set_frame_count(len(self.controller.all_frames))
            self.control_bar.set_sam3_available(self.controller.sam3.available)

    def _refresh_canvas_tracks(self):
        ann = self.controller.annotation_set
        tracks = ann.tracks if ann else []
        ts = self.controller.current_frame.timestamp_ms if self.controller.current_frame else None
        self.canvas.set_tracks(tracks, self.controller.selected_track_id, ts)

    def _refresh_status_strip(self):
        """Update the bottom color strip for the selected track."""
        if not self.controller.selected_track_id or not self.controller.annotation_set:
            self.canvas.set_status_strip([], 0)
            return
        track = self.controller.annotation_set.get_track(
            self.controller.selected_track_id
        )
        if not track:
            self.canvas.set_status_strip([], 0)
            return
        # Build status list matching all frames
        obs_map = {o.timestamp_ms: o.obs_class for o in track.observations}
        statuses = [
            obs_map.get(f.timestamp_ms)
            for f in self.controller.all_frames
        ]
        self.canvas.set_status_strip(statuses, self.controller.current_frame_index)
