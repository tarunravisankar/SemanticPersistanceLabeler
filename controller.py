"""
AnnotationController: the central state machine connecting dataset loading,
SAM3 session management, and annotation data.

The GUI calls into this controller; the controller emits Qt signals.
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional
import numpy as np

from PySide6.QtCore import QObject, Signal

from annotator.core.dataset import DatasetLoader, SequenceInfo, FrameInfo
from annotator.core.models import (
    AnnotationSet, ObjectTrack, Observation, ObservationClass
)
from annotator.sam3_integration.sam3_wrapper import (
    SAM3Manager, SAM3Session, mask_to_rle, rle_to_mask
)

logger = logging.getLogger(__name__)


class AnnotationController(QObject):
    """
    Central controller for the annotation session.

    Signals:
        frame_changed(frame_info, frame_index)  - navigated to a new frame
        tracks_changed()                         - track list modified
        track_selected(track_id or None)         - selection changed
        masks_ready(frame_index, masks_list)     - SAM3 returned candidate masks
        status_message(str)                      - message for status bar
        sam3_status_changed(bool)                - SAM3 available/unavailable
    """

    frame_changed = Signal(object, int)          # FrameInfo, index
    tracks_changed = Signal()
    track_selected = Signal(object)              # str track_id or None
    masks_ready = Signal(int, list)              # frame_index, [np.ndarray]
    status_message = Signal(str)
    sam3_status_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.loader: Optional[DatasetLoader] = None
        self.annotation_set: Optional[AnnotationSet] = None
        self.sequences: list[SequenceInfo] = []
        self.all_frames: list[FrameInfo] = []    # Flattened across sequences
        self.current_frame_index: int = 0
        self.selected_track_id: Optional[str] = None

        # SAM3
        self.sam3 = SAM3Manager()
        self.sam3_session: Optional[SAM3Session] = None
        self._current_sequence_idx: int = -1
        # Candidate masks from last SAM3 prompt; user cycles through these
        self._candidate_masks: list[np.ndarray] = []
        self._candidate_mask_cursor: int = 0

    # ------------------------------------------------------------------ #
    # Project / dataset setup                                              #
    # ------------------------------------------------------------------ #

    def open_project(
        self,
        root_dir: Path,
        location_tag: str,
        sequence_ids: Optional[list[str]] = None,
    ):
        self.loader = DatasetLoader(root_dir)
        self.sequences = self.loader.load_sequences(location_tag, sequence_ids)
        if not self.sequences:
            self.status_message.emit(f"No sequences found for location '{location_tag}'")
            return

        # Flatten all frames across sequences (sorted by timestamp within each seq)
        self.all_frames = []
        for seq in self.sequences:
            self.all_frames.extend(seq.frames)

        # Load or create annotation set
        ann_dir = self.loader.get_annotation_output_dir(location_tag)
        self.annotation_set = AnnotationSet.load_or_create(ann_dir, location_tag)

        # Register sequences
        for seq in self.sequences:
            if seq.sequence_id not in self.annotation_set.analyzed_sequences:
                self.annotation_set.analyzed_sequences.append(seq.sequence_id)
            self.annotation_set.sequence_time_ranges[seq.sequence_id] = (
                seq.start_ms, seq.end_ms
            )

        self.current_frame_index = 0
        self.selected_track_id = None
        self.tracks_changed.emit()
        self.status_message.emit(
            f"Loaded {len(self.all_frames)} frames across "
            f"{len(self.sequences)} sequences for '{location_tag}'"
        )
        if self.all_frames:
            self.frame_changed.emit(self.all_frames[0], 0)

    def save(self):
        if self.annotation_set and self.loader:
            ann_dir = self.loader.get_annotation_output_dir(
                self.annotation_set.location_tag
            )
            path = self.annotation_set.save(ann_dir)
            self.status_message.emit(f"Saved → {path}")

    # ------------------------------------------------------------------ #
    # Navigation                                                           #
    # ------------------------------------------------------------------ #

    def go_to_frame(self, index: int):
        if not self.all_frames:
            return
        index = max(0, min(index, len(self.all_frames) - 1))
        self.current_frame_index = index
        frame = self.all_frames[index]
        self._ensure_sam3_session(frame)
        self.frame_changed.emit(frame, index)

    def next_frame(self):
        self.go_to_frame(self.current_frame_index + 1)

    def prev_frame(self):
        self.go_to_frame(self.current_frame_index - 1)

    def go_to_timestamp(self, timestamp_ms: int):
        """Jump to the frame closest to the given timestamp."""
        if not self.all_frames:
            return
        idx = min(
            range(len(self.all_frames)),
            key=lambda i: abs(self.all_frames[i].timestamp_ms - timestamp_ms),
        )
        self.go_to_frame(idx)

    @property
    def current_frame(self) -> Optional[FrameInfo]:
        if self.all_frames and 0 <= self.current_frame_index < len(self.all_frames):
            return self.all_frames[self.current_frame_index]
        return None

    def current_frame_index_in_sequence(self) -> int:
        """Returns the index of the current frame within its own sequence."""
        frame = self.current_frame
        if not frame:
            return 0
        for seq in self.sequences:
            if seq.sequence_id == frame.sequence_id:
                for i, f in enumerate(seq.frames):
                    if f.timestamp_ms == frame.timestamp_ms:
                        return i
        return 0

    # ------------------------------------------------------------------ #
    # SAM3 session management                                              #
    # ------------------------------------------------------------------ #

    def _ensure_sam3_session(self, frame: FrameInfo):
        """Open a SAM3 session when we switch sequences."""
        seq_idx = next(
            (i for i, s in enumerate(self.sequences)
             if s.sequence_id == frame.sequence_id), -1
        )
        if seq_idx == self._current_sequence_idx:
            return  # Same sequence, keep session
        self._current_sequence_idx = seq_idx
        self.sam3_session = None
        if self.sam3.available:
            seq = self.sequences[seq_idx]
            rgb_dir = seq.frames[0].path.parent
            self.sam3_session = self.sam3.open_session(rgb_dir)
            self.sam3_status_changed.emit(self.sam3_session is not None)

    def load_sam3(self) -> bool:
        ok = self.sam3.load_model()
        self.sam3_status_changed.emit(ok)
        if ok:
            # Re-open session for current sequence
            if self.current_frame:
                self._current_sequence_idx = -1
                self._ensure_sam3_session(self.current_frame)
        return ok

    # ------------------------------------------------------------------ #
    # Prompting / mask generation                                          #
    # ------------------------------------------------------------------ #

    def prompt_point(
        self,
        frame_index_in_seq: int,
        x: int,
        y: int,
        foreground: bool = True,
    ) -> list[np.ndarray]:
        """Send a click prompt to SAM3 and cache candidate masks."""
        if not self.sam3_session:
            self.status_message.emit("SAM3 not active — annotate manually.")
            return []
        label = 1 if foreground else 0
        masks = self.sam3_session.add_point_prompt(
            frame_index_in_seq, [(x, y)], [label]
        )
        self._candidate_masks = masks
        self._candidate_mask_cursor = 0
        self.masks_ready.emit(frame_index_in_seq, masks)
        return masks

    def prompt_text(self, frame_index_in_seq: int, text: str) -> list[np.ndarray]:
        if not self.sam3_session:
            return []
        masks = self.sam3_session.add_text_prompt(frame_index_in_seq, text)
        self._candidate_masks = masks
        self._candidate_mask_cursor = 0
        self.masks_ready.emit(frame_index_in_seq, masks)
        return masks

    def cycle_candidate_mask(self, direction: int = 1) -> Optional[np.ndarray]:
        """Cycle forward/backward through granularity candidates."""
        if not self._candidate_masks:
            return None
        n = len(self._candidate_masks)
        self._candidate_mask_cursor = (self._candidate_mask_cursor + direction) % n
        return self._candidate_masks[self._candidate_mask_cursor]

    def current_candidate_mask(self) -> Optional[np.ndarray]:
        if not self._candidate_masks:
            return None
        return self._candidate_masks[self._candidate_mask_cursor]

    def propagate_current_track(self) -> dict[int, np.ndarray]:
        """Propagate masks for the current session through all remaining frames."""
        if not self.sam3_session:
            return {}
        self.status_message.emit("Propagating masks... (this may take a moment)")
        result = self.sam3_session.propagate()
        self.status_message.emit(f"Propagation complete: {len(result)} frames.")
        return result

    # ------------------------------------------------------------------ #
    # Track management                                                     #
    # ------------------------------------------------------------------ #

    def create_track(self, label: str = "") -> ObjectTrack:
        assert self.annotation_set
        track = ObjectTrack(label=label)
        self.annotation_set.add_track(track)
        self.selected_track_id = track.track_id
        self.tracks_changed.emit()
        self.track_selected.emit(track.track_id)
        return track

    def select_track(self, track_id: Optional[str]):
        self.selected_track_id = track_id
        self.track_selected.emit(track_id)

    def delete_track(self, track_id: str):
        assert self.annotation_set
        self.annotation_set.remove_track(track_id)
        if self.selected_track_id == track_id:
            self.selected_track_id = None
            self.track_selected.emit(None)
        self.tracks_changed.emit()

    def merge_tracks(self, track_id_a: str, track_id_b: str):
        assert self.annotation_set
        merged = self.annotation_set.merge_tracks(track_id_a, track_id_b)
        if merged:
            self.selected_track_id = merged.track_id
            self.track_selected.emit(merged.track_id)
            self.tracks_changed.emit()
            self.status_message.emit(f"Merged tracks into {merged.track_id[:8]}...")

    def split_track(self, track_id: str):
        """Split the given track at the current frame timestamp."""
        assert self.annotation_set
        frame = self.current_frame
        if not frame:
            return
        a, b = self.annotation_set.split_track(track_id, frame.timestamp_ms)
        if a and b:
            self.tracks_changed.emit()
            self.status_message.emit(f"Split track at {frame.timestamp_ms} ms")

    def add_observation_to_selected(
        self,
        obs_class: ObservationClass,
        mask: Optional[np.ndarray] = None,
    ):
        """Add (or update) an observation on the currently selected track."""
        frame = self.current_frame
        if not frame or not self.selected_track_id or not self.annotation_set:
            return
        track = self.annotation_set.get_track(self.selected_track_id)
        if not track:
            return

        mask_rle = mask_to_rle(mask) if mask is not None else None
        obs = Observation(
            timestamp_ms=frame.timestamp_ms,
            sequence_id=frame.sequence_id,
            frame_path=str(frame.path),
            obs_class=obs_class,
            mask_rle=mask_rle,
        )
        # Replace if same timestamp already exists
        track.observations = [
            o for o in track.observations if o.timestamp_ms != frame.timestamp_ms
        ]
        track.add_observation(obs)
        self.tracks_changed.emit()

    def add_positive_observation(self, mask: Optional[np.ndarray] = None):
        self.add_observation_to_selected(ObservationClass.POSITIVE, mask)

    def add_not_visible_observation(self):
        self.add_observation_to_selected(ObservationClass.NOT_VISIBLE)

    def remove_observation_from_selected(self):
        frame = self.current_frame
        if not frame or not self.selected_track_id or not self.annotation_set:
            return
        track = self.annotation_set.get_track(self.selected_track_id)
        if track:
            track.remove_observation(frame.timestamp_ms)
            self.tracks_changed.emit()

    def mark_last_not_present_before(self):
        """Mark the current frame as 'last time location observed WITHOUT the object'."""
        frame = self.current_frame
        if not frame or not self.selected_track_id or not self.annotation_set:
            return
        track = self.annotation_set.get_track(self.selected_track_id)
        if track:
            track.last_not_present_before_ms = frame.timestamp_ms
            self.tracks_changed.emit()

    def mark_first_not_present_after(self):
        """Mark the current frame as 'first time location observed WITHOUT object after removal'."""
        frame = self.current_frame
        if not frame or not self.selected_track_id or not self.annotation_set:
            return
        track = self.annotation_set.get_track(self.selected_track_id)
        if track:
            track.first_not_present_after_ms = frame.timestamp_ms
            self.tracks_changed.emit()

    def set_track_label(self, track_id: str, label: str):
        if not self.annotation_set:
            return
        track = self.annotation_set.get_track(track_id)
        if track:
            track.label = label
            self.tracks_changed.emit()

    def get_current_frame_observation(self, track_id: str) -> Optional[Observation]:
        frame = self.current_frame
        if not frame or not self.annotation_set:
            return None
        track = self.annotation_set.get_track(track_id)
        return track.get_observation_at(frame.timestamp_ms) if track else None

    def bulk_add_propagated_masks(
        self,
        track_id: str,
        propagated: dict[int, np.ndarray],
        sequence_id: str,
        frames: list[FrameInfo],
    ):
        """
        Add all propagated masks from a SAM3 propagation run as POSITIVE observations.
        frame_index_in_seq -> mask mapping from SAM3.
        """
        if not self.annotation_set:
            return
        track = self.annotation_set.get_track(track_id)
        if not track:
            return
        for frame_idx, mask in propagated.items():
            if frame_idx >= len(frames):
                continue
            frame = frames[frame_idx]
            obs = Observation(
                timestamp_ms=frame.timestamp_ms,
                sequence_id=sequence_id,
                frame_path=str(frame.path),
                obs_class=ObservationClass.POSITIVE,
                mask_rle=mask_to_rle(mask),
            )
            # Don't overwrite existing
            if not track.get_observation_at(frame.timestamp_ms):
                track.add_observation(obs)
        self.tracks_changed.emit()
        self.status_message.emit(
            f"Added {len(propagated)} propagated observations to track."
        )
