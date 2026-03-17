"""
Core data models for the static object annotation system.
"""

from __future__ import annotations
import json
import uuid
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Optional
import numpy as np


class ObservationClass(IntEnum):
    POSITIVE = 1       # Object is visibly present
    NOT_VISIBLE = 2    # Object location occluded/out of frame — can't confirm absence
    # NOTE: ABSENT is intentionally not stored as an observation —
    # it terminates the track. Use it only in the UI to signal track-end.


@dataclass
class Observation:
    """A single frame observation of a tracked object."""
    timestamp_ms: int
    sequence_id: str
    frame_path: str                          # Absolute path to the source image
    obs_class: ObservationClass = ObservationClass.POSITIVE
    # Segmentation mask stored as RLE dict or None for NOT_VISIBLE
    mask_rle: Optional[dict] = None          # {"counts": ..., "size": [H, W]}

    def to_dict(self) -> dict:
        return {
            "timestamp_ms": self.timestamp_ms,
            "sequence_id": self.sequence_id,
            "frame_path": self.frame_path,
            "obs_class": int(self.obs_class),
            "mask_rle": self.mask_rle,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Observation":
        return cls(
            timestamp_ms=d["timestamp_ms"],
            sequence_id=d["sequence_id"],
            frame_path=d["frame_path"],
            obs_class=ObservationClass(d["obs_class"]),
            mask_rle=d.get("mask_rle"),
        )


@dataclass
class ObjectTrack:
    """
    A single annotation instance for one uninterrupted presence of a static object.
    If the object moves, it becomes a new ObjectTrack.
    """
    track_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    label: str = ""                          # Semantic label (e.g. "chair", "backpack")

    # --- The 4 key timestamps ---
    # First frame where the object was observed
    first_observed_ms: Optional[int] = None
    # Last frame where the object was observed
    last_observed_ms: Optional[int] = None
    # Last timestamp the location was observed WITHOUT the object (before placement)
    last_not_present_before_ms: Optional[int] = None
    # First timestamp the location was observed WITHOUT the object (after removal)
    first_not_present_after_ms: Optional[int] = None

    observations: list[Observation] = field(default_factory=list)

    # Which sequences contributed to this track
    contributing_sequences: list[str] = field(default_factory=list)

    # UI state (not serialized)
    _is_selected: bool = field(default=False, init=False, repr=False)

    def add_observation(self, obs: Observation):
        self.observations.append(obs)
        self.observations.sort(key=lambda o: o.timestamp_ms)
        if self.observations:
            pos_obs = [o for o in self.observations if o.obs_class == ObservationClass.POSITIVE]
            if pos_obs:
                self.first_observed_ms = pos_obs[0].timestamp_ms
                self.last_observed_ms = pos_obs[-1].timestamp_ms
        if obs.sequence_id not in self.contributing_sequences:
            self.contributing_sequences.append(obs.sequence_id)

    def remove_observation(self, timestamp_ms: int):
        self.observations = [o for o in self.observations if o.timestamp_ms != timestamp_ms]
        if self.observations:
            pos_obs = [o for o in self.observations if o.obs_class == ObservationClass.POSITIVE]
            if pos_obs:
                self.first_observed_ms = pos_obs[0].timestamp_ms
                self.last_observed_ms = pos_obs[-1].timestamp_ms
        # Refresh contributing sequences
        self.contributing_sequences = list({o.sequence_id for o in self.observations})

    def get_observation_at(self, timestamp_ms: int) -> Optional[Observation]:
        for obs in self.observations:
            if obs.timestamp_ms == timestamp_ms:
                return obs
        return None

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "first_observed_ms": self.first_observed_ms,
            "last_observed_ms": self.last_observed_ms,
            "last_not_present_before_ms": self.last_not_present_before_ms,
            "first_not_present_after_ms": self.first_not_present_after_ms,
            "contributing_sequences": self.contributing_sequences,
            "observations": [o.to_dict() for o in self.observations],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ObjectTrack":
        track = cls(
            track_id=d["track_id"],
            label=d.get("label", ""),
            first_observed_ms=d.get("first_observed_ms"),
            last_observed_ms=d.get("last_observed_ms"),
            last_not_present_before_ms=d.get("last_not_present_before_ms"),
            first_not_present_after_ms=d.get("first_not_present_after_ms"),
            contributing_sequences=d.get("contributing_sequences", []),
        )
        track.observations = [Observation.from_dict(o) for o in d.get("observations", [])]
        return track


@dataclass
class AnnotationSet:
    """
    Top-level annotation set for a location tag.
    One file per location, containing all tracks across analyzed sequences.
    """
    location_tag: str
    analyzed_sequences: list[str] = field(default_factory=list)
    # sequence_id -> (start_ms, end_ms)
    sequence_time_ranges: dict[str, tuple[Optional[int], Optional[int]]] = field(default_factory=dict)
    tracks: list[ObjectTrack] = field(default_factory=list)

    def add_track(self, track: ObjectTrack):
        self.tracks.append(track)

    def remove_track(self, track_id: str):
        self.tracks = [t for t in self.tracks if t.track_id != track_id]

    def get_track(self, track_id: str) -> Optional[ObjectTrack]:
        return next((t for t in self.tracks if t.track_id == track_id), None)

    def merge_tracks(self, track_id_a: str, track_id_b: str) -> Optional[ObjectTrack]:
        """
        Join two tracks into one (e.g. bridging across sequences or occlusions).
        Keeps track_a's ID, merges all observations, recomputes timestamps.
        """
        a = self.get_track(track_id_a)
        b = self.get_track(track_id_b)
        if not a or not b:
            return None
        for obs in b.observations:
            a.add_observation(obs)
        # Merge boundary timestamps conservatively
        if b.last_not_present_before_ms is not None:
            if a.last_not_present_before_ms is None:
                a.last_not_present_before_ms = b.last_not_present_before_ms
            else:
                a.last_not_present_before_ms = min(
                    a.last_not_present_before_ms, b.last_not_present_before_ms
                )
        if b.first_not_present_after_ms is not None:
            if a.first_not_present_after_ms is None:
                a.first_not_present_after_ms = b.first_not_present_after_ms
            else:
                a.first_not_present_after_ms = max(
                    a.first_not_present_after_ms, b.first_not_present_after_ms
                )
        a.label = a.label or b.label
        self.remove_track(track_id_b)
        return a

    def split_track(
        self, track_id: str, split_timestamp_ms: int
    ) -> tuple[Optional[ObjectTrack], Optional[ObjectTrack]]:
        """
        Split a track at a given timestamp into two separate tracks.
        Observations before split_timestamp_ms stay in the original track;
        observations >= split_timestamp_ms go into a new track.
        """
        original = self.get_track(track_id)
        if not original:
            return None, None

        before = [o for o in original.observations if o.timestamp_ms < split_timestamp_ms]
        after = [o for o in original.observations if o.timestamp_ms >= split_timestamp_ms]

        original.observations = before
        # Recompute timestamps
        pos_before = [o for o in before if o.obs_class == ObservationClass.POSITIVE]
        original.first_observed_ms = pos_before[0].timestamp_ms if pos_before else None
        original.last_observed_ms = pos_before[-1].timestamp_ms if pos_before else None
        original.first_not_present_after_ms = None  # Now unknown at split point
        original.contributing_sequences = list({o.sequence_id for o in before})

        new_track = ObjectTrack(label=original.label)
        new_track.last_not_present_before_ms = None  # Unknown before split
        new_track.first_not_present_after_ms = original.first_not_present_after_ms
        for obs in after:
            new_track.add_observation(obs)
        self.add_track(new_track)
        return original, new_track

    def save(self, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{self.location_tag}_annotations.json"
        data = {
            "location_tag": self.location_tag,
            "analyzed_sequences": self.analyzed_sequences,
            "sequence_time_ranges": {
                k: list(v) for k, v in self.sequence_time_ranges.items()
            },
            "tracks": [t.to_dict() for t in self.tracks],
        }
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        return output_path

    @classmethod
    def load(cls, path: Path) -> "AnnotationSet":
        with open(path) as f:
            data = json.load(f)
        ann = cls(
            location_tag=data["location_tag"],
            analyzed_sequences=data.get("analyzed_sequences", []),
        )
        ann.sequence_time_ranges = {
            k: tuple(v) for k, v in data.get("sequence_time_ranges", {}).items()
        }
        ann.tracks = [ObjectTrack.from_dict(t) for t in data.get("tracks", [])]
        return ann

    @classmethod
    def load_or_create(cls, output_dir: Path, location_tag: str) -> "AnnotationSet":
        path = output_dir / f"{location_tag}_annotations.json"
        if path.exists():
            return cls.load(path)
        return cls(location_tag=location_tag)
