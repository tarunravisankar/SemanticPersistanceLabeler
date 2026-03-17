"""
Dataset loading utilities.

Expected structure:
    <root>/<extracted_data>/<location_tag>/<sequence_id>/rgb/<images>

Timestamps are extracted from filenames (ms since epoch by default).
The TimestampExtractor is designed to be swappable for other strategies.
"""

from __future__ import annotations
import re
from pathlib import Path
from typing import Optional, Protocol
from dataclasses import dataclass


# --------------------------------------------------------------------------- #
# Timestamp extraction strategies                                              #
# --------------------------------------------------------------------------- #

class TimestampExtractor(Protocol):
    """Protocol for extracting a timestamp (ms) from a file path."""
    def extract(self, path: Path) -> Optional[int]:
        ...


class FilenameTimestampExtractor:
    """
    Extracts the timestamp from the filename stem.
    Looks for the first long numeric run (≥10 digits = ms-epoch range).
    E.g. "1700000000123_rgb.jpg" → 1700000000123
    """
    def extract(self, path: Path) -> Optional[int]:
        stem = path.stem
        # Try to find a 10+ digit number (covers ms-epoch timestamps)
        matches = re.findall(r"\d{10,}", stem)
        if matches:
            return int(matches[0])
        # Fallback: any numeric run
        matches = re.findall(r"\d+", stem)
        if matches:
            return int("".join(matches))
        return None


# --------------------------------------------------------------------------- #
# Frame and sequence data structures                                           #
# --------------------------------------------------------------------------- #

@dataclass
class FrameInfo:
    path: Path
    timestamp_ms: int
    sequence_id: str
    location_tag: str


@dataclass
class SequenceInfo:
    sequence_id: str
    location_tag: str
    frames: list[FrameInfo]

    @property
    def start_ms(self) -> Optional[int]:
        return self.frames[0].timestamp_ms if self.frames else None

    @property
    def end_ms(self) -> Optional[int]:
        return self.frames[-1].timestamp_ms if self.frames else None

    @property
    def frame_paths(self) -> list[Path]:
        return [f.path for f in self.frames]


# --------------------------------------------------------------------------- #
# Dataset scanner                                                              #
# --------------------------------------------------------------------------- #

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


class DatasetLoader:
    """
    Scans the dataset directory structure and returns SequenceInfo objects.

    root/
      extracted_data/
        <location_tag>/
          <sequence_id>/
            rgb/
              <images>
    """

    def __init__(
        self,
        root_dir: Path,
        extractor: TimestampExtractor = None,
        extracted_data_subdir: str = "extracted_data",
    ):
        self.root_dir = Path(root_dir)
        self.extractor = extractor or FilenameTimestampExtractor()
        self.extracted_data_subdir = extracted_data_subdir

    def get_extracted_root(self) -> Path:
        return self.root_dir / self.extracted_data_subdir

    def list_location_tags(self) -> list[str]:
        extracted = self.get_extracted_root()
        if not extracted.exists():
            return []
        return sorted(p.name for p in extracted.iterdir() if p.is_dir())

    def list_sequences(self, location_tag: str) -> list[str]:
        loc_dir = self.get_extracted_root() / location_tag
        if not loc_dir.exists():
            return []
        return sorted(p.name for p in loc_dir.iterdir() if p.is_dir())

    def load_sequence(self, location_tag: str, sequence_id: str) -> Optional[SequenceInfo]:
        rgb_dir = self.get_extracted_root() / location_tag / sequence_id / "rgb"
        if not rgb_dir.exists():
            return None

        frames = []
        for img_path in sorted(rgb_dir.iterdir()):
            if img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            ts = self.extractor.extract(img_path)
            if ts is None:
                # Fall back to file index if no timestamp parseable
                continue
            frames.append(FrameInfo(
                path=img_path,
                timestamp_ms=ts,
                sequence_id=sequence_id,
                location_tag=location_tag,
            ))

        frames.sort(key=lambda f: f.timestamp_ms)
        return SequenceInfo(
            sequence_id=sequence_id,
            location_tag=location_tag,
            frames=frames,
        )

    def load_sequences(
        self, location_tag: str, sequence_ids: Optional[list[str]] = None
    ) -> list[SequenceInfo]:
        seq_ids = sequence_ids or self.list_sequences(location_tag)
        result = []
        for sid in seq_ids:
            seq = self.load_sequence(location_tag, sid)
            if seq and seq.frames:
                result.append(seq)
        return result

    def get_annotation_output_dir(self, location_tag: str) -> Path:
        return self.root_dir / "annotations" / location_tag
