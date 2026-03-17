"""
SAM3 integration wrapper.

Provides a clean interface that the GUI can call without knowing SAM3 internals.
Falls back gracefully if SAM3 is not installed, so the GUI is still usable
(you just won't get auto-segmentation).

SAM3 video predictor API summary:
  - handle_request(type="start_session", resource_path=<jpeg_folder_or_mp4>)
  - handle_request(type="add_prompt", session_id=..., frame_index=...,
                   points=[[x,y]], labels=[1], text="...")
  - handle_request(type="propagate", session_id=...)
  - handle_request(type="reset_session", session_id=...)
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

# Attempt import — not fatal if missing
try:
    from sam3.model_builder import build_sam3_video_predictor
    SAM3_AVAILABLE = True
except ImportError:
    SAM3_AVAILABLE = False
    logger.warning(
        "SAM3 not found. Install from https://github.com/facebookresearch/sam3 "
        "to enable auto-segmentation. The GUI will still work for manual annotation."
    )

# RLE encoding (requires pycocotools or equivalent)
try:
    from pycocotools import mask as mask_utils
    COCO_AVAILABLE = True
except ImportError:
    COCO_AVAILABLE = False


def mask_to_rle(binary_mask: np.ndarray) -> dict:
    """Convert a binary numpy mask to COCO RLE format."""
    if COCO_AVAILABLE:
        rle = mask_utils.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
        rle["counts"] = rle["counts"].decode("utf-8")
        return rle
    # Fallback: store as flat list (lossless but larger)
    return {
        "counts": binary_mask.flatten().tolist(),
        "size": list(binary_mask.shape),
        "encoding": "raw",
    }


def rle_to_mask(rle: dict) -> np.ndarray:
    """Convert COCO RLE (or raw fallback) back to binary numpy mask."""
    if rle.get("encoding") == "raw":
        arr = np.array(rle["counts"], dtype=np.uint8)
        return arr.reshape(rle["size"])
    if COCO_AVAILABLE:
        if isinstance(rle.get("counts"), str):
            rle = dict(rle)
            rle["counts"] = rle["counts"].encode("utf-8")
        return mask_utils.decode(rle).astype(bool)
    raise RuntimeError("pycocotools not available and mask is in RLE format.")


class SAM3Session:
    """
    Manages a single SAM3 video session for one sequence (JPEG folder).
    Provides frame-level prompting and mask propagation.
    """

    def __init__(self, predictor, session_id: str, frame_paths: list[Path]):
        self._predictor = predictor
        self._session_id = session_id
        self._frame_paths = frame_paths
        # frame_index -> list of candidate masks (numpy bool arrays)
        self._pending_masks: dict[int, list[np.ndarray]] = {}

    def add_point_prompt(
        self,
        frame_index: int,
        points: list[tuple[int, int]],   # [(x, y), ...]
        labels: list[int],                # 1 = foreground, 0 = background
        object_id: int = 1,
    ) -> list[np.ndarray]:
        """
        Send a point click prompt for a specific frame.
        Returns a list of candidate masks (multiple granularities).
        """
        if not SAM3_AVAILABLE:
            return []
        pt_list = [[x, y] for x, y in points]
        response = self._predictor.handle_request({
            "type": "add_prompt",
            "session_id": self._session_id,
            "frame_index": frame_index,
            "points": pt_list,
            "labels": labels,
            "obj_id": object_id,
        })
        masks = self._extract_masks(response)
        self._pending_masks[frame_index] = masks
        return masks

    def add_text_prompt(
        self, frame_index: int, text: str, object_id: int = 1
    ) -> list[np.ndarray]:
        """Send a text prompt (SAM3 supports open-vocabulary text)."""
        if not SAM3_AVAILABLE:
            return []
        response = self._predictor.handle_request({
            "type": "add_prompt",
            "session_id": self._session_id,
            "frame_index": frame_index,
            "text": text,
            "obj_id": object_id,
        })
        masks = self._extract_masks(response)
        self._pending_masks[frame_index] = masks
        return masks

    def propagate(self) -> dict[int, np.ndarray]:
        """
        Propagate masks through the whole video.
        Returns dict of frame_index -> binary mask.
        """
        if not SAM3_AVAILABLE:
            return {}
        response = self._predictor.handle_request({
            "type": "propagate",
            "session_id": self._session_id,
        })
        return self._extract_propagated(response)

    def reset(self):
        """Reset session state (e.g. before re-prompting for new track)."""
        if not SAM3_AVAILABLE:
            return
        self._predictor.handle_request({
            "type": "reset_session",
            "session_id": self._session_id,
        })
        self._pending_masks.clear()

    def _extract_masks(self, response: dict) -> list[np.ndarray]:
        """Pull mask arrays out of a SAM3 add_prompt response."""
        try:
            outputs = response.get("outputs", {})
            # SAM3 returns masks under various keys depending on version
            for key in ("masks", "mask", "segmentation"):
                if key in outputs:
                    raw = outputs[key]
                    if isinstance(raw, np.ndarray):
                        if raw.ndim == 2:
                            return [raw.astype(bool)]
                        elif raw.ndim == 3:
                            return [raw[i].astype(bool) for i in range(raw.shape[0])]
            return []
        except Exception as e:
            logger.error(f"Failed to extract masks from response: {e}")
            return []

    def _extract_propagated(self, response: dict) -> dict[int, np.ndarray]:
        """Pull per-frame masks from a propagate response."""
        try:
            result = {}
            outputs = response.get("outputs", {})
            # Expected: dict of frame_idx -> mask, or list
            frames = outputs.get("frames", outputs.get("masks", {}))
            if isinstance(frames, dict):
                for idx, mask in frames.items():
                    result[int(idx)] = np.array(mask).astype(bool)
            elif isinstance(frames, list):
                for i, mask in enumerate(frames):
                    result[i] = np.array(mask).astype(bool)
            return result
        except Exception as e:
            logger.error(f"Failed to extract propagated masks: {e}")
            return {}


class SAM3Manager:
    """
    Top-level manager. Call open_session() for each sequence you want to
    work with. Handles model loading (lazy, on first use).
    """

    def __init__(self, model_size: str = "large"):
        self._predictor = None
        self._model_size = model_size
        self._available = SAM3_AVAILABLE

    @property
    def available(self) -> bool:
        return self._available

    def load_model(self) -> bool:
        """
        Lazy-load the SAM3 model. Returns True on success.
        Requires HuggingFace access token to be set up (hf auth login).
        """
        if not self._available:
            return False
        if self._predictor is not None:
            return True
        try:
            logger.info("Loading SAM3 video predictor (this may take a moment)...")
            self._predictor = build_sam3_video_predictor()
            logger.info("SAM3 loaded successfully.")
            return True
        except Exception as e:
            logger.error(f"Failed to load SAM3: {e}")
            self._available = False
            return False

    def open_session(self, jpeg_folder: Path) -> Optional[SAM3Session]:
        """
        Open a SAM3 session for a folder of JPEG frames.
        jpeg_folder should contain only the RGB images (the rgb/ subdir).
        """
        if not self.load_model():
            return None
        try:
            response = self._predictor.handle_request({
                "type": "start_session",
                "resource_path": str(jpeg_folder),
            })
            session_id = response["session_id"]
            frame_paths = sorted(jpeg_folder.iterdir())
            return SAM3Session(self._predictor, session_id, frame_paths)
        except Exception as e:
            logger.error(f"Failed to open SAM3 session for {jpeg_folder}: {e}")
            return None
