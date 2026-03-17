"""
ImageCanvas: the central viewer widget.

- Displays the current frame
- Overlays segmentation masks for all visible tracks
- Handles mouse clicks for SAM3 point prompting
- Highlights selected track mask distinctly
- Shows color-coded status bar (green=POSITIVE, yellow=NOT_VISIBLE)
"""

from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QWidget, QSizePolicy
from PySide6.QtCore import Qt, Signal, QPoint, QRect, QSize
from PySide6.QtGui import (
    QPainter, QPixmap, QImage, QColor, QPen, QBrush,
    QMouseEvent, QPaintEvent, QResizeEvent, QFont
)

from annotator.core.models import ObservationClass, ObjectTrack
from annotator.sam3_integration.sam3_wrapper import rle_to_mask

# Colors for each track (cycles through these)
TRACK_COLORS = [
    QColor(255, 80,  80,  150),   # red
    QColor(80,  200, 80,  150),   # green
    QColor(80,  130, 255, 150),   # blue
    QColor(255, 200, 50,  150),   # yellow
    QColor(200, 80,  255, 150),   # purple
    QColor(50,  220, 220, 150),   # cyan
    QColor(255, 140, 0,   150),   # orange
    QColor(180, 255, 100, 150),   # lime
]
SELECTED_MASK_ALPHA = 190
UNSELECTED_MASK_ALPHA = 80

STATUS_COLORS = {
    ObservationClass.POSITIVE:    QColor(60,  200, 60),
    ObservationClass.NOT_VISIBLE: QColor(220, 180, 0),
}


class ImageCanvas(QWidget):
    """
    Main image display with mask overlays.

    Signals:
        clicked(x, y, button)  - pixel coord click on image (image space)
    """

    clicked = Signal(int, int, Qt.MouseButton)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)

        self._pixmap: Optional[QPixmap] = None
        self._image_rect: QRect = QRect()           # Where image is drawn in widget coords
        self._tracks: list[ObjectTrack] = []
        self._selected_track_id: Optional[str] = None
        self._current_timestamp_ms: Optional[int] = None
        self._candidate_mask: Optional[np.ndarray] = None  # Live SAM3 preview
        self._hover_pos: Optional[QPoint] = None
        self._click_mode: str = "prompt"            # "prompt" | "review"

        # Status bar data: list of (obs_class_or_None) per frame for selected track
        self._status_strip: list[Optional[ObservationClass]] = []
        self._status_strip_current: int = 0

        self.setFocusPolicy(Qt.StrongFocus)

    def load_frame(self, path: Path, timestamp_ms: int):
        img = QImage(str(path))
        if not img.isNull():
            self._pixmap = QPixmap.fromImage(img)
        else:
            self._pixmap = None
        self._current_timestamp_ms = timestamp_ms
        self._candidate_mask = None
        self._update_image_rect()
        self.update()

    def set_tracks(
        self,
        tracks: list[ObjectTrack],
        selected_id: Optional[str],
        current_timestamp_ms: Optional[int] = None,
    ):
        self._tracks = tracks
        self._selected_track_id = selected_id
        if current_timestamp_ms is not None:
            self._current_timestamp_ms = current_timestamp_ms
        self.update()

    def set_candidate_mask(self, mask: Optional[np.ndarray]):
        """Show a live SAM3 candidate mask preview."""
        self._candidate_mask = mask
        self.update()

    def set_status_strip(
        self,
        statuses: list[Optional[ObservationClass]],
        current_index: int,
    ):
        """Feed the status strip data for the bottom bar."""
        self._status_strip = statuses
        self._status_strip_current = current_index
        self.update()

    # ------------------------------------------------------------------ #
    # Coordinate helpers                                                   #
    # ------------------------------------------------------------------ #

    def _update_image_rect(self):
        if not self._pixmap:
            self._image_rect = QRect()
            return
        pw, ph = self._pixmap.width(), self._pixmap.height()
        ww, wh = self.width(), self.height()
        # Leave room for status strip at bottom
        strip_height = 16
        avail_h = wh - strip_height - 4
        scale = min(ww / pw, avail_h / ph)
        iw = int(pw * scale)
        ih = int(ph * scale)
        x = (ww - iw) // 2
        y = (avail_h - ih) // 2
        self._image_rect = QRect(x, y, iw, ih)

    def widget_to_image(self, wx: int, wy: int) -> tuple[int, int]:
        """Convert widget pixel coords → image pixel coords."""
        r = self._image_rect
        if r.width() == 0 or r.height() == 0 or not self._pixmap:
            return 0, 0
        ix = int((wx - r.x()) / r.width() * self._pixmap.width())
        iy = int((wy - r.y()) / r.height() * self._pixmap.height())
        return ix, iy

    # ------------------------------------------------------------------ #
    # Events                                                               #
    # ------------------------------------------------------------------ #

    def resizeEvent(self, event: QResizeEvent):
        self._update_image_rect()
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent):
        self._hover_pos = event.position().toPoint()
        self.update()

    def mousePressEvent(self, event: QMouseEvent):
        pos = event.position().toPoint()
        if self._image_rect.contains(pos):
            ix, iy = self.widget_to_image(pos.x(), pos.y())
            self.clicked.emit(ix, iy, event.button())

    # ------------------------------------------------------------------ #
    # Painting                                                             #
    # ------------------------------------------------------------------ #

    def paintEvent(self, event: QPaintEvent):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        # Background
        p.fillRect(self.rect(), QColor(18, 18, 22))

        if not self._pixmap:
            p.setPen(QColor(100, 100, 120))
            p.setFont(QFont("Courier", 14))
            p.drawText(self.rect(), Qt.AlignCenter, "No frame loaded")
            return

        # Image
        p.drawPixmap(self._image_rect, self._pixmap)

        # Mask overlays
        self._draw_masks(p)

        # Candidate mask (SAM3 preview)
        if self._candidate_mask is not None:
            self._draw_single_mask(p, self._candidate_mask, QColor(255, 255, 100, 160))

        # Crosshair on hover
        if self._hover_pos and self._image_rect.contains(self._hover_pos):
            self._draw_crosshair(p, self._hover_pos)

        # Status strip
        self._draw_status_strip(p)

        p.end()

    def _track_color(self, track_idx: int, selected: bool, alpha: int = None) -> QColor:
        color = QColor(TRACK_COLORS[track_idx % len(TRACK_COLORS)])
        if alpha is not None:
            color.setAlpha(alpha)
        elif selected:
            color.setAlpha(SELECTED_MASK_ALPHA)
        else:
            color.setAlpha(UNSELECTED_MASK_ALPHA)
        return color

    def _draw_masks(self, p: QPainter):
        for i, track in enumerate(self._tracks):
            if not self._current_timestamp_ms:
                continue
            obs = track.get_observation_at(self._current_timestamp_ms)
            if not obs or obs.mask_rle is None:
                continue
            try:
                mask = rle_to_mask(obs.mask_rle)
            except Exception:
                continue
            is_selected = track.track_id == self._selected_track_id
            color = self._track_color(i, is_selected)
            if obs.obs_class == ObservationClass.NOT_VISIBLE:
                color.setAlpha(40)  # Very faint for not-visible
            self._draw_single_mask(p, mask, color)
            # Draw outline for selected
            if is_selected:
                self._draw_mask_outline(p, mask, QColor(255, 255, 255, 200))

    def _draw_single_mask(self, p: QPainter, mask: np.ndarray, color: QColor):
        if mask is None or mask.size == 0:
            return
        r = self._image_rect
        h, w = mask.shape[:2]
        # Create RGBA image from mask
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[mask > 0] = [color.red(), color.green(), color.blue(), color.alpha()]
        img = QImage(
            rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888
        )
        p.drawImage(r, img)

    def _draw_mask_outline(self, p: QPainter, mask: np.ndarray, color: QColor):
        """Draw a simple border around the mask bounding box."""
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if not rows.any():
            return
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        r = self._image_rect
        h, w = mask.shape
        sx = r.width() / w
        sy = r.height() / h
        x = int(r.x() + cmin * sx)
        y = int(r.y() + rmin * sy)
        bw = int((cmax - cmin) * sx)
        bh = int((rmax - rmin) * sy)
        pen = QPen(color, 2, Qt.DashLine)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRect(x, y, bw, bh)

    def _draw_crosshair(self, p: QPainter, pos: QPoint):
        pen = QPen(QColor(255, 255, 255, 120), 1, Qt.DotLine)
        p.setPen(pen)
        p.drawLine(self._image_rect.left(), pos.y(), self._image_rect.right(), pos.y())
        p.drawLine(pos.x(), self._image_rect.top(), pos.x(), self._image_rect.bottom())

    def _draw_status_strip(self, p: QPainter):
        """
        Draw a color-coded strip at the bottom showing observation status
        per frame for the currently selected track.
        Green = POSITIVE, Yellow = NOT_VISIBLE, Dark = unobserved.
        """
        strip_h = 14
        strip_y = self.height() - strip_h - 1
        strip_w = self.width()

        if not self._status_strip:
            p.fillRect(0, strip_y, strip_w, strip_h, QColor(30, 30, 35))
            return

        n = len(self._status_strip)
        cell_w = max(1, strip_w / n)

        for i, status in enumerate(self._status_strip):
            x = int(i * cell_w)
            w = int((i + 1) * cell_w) - x
            if status is not None:
                color = STATUS_COLORS.get(status, QColor(60, 60, 70))
            else:
                color = QColor(30, 30, 38)
            p.fillRect(x, strip_y, w, strip_h, color)

        # Current frame indicator
        if 0 <= self._status_strip_current < n:
            cx = int(self._status_strip_current * cell_w)
            cw = max(2, int(cell_w))
            p.fillRect(cx, strip_y, cw, strip_h, QColor(255, 255, 255, 220))
