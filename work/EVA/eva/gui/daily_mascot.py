"""Compact Qt presentation of the EVA Mascot v3.2 inverse mesh."""
import math
from pathlib import Path
from time import monotonic

import numpy as np

from .image_ops import cv2, decode_bgra, remap
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel


# Source mesh coordinates from the supplied EVA Mascot v3.2 rig.
BONES = (
    (434, 102, 145, 75, 434, 105), (206, 254, 155, 205, 347, 96),
    (614, 254, 150, 205, 501, 96), (402, 242, 91, 88, 398, 308),
    (341, 269, 32, 56, 351, 198), (461, 255, 32, 61, 450, 191),
    (276, 382, 68, 55, 343, 335), (553, 365, 115, 60, 431, 331),
    (262, 465, 79, 100, 314, 385), (501, 410, 115, 104, 458, 345),
    (403, 525, 218, 100, 365, 434), (333, 642, 48, 163, 320, 492),
    (437, 602, 86, 133, 382, 484),
)


class Mascot(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("characterPortrait")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(244, 244)
        self.phase = "rest"
        self.started = monotonic()
        art = Path(__file__).with_name("assets") / "eva-portrait.webp"
        self.resolution = 288
        try:
            self.src, width = self._load_rgba(art)
        except Exception:
            # A missing/corrupt portrait must not prevent GUI startup.
            self.src = None
            self.setText("EVA")
            return
        self.scale = self.resolution / width
        self.y, self.x = np.mgrid[:self.resolution, :self.resolution].astype(np.float32)
        self.fields = []
        for cx, cy, rx, ry, px, py in BONES:
            weight = self._mask(cx, cy, rx, ry)
            self.fields.append((weight, (self.y - py * self.scale) * weight, -(self.x - px * self.scale) * weight))
        self.eyes = [(self._mask(cx, cy, 19, 18), cy * self.scale) for cx, cy in ((363, 249), (423, 239))]
        self.mouth = self._mask(392, 282, 14, 12)
        self.frames = QTimer(self)
        self.frames.timeout.connect(self._render)
        if self.src is not None:
            # ~30fps like the desktop mascot; 85ms looked choppy in
            # the management window.  _render slows the timer while
            # hidden so the faster rate costs nothing off-screen.
            self.frames.start(33)
        self._render()

    def _load_rgba(self, art):
        """(288x288 RGBA array, source width) via cv2 or Qt fallback."""
        raw = art.read_bytes()
        if cv2 is not None:
            pixels = decode_bgra(raw)
            size = (self.resolution, self.resolution)
            return (cv2.cvtColor(cv2.resize(pixels, size,
                                            interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGRA2RGBA), pixels.shape[1])
        image = QImage.fromData(raw)
        if image.isNull():
            raise ValueError("portrait image unreadable")
        width = image.width()
        image = image.convertToFormat(QImage.Format.Format_RGBA8888).scaled(
            self.resolution, self.resolution,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        array = np.frombuffer(image.bits(), dtype=np.uint8).reshape(
            self.resolution, image.bytesPerLine() // 4, 4)
        return np.ascontiguousarray(array[:, :self.resolution]), width

    def _mask(self, cx, cy, rx, ry):
        return np.maximum(0, 1 - ((self.x / self.scale - cx) / rx) ** 2
                          - ((self.y / self.scale - cy) / ry) ** 2) ** 2

    def set_phase(self, phase):
        if self.phase != phase:
            self.phase = phase
            self._render()

    def _render(self):
        if getattr(self, "src", None) is None:
            return
        if not self.isVisible() and self.pixmap() is not None and not self.pixmap().isNull():
            if self.frames.interval() != 500:
                self.frames.start(500)
            return
        if self.frames.interval() != 33:
            self.frames.start(33)
        elapsed = monotonic() - self.started
        x, y = self.x.copy(), self.y.copy()
        motion = {"rest": .4, "listening": .65, "recognising": .65,
                  "thinking": .8, "preparing": .8,
                  "speaking": 1.0}.get(self.phase, .4)
        for i, (weight, dx, dy) in enumerate(self.fields):
            angle = math.sin(elapsed * (1.1 + i % 3 * .22) + i * .71) * (.045 if i in (1, 2) else .025)
            x += dx * angle * motion
            y += dy * angle * motion
            if i == 0:
                y += weight * math.sin(elapsed * 1.3) * 4 * self.scale
        blink = max(0, 1 - abs((elapsed % 4.7) - 4.4) * 9)
        for mask, center in self.eyes:
            y += (self.y - center) * mask * blink * 4.5
        # Only playback activity drives the mouth. This display has no
        # linguistic or microphone input and never generates speech.
        if self.phase == "speaking":
            y -= (self.y - 282 * self.scale) * self.mouth * (.5 + math.sin(elapsed * 19) * .24)
        frame = remap(self.src, x, y)
        image = QImage(frame.data, self.resolution, self.resolution, frame.strides[0], QImage.Format.Format_RGBA8888).copy()
        self.setPixmap(QPixmap.fromImage(image).scaled(244, 244, Qt.AspectRatioMode.KeepAspectRatio,
                                                       Qt.TransformationMode.SmoothTransformation))
