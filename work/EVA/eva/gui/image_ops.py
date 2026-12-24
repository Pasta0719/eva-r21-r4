"""Portrait decode/remap with or without OpenCV.

opencv-python-headless is a declared dependency, but the mascot is
decorative: a missing cv2 must not prevent GUI startup or take the
desktop mascot down.  When cv2 is absent, Qt decodes the portrait
and numpy does the same bilinear remap with a constant border.
"""
import numpy as np
from PySide6.QtGui import QImage

try:
    import cv2
except ImportError:
    cv2 = None


def decode_bgra(raw):
    """Decode image bytes to a BGRA uint8 array (cv2's channel order)."""
    if cv2 is not None:
        pixels = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8),
                              cv2.IMREAD_UNCHANGED)
        if pixels is None or pixels.ndim < 2:
            raise ValueError("portrait image unreadable")
        return pixels
    image = QImage.fromData(raw)
    if image.isNull():
        raise ValueError("portrait image unreadable")
    # Format_ARGB32 is BGRA in memory on little-endian hosts, matching
    # cv2.IMREAD_UNCHANGED channel order.
    image = image.convertToFormat(QImage.Format.Format_ARGB32)
    array = np.frombuffer(image.bits(), dtype=np.uint8).reshape(
        image.height(), image.bytesPerLine() // 4, 4)
    return np.ascontiguousarray(array[:, :image.width()])


def remap(src, x, y):
    """cv2.remap(INTER_LINEAR, BORDER_CONSTANT), with numpy fallback."""
    if cv2 is not None:
        return cv2.remap(src, x, y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)
    height, width = src.shape[:2]
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]

    def sample(xx, yy):
        valid = (0 <= xx) & (xx < width) & (0 <= yy) & (yy < height)
        clipped = src[np.clip(yy, 0, height - 1), np.clip(xx, 0, width - 1)]
        return np.where(valid[..., None], clipped, 0).astype(np.float32)

    top = sample(x0, y0) * (1 - fx) + sample(x0 + 1, y0) * fx
    bottom = sample(x0, y0 + 1) * (1 - fx) + sample(x0 + 1, y0 + 1) * fx
    return np.clip(top * (1 - fy) + bottom * fy, 0, 255).astype(np.uint8)
