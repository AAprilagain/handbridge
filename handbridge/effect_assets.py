"""Shared, offline, read-only frames for the camera and the lesson renderer."""

from functools import cache
from pathlib import Path

from PySide6.QtCore import QRectF, QThreadPool
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter

DIRECTORY = Path(__file__).with_name("assets") / "vfx"
CLIPS = ("chidori", "clone", "fireball", "jet", "wall", "summon", "sparks", "rush")
COLS, ROWS = 6, 4
# Kenney's coloured puffs have their own alpha. The other sprites are masks.
PARTICLES = {
    "whitePuff03": None, "whitePuff14": None, "blackSmoke10": None,
    "explosion04": None, "flash01": None,
    "spark_01": "#339eff", "spark_05": "#c0f6ff", "scorch_01": "#fff2a2",
    "twirl_03": "#100e21", "dirt_02": "#100e21",
}
_sheets: dict[str, QImage] = {}
_particles: dict[str, QImage] = {}


def read_sheet(path):
    reader = QImageReader(str(path))
    size = reader.size()
    if (not 0 < size.width() <= COLS*512 or not 0 < size.height() <= ROWS*384
            or size.width() % COLS or size.height() % ROWS):
        return None
    image = reader.read()
    if image.isNull() or not image.hasAlphaChannel():
        return None
    return image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)


def read_particle(path, tint):
    reader = QImageReader(str(path), b"png")
    size = reader.size()
    if size.isEmpty() or max(size.width(), size.height()) > 768:
        return None
    image = reader.read()
    if image.isNull() or (not tint and not image.hasAlphaChannel()):
        return None
    fmt = QImage.Format.Format_ARGB32_Premultiplied
    if not tint:
        return image.convertToFormat(fmt)
    # Some sprites store light intensity on opaque black. Convert that to
    # coverage once so the camera still shows through the dark areas.
    result = QImage(size, fmt)
    result.fill(QColor(tint))
    result.setAlphaChannel(image.convertToFormat(QImage.Format.Format_Grayscale8))
    return result


def _load():
    # Publish each completed immutable image separately. On a missing WebP
    # plugin or asset the original vector renderer remains available.
    for name in CLIPS:
        image = read_sheet(DIRECTORY / (name + ".webp"))
        if image is not None:
            _sheets[name] = image
    for name, tint in PARTICLES.items():
        image = read_particle(DIRECTORY / "particles" / (name + ".png"), tint)
        if image is not None:
            _particles[name] = image


@cache
def preload_effects():
    QThreadPool.globalInstance().start(_load)


def draw_particle(p, name, x, y, width, height, opacity=1., angle=0.):
    """Stamp a centred sprite in seal coordinates without changing the painter."""
    image = _particles.get(name)
    if image is None or opacity <= 0:
        return
    p.save()
    p.setOpacity(p.opacity()*min(1., opacity))
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    p.translate(x, y)
    if angle:
        p.rotate(angle)
    p.drawImage(QRectF(-width/2, -height/2, width, height), image)
    p.restore()


def draw_clip(p, name, t, x, y, width, height, opacity=1.):
    """Paint one time sample, without filesystem access or per-frame copies."""
    image = _sheets.get(name)
    if image is None:
        return False
    frame = max(0, min(COLS*ROWS-1, int(t*COLS*ROWS)))
    row, col = divmod(frame, COLS)
    w, h = image.width() // COLS, image.height() // ROWS
    p.save()
    p.setOpacity(p.opacity()*max(0., min(1., opacity)))
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    p.drawImage(QRectF(x, y, width, height), image, QRectF(col*w, row*h, w, h))
    p.restore()
    return True
