"""Verify the offline effects and the no-assets renderer, without a camera."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt, QThreadPool
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from handbridge import effect_assets as fx
from handbridge.combinations import EGG_LABELS
from handbridge.seal_effects import paint_seal
from handbridge.seals import QUICK
from handbridge.surprise_effects import EFFECTS, paint_surprise


@pytest.fixture(scope="module", autouse=True)
def loaded():
    app = QApplication.instance() or QApplication([])
    fx.preload_effects()
    assert QThreadPool.globalInstance().waitForDone(10000)
    yield app


def _render(technique, t=.27, draw=paint_seal):
    canvas = QImage(330, 210, QImage.Format.Format_ARGB32_Premultiplied)
    canvas.fill(Qt.GlobalColor.transparent)
    painter = QPainter(canvas)
    try:
        draw(painter, technique, QPointF(165, 105), 65, t)
    finally:
        painter.end()
    return bytes(canvas.constBits())


def test_surprise_renderers_are_distinct_animated_and_transparent():
    assert EFFECTS.keys() == EGG_LABELS.keys()
    frames = set()
    for name in EGG_LABELS:
        first = _render(name, .3, paint_surprise)
        second = _render(name, .6, paint_surprise)
        assert first != second and any(first) and any(second)
        assert first == _render(name, .3, paint_surprise)
        assert first.count(0) > len(first)//2
        frames.add(first)
    assert len(frames) == len(EGG_LABELS)


@pytest.mark.parametrize("name", fx.CLIPS)
def test_sheet_has_motion_and_transparent_edges(name):
    image = fx._sheets[name]
    assert image.hasAlphaChannel()
    w, h = image.width() // fx.COLS, image.height() // fx.ROWS
    tile = np.frombuffer(image.constBits(), np.uint32).reshape(image.height(), image.width())
    samples = tile.reshape(fx.ROWS, h, fx.COLS, w).transpose(0, 2, 1, 3)
    assert not samples[:, :, 0, :].any() and not samples[:, :, :, -1].any()
    assert samples.any(axis=(2, 3)).all()
    assert not np.array_equal(samples[0, 0], samples[2, 1])


@pytest.mark.parametrize("technique", [*QUICK.values(), "火遁 · 龙火之术"])
def test_release_uses_local_motion_and_can_fall_back(technique, monkeypatch):
    monkeypatch.setattr(fx, "read_sheet", lambda _: pytest.fail("Disk access while painting"))
    monkeypatch.setattr(fx, "read_particle", lambda *_: pytest.fail("Disk access while painting"))
    frame = _render(technique)
    assert frame == _render(technique)
    assert frame != _render(technique, .51)
    monkeypatch.setattr(fx, "_particles", {})
    monkeypatch.setattr(fx, "_sheets", {})
    fallback = _render(technique)
    assert any(fallback) and fallback != frame


@pytest.mark.parametrize("name", fx.PARTICLES)
def test_particle_masks_leave_camera_visible(name):
    image = fx._particles[name]
    pixels = np.frombuffer(image.constBits(), np.uint32).reshape(image.height(), image.width())
    alpha = pixels >> 24
    assert alpha.max() > 100
    assert not alpha[::image.height()-1, ::image.width()-1].any()


@pytest.mark.parametrize("technique", [*QUICK.values(), "火遁 · 龙火之术"])
def test_game_particles_enhance_each_cast_without_replacing_it(technique, monkeypatch):
    t = .68 if technique == QUICK["combo_tiger"] else .37
    enhanced = _render(technique, t)
    monkeypatch.setattr(fx, "_particles", {})
    original = _render(technique, t)
    assert any(original) and enhanced != original


def test_particles_do_not_cover_clone_reveal_or_intermediate_seals(monkeypatch):
    clone, fire = QUICK["combo_cross"], QUICK["combo_tiger"]
    charge, flying = _render("charge"), _render(fire, .48)
    assert not any(_render(clone, .77))
    monkeypatch.setattr(fx, "_particles", {})
    assert _render("charge") == charge
    assert _render(fire, .48) == flying


def test_unreadable_or_unrelated_image_is_not_an_effect(tmp_path):
    path = tmp_path / "missing.webp"
    assert fx.read_sheet(path) is None
    assert fx.read_particle(path, None) is None
    path.write_bytes(b"unreadable")
    assert fx.read_sheet(path) is None
    assert fx.read_particle(path, "#fafafa") is None
    wrong = QImage(16, 16, QImage.Format.Format_RGB32)
    wrong.fill(Qt.GlobalColor.black)
    assert wrong.save(str(path), "PNG")
    assert fx.read_sheet(path) is None
    assert fx.read_particle(path, None) is None
