"""
Legend overlay matching NASA SVS #4879: a 'Tidal Elevation (cm)' colorbar
(-5..+5, transparent near zero shown over a checkerboard) and a
'Time elapsed (hh:mm)' timestamp. Drawn onto each rendered frame.

Text is dark navy for legibility on the sky-blue background (the original used
white on black space); every other legend element matches the original.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

import globe as G

INK = (9, 38, 64)          # dark navy text/lines (readable on sky-blue)
BAR_X, BAR_Y, BAR_W, BAR_H = 60, 70, 280, 16


def _font(size):
    path = matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf"
    return ImageFont.truetype(path, size)


def _checker(w, h, s=4):
    """Light/grey checkerboard (for the transparent part of the bar)."""
    a = np.full((h, w, 3), 235, np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    a[((xx // s + yy // s) % 2) == 0] = 200
    return a


def _colorbar():
    """Static RGB image of the colorbar strip (over checkerboard)."""
    base = _checker(BAR_W, BAR_H).astype(np.float32)
    cols = np.linspace(-G.CLIM, G.CLIM, BAR_W)
    rgba = G.tide_rgba(np.tile(cols, (BAR_H, 1)))          # (H,W,4) 0..1
    rgb = rgba[..., :3] * 255
    a = rgba[..., 3:4]
    out = (rgb * a + base * (1 - a)).astype(np.uint8)
    return out


_BAR = None


def draw_overlay(img, t_hours):
    """img: HxWx3 uint8 (modified copy returned). t_hours in [0,24)."""
    global _BAR
    if _BAR is None:
        _BAR = _colorbar()
    im = Image.fromarray(img).convert("RGB")
    im.paste(Image.fromarray(_BAR), (BAR_X, BAR_Y))
    d = ImageDraw.Draw(im)

    # bar border
    d.rectangle([BAR_X, BAR_Y, BAR_X + BAR_W, BAR_Y + BAR_H], outline=INK, width=1)

    # title
    d.text((BAR_X, BAR_Y - 26), "Tidal Elevation (cm)", font=_font(19), fill=INK)

    # ticks -5..5
    ftick = _font(14)
    for i, v in enumerate(range(-5, 6)):
        x = BAR_X + int(BAR_W * i / 10)
        d.line([x, BAR_Y + BAR_H, x, BAR_Y + BAR_H + 5], fill=INK, width=1)
        lab = str(v)
        w = d.textlength(lab, font=ftick)
        d.text((x - w / 2, BAR_Y + BAR_H + 7), lab, font=ftick, fill=INK)

    # timestamp
    hh = int(t_hours) % 24
    mm = int(round((t_hours - int(t_hours)) * 60)) % 60
    d.text((BAR_X, BAR_Y + BAR_H + 34),
           f"Time elapsed (hh:mm): {hh:02d}:{mm:02d}",
           font=_font(19), fill=INK)
    return np.asarray(im)
