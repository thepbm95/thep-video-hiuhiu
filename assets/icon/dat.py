"""Dat icon co san len khung hinh. Khong ve lai.
from dat import dat; khung = dat(khung, "them-an", t, cx, cy, cao=230)
khung: uint8 RGB (cao, rong, 3); t: giay tu luc icon bat ra (t <= 0 thi giu nguyen); cx, cy: tam icon; cao: px.
"""
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


@lru_cache(maxsize=16)
def _anh(ten):
    p = HERE / f"{ten}.png"
    if not p.exists():
        raise FileNotFoundError(f"kho khong co icon '{ten}': {sorted(x.stem for x in HERE.glob('*.png'))}")
    return Image.open(p).convert("RGBA")


def _nay(ten, t):
    """Nay chung cho moi PNG 600x600: bat ra, nhun, nghieng nhe roi dung yen."""
    q = min(1.0, t / 0.3)
    co = max(0.0, 1 + 3.2 * (q - 1) ** 3 + 2.2 * (q - 1) ** 2)
    d = max(0.0, t - 0.25)
    ep = 0.09 * np.sin(d * 15) * np.exp(-d * 3.2)
    ra = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
    w, h = int(520 * co * (1 + ep)), int(520 * co * (1 - ep))
    if min(w, h) < 8:
        return ra
    x = _anh(ten).resize((w, h), Image.LANCZOS).rotate(7 * np.sin(d * 8) * np.exp(-d * 2), Image.BICUBIC, expand=True)
    ra.paste(x, (300 - x.width // 2, 300 - x.height // 2), x)
    return ra


def dat(khung, ten, t, cx, cy, cao=230):
    if t <= 0:
        return khung
    if ten == "cuoi-nac-ne":            # ban rieng: lac cuoi, hai giot nuoc mat vang ra
        import icon_cuoi
        r = int(cao * 1.2)              # dem vien de dat sat mep khung khong loi
        x0, y0 = int(cx) - r, int(cy) - r
        H, W = khung.shape[:2]
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + 2 * r), min(H, y0 + 2 * r)
        if X0 >= X1 or Y0 >= Y1:
            return khung
        o = np.zeros((2 * r, 2 * r, 3), np.uint8)
        o[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = khung[Y0:Y1, X0:X1]
        o = icon_cuoi.dat(o, t, r + cx - int(cx), r + cy - int(cy), cao)
        ra = khung.copy()
        ra[Y0:Y1, X0:X1] = o[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
        return ra
    if ten == "them-an":                # ban rieng: giot nuoc mieng dai ra
        import icon_them
        lop = icon_them.nay(t)
    else:
        lop = _nay(ten, t)
    a = np.asarray(lop, np.float32) / 255
    n = max(2, int(round(cao * 600 / 440)))
    a = cv2.resize(np.dstack([a[..., :3] * a[..., 3:], a[..., 3]]), (n, n), interpolation=cv2.INTER_AREA)
    H, W = khung.shape[:2]
    x0, y0 = int(cx - n / 2), int(cy - n / 2)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + n), min(H, y0 + n)
    if X0 >= X1 or Y0 >= Y1:
        return khung
    a = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    ra = khung.copy()
    o = ra[Y0:Y1, X0:X1].astype(np.float32) / 255 * (1 - a[..., 3:]) + a[..., :3]
    ra[Y0:Y1, X0:X1] = np.clip(o * 255 + 0.5, 0, 255).astype(np.uint8)
    return ra
