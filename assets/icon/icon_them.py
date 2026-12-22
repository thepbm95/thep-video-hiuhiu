"""Icon them an: mat cuoi chay nuoc mieng kieu nhan dan, ve bang ma.
ve_icon(nho) -> RGBA 600x600;  nay(t) -> khung RGBA 600x600 cua doan nay 1,5 giay (dung lai trong video khac).
python icon_them.py  -> them-an.png, icon-them-nay.mov (nen trong, qtrle), icon-them-nay.mp4 (xem truoc tren nen nau)."""
import subprocess
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
S = 4
NAU, KEM = (86, 44, 16), (255, 246, 226)


def diem(cx, cy, rx, ry, a0=0, a1=360, rung=0.0, hat=1, n=160):
    """Cung elip co do run tay ve."""
    rs = np.random.default_rng(hat)
    a = np.radians(np.linspace(a0, a1, n))
    ph = rs.random(3) * 6.28
    d = 1 + rung * (np.sin(3 * a + ph[0]) + 0.6 * np.sin(5 * a + ph[1]) + 0.4 * np.sin(9 * a + ph[2])) / 2
    return [(float((cx + rx * k * np.cos(t)) * S), float((cy + ry * k * np.sin(t)) * S)) for t, k in zip(a, d)]


def net(d, pts, day, mau=NAU):
    d.line(pts, fill=mau, width=int(day * S))
    for x, y in pts:
        r = day * S / 2
        d.ellipse((x - r, y - r, x + r, y + r), fill=mau)


@lru_cache(maxsize=None)
def ve_icon(nho=1.0):
    """nho = do dai giot nuoc mieng (0,4..1,2)."""
    W = 600 * S
    mat = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    than = diem(300, 300, 222, 216, rung=0.016, hat=3)
    # khuon mat: chuyen mau vang -> cam
    g = np.linspace(0, 1, W)[:, None]
    col = (np.array((255, 222, 82)) * (1 - g ** 1.6) + np.array((255, 160, 40)) * g ** 1.6).astype(np.uint8)
    nen = Image.fromarray(np.repeat(col[:, None, :], W, 1)).convert("RGBA")
    m = Image.new("L", (W, W), 0)
    ImageDraw.Draw(m).polygon(than, fill=255)
    mat.paste(nen, (0, 0), m)
    d = ImageDraw.Draw(mat)
    net(d, than + than[:3], 15)
    net(d, diem(300, 300, 190, 186, 200, 250, rung=0.01, hat=8), 16, (255, 244, 190))     # vet sang
    for x in (222, 378):                                                                    # mat nham cuoi ^ ^
        net(d, diem(x, 268, 46, 40, 200, 340, rung=0.02, hat=x), 19)
    for x, s in ((222, -1), (378, 1)):                                                      # long may vui
        net(d, diem(x + 4 * s, 222, 44, 24, 232, 308, hat=x + 1), 10)
    for x in (158, 442):                                                                    # ma hong
        lop = Image.new("RGBA", (W, W), (0, 0, 0, 0))
        ImageDraw.Draw(lop).ellipse(((x - 44) * S, 312 * S, (x + 44) * S, 364 * S), fill=(255, 104, 92, 190))
        mat.alpha_composite(lop.filter(ImageFilter.GaussianBlur(7 * S)))
    d = ImageDraw.Draw(mat)
    for x in (158, 442):
        for k in (-1, 0, 1):
            net(d, [((x + 16 * k + 6) * S, 328 * S), ((x + 16 * k - 6) * S, 350 * S)], 6, (216, 70, 62))
    mieng = diem(300, 336, 112, 104, 4, 176, rung=0.016, hat=5)
    d.polygon(mieng, fill=(122, 36, 26))
    moi = [(408 * S, 343 * S), (352 * S, 356 * S), (300 * S, 360 * S), (248 * S, 356 * S), (192 * S, 343 * S)]
    luoi = diem(322, 410, 58, 40, rung=0.01, hat=6)
    lm = Image.new("L", (W, W), 0)
    ImageDraw.Draw(lm).polygon(mieng + moi, fill=255)
    lop = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    ld = ImageDraw.Draw(lop)
    ld.polygon(luoi, fill=(255, 122, 122))
    net(ld, [(322 * S, 386 * S), (328 * S, 420 * S)], 6, (214, 74, 84))
    ld.rounded_rectangle((236 * S, 340 * S, 366 * S, 368 * S), 12 * S, fill=(255, 252, 244))  # rang
    mat.paste(lop, (0, 0), Image.fromarray(np.minimum(np.asarray(lm), np.asarray(lop)[..., 3])))
    d = ImageDraw.Draw(mat)
    net(d, mieng + moi + mieng[:2], 13)
    # giot nuoc mieng o khoe mieng
    x, y, L = 396, 366, 118 * nho
    r = 25 * (0.75 + 0.25 * nho)
    a = np.linspace(-0.28 * np.pi, 1.28 * np.pi, 80)
    cx, cy = x + 10, y + L
    giot = [((cx + 9) * S, (y - 2) * S), ((cx + 4) * S, (cy - 1.75 * r) * S)] + [((cx + r * np.cos(t)) * S, (cy + r * np.sin(t)) * S) for t in a] + [((cx - 4) * S, (cy - 1.75 * r) * S), ((cx - 11) * S, y * S)]
    d.polygon(giot, fill=(140, 214, 255))
    net(d, giot, 9, (34, 110, 170))
    net(d, [((x + 5) * S, (y + L - 14) * S), ((x + 2) * S, (y + L + 4) * S)], 8, (240, 252, 255))
    # vien kem kieu nhan dan + bong
    al = np.asarray(mat)[..., 3]
    nho_al = cv2.resize(al, (600, 600), interpolation=cv2.INTER_AREA)
    vien = cv2.dilate(nho_al, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    vien = cv2.GaussianBlur(vien, (0, 0), 0.8)
    ra = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
    bong = Image.new("RGBA", (600, 600), (40, 18, 4, 0))
    bong.putalpha(Image.fromarray((np.roll(vien, 12, 0) * 0.38).astype(np.uint8)).filter(ImageFilter.GaussianBlur(9)))
    ra.alpha_composite(bong)
    nhan = Image.new("RGBA", (600, 600), KEM + (0,))
    nhan.putalpha(Image.fromarray(vien))
    ra.alpha_composite(nhan)
    ra.alpha_composite(mat.resize((600, 600), Image.LANCZOS))
    return ra


def nay(t):
    """Nay nhe 1,5 giay: bat ra, nhun hai nhip, giot nuoc mieng dai ra."""
    q = min(1.0, max(0.0, t / 0.38))
    bat = 1 + 3.2 * (q - 1) ** 3 + 2.2 * (q - 1) ** 2
    d = max(0.0, t - 0.30)
    ep = 0.11 * np.sin(d * 15) * np.exp(-d * 3.2)
    nhun = -20 * abs(np.sin(d * 5.2)) * np.exp(-d * 1.1)
    nghieng = 7 * np.sin(d * 8) * np.exp(-d * 2.0)
    nho = round(0.45 + 0.6 * min(1.0, d / 1.1), 2)
    sc = 0.84 * max(0.0, bat)
    ic = ve_icon(nho)
    ra = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
    if sc < 0.05:
        return ra
    w, h = int(600 * sc * (1 + ep)), int(600 * sc * (1 - ep))
    x = ic.resize((w, h), Image.LANCZOS).rotate(nghieng, Image.BICUBIC, expand=True)
    ra.paste(x, (300 - x.width // 2, int(300 + 250 * sc - h * 0.92 + nhun - (x.height - h) / 2)), x)
    return ra


def ghi(path, khung, fmt, *args):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-f", "rawvideo", "-pix_fmt", fmt, "-s", "600x600",
                          "-r", "30", "-i", "-", "-an", *args, str(path)], stdin=subprocess.PIPE)
    for f in khung:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    assert p.wait() == 0


if __name__ == "__main__":
    ve_icon(1.0).save(HERE / "them-an.png")
    fr = [nay(i / 30) for i in range(45)]
    ghi(HERE / "icon-them-nay.mov", [np.asarray(f) for f in fr], "rgba", "-c:v", "qtrle")
    nen = []
    for f in fr:
        b = Image.new("RGBA", (600, 600), (74, 44, 26, 255))
        b.alpha_composite(f)
        nen.append(np.asarray(b.convert("RGB")))
    ghi(HERE / "icon-them-nay.mp4", nen, "rgb24", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p")
    to = Image.new("RGB", (6 * 300, 2 * 300), (74, 44, 26))
    for n, i in enumerate(range(2, 45, 4)):
        to.paste(Image.fromarray(nen[i]).resize((300, 300), Image.LANCZOS), (n % 6 * 300, n // 6 * 300))
    (HERE / "work").mkdir(exist_ok=True)
    to.save(HERE / "work" / "icon-to.jpg", quality=92)
    print("xong")
