"""Nhan dan mat cuoi nac ne, tu ve. ve_lop() -> (mat, giot_trai, giot_phai) RGBA 600x600.
Chay truc tiep: luu icon-cuoi.png. dat(f, t, cx, cy, cao) dat len khung (t = giay tu luc bat)."""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
N = 1200                                   # ve gap doi 600
NAU, KEM = (74, 33, 10), (255, 244, 220)


def nen():
    return Image.new("RGBA", (N, N), (0, 0, 0, 0))


def mn(ve):
    m = Image.new("L", (N, N), 0)
    ve(ImageDraw.Draw(m))
    return m


def to(lop, mask, mau):
    lop.paste(Image.new("RGBA", (N, N), mau + (255,)), (0, 0), mask)


def doc_mau(c0, c1, y0, y1):
    g = np.clip((np.arange(N) - y0) / (y1 - y0), 0, 1)[:, None, None]
    a = (np.array(c0) * (1 - g) + np.array(c1) * g).repeat(N, 1)
    return Image.fromarray(a.astype(np.uint8)).convert("RGBA")


def net(d, pts, w, fill=255):
    d.line(pts, fill=fill, width=w, joint="curve")
    for x, y in pts:
        d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=fill)


def bez(p0, p1, p2, n=40):
    return [tuple((1 - u) ** 2 * np.array(p0) + 2 * u * (1 - u) * np.array(p1) + u * u * np.array(p2))
            for u in np.linspace(0, 1, n)]


def mat_cuoi():
    cx, cy, R = 600, 600, 450
    lop = nen()
    tron = lambda r: mn(lambda d: d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255))
    to(lop, tron(R + 82), NAU)
    to(lop, tron(R + 62), KEM)                         # vien kem kieu nhan dan
    to(lop, tron(R + 14), NAU)
    mat = tron(R - 14)
    lop.paste(doc_mau((255, 224, 92), (255, 160, 30), cy - R, cy + R), (0, 0), mat)
    # bong sang tran, ma hong
    s = mn(lambda d: d.ellipse((cx - 300, cy - 405, cx + 60, cy - 250), fill=150)).filter(ImageFilter.GaussianBlur(30))
    lop.paste(Image.new("RGBA", (N, N), (255, 250, 205, 255)), (0, 0), s)
    ma = mn(lambda d: [d.ellipse((x - 105, 630, x + 105, 750), fill=165) for x in (270, 930)])
    lop.paste(Image.new("RGBA", (N, N), (245, 92, 48, 255)), (0, 0), ma.filter(ImageFilter.GaussianBlur(26)))
    # mat nham tit: > <
    for dau in (1, -1):
        x = cx - dau * 195
        pts = bez((x - dau * 105, 362), (x + dau * 30, 430), (x + dau * 108, 462), 30) \
            + bez((x + dau * 108, 462), (x + dau * 20, 492), (x - dau * 100, 548), 30)
        to(lop, mn(lambda d: net(d, pts, 52)), NAU)
    # mieng ha to
    mieng = bez((285, 650), (600, 715), (915, 650)) + bez((915, 650), (870, 985), (600, 985)) \
        + bez((600, 985), (330, 985), (285, 650))
    trong = mn(lambda d: d.polygon(mieng, fill=255))
    to(lop, trong, (112, 30, 18))
    rang = mn(lambda d: d.polygon(bez((250, 600), (600, 690), (950, 600)) + bez((950, 715), (600, 800), (250, 715)), fill=255))
    to(lop, Image.fromarray(np.minimum(np.array(rang), np.array(trong))), (255, 250, 240))
    luoi = mn(lambda d: d.ellipse((390, 850, 810, 1100), fill=255))
    to(lop, Image.fromarray(np.minimum(np.array(luoi), np.array(trong))), (240, 96, 82))
    to(lop, mn(lambda d: net(d, mieng + mieng[:2], 34)), NAU)
    return lop


def giot(dau):
    """Giot nuoc mat vang ra hai ben (dau = -1 trai, 1 phai)."""
    lop = nen()
    goc = np.array((600 + dau * 330, 505.0))              # duoi nhon o duoi mat
    u = np.array((dau * 0.93, 0.37)); v = np.array((-u[1], u[0]))
    tam = goc + u * 150
    r = 86
    def hinh(them):
        a = goc - u * them * 1.6
        pts = bez(a, goc + u * 75 + v * (r * 0.75 + them), tam + v * (r + them))
        ang = np.arctan2(v[1], v[0])
        chieu = -1                                        # tu +v qua +u (dau tron) toi -v
        pts += [tuple(tam + (r + them) * np.array((np.cos(ang + chieu * q), np.sin(ang + chieu * q))))
                for q in np.linspace(0, np.pi, 40)]
        pts += bez(tam - v * (r + them), goc + u * 75 - v * (r * 0.75 + them), a)
        return mn(lambda d: d.polygon(pts, fill=255))
    to(lop, hinh(34), KEM)
    to(lop, hinh(20), NAU)
    lop.paste(doc_mau((214, 244, 255), (96, 188, 240), tam[1] - r, tam[1] + r), (0, 0), hinh(0))
    h = tam + u * 18 - np.array((0, 30))
    to(lop, mn(lambda d: d.ellipse((h[0] - 22, h[1] - 22, h[0] + 22, h[1] + 22), fill=255)), (255, 255, 255))
    return lop


@lru_cache(maxsize=1)
def ve_lop():
    return tuple(l.resize((600, 600), Image.LANCZOS) for l in (mat_cuoi(), giot(-1), giot(1)))


def nhan_truoc(im):
    a = np.asarray(im, np.float32) / 255
    return np.dstack([a[..., :3] * a[..., 3:], a[..., 3]])


@lru_cache(maxsize=1)
def lop_np():
    return tuple(nhan_truoc(l) for l in ve_lop())


def dat(f, t, cx, cy, cao=175):
    """t giay tu luc bat: bat mem 0,25 s roi lac nghieng, nho dan, dung."""
    if t <= 0:
        return f
    x = min(1.0, t / 0.25) - 1
    co = 1 + x * x * (3.2 * x + 2.2)                       # out back
    q = max(0.0, t - 0.20)
    tat = np.exp(-q * 2.3)
    goc = 15 * np.sin(2 * np.pi * 3.1 * q) * tat           # lac
    nhun = -9 * abs(np.sin(2 * np.pi * 3.1 * q)) * tat     # nay theo tieng cuoi
    vang = 1 + 0.07 * abs(np.sin(2 * np.pi * 3.1 * q)) * tat
    s = cao / 540 * co                                     # net chiem ~540 / 600 px
    if s <= 0.01:
        return f
    H, W = f.shape[:2]
    rong = int(cao * 2.0)
    x0, y0 = int(cx - rong / 2), int(cy - rong / 2)
    out = f.astype(np.float32) / 255
    roi = out[y0:y0 + rong, x0:x0 + rong]
    mo = min(1.0, t / 0.08)
    day = np.array((300.0, 560.0))                         # tam xoay: cam
    mat, gt, gp = lop_np()
    for lop, k in ((mat, 1.0), (gt, vang), (gp, vang)):
        M = cv2.getRotationMatrix2D(tuple(day), goc, 1.0)
        M = np.vstack([M, (0, 0, 1)])
        P = np.array([[k, 0, 300 * (1 - k)], [0, k, 300 * (1 - k)], [0, 0, 1]])
        S = np.array([[s, 0, cx - x0 - 300 * s], [0, s, cy - y0 - 300 * s + nhun], [0, 0, 1]])
        A = (S @ M @ P)[:2]
        # ve 2x roi thu cho net
        A2 = A * 2
        A2[:, 2] += 0.5
        w = cv2.resize(cv2.warpAffine(lop, A2, (rong * 2, rong * 2), flags=cv2.INTER_LINEAR),
                       (rong, rong), interpolation=cv2.INTER_AREA) * mo
        if lop is mat:                                     # bong nhe duoi nhan dan
            b = cv2.GaussianBlur(np.roll(w[..., 3], 8, 0), (0, 0), 7) * 0.45
            roi *= 1 - b[..., None]
        roi *= 1 - w[..., 3:]
        roi += w[..., :3]
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    mat, gt, gp = ve_lop()
    im = mat.copy(); im.alpha_composite(gt); im.alpha_composite(gp)
    im.save(HERE / "cuoi-nac-ne.png")
