"""Gerçeğe yakın PTS sahneleri: araç önü, plakalık içinde kabartmalı plaka, kamera perspektifi ve saha koşulları.

Hem eğitim verisi (plaka köşe koordinatlarıyla) hem test seti üretimi için kullanılır.
"""
import csv
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import FONTS_DIR, PLATE_FORMATS, LETTERS, DIGITS

W, H = 1280, 720
_LAST = {}  # son kamera dönüşümü (plaka köşelerini izlemek için)
NARROW = [str(FONTS_DIR / f) for f in ("DejaVuSansCondensed-Bold.ttf", "LiberationSansNarrow-Bold.ttf")]
PAINTS = [(235, 235, 232), (190, 192, 196), (40, 40, 44), (120, 122, 126), (35, 50, 95), (150, 30, 30), (60, 70, 60)]


def split_plate(text):
    i = 2
    while i < len(text) and text[i].isalpha():
        i += 1
    return text[:2], text[2:i], text[i:]


def random_plate_text(r):
    il = r.randint(1, 81)
    n_let, n_dig = r.choice(PLATE_FORMATS)
    let = "".join(r.choice(LETTERS) for _ in range(n_let))
    dig = str(r.randint(1, 9)) + "".join(r.choice(DIGITS) for _ in range(n_dig - 1))
    return f"{il:02d}{let}{dig}"


def format_plate(t):
    il, let, dig = split_plate(t)
    return f"{il} {let} {dig}"


# ------------------------------------------------------------------ plaka
def render_plate(text, r):
    """Kabartmalı, vidalı Türk plakası (BGR, 1040x220 -> 520x110 kenar yumuşatmalı)."""
    S = 2
    pw, ph = 520 * S, 110 * S
    base = r.randint(232, 250)
    img = Image.new("RGB", (pw, ph), (base, base, base - 4))
    d = ImageDraw.Draw(img)
    # yüzey: hafif dikey ışık değişimi
    arr = np.array(img).astype(np.float32)
    arr *= np.linspace(1.03, 0.94, ph)[:, None, None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([4, 4, pw - 5, ph - 5], radius=18, outline=(20, 20, 20), width=7)
    band = int(pw * 0.085)
    d.rounded_rectangle([12, 12, band, ph - 12], radius=8, fill=(28, 72, 170))
    d.text(((12 + band) / 2, ph * 0.76), "TR", font=ImageFont.truetype(NARROW[0], int(ph * 0.22)),
           fill=(250, 250, 250), anchor="mm")
    il, let, dig = split_plate(text)
    s = f"{il} {let} {dig}"
    fp = r.choice(NARROW)
    size = int(ph * 0.74)
    while d.textlength(s, font=ImageFont.truetype(fp, size)) > pw - band - 70:
        size -= 4
    font = ImageFont.truetype(fp, size)
    cx, cy = band + (pw - band) / 2 + 4, ph / 2 + 4
    # kabartma: gölge, yüzey, ışık kenarı
    shadow = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(shadow).text((cx + 5, cy + 5), s, font=font, fill=110, anchor="mm")
    shadow = shadow.filter(ImageFilter.GaussianBlur(4))
    img = Image.composite(Image.new("RGB", (pw, ph), (120, 120, 120)), img, shadow)
    d = ImageDraw.Draw(img)
    d.text((cx - 2, cy - 2), s, font=font, fill=(95, 95, 95), anchor="mm")
    d.text((cx, cy), s, font=font, fill=(18, 18, 20), anchor="mm")
    # vidalar
    for sx in (band + 40, pw - 60):
        d.ellipse([sx - 11, 18, sx + 11, 40], fill=(165, 165, 160), outline=(90, 90, 90), width=2)
        d.line([sx - 7, 29, sx + 7, 29], fill=(80, 80, 80), width=3)
    arr = np.array(img.resize((520, 110), Image.LANCZOS)).astype(np.float32)
    arr += np.random.default_rng(r.randint(0, 1 << 30)).normal(0, 2.5, arr.shape)
    return cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------ araç önü sahnesi
def car_front(r):
    paint = np.array(r.choice(PAINTS)[::-1], np.float32)  # BGR
    img = np.zeros((H, W, 3), np.float32)
    yy = np.linspace(0, 1, H)[:, None, None]
    # arka plan (otopark girişi / bina): bulanık gri
    img[:] = (np.array([r.randint(90, 150)] * 3) * (1.1 - 0.4 * yy))
    # gövde
    x0, x1 = int(W * r.uniform(0.02, 0.08)), int(W * r.uniform(0.92, 0.98))
    hood = int(H * r.uniform(0.18, 0.26))
    body = paint * (1.15 - 0.45 * yy[hood:])
    img[hood:, x0:x1] = body[:, :1] * np.ones((1, x1 - x0, 1))
    # kaporta yansıması
    band_y = hood + int(H * 0.06)
    refl = np.exp(-((np.arange(H) - band_y) ** 2) / (2 * (H * 0.035) ** 2))[:, None, None]
    img[:, x0:x1] += refl * 70
    # ön cam
    img[:hood, x0 + 60:x1 - 60] = img[:hood, x0 + 60:x1 - 60] * 0.35 + 25
    # farlar
    for side in (0, 1):
        cxh = int(W * (0.17 if side == 0 else 0.83))
        cyh = int(H * 0.36)
        m = np.zeros((H, W), np.float32)
        cv2.ellipse(m, (cxh, cyh), (int(W * 0.11), int(H * 0.055)), r.uniform(-8, 8) * (1 if side else -1), 0, 360, 1, -1)
        m = cv2.GaussianBlur(m, (21, 21), 0)[..., None]
        img = img * (1 - m) + m * np.array([200, 205, 210], np.float32)
        cv2.ellipse(img, (cxh, cyh), (int(W * 0.04), int(H * 0.025)), 0, 0, 360, (240, 245, 250), -1)
    # ızgara
    gx0, gx1 = int(W * 0.31), int(W * 0.69)
    gy0, gy1 = int(H * 0.30), int(H * 0.47)
    cv2.rectangle(img, (gx0, gy0), (gx1, gy1), (28, 28, 30), -1)
    for y in range(gy0 + 8, gy1, r.randint(10, 16)):
        cv2.line(img, (gx0 + 6, y), (gx1 - 6, y), (70, 70, 74), 2)
    cv2.rectangle(img, (gx0, gy0), (gx1, gy1), (110, 110, 115), 3)
    # alt hava girişi ve tampon
    cv2.rectangle(img, (int(W * 0.25), int(H * 0.74)), (int(W * 0.75), int(H * 0.84)), (25, 25, 27), -1)
    for i in range(int(W * 0.25) + 12, int(W * 0.75), 18):
        cv2.line(img, (i, int(H * 0.74)), (i, int(H * 0.84)), (45, 45, 48), 2)
    # asfalt
    road = int(H * 0.9)
    tex = np.random.default_rng(r.randint(0, 1 << 30)).normal(75, 14, (H - road, W, 1))
    img[road:] = cv2.GaussianBlur(tex, (3, 3), 0)[..., None] if tex.ndim == 2 else cv2.GaussianBlur(tex, (3, 3), 0).reshape(H - road, W, 1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def compose(text, r, plate_w):
    scene = car_front(r)
    plate = render_plate(text, r).astype(np.float32)
    ph = int(plate_w * 110 / 520)
    plate = cv2.resize(plate, (plate_w, ph), interpolation=cv2.INTER_AREA)
    cx = int(W / 2 + r.uniform(-40, 40))
    cy = int(H * r.uniform(0.58, 0.63))
    x0, y0 = cx - plate_w // 2, cy - ph // 2
    # plakalık (siyah plastik çerçeve) ve gölge
    pad = max(6, plate_w // 40)
    sh = np.zeros((H, W), np.float32)
    cv2.rectangle(sh, (x0 - pad + 8, y0 - pad + 10), (x0 + plate_w + pad + 8, y0 + ph + pad + 10), 1, -1)
    sh = cv2.GaussianBlur(sh, (31, 31), 0)[..., None]
    scene = scene * (1 - 0.55 * sh)
    cv2.rectangle(scene, (x0 - pad, y0 - pad), (x0 + plate_w + pad, y0 + ph + pad), (22, 22, 24), -1, lineType=cv2.LINE_AA)
    scene[y0:y0 + ph, x0:x0 + plate_w] = plate
    rect = (x0, y0, plate_w, ph)
    return scene, rect


# ------------------------------------------------------------------ kamera ve koşullar
def camera(img, r, yaw=0.0):
    """PTS kamerası: yukarıdan bakış (üst kenar daralır), hafif dönüş ve isteğe bağlı açılı giriş."""
    k = r.uniform(0.04, 0.09)
    yv = yaw * H
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[W * k, yv], [W * (1 - k), -yv], [W, H - yv], [0, H + yv]])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    R = cv2.getRotationMatrix2D((W / 2, H / 2), r.uniform(-3, 3), 1.0)
    out = cv2.warpAffine(out, R, (W, H), borderMode=cv2.BORDER_REFLECT)
    _LAST["M"] = np.vstack([R, [0, 0, 1]]) @ M
    return out


def vignette(img, s=0.35):
    yy, xx = np.mgrid[0:H, 0:W]
    d = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    return img * (1 - s * d)[..., None]


def finish(img, r, noise=4.0, q=(70, 88)):
    img = vignette(img, r.uniform(0.15, 0.35))
    img = img + np.random.default_rng(r.randint(0, 1 << 30)).normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, r.randint(*q)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def add_rain(img, r, amount=900):
    layer = np.zeros((H, W), np.float32)
    dx = np.tan(np.deg2rad(r.uniform(-15, 5)))
    for _ in range(amount):
        x, y, ln = r.randint(0, W), r.randint(0, H), r.randint(18, 45)
        cv2.line(layer, (x, y), (int(x + dx * ln), y + ln), r.uniform(0.3, 0.7), 1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (3, 3), 0)
    out = img * 0.82 + 30 + layer[..., None] * 110
    blurred = cv2.GaussianBlur(img, (21, 21), 0)
    m = np.zeros((H, W), np.float32)
    for _ in range(r.randint(10, 22)):
        cv2.circle(m, (r.randint(0, W), r.randint(0, H)), r.randint(12, 40), 1.0, -1)
    m = cv2.GaussianBlur(m, (15, 15), 0)[..., None]
    return out * (1 - m) + blurred * m


def add_mud(img, rect, r):
    x0, y0, w, h = rect
    out = img.copy()
    m = np.zeros((H, W), np.float32)
    for _ in range(r.randint(25, 45)):
        cx = r.randint(x0, x0 + w)
        cy = int(y0 + h * r.uniform(0.45, 1.05))
        cv2.ellipse(m, (cx, cy), (r.randint(3, 14), r.randint(2, 8)), r.randint(0, 180), 0, 360, r.uniform(0.4, 0.9), -1)
    m = cv2.GaussianBlur(m, (5, 5), 0)[..., None]
    mudc = np.array([45, 70, 95], np.float32)
    return out * (1 - m) + mudc * m


def add_glare(img, rect, r, strength=(140, 210)):
    x0, y0, w, h = rect
    c = (x0 + w * r.uniform(0.15, 0.85), y0 + h * r.uniform(0.1, 0.6))
    yy, xx = np.mgrid[0:H, 0:W]
    rad = w * r.uniform(0.18, 0.3)
    g = np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * rad ** 2))
    return img + g[..., None] * r.uniform(*strength)


def scenario_with_quad(kind, text, r):
    """Görüntü ve plakanın son görüntüdeki 4 köşesi."""
    img = scenario(kind, text, r)
    x0, y0, w, h = _LAST["rect"]
    pts = np.float32([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]]).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(pts, _LAST["M"]).reshape(4, 2)
    return img, q


def scenario(kind, text, r):
    plate_w = r.randint(330, 470)
    if kind == "Uzak araç (küçük plaka)":
        plate_w = r.randint(190, 240)
    img, rect = compose(text, r, plate_w)
    _LAST["rect"] = rect
    yaw = 0.0
    if kind == "Gündüz, net":
        img = img * r.uniform(0.95, 1.1)
        img = camera(img, r)
        return finish(img, r, noise=3)
    if kind == "Gündüz, güneş yansıması":
        img = add_glare(img * 1.05, rect, r)
        return finish(camera(img, r), r, noise=3)
    if kind == "Akşam / alacakaranlık":
        img = img * r.uniform(0.45, 0.6) * np.array([0.85, 0.95, 1.12])
        return finish(camera(img, r), r, noise=8)
    if kind == "Gece, IR kamera":
        g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g *= 0.22
        x0, y0, w, h = rect
        plate = cv2.cvtColor(np.clip(img[y0:y0 + h, x0:x0 + w], 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g[y0:y0 + h, x0:x0 + w] = np.clip(plate * r.uniform(0.85, 1.05), 0, 255)  # retroreflektif plaka parlar
        bloom = cv2.GaussianBlur(g, (41, 41), 0)
        g = g + 0.35 * np.clip(bloom - 60, 0, None)
        img = np.repeat(g[..., None], 3, axis=2)
        return finish(camera(img, r), r, noise=10, q=(60, 80))
    if kind == "Gece, farlar açık":
        img = img * 0.25
        x0, y0, w, h = rect
        img[y0:y0 + h, x0:x0 + w] *= 2.4
        for cxh in (0.17, 0.83):
            yy, xx = np.mgrid[0:H, 0:W]
            g = np.exp(-((xx - W * cxh) ** 2 + (yy - H * 0.36) ** 2) / (2 * (W * 0.07) ** 2))
            img += g[..., None] * 255
        return finish(camera(img, r), r, noise=11, q=(60, 80))
    if kind == "Yağmurlu":
        img = cv2.GaussianBlur(img, (3, 3), 0) * 0.85
        img = add_rain(camera(img, r), r)
        return finish(img, r, noise=6)
    if kind == "Kirli / çamurlu plaka":
        img = add_mud(img, rect, r)
        return finish(camera(img, r), r, noise=4)
    if kind == "Hareketli araç":
        img = camera(img, r)
        k = r.randint(7, 13)
        ker = np.zeros((k, k), np.float32)
        ker[:, k // 2] = 1.0 / k
        img = cv2.filter2D(img, -1, ker)
        return finish(img, r, noise=5)
    if kind == "Uzak araç (küçük plaka)":
        img = camera(img, r)
        small = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        return finish(img, r, noise=5, q=(55, 75))
    if kind == "Açılı giriş":
        yaw = r.choice([-1, 1]) * r.uniform(0.07, 0.11)
        return finish(camera(img, r, yaw=yaw), r, noise=4)
    raise ValueError(kind)


KINDS = ["Gündüz, net", "Gündüz, güneş yansıması", "Akşam / alacakaranlık", "Gece, IR kamera", "Gece, farlar açık",
         "Yağmurlu", "Kirli / çamurlu plaka", "Hareketli araç", "Uzak araç (küçük plaka)", "Açılı giriş"]




def random_scene(r, kinds=None):
    """Eğitim için rastgele koşulda bir sahne: (görüntü, plaka metni, köşeler)."""
    kind = r.choice(kinds or KINDS)
    text = random_plate_text(r)
    img, q = scenario_with_quad(kind, text, r)
    return img, text, q, kind


def build_test(n=20, out="gercekci_test", seed=1128):
    r = random.Random(seed)
    np.random.seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        kind = KINDS[i % len(KINDS)]
        text = random_plate_text(r)
        img = scenario(kind, text, r)
        fname = f"plaka_{i + 1:02d}.jpg"
        cv2.imwrite(str(out / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append([fname, format_plate(text), kind])
    with open(out / "cevap_anahtari.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["dosya", "dogru_plaka", "kosul"])
        w.writerows(rows)
    return rows
