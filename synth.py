"""Sentetik Türk plakası + PTS kamera sahnesi üreteci.

Her örnek: araç önü benzeri arka plan üzerine perspektifli yerleştirilmiş plaka,
ardından PTS kameralarında görülen bozulmalar (bulanıklık, hareket, gürültü,
gece/IR, parlama, kir, JPEG sıkıştırma) uygulanır.
"""
import csv
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import FONTS_DIR, LETTERS, DIGITS, PLATE_FORMATS, SYNTH_DIR

FONT_FILES = sorted(str(p) for p in FONTS_DIR.glob("*.ttf"))


def random_plate_text(rng: random.Random) -> str:
    il = rng.randint(1, 81)
    n_let, n_dig = rng.choice(PLATE_FORMATS)
    letters = "".join(rng.choice(LETTERS) for _ in range(n_let))
    digits = "".join(rng.choice(DIGITS) for _ in range(n_dig))
    if digits[0] == "0":  # seri numarası 0 ile başlamaz
        digits = str(rng.randint(1, 9)) + digits[1:]
    return f"{il:02d}{letters}{digits}"


def split_plate(text: str):
    il = text[:2]
    rest = text[2:]
    i = 0
    while i < len(rest) and rest[i].isalpha():
        i += 1
    return il, rest[:i], rest[i:]


def render_plate(text: str, rng: random.Random, W=520, H=110, fonts=None) -> np.ndarray:
    """Düz (ön-yüz) plaka görüntüsü üretir, BGR döner."""
    bg = rng.randint(225, 255)
    img = Image.new("RGB", (W, H), (bg, bg, bg - rng.randint(0, 15)))
    d = ImageDraw.Draw(img)
    # Çerçeve
    bw = rng.randint(3, 6)
    d.rounded_rectangle([1, 1, W - 2, H - 2], radius=8, outline=(15, 15, 15), width=bw)
    # Mavi TR şeridi
    band_w = int(W * rng.uniform(0.075, 0.09))
    d.rounded_rectangle([bw, bw, band_w, H - bw], radius=4,
                        fill=(rng.randint(140, 190), rng.randint(40, 70), rng.randint(0, 30))[::-1])
    tr_font = ImageFont.truetype(FONT_FILES[0], int(H * 0.25))
    d.text((band_w / 2 + bw / 2, H * 0.72), "TR", font=tr_font, fill=(255, 255, 255), anchor="mm")
    # Metin
    il, let, dig = split_plate(text)
    s = f"{il} {let} {dig}"
    font_path = rng.choice(fonts or FONT_FILES)
    avail_w = W - band_w - 3 * bw - 16
    size = int(H * rng.uniform(0.68, 0.80))
    while True:
        font = ImageFont.truetype(font_path, size)
        tw = d.textlength(s, font=font)
        if tw <= avail_w or size < 20:
            break
        size -= 2
    cx = band_w + (W - band_w) / 2
    d.text((cx, H / 2 + rng.uniform(-3, 3)), s, font=font, fill=(10, 10, 10), anchor="mm")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _background(rng: random.Random, W=640, H=480) -> np.ndarray:
    """Araç önü / otopark girişi benzeri kaba bir sahne."""
    base = np.array([rng.randint(0, 255) for _ in range(3)], np.float32)
    top = np.array([rng.randint(40, 200)] * 3, np.float32)
    grad = np.linspace(0, 1, H)[:, None, None]
    img = (top * (1 - grad) + base * grad) * np.ones((H, W, 3))
    img = img.astype(np.uint8)
    # Araç gövdesi / tampon / ızgara
    car = tuple(rng.randint(0, 255) for _ in range(3))
    y0 = rng.randint(int(H * 0.15), int(H * 0.4))
    cv2.rectangle(img, (rng.randint(0, 80), y0), (W - rng.randint(0, 80), H), car, -1)
    for _ in range(rng.randint(3, 9)):  # ızgara çizgileri
        yy = rng.randint(y0, H - 1)
        c = tuple(int(v * rng.uniform(0.3, 1.2)) % 256 for v in car)
        cv2.line(img, (rng.randint(0, W // 3), yy), (rng.randint(2 * W // 3, W), yy), c, rng.randint(1, 6))
    for _ in range(rng.randint(2, 6)):  # farlar, logolar, rastgele şekiller
        c = tuple(rng.randint(0, 255) for _ in range(3))
        cx, cy = rng.randint(0, W), rng.randint(0, H)
        if rng.random() < 0.5:
            cv2.ellipse(img, (cx, cy), (rng.randint(10, 80), rng.randint(5, 40)), rng.randint(0, 180), 0, 360, c, -1)
        else:
            cv2.rectangle(img, (cx, cy), (cx + rng.randint(10, 120), cy + rng.randint(5, 50)), c, -1)
    if rng.random() < 0.4:  # sahte yazı (dikkat dağıtıcı metin)
        pil = Image.fromarray(img)
        d = ImageDraw.Draw(pil)
        f = ImageFont.truetype(rng.choice(FONT_FILES), rng.randint(14, 30))
        d.text((rng.randint(0, W - 150), rng.randint(0, H - 40)), rng.choice(["ISPARK", "GIRIS", "OTOPARK", "EXIT", "P1"]),
               font=f, fill=tuple(rng.randint(0, 255) for _ in range(3)))
        img = np.array(pil)
    noise = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def _degrade(img: np.ndarray, rng: random.Random, strength: float = 1.0) -> np.ndarray:
    npr = np.random.default_rng(rng.randint(0, 1 << 30))
    out = img.astype(np.float32)
    # Aydınlatma gradyanı / gölge
    if rng.random() < 0.6 * strength:
        H, W = img.shape[:2]
        gx = np.linspace(rng.uniform(0.5, 1.2), rng.uniform(0.5, 1.2), W)[None, :, None]
        out *= gx
    # Gece / IR modu
    mode = rng.random()
    if mode < 0.2 * strength:  # gece: karanlık + gürültülü
        out = out * rng.uniform(0.25, 0.5)
    elif mode < 0.35 * strength:  # IR gri tonlama, plaka parlıyor
        g = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        out = np.stack([g] * 3, -1) * rng.uniform(0.8, 1.3)
    elif mode < 0.45 * strength:  # aşırı pozlama / parlama
        out = out * rng.uniform(1.2, 1.6) + 30
    out = np.clip(out, 0, 255).astype(np.uint8)
    # Bulanıklık
    r = rng.random()
    if r < 0.3 * strength:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    elif r < 0.5 * strength:  # hareket bulanıklığı
        k = rng.randint(3, 9)
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k
        M = cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(-30, 30), 1)
        ker = cv2.warpAffine(ker, M, (k, k))
        ker /= max(ker.sum(), 1e-6)
        out = cv2.filter2D(out, -1, ker)
    # Gürültü
    sigma = rng.uniform(2, 14) * strength
    out = np.clip(out.astype(np.float32) + npr.normal(0, sigma, out.shape), 0, 255).astype(np.uint8)
    # Düşük çözünürlük (uzak kamera)
    if rng.random() < 0.3 * strength:
        H, W = out.shape[:2]
        f = rng.uniform(0.45, 0.8)
        out = cv2.resize(cv2.resize(out, (int(W * f), int(H * f))), (W, H))
    # JPEG
    q = rng.randint(25, 90)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def _dirt(plate: np.ndarray, rng: random.Random) -> np.ndarray:
    p = plate.copy()
    for _ in range(rng.randint(1, 6)):
        c = rng.randint(60, 160)
        cv2.circle(p, (rng.randint(0, p.shape[1]), rng.randint(0, p.shape[0])), rng.randint(2, 7), (c, c, c), -1)
    return p


def make_scene(text: str, rng: random.Random, W=640, H=480, strength=1.0, fonts=None):
    """Plaka içeren sahne + plaka köşe noktaları (4x2) döner."""
    plate = render_plate(text, rng, fonts=fonts)
    if rng.random() < 0.3:
        plate = _dirt(plate, rng)
    ph, pw = plate.shape[:2]
    bg = _background(rng, W, H)
    tw = rng.uniform(150, 330)
    th = tw * ph / pw
    cx = rng.uniform(tw / 2 + 10, W - tw / 2 - 10)
    cy = rng.uniform(H * 0.4, H - th / 2 - 10)
    ang = np.deg2rad(rng.uniform(-7, 7))
    # perspektif: köşelere küçük rastgele kaymalar
    base = np.array([[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]])
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    pts = base @ R.T
    skew = rng.uniform(-0.12, 0.12) * th
    pts[[0, 3], 1] += skew
    pts[[1, 2], 1] -= skew
    pts += np.array([[rng.uniform(-4, 4), rng.uniform(-3, 3)] for _ in range(4)])
    pts += [cx, cy]
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    M = cv2.getPerspectiveTransform(src, np.float32(pts))
    warped = cv2.warpPerspective(plate, M, (W, H))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H))
    mask = cv2.GaussianBlur(mask, (3, 3), 0)[..., None] / 255.0
    scene = (bg * (1 - mask) + warped * mask).astype(np.uint8)
    scene = _degrade(scene, rng, strength)
    return scene, np.float32(pts)


DATA_VERSION = "2"  # 2: klasik sahnelere gerçekçi araç önü sahneleri eklendi


def generate(n=1000, out_dir: Path = SYNTH_DIR, seed=42, test_ratio=0.2, n_real=600, progress=None):
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    np.random.seed(seed)
    rows = []
    for i in range(n):
        text = random_plate_text(rng)
        scene, pts = make_scene(text, rng)
        name = f"synth_{i:05d}.jpg"
        cv2.imwrite(str(out_dir / "images" / name), scene)
        split = "test" if i >= n * (1 - test_ratio) else "train"
        rows.append([name, text, split] + [f"{v:.1f}" for v in pts.flatten()])
        if progress and i % 100 == 0:
            progress((i + 1) / (n + n_real))
    # Gerçekçi araç önü sahneleri (plakalık, kabartma, kamera açısı, gece/yağmur/kir)
    from .realistic import random_scene
    rr = random.Random(seed + 1)
    for i in range(n_real):
        img, text, q, _ = random_scene(rr)
        img = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
        q = q * 0.75
        name = f"real_{i:05d}.jpg"
        cv2.imwrite(str(out_dir / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        split = "test" if i >= n_real * (1 - test_ratio) else "train"
        rows.append([name, text, split] + [f"{v:.1f}" for v in q.flatten()])
        if progress and i % 50 == 0:
            progress((n + i + 1) / (n + n_real))
    (out_dir / "VERSION").write_text(DATA_VERSION)
    with open(out_dir / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "plate", "split"] + [f"p{i}{a}" for i in range(4) for a in "xy"])
        w.writerows(rows)
    return out_dir / "labels.csv"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    print("Yazıldı:", generate(a.n, seed=a.seed))
