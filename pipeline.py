"""Plaka okuma hattı (ALPR):

1. Aday üretimi   : morfolojik metin yoğunluğu + parlak dikdörtgen bölgeler (OpenCV)
2. Plaka skoru    : HOG + SVM plaka/plaka-değil sınıflandırıcı
3. Düzeltme       : perspektif dönüşümüyle plakayı 416x88 boyutuna oturtma
4. Segmentasyon   : birden fazla eşikleme hipotezi + bağlı bileşen analizi
5. Karakter tanıma: HOG + piksel özellikleri, SVM (olasılık çıktılı)
6. Format çözümü  : Türk plaka grameri (il kodu 01-81 + 1-3 harf + 2-5 rakam)
                    ile en olası geçerli plakayı seçme (0/O, 1/I, 8/B, 5/S karışıklığı düzelir)
"""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from .config import (CHAR_H, CHAR_W, CLASSES, CLS2IDX, DIGITS, LETTERS,
                     PLATE_FORMATS, PLATE_H, PLATE_W)

# Hipotez seçimi ağırlıkları
W_DROP, W_GARB, W_PLATE = 2.0, 8.0, 0.3
W_UNC, W_WIDE, W_PRIOR = 1.0, 1.0, 1.0  # dışarıda kalan karakter, birleşik karakter, plaka görünümü
W_LEN = 0.25  # karakter başına küçük pay: kenardaki karakteri düşüren kısa okumalar öne geçmesin

GARBAGE = len(CLASSES)  # "karakter değil" sınıfı (yanlış kesitleri cezalandırır)
DIGIT_IDX = np.array([CLS2IDX[c] for c in DIGITS])
LETTER_IDX = np.array([CLS2IDX[c] for c in LETTERS])

# ---------------------------------------------------------------- özellikler
_char_hog = cv2.HOGDescriptor((CHAR_W, CHAR_H), (10, 12), (5, 6), (5, 6), 9)
_plate_hog = cv2.HOGDescriptor((96, 24), (16, 8), (8, 4), (8, 4), 9)


def char_features(crop_gray: np.ndarray) -> np.ndarray:
    """Karakter kesiti -> sabit boyut özellik vektörü."""
    c = _fit_char(crop_gray)
    h = _char_hog.compute(c).ravel()
    px = cv2.resize(c, (10, 18), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0
    return np.concatenate([h, px])


def _fit_char(g: np.ndarray) -> np.ndarray:
    """En-boy oranını koruyarak CHAR_W x CHAR_H tuvale yerleştir, kontrastı normalize et."""
    h, w = g.shape[:2]
    if h == 0 or w == 0:
        return np.full((CHAR_H, CHAR_W), 255, np.uint8)
    s = min(CHAR_W / w, CHAR_H / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    r = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
    r = cv2.normalize(r, None, 0, 255, cv2.NORM_MINMAX)
    canvas = np.full((CHAR_H, CHAR_W), 255, np.uint8)
    x0, y0 = (CHAR_W - nw) // 2, (CHAR_H - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = r
    return canvas


def plate_features(warp_bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(warp_bgr, cv2.COLOR_BGR2GRAY) if warp_bgr.ndim == 3 else warp_bgr
    g = cv2.equalizeHist(cv2.resize(g, (96, 24), interpolation=cv2.INTER_AREA))
    return _plate_hog.compute(g).ravel()


# ---------------------------------------------------------------- geometri
def order_quad(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def warp_plate(img: np.ndarray, quad: np.ndarray, pad: float = 0.0) -> np.ndarray:
    q = order_quad(quad)
    if pad:
        c = q.mean(0)
        q = c + (q - c) * (1 + pad)
    dst = np.float32([[0, 0], [PLATE_W, 0], [PLATE_W, PLATE_H], [0, PLATE_H]])
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (PLATE_W, PLATE_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def expand_quad(quad, sx=1.0, sy=1.0):
    """Dörtgeni kendi eksenleri boyunca büyütür (sx: yatay, sy: dikey)."""
    q = order_quad(quad)
    ux = (q[1] - q[0] + q[2] - q[3]) / 2
    uy = (q[3] - q[0] + q[2] - q[1]) / 2
    c = q.mean(0)
    return np.float32([c - ux * sx / 2 - uy * sy / 2, c + ux * sx / 2 - uy * sy / 2,
                       c + ux * sx / 2 + uy * sy / 2, c - ux * sx / 2 + uy * sy / 2])


def plate_prior(warp_bgr) -> float:
    """Plaka görünümü: açık zemin üzerinde koyu yazı (+ varsa mavi TR şeridi).

    Izgara, hava girişi gibi koyu zeminli çizgili bölgeler negatif puan alır.
    """
    g = cv2.cvtColor(warp_bgr, cv2.COLOR_BGR2GRAY) if warp_bgr.ndim == 3 else warp_bgr
    inner = g[int(PLATE_H * .2):int(PLATE_H * .8), int(PLATE_W * .12):int(PLATE_W * .97)]
    t, _ = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    bright = float((inner > t).mean())
    prior = float(np.clip((bright - 0.5) * 4, -2.0, 0.4))
    if warp_bgr.ndim == 3:
        band = warp_bgr[int(PLATE_H * .1):int(PLATE_H * .9), :int(PLATE_W * .09)].astype(np.float32)
        blue = float((band[..., 0] - (band[..., 1] + band[..., 2]) / 2).mean())
        if blue > 25:
            prior += 0.3
    return prior


def uncovered_ink(plate_img, segs) -> float:
    """Seçilen karakter kutularının dışında kalan, karakter yüksekliğinde koyu bölge miktarı
    (karakter genişliği cinsinden). Kırpımın dışında kalan ya da atlanan karakteri yakalar."""
    if not segs:
        return 0.0
    g = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY) if plate_img.ndim == 3 else plate_img
    g = cv2.createCLAHE(2.0, (4, 4)).apply(g)
    _, b = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    y0 = int(np.median([s.y for s in segs]))
    h = int(np.median([s.h for s in segs]))
    y1 = min(PLATE_H, y0 + h)
    core = b[y0 + h // 4:y1 - h // 4]           # karakterlerin orta bandı
    # karakter bandının hemen üstü ve altı (plaka zemini); kırpıma giren arka planı dışarıda bırakır
    outside = np.concatenate([b[max(0, y0 - 9):max(1, y0 - 3)], b[min(PLATE_H - 1, y1 + 3):min(PLATE_H, y1 + 9)]])
    col_in = core.mean(0) if core.size else np.zeros(PLATE_W)
    col_out = outside.mean(0) if outside.size else np.zeros(PLATE_W)
    covered = np.zeros(PLATE_W, bool)
    for s in segs:
        covered[max(0, s.x - 3):s.x + s.w + 3] = True
    covered[:int(PLATE_W * 0.09)] = True        # TR şeridi
    charlike = (col_in > 0.22) & (col_out < 0.35) & ~covered
    mw = float(np.median([s.w for s in segs]))
    unc = float(charlike.sum() / max(mw, 1.0))
    # Gerçek plakada son karakterden sonra boşluk ve çerçeve vardır; karakter kenara yapışıksa
    # kırpım büyük olasılıkla bir karakteri dışarıda bırakmıştır.
    right_margin = (PLATE_W - max(s.x + s.w for s in segs)) / max(mw, 1.0)
    unc += 1.5 * max(0.0, 0.4 - right_margin) / 0.4
    # kırpımın sağ kenarına değen, karakter yüksekliğinde mürekkep: kenarda yarım kalmış karakter
    edge = slice(int(PLATE_W * 0.975), PLATE_W)
    if (col_in[edge] > 0.3).mean() > 0.5 and (col_out[edge] < 0.35).mean() > 0.5:
        unc += 1.0
    return unc


def quad_iou(a, b, shape=None) -> float:
    """İki dörtgenin kesişim/birleşim oranı (geometrik, görüntü boyutundan bağımsız ve hızlı)."""
    a = order_quad(a).astype(np.float32)
    b = order_quad(b).astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    ua = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / ua) if ua > 0 else 0.0


# ---------------------------------------------------------------- aday üretimi
def _rect_ok(rect, W, H):
    (cx, cy), (w, h), ang = rect
    if w < h:
        w, h = h, w
    if h < 8 or w < 40:
        return False
    ar = w / h
    return 2.2 <= ar <= 7.5 and w < 0.7 * W


def _contour_quads(binary, W, H, out):
    cnts, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) < 300:
            continue
        rect = cv2.minAreaRect(c)
        if not _rect_ok(rect, W, H):
            continue
        box = cv2.boxPoints(rect)
        # dörtgene yaklaştırma (perspektif varsa daha iyi köşe verir)
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            out.append(order_quad(approx.reshape(4, 2)))
        out.append(order_quad(box))


def mask_overlays(img: np.ndarray) -> np.ndarray:
    """PTS yazılımının görüntüye bastığı alt bilgi bandını (mavi zemin, okunan plaka, tarih) siler.

    Bant okunan plakayı yazı olarak içerdiği için hem eğitimde hem okumada maskelenmelidir.
    """
    if img.ndim != 3:
        return img
    out = img
    H = img.shape[0]
    zone = img[int(H * 0.88):].astype(np.int16)
    blue = (zone[..., 0] - zone[..., 2] > 35) & (zone[..., 0] > 80)
    rows = np.where(blue.mean(1) > 0.35)[0]
    if len(rows) >= 6:
        out = img.copy()
        out[int(H * 0.88) + rows.min():] = 0
    # PTS'nin plaka çevresine çizdiği kırmızı köşe işaretleri (kamera görüntüsü gri tonlu olduğunda)
    b, g, r = [out[..., i].astype(np.int16) for i in range(3)]
    sat = np.abs(b - g).mean() + np.abs(g - r).mean()
    if sat < 12:  # görüntünün kendisi renksiz -> renkli pikseller bindirmedir
        red = ((r - g > 60) & (r - b > 60)).astype(np.uint8)
        if red.sum() > 20:
            red = cv2.dilate(red, np.ones((3, 3), np.uint8))
            out = cv2.inpaint(out if out is not img else img.copy(), red, 3, cv2.INPAINT_TELEA)
    return out


def generate_candidates(img: np.ndarray, max_cands: int = 200):
    """Görüntüde plaka olabilecek dörtgen bölgeleri döner (orijinal koordinatlarda)."""
    H0, W0 = img.shape[:2]
    scale = 800.0 / max(W0, 1) if W0 > 800 else 1.0
    small = cv2.resize(img, (int(W0 * scale), int(H0 * scale))) if scale != 1.0 else img
    H, W = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    quads = []

    # Yağmur / kar çizgileri gibi ince yapıları silen medyan filtreli kopya da taranır
    grays = [gray, cv2.medianBlur(gray, 5)]
    text_boxes = []
    # (a) Metin yoğunluğu: blackhat + dikey kenar + yatay kapama
    for gray, kw in [(g_, k_) for g_ in grays for k_ in (13, 21, 33)]:
        rk = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 5))
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rk)
        gx = np.abs(cv2.Sobel(bh, cv2.CV_32F, 1, 0, ksize=3))
        gx = cv2.normalize(gx, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        gx = cv2.GaussianBlur(gx, (5, 5), 0)
        gx = cv2.morphologyEx(gx, cv2.MORPH_CLOSE, rk)
        _, th = cv2.threshold(gx, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        th = cv2.erode(th, None, iterations=1)
        th = cv2.dilate(th, None, iterations=2)
        _contour_quads(th, W, H, quads)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if 8 <= h <= H * 0.3 and w >= 10 and cv2.contourArea(c) > 80:
                text_boxes.append((x, y, w, h, c))
    # Aynı satırdaki parçalı metin bloklarını birleştir ("34 AB" + "1234" gibi)
    text_boxes.sort(key=lambda b: b[0])
    for i, (x1, y1, w1, h1, c1) in enumerate(text_boxes):
        pts = [c1.reshape(-1, 2)]
        xe, hh = x1 + w1, h1
        for (x2, y2, w2, h2, c2) in text_boxes[i + 1:]:
            if x2 - xe > 1.6 * hh:
                break
            cy1, cy2 = y1 + h1 / 2, y2 + h2 / 2
            if abs(cy1 - cy2) < 0.6 * max(h1, h2) and 0.5 < h2 / h1 < 2 and x2 >= xe - 0.3 * w2:
                pts.append(c2.reshape(-1, 2))
                xe = max(xe, x2 + w2)
                rect = cv2.minAreaRect(np.concatenate(pts).astype(np.float32))
                if _rect_ok(rect, W, H):
                    quads.append(order_quad(cv2.boxPoints(rect)))

    # (b) Parlak (beyaz zeminli) dikdörtgen bölgeler, birkaç eşikte
    for gray, t in [(g_, t_) for g_ in grays for t_ in (None, 0.75, 0.6)]:
        if t is None:
            _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        else:
            _, th = cv2.threshold(gray, int(np.quantile(gray, t)), 255, cv2.THRESH_BINARY)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
        _contour_quads(th, W, H, quads)

    # (c) Görüntünün kendisi zaten plaka kırpımı olabilir (PTS çıktıları)
    if 2.0 <= W / H <= 7.5:
        quads.append(np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
        m = 0.04
        quads.append(np.float32([[W * m, H * m], [W * (1 - m), H * m], [W * (1 - m), H * (1 - m)], [W * m, H * (1 - m)]]))

    # Metin bölgesi adayları plakanın sadece iç kısmını kapsar; çerçeveyi ve
    # TR şeridini içerecek şekilde genişletilmiş versiyonlarını da ekle.
    expanded = []
    for q in quads:
        q = order_quad(q)
        ux = (q[1] - q[0] + q[2] - q[3]) / 2  # yatay eksen vektörü
        uy = (q[3] - q[0] + q[2] - q[1]) / 2  # dikey eksen vektörü
        c = q.mean(0)
        for sx, sy, shift in ((1.18, 1.45, -0.07), (1.08, 1.3, -0.03)):
            cc = c + ux * shift
            expanded.append(np.float32([cc - ux * sx / 2 - uy * sy / 2, cc + ux * sx / 2 - uy * sy / 2,
                                        cc + ux * sx / 2 + uy * sy / 2, cc - ux * sx / 2 + uy * sy / 2]))
    quads += expanded

    # yinelenenleri ele, büyükten küçüğe sırala
    uniq = []
    for q in sorted(quads, key=lambda q: -cv2.contourArea(q.astype(np.float32))):
        c = q.mean(0)
        if any(np.abs(c - u.mean(0)).max() < 6 and abs(cv2.contourArea(q) - cv2.contourArea(u)) < 0.15 * cv2.contourArea(u)
               for u in uniq):
            continue
        uniq.append(q)
        if len(uniq) >= max_cands:
            break
    return [q / scale for q in uniq]


# ---------------------------------------------------------------- segmentasyon
@dataclass
class Segment:
    x: int
    y: int
    w: int
    h: int
    crop: np.ndarray


def _binarizations(gray: np.ndarray):
    g = cv2.createCLAHE(2.0, (4, 4)).apply(gray)
    out = []
    _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    out.append(otsu)
    for bs, C in ((31, 10), (51, 15)):
        out.append(cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, bs, C))
    # iç bölgeye göre otsu (çerçeve ve TR şeridini dışarıda bırakarak eşik hesapla)
    # netleştirme (unsharp mask): bulanık / gece görüntülerinde karakter kenarlarını keskinleştirir
    sh = cv2.addWeighted(g, 1.7, cv2.GaussianBlur(g, (0, 0), 2.0), -0.7, 0)
    out.append(cv2.adaptiveThreshold(sh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 8))
    inner = g[int(PLATE_H * 0.15):int(PLATE_H * 0.85), int(PLATE_W * 0.12):int(PLATE_W * 0.97)]
    t, _ = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    out.append(((g < t) * 255).astype(np.uint8))
    return g, out


def _split_wide(b, x, y, w, h, exp_w):
    """Birbirine yapışmış karakterleri dikey izdüşüm minimumlarından ayırır."""
    k = int(round(w / exp_w))
    if k <= 1:
        return [[x, y, w, h]]
    prof = (b[y:y + h, x:x + w] > 0).sum(0).astype(np.float32)
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    cuts = [0]
    for j in range(1, k):
        c = int(round(j * w / k))
        r = max(2, int(w / k * 0.3))
        lo, hi = max(cuts[-1] + 2, c - r), min(w - 2, c + r)
        cuts.append(lo + int(np.argmin(prof[lo:hi])) if hi > lo else c)
    cuts.append(w)
    out = []
    for a, bb in zip(cuts[:-1], cuts[1:]):
        if bb - a < 3:
            continue
        col = b[y:y + h, x + a:x + bb]
        rows = np.where(col.sum(1) > 0)[0]
        yy0, yy1 = (rows[0], rows[-1] + 1) if len(rows) else (0, h)
        out.append([x + a, y + yy0, bb - a, yy1 - yy0])
    return out


def segment_chars(plate_bgr: np.ndarray):
    """Düzeltilmiş plakadan karakter kesiti hipotezleri listesi döner."""
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY) if plate_bgr.ndim == 3 else plate_bgr
    g, bins = _binarizations(gray)
    hyps = []
    seen = set()
    for b in bins:
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(b, 8)
        comps = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if not (0.38 * PLATE_H <= h <= 0.95 * PLATE_H):
                continue
            if w > 0.6 * PLATE_W or w < 3 or a < 40:
                continue
            if x < 0.06 * PLATE_W or x + w > 0.995 * PLATE_W:  # TR şeridi / kenar
                continue
            fill = a / float(w * h)
            if fill < 0.12 or fill > 0.92:
                continue
            comps.append([x, y, w, h])
        if not comps:
            continue
        # medyan yüksekliğe uymayanları at
        mh = np.median([s[3] for s in comps])
        comps = [s for s in comps if 0.7 * mh <= s[3] <= 1.3 * mh]
        if not comps:
            continue
        # tek karakter genişliği tahmini (dar 1/I'ları ve yapışıkları hariç tutarak)
        ratios = [s[2] / s[3] for s in comps if 0.3 < s[2] / s[3] < 0.85]
        base_ratio = float(np.median(ratios)) if ratios else 0.55
        for scale in (1.0, 0.85, 1.18):
            exp_w = max(4.0, base_ratio * mh * scale)
            split = []
            for x, y, w, h in comps:
                if w > 1.45 * exp_w:
                    split += _split_wide(b, x, y, w, h, exp_w)
                else:
                    split.append([x, y, w, h])
            split.sort(key=lambda s: s[0])
            key = tuple(tuple(int(v) for v in s) for s in split)
            if key in seen:
                continue
            seen.add(key)
            crops = []
            for x, y, w, h in split:
                p = 2
                c = g[max(0, y - p):y + h + p, max(0, x - p):x + w + p]
                crops.append(Segment(int(x), int(y), int(w), int(h), c))
            hyps.append(crops)
    return hyps


# ---------------------------------------------------------------- format çözücü
def _valid_patterns(n):
    """n karakter için olası (harf, rakam) grupları."""
    return [(l, d) for (l, d) in PLATE_FORMATS if 2 + l + d == n]


GROUP_PENALTY = 4.0


def gap_groups(gaps):
    """Karakterler arası boşluklardan grup sınırlarını çıkarır. Belirgin iki büyük boşluk varsa
    {i, j} (sınırdan önceki karakter indeksleri) döner, yoksa None. İl kodu daima 2 hanedir (i = 1)."""
    g = np.asarray(gaps, np.float32)
    if len(g) < 5:
        return None
    med = float(np.median(g)) + 1e-6
    order = list(np.argsort(-g))
    a, b = order[0], order[1]
    third = g[order[2]]
    if g[b] < 1.8 * med or g[b] < 1.5 * max(third, 0.5):
        return None
    grp = {int(a), int(b)}
    if 1 not in grp or max(grp) > len(g) - 2 or max(grp) < 2:
        return None
    return grp


def decode(probs: np.ndarray, gaps: np.ndarray = None):
    """probs: (n, C) olasılıklar. Türk plaka gramerine uyan en olası diziyi döner.

    Dönüş: (metin, ortalama_log_olasılık, karakter_güvenleri) veya None.
    """
    n = probs.shape[0]
    lp = np.log(np.clip(probs, 1e-6, 1))
    best = None
    groups = gap_groups(gaps) if gaps is not None and len(gaps) == n - 1 else None
    for (L, D) in _valid_patterns(n):
        # il kodu: 01-81
        il_best, il_score = None, -1e9
        for il in range(1, 82):
            s = f"{il:02d}"
            sc = lp[0, CLS2IDX[s[0]]] + lp[1, CLS2IDX[s[1]]]
            if sc > il_score:
                il_best, il_score = s, sc
        text, score, conf = il_best, il_score, [probs[0, CLS2IDX[il_best[0]]], probs[1, CLS2IDX[il_best[1]]]]
        for i in range(2, 2 + L):
            j = LETTER_IDX[np.argmax(lp[i, LETTER_IDX])]
            text += CLASSES[j]; score += lp[i, j]; conf.append(probs[i, j])
        for k, i in enumerate(range(2 + L, n)):
            allowed = DIGIT_IDX  # seri 0 ile başlayabilir (34 KT 0204, 41 ASS 055)
            j = allowed[np.argmax(lp[i, allowed])]
            text += CLASSES[j]; score += lp[i, j]; conf.append(probs[i, j])
        # boşluk ipucu: grup sınırlarında büyük boşluk beklenir
        if gaps is not None and len(gaps) == n - 1:
            g = gaps / (np.median(gaps) + 1e-6)
            bonus = 0.25 * (min(g[1], 3) + min(g[1 + L], 3))
            score += bonus
            if groups is not None and {1, 1 + L} != groups:
                # Plakadaki boşluklar grupları açıkça gösteriyorsa (34 | SB | 8378), bu yapıya uymayan
                # okumalar güçlü şekilde cezalandırılır: B/8, J/9, G/6, S/5, O/0 karışıklığını önler.
                score -= GROUP_PENALTY * len({1, 1 + L} ^ groups) / 2
        if best is None or score > best[1]:
            best = (text, score, conf)
    if best is None:
        return None
    return best[0], best[1] / n, [float(c) for c in best[2]]


def format_plate(t: str) -> str:
    if not t or len(t) < 4:
        return t or ""
    i = 2
    while i < len(t) and t[i].isalpha():
        i += 1
    return f"{t[:2]} {t[2:i]} {t[i:]}"


def is_valid_plate(t: str) -> bool:
    t = t.replace(" ", "").upper()
    if len(t) not in (7, 8) or not t[:2].isdigit() or not (1 <= int(t[:2]) <= 81):
        return False
    rest = t[2:]
    i = 0
    while i < len(rest) and rest[i] in LETTERS:
        i += 1
    L, D = i, len(rest) - i
    return (L, D) in PLATE_FORMATS and rest[i:].isdigit()


# ---------------------------------------------------------------- uçtan uca
SUPERSET_MARGIN = 0.3


def _is_subsequence(short, long):
    it = iter(long)
    return all(c in it for c in short)


def confidence_features(char_conf, margin, plate_score, unc=0.0, wide=1.0, prior=0.0, drop=0.0):
    """Plaka güven modelinin girdileri (hepsi okumanın kendisinden hesaplanır)."""
    c = np.clip(np.asarray(char_conf, float), 1e-4, 1.0)
    return [float(np.mean(np.log(c))), float(np.log(c.min())), float(min(margin, 5.0)),
            float(np.log(max(plate_score, 1e-3))), float(min(unc, 3.0)), float(min(wide, 3.0)),
            float(prior), float(min(drop, 3.0))]


@dataclass
class Result:
    plate: str = ""
    confidence: float = 0.0   # 0-1 arası: "bu plaka tamamen doğru" olasılığı
    char_conf: list = field(default_factory=list)
    quad: np.ndarray = None
    plate_img: np.ndarray = None
    segments: list = field(default_factory=list)
    plate_score: float = 0.0
    features: list = None
    aday_dortgenler: list = None  # derin okuyucuya verilecek plaka dörtgenleri (en olası önce)


class PlateReader:
    def __init__(self, char_clf, plate_clf, scaler_c=None, scaler_p=None, calibrator=None, detector=None):
        self.detector = detector  # öğrenilmiş plaka konum dedektörü (HOG+SVM), yoksa klasik aday üretimi
        self.char_clf = char_clf
        self.plate_clf = plate_clf
        self.scaler_c = scaler_c
        self.scaler_p = scaler_p
        self.calibrator = calibrator  # okuma özelliklerinden P(plaka doğru) tahmini
        self.pts_calibrator = None    # aynı özelliklerden P(PTS okuması doğru) tahmini (PTS'ye özgü)
        self.derin = None             # derin öğrenme okuyucusu (plaka.derin.DerinOkuyucu), yoksa devre dışı

    def plate_confidence(self, feats, char_conf):
        """Plakanın bütün olarak doğru olma olasılığı, daima 0-1 arası."""
        if self.calibrator is not None:
            k = getattr(self.calibrator, "n_features_in_", len(feats))
            return float(self.calibrator.predict_proba([feats[:k]])[0, 1])
        # kalibrasyon yoksa: tüm karakterlerin birlikte doğru olma olasılığı
        return float(np.prod(np.clip(char_conf, 0, 1)))

    # -- yardımcılar
    def plate_scores(self, img, quads):
        if not quads:
            return np.array([])
        X = np.stack([plate_features(warp_plate(img, q)) for q in quads])
        if self.scaler_p is not None:
            X = self.scaler_p.transform(X)
        return self.plate_clf.predict_proba(X)[:, 1]

    def char_probs(self, segs):
        X = np.stack([char_features(s.crop) for s in segs])
        if self.scaler_c is not None:
            X = self.scaler_c.transform(X)
        P = self.char_clf.predict_proba(X)
        full = np.zeros((len(segs), len(CLASSES) + 1))
        full[:, self.char_clf.classes_.astype(int)] = P
        return full

    def plate_hypotheses(self, plate_img):
        """Düzeltilmiş plakadan tüm geçerli okuma hipotezlerini döner.

        Her hipotez: dict(text, lp, conf, segs, dropped, garbage)
        """
        out = []
        hyps = [h for h in segment_chars(plate_img) if len(h) >= 7]
        if not hyps:
            return out
        # aynı kutu birden çok hipotezde geçer: her kutuyu bir kez sınıflandır
        uniq = {}
        for h in hyps:
            for sgm in h:
                uniq.setdefault((sgm.x, sgm.y, sgm.w, sgm.h), sgm)
        keys = list(uniq)
        Pu = self.char_probs([uniq[k] for k in keys])
        kidx = {k: i for i, k in enumerate(keys)}
        for segs in hyps:
            n = len(segs)
            P = Pu[[kidx[(sg.x, sg.y, sg.w, sg.h)] for sg in segs]]
            idx = list(range(n))
            while len(idx) > 8:  # en "karakter-dışı" bileşenleri at
                idx.remove(max(idx, key=lambda i: P[i, GARBAGE]))
            options = [idx]
            if len(idx) == 8:  # 8'den birini atarak 7'li de dene
                options += [idx[:k] + idx[k + 1:] for k in (0, len(idx) - 1)]
            for opt in options:
                ss = [segs[i] for i in opt]
                gaps = np.array([ss[i + 1].x - (ss[i].x + ss[i].w) for i in range(len(ss) - 1)], np.float32)
                d = decode(P[opt], gaps)
                if d is None:
                    continue
                dropped = [i for i in range(n) if i not in opt]
                # atılan bileşen gerçekten karakter gibi görünüyorsa cezalandır
                drop_pen = float(sum(P[i, :GARBAGE].max() for i in dropped))
                ws = [sg.w for sg in ss]
                out.append(dict(text=d[0], lp=d[1], conf=d[2], segs=ss, drop_pen=drop_pen, P=P[opt],
                                garbage=float(P[opt, GARBAGE].mean()),
                                unc=uncovered_ink(plate_img, ss),
                                wide=float(max(ws) / max(np.median(ws), 1.0))))
        return out

    @staticmethod
    def _score(h, plate_score):
        return (h["lp"] - W_DROP * h["drop_pen"] - W_GARB * h["garbage"]
                + W_PLATE * math.log(max(plate_score, 1e-3))
                - W_UNC * min(h.get("unc", 0.0), 3.0)
                - W_WIDE * max(0.0, h.get("wide", 1.0) - 1.6)
                + W_PRIOR * h.get("prior", 0.0)
                + W_LEN * (len(h["text"]) - 7))

    def read_plate_image(self, plate_img):
        hs = self.plate_hypotheses(plate_img)
        if not hs:
            return None
        h = max(hs, key=lambda h: self._score(h, 1.0))
        return h["text"], h["lp"], h["conf"], h["segs"]

    # Aday dörtgen + kırpım varyantları: (yatay, dikey) büyütme. Dar kırpımda dışarıda kalan karakteri yakalar.
    VARIANTS = ((1.0, 1.0), (1.06, 1.06), (1.14, 1.04))

    def locate(self, img, pts_bbox=None):
        """PTS kutusu verilirse arama yalnızca o bölgede yapılır (kutudan türetilen dörtgenler + bölgeyle
        örtüşen dedektör/klasik adaylar).
        Plaka aday dörtgenleri. Dedektör varsa önce onun bulduğu bölgeler ve bu bölgelerle örtüşen
        klasik adaylar kullanılır; dedektör bir şey bulamazsa tüm görüntüde klasik aday üretimine dönülür."""
        classic = generate_candidates(img)
        if pts_bbox is not None:
            from .realdata import bbox_quads
            x, y, w, h = pts_bbox
            zone = (x - 0.5 * w, y - 1.5 * h, 2.0 * w, 4.0 * h)
            from plaka import detector as _D
            near = []
            pool = list(classic)
            if self.detector is not None:
                pool += _D.candidate_quads(img, self.detector, top=4)
            for q in pool:
                x0, y0 = q.min(0)
                x1, y1 = q.max(0)
                if _D.rect_iou((x0, y0, x1 - x0, y1 - y0), zone) >= 0.1:
                    near.append(q)
            base = self.locate(img) if self.detector is not None else classic
            # PTS kutusu ek aday olarak verilir; dedektör o kamerayı tanımasa da plaka bölgesi aranır
            return base + bbox_quads(pts_bbox) + near
        if self.detector is None:
            return classic
        from plaka import detector as _D
        # kameranın tarih/saat yazısı (OSD) genelde en üst şeritte: oradaki tespitler plaka sayılmaz
        hits = [h for h in _D.detect(img, self.detector, top=6) if h[0][1] + h[0][3] > 0.09 * img.shape[0]][:4]
        if not hits:
            return classic
        quads = _D.candidate_quads(img, self.detector, hits=hits)
        zones = [h[0] for h in hits[:3]]
        for q in classic:
            x0, y0 = q.min(0)
            x1, y1 = q.max(0)
            r = (x0, y0, x1 - x0, y1 - y0)
            if any(_D.rect_iou(r, z) >= 0.35 for z in zones):
                quads.append(q)
        return quads

    def _square_cands(self, img, pts_bbox=None):
        from .square import square_candidates, warp_square, square_hypotheses
        if pts_bbox is not None:
            x, y, w, h = pts_bbox
            qs = [np.float32([[x - w * a, y - h * b], [x + w * (1 + a), y - h * b],
                              [x + w * (1 + a), y + h * (1 + b)], [x - w * a, y + h * (1 + b)]])
                  for a in (0.05, 0.12) for b in (0.08, 0.18)]
            # PTS kutusu plakanın yalnızca bir kısmını da gösterebilir: yakındaki kare adaylarını da ekle
            cx, cy = x + w / 2, y + h / 2
            qs += [q for q in square_candidates(img)
                   if abs(q.mean(0)[0] - cx) < 1.2 * w and abs(q.mean(0)[1] - cy) < 1.5 * h]
        else:
            qs = square_candidates(img)
        out = []
        for q in qs:
            sq = warp_square(img, q)
            for h in square_hypotheses(self, sq):
                h.update(quad=q, warp=sq, plate_score=0.3, prior=0.0)
                h["score"] = self._score(h, 0.3)
                out.append(h)
        return sorted(out, key=lambda h: -h["score"])

    def read(self, img: np.ndarray, top_k: int = 8, return_all: bool = False, pts_bbox=None):
        img = mask_overlays(img)
        quads = self.locate(img, pts_bbox)
        if not quads:
            return (Result(), []) if return_all else Result()
        scores = self.plate_scores(img, quads)
        order = np.argsort(-scores)[:top_k]
        cands = []
        for rank, i in enumerate(order):
            if rank >= 5 and scores[i] < 0.01:  # zayıf adaylarla vakit kaybetme
                break
            if EARLY_STOP is not None and cands and rank >= EARLY_MIN_RANK:
                top = max(cands, key=lambda h: h["score"])
                if top["score"] >= EARLY_STOP and min(top["conf"]) >= 0.5:
                    break  # güçlü bir okuma bulundu: kalan (daha zayıf) adaylarla vakit kaybetme
            for sx, sy in self.VARIANTS:
                q = expand_quad(quads[i], sx, sy)
                warp = warp_plate(img, q)
                prior = plate_prior(warp)
                for h in self.plate_hypotheses(warp):
                    h.update(quad=q, warp=warp, plate_score=float(scores[i]), prior=prior)
                    h["score"] = self._score(h, float(scores[i]))
                    cands.append(h)
        cands.sort(key=lambda h: -h["score"])
        if SQUARE_ENABLED and (not cands or cands[0]["score"] < SQUARE_TRIGGER or
                               (pts_bbox is not None and pts_bbox[2] < 2.6 * pts_bbox[3])):
            sq = self._square_cands(img, pts_bbox)
            if sq and (not cands or sq[0]["score"] > cands[0]["score"] + SQUARE_MARGIN):
                cands = sorted(sq + cands, key=lambda h: -h["score"])
        if cands:
            b = cands[0]
            # Eksik karakter kuralı: neredeyse aynı puanlı, bu okumayı içeren daha uzun bir okuma
            # varsa (ör. 44N9160 -> 44BN9160) uzun olan seçilir; tipik hata karakter atlamaktır.
            for h in cands[1:]:
                if b["score"] - h["score"] > SUPERSET_MARGIN:
                    break
                if (len(h["text"]) > len(b["text"]) and _is_subsequence(b["text"], h["text"])
                        and min(h["conf"]) >= 0.5 and not b.get("square")):
                    b = h
                    break
            second = next((h["score"] for h in cands if h["text"] != b["text"]), b["score"] - 5.0)
            feats = confidence_features(b["conf"], b["score"] - second, b["plate_score"],
                                        b["unc"], b["wide"], b["prior"], b["drop_pen"])
            best = Result(b["text"], self.plate_confidence(feats, b["conf"]), b["conf"], b["quad"], b["warp"],
                          b["segs"], b["plate_score"])
            best.features = feats
        else:  # okunamadıysa en iyi adayı yine de göster
            q = quads[order[0]]
            best = Result("", 0.0, [], q, warp_plate(img, q), [], float(scores[order[0]]))
        best.aday_dortgenler = [quads[i] for i in order[:4]]
        if pts_bbox is not None:
            from .realdata import bbox_quads
            best.aday_dortgenler += bbox_quads(pts_bbox)[:2]
        if not return_all:
            return best
        if return_all == "raw":
            return best, cands
        alts, seen = [], set()
        for h in cands:
            if h["text"] not in seen:
                seen.add(h["text"])
                alts.append((h["text"], h["score"]))
        return best, alts


EARLY_STOP = None       # hız: bu puanı geçen okuma bulununca kalan plaka adayları denenmez (None = kapalı)
EARLY_MIN_RANK = 2
SQUARE_ENABLED = True   # kare (iki satırlı) plaka okuma yolu
SQUARE_TRIGGER = -2.5   # tek satır okuması bu puanın altındaysa kare plaka da denenir
SQUARE_MARGIN = 0.5     # kare okuma ancak tek satırdan bu kadar iyiyse seçilir


def forced_lp(P, text):
    """Verilen metnin (ör. PTS okuması) bu karakter olasılıklarıyla ortalama log-olasılığı."""
    if P.shape[0] != len(text) or any(c not in CLS2IDX for c in text):
        return None
    return float(np.mean([math.log(max(P[i, CLS2IDX[c]], 1e-6)) for i, c in enumerate(text)]))


PTS_VARSAYILAN_GUVEN = 0.92  # PTS okuması modelle puanlanamadığında kullanılır: PTS'nin ölçülen genel doğruluğu


def pts_guveni(reader, best, cands, pts_text):
    """PTS okumasının doğru olma olasılığı. PTS metni, modelin aynı plaka görüntüsündeki karakter
    olasılıklarıyla puanlanır; bu özellikler PTS okumalarının gerçek doğruluğuyla ayrıca kalibre edilir
    (pts_calibrator). Aynı uzunlukta aday yoksa (None, None) döner."""
    top = cands[0]["score"] if cands else 0.0
    secim = None
    for h in cands:
        if h.get("P") is None:
            continue
        lp = forced_lp(h["P"], pts_text)
        if lp is None:
            continue
        sc = h["score"] - h["lp"] + lp
        if secim is None or sc > secim[0]:
            secim = (sc, h)
    if secim is None or reader is None:
        return None, None
    sc, h = secim
    cc = [float(h["P"][i, CLS2IDX[c]]) for i, c in enumerate(pts_text)]
    rakip = max((c["score"] for c in cands if c["text"] != pts_text), default=sc - 5.0)
    feats = confidence_features(cc, sc - rakip, h["plate_score"], h.get("unc", 0.0), h.get("wide", 1.0),
                                h.get("prior", 0.0), h.get("drop_pen", 0.0))
    pc = getattr(reader, "pts_calibrator", None)
    if pc is not None:  # PTS'nin kendi hata örüntüsüyle kalibre edilmiş güven
        return float(pc.predict_proba([feats])[0, 1]), sc
    return reader.plate_confidence(feats, cc), sc


def tek_sonuc(best, cands, pts_text, reader=None):
    """PTS ve model okumasından tek sonuç üretir.

    İkisi aynı okuduysa o plaka döner (kaynak 'ortak'). Farklıysa güveni yüksek olan döner
    (kaynak 'model' veya 'pts'). PTS okuması yoksa ya da geçersizse model sonucu döner.
    """
    pts_text = (pts_text or "").replace(" ", "").upper()
    model, mg = best.plate, float(best.confidence)
    sonuc = dict(model_plaka=model, model_guven=mg, pts_plaka=pts_text, pts_guven=None)
    if not pts_text or not is_valid_plate(pts_text):
        return dict(sonuc, plaka=model, kaynak="model", guven=mg)
    if model == pts_text:
        return dict(sonuc, plaka=model, kaynak="ortak", guven=max(mg, 0.99), pts_guven=max(mg, 0.99))
    pg, _ = pts_guveni(reader, best, cands, pts_text) if cands else (None, None)
    if pg is None:
        pg = PTS_VARSAYILAN_GUVEN
    sonuc["pts_guven"] = float(pg)
    if not model or pg > mg:
        return dict(sonuc, plaka=pts_text, kaynak="pts", guven=float(pg))
    return dict(sonuc, plaka=model, kaynak="model", guven=mg)


OKUNAMADI_ESIGI = 0.30   # okumalar birbirini tutmuyor ve en yüksek güven bunun altındaysa plaka "okunamadı"
KISMI_KARAKTER_ESIGI = 0.6


def kismi_desenler(ham, en_dusuk_guven=0.05, en_cok=3):
    """Derin modelin ham okumalarından görünen kısmı çıkarır; emin olunmayan karakterler '?' olur.
    Örnek: plakanın sağ tarafı güneş parlamasında kaybolduğunda '34KJ?'. En olası okuma önce gelir."""
    out = []
    for i, h in enumerate(ham):
        if i and h["guven"] < en_dusuk_guven:
            continue
        d = "".join(c if g >= KISMI_KARAKTER_ESIGI else "?" for c, g in zip(h["metin"], h["karakter_guven"]))
        if d not in out:
            out.append(d)
    return out[:en_cok]


def uclu_sonuc(best, cands, pts_text, reader=None, derin=None, img=None):
    """PTS, klasik model ve derin modelden tek sonuç.

    En az ikisi aynı plakayı okuduysa o plaka döner (çoğunluk). Üçü de farklıysa güveni en
    yüksek olan döner. Derin model yüklü değilse tek_sonuc ile aynı davranır.
    Okumalar birbirini tutmuyor ve en yüksek güven OKUNAMADI_ESIGI altındaysa plaka boş döner
    (kaynak 'okunamadi'); bu durumda kismi_okuma ve ham_okumalar kısmi eşleştirmede kullanılır.
    """
    sonuc = _uclu_karar(best, cands, pts_text, reader, derin, img)
    sonuc.setdefault("ham_okumalar", [])
    sonuc["kismi_desenler"] = kismi_desenler(sonuc["ham_okumalar"])
    sonuc["kismi_okuma"] = sonuc["kismi_desenler"][0] if sonuc["kismi_desenler"] else ""
    if sonuc["plaka"] and sonuc["kaynak"] != "ortak" and "+" not in sonuc["kaynak"] \
            and sonuc["guven"] < OKUNAMADI_ESIGI:
        sonuc.update(plaka="", kaynak="okunamadi")
    elif not sonuc["plaka"]:
        sonuc["kaynak"] = "okunamadi"
    return sonuc


def _uclu_karar(best, cands, pts_text, reader=None, derin=None, img=None):
    sonuc = tek_sonuc(best, cands, pts_text, reader)
    sonuc.update(derin_plaka="", derin_guven=None, derin_alternatifler=[])
    if derin is None or img is None or not best.aday_dortgenler:
        return sonuc
    d = derin.oku(mask_overlays(img), best.aday_dortgenler)
    sonuc.update(derin_plaka=d["plaka"], derin_guven=d["guven"], derin_alternatifler=d["alternatifler"],
                 ham_okumalar=d.get("ham", []))
    pts = sonuc["pts_plaka"] if sonuc["pts_plaka"] and is_valid_plate(sonuc["pts_plaka"]) else ""
    karar = cogunluk_karari([("model", sonuc["model_plaka"], sonuc["model_guven"]),
                             ("pts", pts, sonuc["pts_guven"] or 0.0),
                             ("derin", d["plaka"], d["guven"])])
    if karar:
        sonuc.update(plaka=karar[0], kaynak=karar[1], guven=karar[2])
    return sonuc


def cogunluk_karari(okumalar):
    """okumalar: [(kaynak, plaka, güven), ...]. Dönüş: (plaka, kaynak, güven) ya da None.

    En çok kaynağın okuduğu plaka seçilir; her plaka tek kaynaktan geldiyse güveni en yüksek olan.
    Kaynak adı: üçü aynıysa 'ortak', ikisi aynıysa 'model+pts' gibi, tek kaynaksa o kaynağın adı.
    """
    oylar = {}
    for kaynak, plaka, guven in okumalar:
        if plaka:
            oylar.setdefault(plaka, []).append((kaynak, float(guven or 0.0)))
    if not oylar:
        return None
    plaka, destek = max(oylar.items(), key=lambda kv: (len(kv[1]), max(g for _, g in kv[1])))
    kaynaklar = [k for k, _ in destek]
    if len(destek) == len(okumalar) and len(destek) > 1:
        kaynak = "ortak"
    else:
        kaynak = "+".join(kaynaklar)
    # birbirinden bağımsız okumaların aynı sonuca varması güveni artırır
    guven = 1.0 - float(np.prod([1.0 - min(g, 0.999) for _, g in destek]))
    if len(destek) >= 2:
        guven = max(guven, 0.99)
    return plaka, kaynak, min(guven, 0.999)


def fuse_decision(best, cands, pts_text, reader=None):
    """Geriye uyumluluk: (plaka, kaynak, güven). kaynak: 'ortak', 'pts' veya 'model'."""
    r = tek_sonuc(best, cands, pts_text, reader)
    return r["plaka"], r["kaynak"], r["guven"]


def fuse_with_pts(reader, img, pts_text, pts_bbox=None):
    best, cands = reader.read(img, return_all="raw", pts_bbox=pts_bbox)
    return fuse_decision(best, cands, pts_text, reader)


def draw_result(img: np.ndarray, res: Result) -> np.ndarray:
    out = img.copy()
    if res.quad is not None:
        q = order_quad(res.quad).astype(np.int32)
        cv2.polylines(out, [q], True, (0, 220, 0), max(2, img.shape[1] // 300))
        if res.plate:
            x, y = q[:, 0].min(), max(20, q[:, 1].min() - 10)
            fs = max(0.6, img.shape[1] / 900)
            cv2.putText(out, format_plate(res.plate), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 5)
            cv2.putText(out, format_plate(res.plate), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), 2)
    return out


def draw_segments(plate_img: np.ndarray, segs) -> np.ndarray:
    out = plate_img.copy() if plate_img.ndim == 3 else cv2.cvtColor(plate_img, cv2.COLOR_GRAY2BGR)
    for s in segs:
        cv2.rectangle(out, (s.x, s.y), (s.x + s.w, s.y + s.h), (0, 0, 255), 1)
    return out
