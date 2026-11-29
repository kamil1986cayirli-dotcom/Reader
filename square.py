"""Kare (iki satırlı) plaka okuma.

Tek satırlı okuyucu kare plakayı ya hiç bulamaz ya da iki satırı tek satır gibi kesmeye çalışır.
Bu modül:
  1. En/boy oranı 1.1-2.3 arasındaki parlak dikdörtgen bölgeleri aday olarak üretir,
  2. adayı düzeltip yatay mürekkep izdüşümündeki boşluktan iki satıra böler,
  3. her satırı tek satırlık plaka formatına (416x88) yerleştirip mevcut karakter kesiciyle böler,
  4. üst satır + alt satır karakterlerini birleştirip Türk plaka grameriyle çözer.
Karakter sınıflandırıcısı tek satırlı plakalarla aynıdır; ayrı eğitim gerektirmez.
"""
import cv2
import numpy as np

from .config import PLATE_W, PLATE_H
from .pipeline import (order_quad, decode, segment_chars, uncovered_ink, GARBAGE)

SQ_W, SQ_H = 240, 170          # düzeltilmiş kare plaka boyutu
MAX_SQ_CANDS = 12


def _sq_ok(rect, W, H):
    (cx, cy), (w, h), ang = rect
    if w < h:
        w, h = h, w
    if h < 14 or w < 28 or w > 0.5 * W:
        return False
    return 1.1 <= w / h <= 2.3


def square_candidates(img):
    """Kare plaka olabilecek dörtgenler (orijinal koordinatlarda), kabaca güçlüden zayıfa."""
    H0, W0 = img.shape[:2]
    scale = 800.0 / W0 if W0 > 800 else 1.0
    small = cv2.resize(img, (int(W0 * scale), int(H0 * scale))) if scale != 1.0 else img
    H, W = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    out = []
    # 1) parlak, dolu dikdörtgen bölgeler: beyaz plaka zemini. Çok seviyeli eşik; küçük kapama,
    #    böylece koyu plaka çerçevesi plakayı açık renkli tampondan ayırır.
    for t in range(100, 231, 15):
        th = (gray > t).astype(np.uint8) * 255
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a = cv2.contourArea(c)
            if a < 350:
                continue
            rect = cv2.minAreaRect(c)
            if not _sq_ok(rect, W, H) or rect[1][0] < 16 or rect[1][1] < 16 or a < 0.72 * rect[1][0] * rect[1][1]:
                continue
            box = order_quad(cv2.boxPoints(rect)) / scale
            cxy = box.mean(0)
            out.append(((box - cxy) * 1.03 + cxy).astype(np.float32))
    # 2) koyu yazı kümeleri (blackhat)
    for k in (9, 15):
        rk = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rk)   # açık zemin üstünde koyu yazı
        _, th = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < 250:
                continue
            rect = cv2.minAreaRect(c)
            if not _sq_ok(rect, W, H):
                continue
            box = order_quad(cv2.boxPoints(rect)) / scale
            # yazı kutusundan plaka kenarına kadar biraz büyüt
            cxy = box.mean(0)
            out.append(((box - cxy) * 1.12 + cxy).astype(np.float32))
    # aynı bölgeyi tekrar eden adayları ele
    uniq = []
    for q in out:
        c = q.mean(0)
        if all(np.linalg.norm(c - u.mean(0)) > 8 for u in uniq):
            uniq.append(q)
    return uniq[:MAX_SQ_CANDS]


def warp_square(img, quad):
    dst = np.float32([[0, 0], [SQ_W - 1, 0], [SQ_W - 1, SQ_H - 1], [0, SQ_H - 1]])
    M = cv2.getPerspectiveTransform(order_quad(quad).astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (SQ_W, SQ_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def split_rows(sq):
    """Kare plakayı satırlar arasındaki en düşük mürekkep yoğunluğundan ikiye böler."""
    gray = cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY) if sq.ndim == 3 else sq
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    prof = cv2.GaussianBlur(b.mean(1).reshape(-1, 1).astype(np.float32), (1, 9), 0).ravel()
    lo, hi = int(0.32 * SQ_H), int(0.68 * SQ_H)
    y = lo + int(np.argmin(prof[lo:hi]))
    return gray[:y], gray[y:], y


def row_to_plate(row):
    """Satırı tek satırlı plaka formatına yerleştirir: yükseklik PLATE_H, iki yana boşluk."""
    h, w = row.shape[:2]
    nw = max(8, int(w * PLATE_H / max(h, 1)))
    r = cv2.resize(row, (min(nw, int(0.86 * PLATE_W)), PLATE_H), interpolation=cv2.INTER_CUBIC)
    bg = int(np.percentile(row, 90))
    canvas = np.full((PLATE_H, PLATE_W), bg, np.uint8)
    x0 = (PLATE_W - r.shape[1]) // 2
    canvas[:, x0:x0 + r.shape[1]] = r
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), x0


def square_hypotheses(reader, sq, top_each=3):
    """İki satırlı okuma hipotezleri; plate_hypotheses ile aynı alanları taşır."""
    top, bot, _ = split_rows(sq)
    rows = []
    for r in (top, bot):
        img, _ = row_to_plate(r)
        hs = [h for h in segment_chars(img) if 2 <= len(h) <= 5]
        hs.sort(key=len, reverse=True)
        rows.append((img, hs[:top_each]))
    out = []
    (timg, ths), (bimg, bhs) = rows
    for a in ths:
        for b in bhs:
            n = len(a) + len(b)
            if not 6 <= n <= 8:
                continue
            P = reader.char_probs(a + b)
            ga = [a[i + 1].x - (a[i].x + a[i].w) for i in range(len(a) - 1)]
            gb = [b[i + 1].x - (b[i].x + b[i].w) for i in range(len(b) - 1)]
            big = 3.0 * (np.median(ga + gb) if ga + gb else 10.0)
            gaps = np.array(ga + [big] + gb, np.float32)  # satır sonu = grup sınırı
            d = decode(P, gaps)
            if d is None:
                continue
            out.append(dict(text=d[0], lp=d[1], conf=d[2], segs=a + b, drop_pen=0.0, P=P,
                            garbage=float(P[:, GARBAGE].mean()),
                            unc=0.5 * (uncovered_ink(timg, a) + uncovered_ink(bimg, b)),
                            wide=1.0, square=True))
    return out
