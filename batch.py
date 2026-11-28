"""Toplu test: bir klasördeki fotoğrafları okur, iki aşamalı sonuç üretir.

  1. çıktı  Okudu mu?   Güven puanı eşiğin üstündeyse "Okundu", değilse "Okunamadı"
  2. çıktı  Doğru mu?   Okunan plaka, dosya adındaki referans plaka ile aynı mı

Referans plaka dosya adından alınır (ör. 34ABC123.jpg). Adında plaka olmayan fotoğraflar
"referanssız" sayılır (PTS'nin okuyamadıkları); bunlar için yalnızca 1. çıktı üretilir.
"""
import io
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .pipeline import format_plate
from .realdata import IMG_EXT, plate_from_name

DEFAULT_THRESHOLD = 70


def read_one(reader, img, threshold=DEFAULT_THRESHOLD):
    t0 = time.time()
    res = reader.read(img)
    score = int(min(99, max(0, round(res.confidence * 100)))) if res.plate else 0
    return {"okunan_plaka": format_plate(res.plate) if res.plate else "",
            "guven": score,
            "okundu_mu": "Okundu" if res.plate and score >= threshold else "Okunamadı",
            "sure_ms": int((time.time() - t0) * 1000)}


def run(reader, items, threshold=DEFAULT_THRESHOLD, progress=None):
    """items: [(ad, görüntü_bytes_veya_yol)] -> detay DataFrame"""
    rows = []
    for k, (name, src) in enumerate(items):
        if isinstance(src, (bytes, bytearray)):
            img = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(str(src))
        ref = plate_from_name(name)
        row = {"dosya": name, "referans_plaka": format_plate(ref) if ref else ""}
        if img is None:
            row.update({"okunan_plaka": "", "guven": 0, "okundu_mu": "Okunamadı", "sure_ms": 0, "not": "görüntü açılamadı"})
        else:
            row.update(read_one(reader, img, threshold))
        if ref and row["okundu_mu"] == "Okundu":
            row["dogru_mu"] = "Doğru" if row["okunan_plaka"] == format_plate(ref) else "Yanlış"
        else:
            row["dogru_mu"] = "" if ref else "Referans yok"
        rows.append(row)
        if progress:
            progress((k + 1) / len(items), name)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, threshold=DEFAULT_THRESHOLD):
    n = len(df)
    ref = df[df["referans_plaka"] != ""]
    noref = df[df["referans_plaka"] == ""]
    read = df["okundu_mu"] == "Okundu"
    ref_read = ref[ref["okundu_mu"] == "Okundu"]
    correct = (ref_read["dogru_mu"] == "Doğru").sum()
    pct = lambda a, b: f"%{100 * a / b:.1f}" if b else "-"
    rows = [
        ("Toplam fotoğraf", n, ""),
        ("Güven eşiği (okundu sayılmak için)", threshold, ""),
        ("1. ÇIKTI: Okundu", int(read.sum()), pct(read.sum(), n)),
        ("1. ÇIKTI: Okunamadı", int((~read).sum()), pct((~read).sum(), n)),
        ("Referanslı fotoğraf (adında plaka var)", len(ref), ""),
        ("2. ÇIKTI: Okunanlarda doğru", int(correct), pct(correct, len(ref_read))),
        ("2. ÇIKTI: Okunanlarda yanlış", int(len(ref_read) - correct), pct(len(ref_read) - correct, len(ref_read))),
        ("Referanslılarda uçtan uca doğru (doğru / tümü)", int(correct), pct(correct, len(ref))),
        ("Referanssız fotoğraf (PTS okuyamamış)", len(noref), ""),
        ("Referanssızlardan bizim okuduğumuz", int((noref["okundu_mu"] == "Okundu").sum()),
         pct((noref["okundu_mu"] == "Okundu").sum(), len(noref))),
        ("Ortalama okuma süresi (ms)", int(df["sure_ms"].mean()) if n else 0, ""),
    ]
    return pd.DataFrame(rows, columns=["Gösterge", "Değer", "Oran"])


def to_excel(df: pd.DataFrame, summary: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Özet", index=False)
        cols = ["dosya", "referans_plaka", "okundu_mu", "okunan_plaka", "guven", "dogru_mu", "sure_ms"]
        out = df[[c for c in cols if c in df]].rename(columns={
            "dosya": "Dosya", "referans_plaka": "Referans plaka (dosya adı)", "okundu_mu": "1. Okudu mu",
            "okunan_plaka": "Okunan plaka", "guven": "Güven (0-100)", "dogru_mu": "2. Doğru mu", "sure_ms": "Süre (ms)"})
        out.to_excel(xw, sheet_name="Detay", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = max(12, min(48, max(len(str(c.value or "")) for c in col) + 2))
            ws.freeze_panes = "A2"
    return buf.getvalue()


def folder_items(folder):
    return [(p.name, p) for p in sorted(Path(folder).rglob("*")) if p.suffix.lower() in IMG_EXT]
