"""Araç tipi tahmini (otomobil, SUV, hafif ticari ...).

Plakanın etrafından, plaka genişliğine göre ölçeklenen bir araç ön yüzü kesiti alınır ve
HOG özellikleriyle sınıflandırılır. Plaka standart genişlikte olduğu için kesit, kameranın
uzaklığından bağımsız olarak aracın aynı bölgesini kapsar.

Model, operatörün çıkış ekranında onayladığı veya düzelttiği araç tipleriyle eğitilir.
Eğitilen model, çapraz doğrulamada "her araca en sık görülen tipi demek" kadar bile başarılı
değilse devreye alınmaz; bu durumda ekran tahmin göstermez, tip operatörden istenir.
"""
import json
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np

ARAC_TIPLERI = ["Otomobil", "SUV", "Hafif ticari / Kamyonet", "Kamyon", "Minibüs / Otobüs", "Motosiklet"]
KESIT = (128, 96)
EN_AZ_ETIKET = 60          # eğitim için toplam etiket
EN_AZ_SINIF_ETIKETI = 8    # bir tipin modele girmesi için gereken etiket
GUVEN_ESIGI = 0.80         # bunun altındaki tahminler "belirsiz" gösterilir, tip operatörden istenir

_HOG = cv2.HOGDescriptor(KESIT, (16, 16), (8, 8), (8, 8), 9)


def plaka_kutusu(bbox=None, quad=None):
    """PTS kutusu (x, y, w, h) veya model dörtgeninden (x, y, w, h)."""
    if bbox:
        return bbox
    if quad is not None:
        x, y, w, h = cv2.boundingRect(np.asarray(quad, dtype=np.float32))
        return [x, y, w, h]
    return None


def arac_kesiti(img, kutu):
    """Plakayı alt ortada tutan, yaklaşık 7 x 4,6 plaka genişliğinde gri kesit."""
    x, y, w, h = kutu
    cx, cy, pw = x + w / 2, y + h / 2, w * 1.15
    x1, x2 = int(cx - 3.4 * pw), int(cx + 3.4 * pw)
    y1, y2 = int(cy - 3.6 * pw), int(cy + 1.0 * pw)
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pad = max(0, -x1, -y1, x2 - g.shape[1], y2 - g.shape[0])
    if pad:
        g = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, 0)
    k = g[y1 + pad:y2 + pad, x1 + pad:x2 + pad]
    return cv2.equalizeHist(cv2.resize(k, KESIT, interpolation=cv2.INTER_AREA))


def ozellik(kesit):
    return _HOG.compute(kesit).ravel()


class AracTipiTahminci:
    def __init__(self, model_yolu: Path):
        self.yol = Path(model_yolu)
        self.model, self.bilgi = None, {}
        if self.yol.exists():
            paket = joblib.load(self.yol)
            self.model, self.bilgi = paket["model"], paket["bilgi"]

    @property
    def hazir(self):
        return self.model is not None

    def tahmin(self, img, kutu):
        """(tip, güven) veya model yoksa (None, 0)."""
        if not self.hazir or kutu is None:
            return None, 0.0
        p = self.model.predict_proba([ozellik(arac_kesiti(img, kutu))])[0]
        i = int(p.argmax())
        return str(self.model.classes_[i]), float(p[i])


def egit(etiket_klasoru: Path, model_yolu: Path):
    """Kaydedilen kesitlerle modeli eğitir. Dönüş: sonuç sözlüğü (devreye alındı mı, doğruluk ...)."""
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import SVC

    kayitlar = [json.loads(s) for s in (etiket_klasoru / "etiketler.jsonl").read_text().splitlines() if s.strip()] \
        if (etiket_klasoru / "etiketler.jsonl").exists() else []
    son = {}
    for k in kayitlar:  # aynı görüntü için son düzeltme geçerli
        son[k["kesit"]] = k["tip"]
    sayac = {}
    for t in son.values():
        sayac[t] = sayac.get(t, 0) + 1
    siniflar = [t for t, n in sayac.items() if n >= EN_AZ_SINIF_ETIKETI]
    sonuc = {"etiket": len(son), "sinif_dagilimi": sayac, "devrede": False}
    if len(son) < EN_AZ_ETIKET or len(siniflar) < 2:
        sonuc["neden"] = (f"En az {EN_AZ_ETIKET} etiket ve en az iki tipte {EN_AZ_SINIF_ETIKETI}'er etiket gerekiyor.")
        return sonuc
    X, y = [], []
    for dosya, tip in son.items():
        if tip in siniflar and (etiket_klasoru / dosya).exists():
            X.append(ozellik(cv2.imread(str(etiket_klasoru / dosya), cv2.IMREAD_GRAYSCALE)))
            y.append(tip)
    X, y = np.array(X), np.array(y)
    model = CalibratedClassifierCV(SVC(C=10, kernel="rbf", class_weight="balanced"), ensemble=False)
    kat = min(5, min(int((y == t).sum()) for t in siniflar))
    tahmin = cross_val_predict(model, X, y, cv=StratifiedKFold(kat, shuffle=True, random_state=0))
    dogruluk = float((tahmin == y).mean())
    taban = float(max((y == t).mean() for t in siniflar))
    sonuc.update(dogruluk=dogruluk, taban=taban)
    if dogruluk <= taban + 0.05:
        sonuc["neden"] = (f"Model doğruluğu (%{dogruluk * 100:.0f}), her araca en sık görülen tipi demekten "
                          f"(%{taban * 100:.0f}) anlamlı şekilde iyi değil; devreye alınmadı.")
        return sonuc
    model.fit(X, y)
    joblib.dump({"model": model, "bilgi": {**sonuc, "egitim": datetime.now().isoformat(timespec="seconds")}},
                model_yolu, compress=3)
    sonuc["devrede"] = True
    return sonuc


def etiket_kaydet(etiket_klasoru: Path, anahtar, img, kutu, tip, tahmin):
    """Operatörün onayladığı / düzelttiği araç tipini eğitim için saklar (kesit + jsonl satırı)."""
    if kutu is None:
        return
    etiket_klasoru.mkdir(parents=True, exist_ok=True)
    dosya = f"{anahtar}.png"
    cv2.imwrite(str(etiket_klasoru / dosya), arac_kesiti(img, kutu))
    with open(etiket_klasoru / "etiketler.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"kesit": dosya, "tip": tip, "tahmin": tahmin,
                            "zaman": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False) + "\n")
