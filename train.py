"""Model eğitimi, versiyonlama ve geri bildirimle sürekli iyileştirme.

Her eğitim turu:
  1. Sentetik eğitim verisi + arayüzden gelen tüm etiketli geri bildirimler toplanır.
  2. Geri bildirim görüntüleri, mevcut modelle "etikete zorlanmış hizalama" yapılarak
     plaka konumu ve karakter kesitlerine ayrılır (kullanıcı sadece plaka metnini girer,
     karakter kutularını sistem kendisi bulur).
  3. Gerçek veriler FEEDBACK_WEIGHT kadar ağırlıklandırılır ve augmente edilir.
  4. Yeni model models/vNNN altına kaydedilir; sentetik test setinde eski modelden
     kötü değilse 'current' yapılır.
"""
import csv
import hashlib
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

from .config import (CLS2IDX, FEEDBACK_DIR, FEEDBACK_WEIGHT, MODELS_DIR,
                     SYNTH_DIR)
from .pipeline import (GARBAGE, PlateReader, Segment, char_features, generate_candidates,
                       plate_features, quad_iou, segment_chars, warp_plate)

FEATURE_VERSION = "f1"  # özellik çıkarımı değişirse artırın (önbellek geçersiz olur)
FEEDBACK_CSV = FEEDBACK_DIR / "labels.csv"
FEEDBACK_FIELDS = ["file", "true_plate", "predicted", "correct", "model_version", "timestamp", "quad", "confidence"]


# ------------------------------------------------------------------ veri okuma
def load_synthetic(split=None):
    rows = list(csv.DictReader(open(SYNTH_DIR / "labels.csv", encoding="utf-8")))
    out = []
    for r in rows:
        if split and r["split"] != split:
            continue
        q = np.float32([[float(r[f"p{i}x"]), float(r[f"p{i}y"])] for i in range(4)])
        out.append((SYNTH_DIR / "images" / r["file"], r["plate"], q))
    return out


def load_feedback():
    if not FEEDBACK_CSV.exists():
        return []
    return list(csv.DictReader(open(FEEDBACK_CSV, encoding="utf-8")))


def append_feedback(row: dict):
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    if FEEDBACK_CSV.exists():  # eski sürüm dosyasında eksik sütun varsa başlığı güncelle
        old = list(csv.DictReader(open(FEEDBACK_CSV, encoding="utf-8")))
        with open(FEEDBACK_CSV, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        if header != FEEDBACK_FIELDS:
            with open(FEEDBACK_CSV, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FEEDBACK_FIELDS)
                w.writeheader()
                w.writerows({k: r.get(k, "") for k in FEEDBACK_FIELDS} for r in old)
    new = not FEEDBACK_CSV.exists()
    with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FEEDBACK_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FEEDBACK_FIELDS})


# ------------------------------------------------------------------ augmentasyon
def _aug_char(g, rng):
    h, w = g.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-6, 6), rng.uniform(0.92, 1.08))
    M[:, 2] += [rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)]
    o = cv2.warpAffine(g, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        o = cv2.GaussianBlur(o, (3, 3), 0)
    if rng.random() < 0.5:
        o = np.clip(o.astype(np.float32) + np.random.normal(0, rng.uniform(3, 12), o.shape), 0, 255).astype(np.uint8)
    return o


def _jitter_quad(q, rng, amt=0.04):
    w = np.linalg.norm(q[1] - q[0])
    return q + np.float32([[rng.uniform(-amt, amt) * w, rng.uniform(-amt, amt) * w * 0.25] for _ in range(4)])


# ------------------------------------------------------------------ hizalama
def chars_from_known_quad(img, quad, plate, return_gray=False):
    """Bilinen plaka konumundan, etiket uzunluğuyla eşleşen karakter kesitlerini döner."""
    for pad in (0.0, 0.06):
        w = warp_plate(img, quad, pad)
        for segs in segment_chars(w):
            if len(segs) == len(plate):
                if return_gray:
                    return segs, cv2.cvtColor(w, cv2.COLOR_BGR2GRAY)
                return segs
    return (None, None) if return_gray else None


def force_align(reader: PlateReader, img, plate, top_k=8):
    """Mevcut modelle, doğru etiketi en iyi açıklayan plaka konumu + karakter kesitlerini bulur."""
    quads = generate_candidates(img)
    if not quads:
        return None
    scores = reader.plate_scores(img, quads)
    best = None
    for i in np.argsort(-scores)[:top_k]:
        for pad in (0.0, 0.06):
            for segs in segment_chars(warp_plate(img, quads[i], pad)):
                if len(segs) != len(plate):
                    continue
                P = reader.char_probs(segs)
                lp = np.mean([np.log(max(P[k, CLS2IDX[c]], 1e-6)) for k, c in enumerate(plate)])
                if best is None or lp > best[0]:
                    best = (lp, quads[i], segs)
    if best is None or best[0] < np.log(0.02):  # etiketi açıklayamıyorsa güvenme
        return None
    return best[1], best[2]


# ------------------------------------------------------------------ model kayıt
def current_version():
    p = MODELS_DIR / "current.txt"
    return p.read_text().strip() if p.exists() else None


def derin_modeli_tasi(kaynak_surum, hedef_dizin):
    """Klasik model yeniden eğitildiğinde derin model dosyalarını önceki sürümden yeni sürüme kopyalar."""
    import shutil
    if not kaynak_surum:
        return
    for ad in ("derin.onnx", "derin.json"):
        f = MODELS_DIR / kaynak_surum / ad
        if f.exists():
            shutil.copy(f, hedef_dizin / ad)


def load_reader(version=None):
    version = version or current_version()
    if not version:
        return None, None
    d = MODELS_DIR / version
    m = joblib.load(d / "model.joblib")
    reader = PlateReader(m["char_clf"], m["plate_clf"], m["scaler_c"], m["scaler_p"], m.get("calibrator"),
                         m.get("detector"))
    reader.pts_calibrator = m.get("pts_calibrator")
    reader.derin = None
    if os.environ.get("PLAKA_DERIN", "1") != "0":
        try:
            from .derin import DerinOkuyucu
            reader.derin = DerinOkuyucu.yukle(d)
        except ImportError:  # onnxruntime kurulu değilse derin okuma devre dışı kalır
            reader.derin = None
    return reader, version


def list_versions():
    out = []
    for d in sorted(MODELS_DIR.glob("v*")):
        mp = d / "meta.json"
        if mp.exists():
            out.append(json.loads(mp.read_text()))
    return out


def _next_version():
    vs = [int(d.name[1:]) for d in MODELS_DIR.glob("v*") if d.name[1:].isdigit()]
    return f"v{(max(vs) + 1 if vs else 1):03d}"


# ------------------------------------------------------------------ değerlendirme
def evaluate(reader: PlateReader, items, limit=None, records=None):
    """Plaka ve karakter doğruluğu. records listesi verilirse (özellikler, doğru mu) çiftleri eklenir."""
    items = items[:limit] if limit else items
    ok = 0
    char_ok = char_tot = 0
    for path, plate, _ in items:
        img = cv2.imread(str(path))
        res = reader.read(img)
        pred = res.plate
        if records is not None and res.features is not None:
            records.append((res.features, pred == plate))
        ok += pred == plate
        char_tot += len(plate)
        char_ok += sum(a == b for a, b in zip(pred, plate)) if len(pred) == len(plate) else 0
    n = max(len(items), 1)
    return {"plate_acc": ok / n, "char_acc": char_ok / max(char_tot, 1), "n": len(items)}


# ------------------------------------------------------------------ güven kalibrasyonu
def fit_calibrator(records):
    """Okuma özelliklerinden "plaka tamamen doğru" olasılığını öğrenen lojistik model.

    Çıktı 0-1 arasıdır; 100 ile çarpılınca "100 benzer okumadan kaçı doğru" anlamına gelir.
    """
    from sklearn.linear_model import LogisticRegression
    X = np.array([r[0] for r in records], float)
    y = np.array([int(r[1]) for r in records])
    if len(records) < 30 or y.min() == y.max():
        return None, None
    cal = LogisticRegression(C=1.0, max_iter=1000).fit(X, y)
    p = cal.predict_proba(X)[:, 1]
    bins = []
    for lo, hi in ((0, .5), (.5, .7), (.7, .9), (.9, 1.01)):
        m = (p >= lo) & (p < hi)
        if m.sum():
            bins.append({"aralik": f"{int(lo*100)}-{min(int(hi*100), 100)}", "n": int(m.sum()),
                         "ort_guven": float(p[m].mean()), "gercek_dogruluk": float(y[m].mean())})
    stats = {"n": int(len(y)), "brier": float(np.mean((p - y) ** 2)), "bins": bins}
    return cal, stats


def calibrate_existing(version=None, log=print):
    """Mevcut bir modele (ör. v001) yeniden eğitmeden güven kalibrasyonu ekler."""
    reader, version = load_reader(version)
    reader.calibrator = None
    recs = []
    evaluate(reader, load_synthetic("test"), records=recs)
    cal, stats = fit_calibrator(recs)
    d = MODELS_DIR / version
    m = joblib.load(d / "model.joblib")
    m["calibrator"] = cal
    joblib.dump(m, d / "model.joblib", compress=3)
    meta = json.loads((d / "meta.json").read_text())
    meta["calibration"] = stats
    (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    log(f"{version} kalibre edildi: {json.dumps(stats, ensure_ascii=False)}")
    return stats


# ------------------------------------------------------------------ eğitim
def _svm(C, gamma="scale"):
    """Olasılık çıktılı RBF-SVM (Platt kalibrasyonu)."""
    try:
        return CalibratedClassifierCV(SVC(C=C, gamma=gamma), cv=3, method="sigmoid", ensemble=False)
    except TypeError:  # çok eski scikit-learn
        return SVC(C=C, gamma=gamma, probability=True)


def is_validation(fname: str) -> bool:
    """Geri bildirimlerin ~%20'si eğitime girmez; yeni modeli gerçek veride sınamak için ayrılır."""
    return int(hashlib.md5(fname.encode()).hexdigest(), 16) % 5 == 0


def train(log=print, seed=0):
    t0 = time.time()
    rng = random.Random(seed)
    np.random.seed(seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    prev_reader, prev_version = load_reader()

    synth_train = load_synthetic("train")
    synth_test = load_synthetic("test")
    feedback = load_feedback()

    Xc, yc, wc = [], [], []   # karakter örnekleri
    Xp, yp, wp = [], [], []   # plaka/plaka-değil örnekleri

    def add_garbage(crop, weight):
        if crop is not None and crop.size > 20:
            Xc.append(char_features(crop)); yc.append(GARBAGE); wc.append(weight)

    def add_plate_samples(img, quad, weight, n_neg=8):
        for k in range(3):
            q = quad if k == 0 else _jitter_quad(quad, rng)
            Xp.append(plate_features(warp_plate(img, q))); yp.append(1); wp.append(weight)
        negs = [c for c in generate_candidates(img) if quad_iou(c, quad, img.shape) < 0.3]
        rng.shuffle(negs)
        for j, c in enumerate(negs[:n_neg]):
            w_ = warp_plate(img, c)
            Xp.append(plate_features(w_)); yp.append(0); wp.append(weight)
            if j < 3:  # plaka olmayan bölgelerden çıkan "karakter benzeri" kesitler
                hyps = segment_chars(w_)
                if hyps:
                    for s in rng.sample(hyps[0], min(3, len(hyps[0]))):
                        add_garbage(s.crop, weight)

    def add_char_samples(segs, plate, weight, n_aug, gray=None):
        for s, ch in zip(segs, plate):
            Xc.append(char_features(s.crop)); yc.append(CLS2IDX[ch]); wc.append(weight)
            for _ in range(n_aug):
                Xc.append(char_features(_aug_char(s.crop, rng))); yc.append(CLS2IDX[ch]); wc.append(weight)
        if gray is None:
            return
        # Yanlış segmentasyon örnekleri: iki karakter birleşik, yarım karakter
        for _ in range(2):
            i = rng.randrange(len(segs) - 1)
            a, b = segs[i], segs[i + 1]
            y0, y1 = min(a.y, b.y), max(a.y + a.h, b.y + b.h)
            add_garbage(gray[y0:y1, a.x:b.x + b.w], weight)
        for _ in range(2):
            s = rng.choice(segs)
            if s.w >= 10:
                half = s.w // 2
                x0 = s.x if rng.random() < 0.5 else s.x + half
                add_garbage(gray[s.y:s.y + s.h, x0:x0 + half], weight)

    log(f"Sentetik eğitim görüntüsü: {len(synth_train)}")
    lbl = SYNTH_DIR / "labels.csv"
    cache_key = f"{FEATURE_VERSION}-{lbl.stat().st_size}-{int(lbl.stat().st_mtime)}"
    cache = MODELS_DIR / "synth_features.npz"
    if cache.exists() and str(np.load(cache)["key"]) == cache_key:
        z = np.load(cache)
        Xc += list(z["Xc"]); yc += list(z["yc"]); wc += list(z["wc"])
        Xp += list(z["Xp"]); yp += list(z["yp"]); wp += list(z["wp"])
        log("Sentetik özellikler önbellekten yüklendi")
    else:
        for path, plate, quad in synth_train:
            img = cv2.imread(str(path))
            add_plate_samples(img, quad, 1.0)
            segs, gray = chars_from_known_quad(img, quad, plate, return_gray=True)
            if segs:
                add_char_samples(segs, plate, 1.0, n_aug=1, gray=gray)
        np.savez_compressed(cache, key=cache_key, Xc=np.array(Xc, np.float32), yc=np.array(yc), wc=np.array(wc),
                            Xp=np.array(Xp, np.float32), yp=np.array(yp), wp=np.array(wp))
    t_feat = time.time()

    n_fb_used = 0
    if feedback:
        log(f"Geri bildirim görüntüsü: {len(feedback)}, mevcut modelle hizalanıyor")
        fb_train = [r for r in feedback if not is_validation(r["file"])]
        log(f"  eğitim: {len(fb_train)}, doğrulama (eğitime girmeyen): {len(feedback) - len(fb_train)}")
        for r in fb_train:
            plate = r["true_plate"].replace(" ", "").upper()
            img = cv2.imread(str(FEEDBACK_DIR / "images" / r["file"]))
            if img is None or not plate:
                continue
            aligned = None
            if r.get("correct") == "True" and r.get("quad"):
                quad = np.float32(json.loads(r["quad"]))
                segs = chars_from_known_quad(img, quad, plate)
                aligned = (quad, segs) if segs else None
            if aligned is None and prev_reader is not None:
                aligned = force_align(prev_reader, img, plate)
            if aligned is None:
                continue
            quad, segs = aligned
            add_plate_samples(img, quad, FEEDBACK_WEIGHT, n_neg=12)
            add_char_samples(segs, plate, FEEDBACK_WEIGHT, n_aug=3)
            n_fb_used += 1
        log(f"Eğitime katılan geri bildirim: {n_fb_used}/{len(fb_train)}")

    log(f"Karakter örneği: {len(Xc)} | Plaka örneği: {len(Xp)}, modeller eğitiliyor")
    Xc, Xp = np.array(Xc, np.float32), np.array(Xp, np.float32)
    sc_c = StandardScaler().fit(Xc)
    sc_p = StandardScaler().fit(Xp)
    char_clf = _svm(10).fit(sc_c.transform(Xc), np.array(yc), sample_weight=np.array(wc))
    plate_clf = _svm(5).fit(sc_p.transform(Xp), np.array(yp), sample_weight=np.array(wp))
    reader = PlateReader(char_clf, plate_clf, sc_c, sc_p)
    log(f"Model eğitimi {time.time() - t_feat:.0f} sn")

    log("Sentetik test setinde değerlendiriliyor")
    cal_records = []
    test_m = evaluate(reader, synth_test, records=cal_records)
    # Gerçek veri doğrulaması: eğitime girmemiş geri bildirimlerde yeni vs. eski model
    val_items = [(FEEDBACK_DIR / "images" / r["file"], r["true_plate"].replace(" ", "").upper(), None)
                 for r in feedback if is_validation(r["file"])]
    fb_m = prev_fb_m = None
    if len(val_items) >= 5:
        log(f"Gerçek doğrulama setinde ({len(val_items)} görüntü) yeni ve önceki model karşılaştırılıyor")
        fb_m = evaluate(reader, val_items, records=cal_records)
        if prev_reader is not None:
            prev_fb_m = evaluate(prev_reader, val_items)

    # Güven kalibrasyonu: test + gerçek doğrulama okumalarından öğrenilir
    calibrator, cal_stats = fit_calibrator(cal_records)
    reader.calibrator = calibrator

    version = _next_version()
    vdir = MODELS_DIR / version
    vdir.mkdir(parents=True)
    joblib.dump({"char_clf": char_clf, "plate_clf": plate_clf, "scaler_c": sc_c, "scaler_p": sc_p,
                 "calibrator": calibrator},
                vdir / "model.joblib", compress=3)
    derin_modeli_tasi(prev_version, vdir)

    prev_meta = json.loads((MODELS_DIR / prev_version / "meta.json").read_text()) if prev_version else None
    if prev_meta is None:
        promote = True
    elif fb_m is not None and prev_fb_m is not None:
        # Gerçek veride eski modelden kötü olmamalı; sentetikte en fazla 3 puan düşüşe izin ver
        promote = (fb_m["plate_acc"] >= prev_fb_m["plate_acc"]
                   and test_m["plate_acc"] >= prev_meta["synthetic_test"]["plate_acc"] - 0.03)
    else:
        promote = test_m["plate_acc"] >= prev_meta["synthetic_test"]["plate_acc"] - 0.01
    meta = {
        "version": version,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "parent": prev_version,
        "n_synthetic_train": len(synth_train),
        "n_feedback_total": len(feedback),
        "n_feedback_used": n_fb_used,
        "n_char_samples": int(len(Xc)),
        "synthetic_test": test_m,
        "feedback_validation": fb_m,
        "feedback_validation_prev_model": prev_fb_m,
        "calibration": cal_stats,
        "promoted": bool(promote),
        "train_seconds": round(time.time() - t0, 1),
    }
    (vdir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    if promote:
        (MODELS_DIR / "current.txt").write_text(version)
    log(f"{version}: test plaka doğruluğu {test_m['plate_acc']:.1%}, karakter {test_m['char_acc']:.1%}"
        + (f", gerçek doğrulama {fb_m['plate_acc']:.1%} (önceki model {prev_fb_m['plate_acc']:.1%})"
           if fb_m and prev_fb_m else "")
        + (" (AKTİF)" if promote else " (önceki modelden kötü, aktif edilmedi)"))
    return meta


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--calibrate":
        calibrate_existing(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        train()
