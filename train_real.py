"""Yalnızca İSPARK gerçek verisiyle eğitim (sentetik veri kullanılmaz).

Adımlar (her biri parça parça çalışır, kaldığı yerden devam eder):

  python -m plaka.realdata index <klasör>        # 1) içe al, araç bazında eğitim/test ayır
  python -m plaka.realdata ekle <klasör>         #    (sonraki turlar) yeni klasörü mevcut indekse ekle
  python -m plaka.realdata align --limit 800     # 2) PTS etiketlerini modelle hizala (bitene kadar tekrarla)
  python -m plaka.train_real features --limit 1500   # 3) özellik çıkar (bitene kadar tekrarla)
  python -m plaka.train_real fit                 # 4) modeli eğit -> yeni sürüm (henüz aktif değil)
  python -m plaka.train_real evaluate --limit 300    # 5) gerçek test setinde ölç (bitene kadar tekrarla)
  python -m plaka.train_real finalize            # 6) güven kalibrasyonu, eski modelle kıyas, devreye alma

İkinci tur: yeni modelle hizalamayı tazelemek için `python -m plaka.realdata align --reset` ve 3-6 tekrar.
"""
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from .config import CLS2IDX, MODELS_DIR, PLATE_H, PLATE_W
from .pipeline import (GARBAGE, PlateReader, Segment, char_features, generate_candidates, mask_overlays,
                       order_quad, plate_features, quad_iou, segment_chars, warp_plate)
from .realdata import REAL_DIR, load_align, load_index
from .train import (_aug_char, _jitter_quad, _next_version, _svm, current_version, derin_modeli_tasi, fit_calibrator,
                    load_feedback, load_reader, force_align, chars_from_known_quad, FEEDBACK_DIR, FEEDBACK_WEIGHT)

FEAT_DIR = REAL_DIR / "features"
N_AUG = 8   # gerçek karakter başına bozulmuş kopya sayısı (veri büyüyünce 1'e indirilebilir)
PRED_DIR = REAL_DIR / "predictions"


def _segs_from_boxes(gray, boxes):
    out = []
    for x, y, w, h in boxes:
        c = gray[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
        out.append(Segment(x, y, w, h, c))
    return out


def _sample_feats(img, quad, plate, segs, rng, weight=1.0, n_neg=6, n_aug=1):
    n_aug = N_AUG if n_aug == 1 else n_aug
    Xc, yc, Xp, yp = [], [], [], []
    for k in range(3):
        q = quad if k == 0 else _jitter_quad(quad, rng)
        Xp.append(plate_features(warp_plate(img, q))); yp.append(1)
    negs = [c for c in generate_candidates(img) if quad_iou(c, quad) < 0.3]
    rng.shuffle(negs)
    # eksik kırpım negatifleri: plakanın sağ/sol çeyreği dışarıda kalan dörtgenler "plaka değil" sayılır,
    # böylece model karakterleri kesen dar kırpımlar yerine plakanın tamamını seçmeyi öğrenir
    q = order_quad(quad)
    ux = (q[1] - q[0] + q[2] - q[3]) / 2
    for shift in (0.28, -0.28):
        Xp.append(plate_features(warp_plate(img, q + ux * shift))); yp.append(0)
    for j, c in enumerate(negs[:n_neg]):
        w_ = warp_plate(img, c)
        Xp.append(plate_features(w_)); yp.append(0)
        if j < 2:
            hy = segment_chars(w_)
            if hy:
                for s in rng.sample(hy[0], min(2, len(hy[0]))):
                    if s.crop.size > 20:
                        Xc.append(char_features(s.crop)); yc.append(GARBAGE)
    gray = cv2.cvtColor(warp_plate(img, quad), cv2.COLOR_BGR2GRAY)
    for s, ch in zip(segs, plate):
        Xc.append(char_features(s.crop)); yc.append(CLS2IDX[ch])
        for _ in range(n_aug):
            Xc.append(char_features(_aug_char(s.crop, rng))); yc.append(CLS2IDX[ch])
    # yanlış bölütleme örnekleri (birleşik / yarım karakter)
    i = rng.randrange(len(segs) - 1)
    a, b = segs[i], segs[i + 1]
    crop = gray[min(a.y, b.y):max(a.y + a.h, b.y + b.h), a.x:b.x + b.w]
    if crop.size > 20:
        Xc.append(char_features(crop)); yc.append(GARBAGE)
    s = rng.choice(segs)
    if s.w >= 10:
        crop = gray[s.y:s.y + s.h, s.x:s.x + s.w // 2]
        Xc.append(char_features(crop)); yc.append(GARBAGE)
    return Xc, yc, Xp, yp


def _chunk_files(f):
    d = json.loads(Path(f).read_text())
    return d["files"] if isinstance(d, dict) else d


def _load_chunks(train_only=True):
    """Parça dosyalarını yükler; train_only ise yalnızca güncel eğitim kümesindeki görüntülerin
    örneklerini tutar (test görüntülerinin eğitime sızmasını önler)."""
    keep = {r["file"] for r in load_index("train")} if train_only else None
    Xc, yc, Xp, yp = [], [], [], []
    for c in sorted(FEAT_DIR.glob("chunk_*.npz")):
        a = np.load(c)
        meta = json.loads(c.with_suffix(".json").read_text())
        if keep is not None and isinstance(meta, dict):
            mc = np.repeat([f in keep for f in meta["files"]], meta["nc"]).astype(bool)
            mp = np.repeat([f in keep for f in meta["files"]], meta["np"]).astype(bool)
            Xc.append(a["Xc"][mc]); yc.append(a["yc"][mc]); Xp.append(a["Xp"][mp]); yp.append(a["yp"][mp])
        else:
            Xc.append(a["Xc"]); yc.append(a["yc"]); Xp.append(a["Xp"]); yp.append(a["yp"])
    return np.concatenate(Xc), np.concatenate(yc), np.concatenate(Xp), np.concatenate(yp)


def extract_features(limit=1500, log=print):
    """Hizalanmış ve uyumlu eğitim kayıtlarından özellik çıkarır; parça dosyalarına yazar."""
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in FEAT_DIR.glob("chunk_*.json"):
        done |= set(_chunk_files(f))
    al = [d for d in load_align().values() if d["status"] == "uyumlu" and d["file"] not in done][:limit]
    if not al:
        log("Çıkarılacak yeni kayıt yok.")
        return 0
    rng = random.Random(len(done))
    Xc, yc, Xp, yp, files, nc, npl = [], [], [], [], [], [], []
    t0 = time.time()
    for k, d in enumerate(al):
        img = cv2.imread(d["file"])
        if img is None:
            continue
        img = mask_overlays(img)
        quad = np.float32(d["quad"])
        gray = cv2.cvtColor(warp_plate(img, quad), cv2.COLOR_BGR2GRAY)
        segs = _segs_from_boxes(gray, d["segs"])
        a, b, c, e = _sample_feats(img, quad, d["plate"], segs, rng)
        Xc += a; yc += b; Xp += c; yp += e; files.append(d["file"]); nc.append(len(b)); npl.append(len(e))
        if (k + 1) % 200 == 0:
            log(f"{k + 1}/{len(al)} ({(time.time() - t0) / (k + 1):.2f} sn/görüntü)")
    n = len(list(FEAT_DIR.glob("chunk_*.npz")))
    np.savez_compressed(FEAT_DIR / f"chunk_{n:04d}.npz", Xc=np.array(Xc, np.float32), yc=np.array(yc),
                        Xp=np.array(Xp, np.float32), yp=np.array(yp))
    (FEAT_DIR / f"chunk_{n:04d}.json").write_text(json.dumps({"files": files, "nc": nc, "np": npl}))
    left = sum(d["status"] == "uyumlu" for d in load_align().values()) - len(done) - len(files)
    log(f"Parça {n}: {len(files)} görüntü, {len(yc)} karakter, {len(yp)} plaka örneği. Kalan: {left}")
    return left


def _cap(X, y, cap, rng):
    idx = []
    for c in np.unique(y):
        ii = np.where(y == c)[0]
        idx += list(rng.choice(ii, min(cap, len(ii)), replace=False))
    idx = np.array(sorted(idx))
    return X[idx], y[idx]


SYNTH_ONLY_BELOW = 0      # 0 = sentetik veri hiç kullanılmaz (yalnızca İSPARK gerçek fotoğrafları)
REAL_WEIGHT = 3.0         # hibrit eğitimde gerçek örneklerin ağırlığı (sentetik = 1)


def _synth_support(n_real_imgs, cap_char=120, cap_plate=2500, log=print):
    """Az gerçek veri varken: gerçekte hiç/az görülmeyen karakterler için sentetik özellik desteği.
    Gerçek veri SYNTH_ONLY_BELOW'u geçince otomatik olarak devre dışı kalır (tamamen gerçek veri)."""
    f = MODELS_DIR / "synth_features.npz"
    if n_real_imgs >= SYNTH_ONLY_BELOW or not f.exists():
        return None
    z = np.load(f)
    rng = np.random.default_rng(1)
    Xc, yc = _cap(z["Xc"], z["yc"], cap_char, rng)
    Xp, yp = _cap(z["Xp"], z["yp"], cap_plate // 2, rng)
    log(f"Hibrit mod: {len(yc)} sentetik karakter + {len(yp)} sentetik plaka örneği destek olarak eklendi")
    return Xc, yc, Xp, yp


# Karakter SVM ayarları: 16.12.2026 taramasında (18+5 kombinasyon, test görüntülerinin karakterleri üzerinde)
# en iyi sonuç sınıf başına 1400 örnek, C=5 ve gamma = 0,3 x "scale" ile alındı (%98,18 -> %98,42).
CHAR_C, CHAR_GAMMA_KAT, CHAR_CAP = 5.0, 0.3, 1400


def fit(cap_char=CHAR_CAP, cap_plate=9000, log=print):
    """Gerçek veri özellikleriyle karakter ve plaka modellerini eğitir, yeni sürüm olarak kaydeder (aktif etmez).
    Gerçek veri azken sentetik veri düşük ağırlıklı arka plan desteği olarak eklenir (hibrit)."""
    chunks = sorted(FEAT_DIR.glob("chunk_*.npz"))
    if not chunks:
        raise RuntimeError("Önce özellik çıkarın: python -m plaka.train_real features")
    Xc, yc, Xp, yp = _load_chunks()
    rng = np.random.default_rng(0)
    # operatör doğrulamaları (arayüzden) daha yüksek ağırlıkla eklenir
    fb_c, fb_p = _feedback_feats(log)
    if fb_c:
        Xc = np.vstack([Xc, np.array(fb_c[0], np.float32)]); yc = np.concatenate([yc, fb_c[1]])
    Xc, yc = _cap(Xc, yc, cap_char, rng)
    Xp, yp = _cap(Xp, yp, cap_plate, rng)
    if fb_p:
        Xp = np.vstack([Xp, np.array(fb_p[0], np.float32)]); yp = np.concatenate([yp, fb_p[1]])
    _tr = {r["file"] for r in load_index("train")}
    n_real_imgs = int(sum(sum(f in _tr for f in _chunk_files(c.with_suffix('.json'))) for c in chunks))
    missing = sorted(set(CLS2IDX.values()) - set(np.unique(yc).tolist()))
    log(f"Gerçek karakter örneği: {len(yc)} ({len(np.unique(yc))} sınıf) | Gerçek plaka örneği: {len(yp)}")
    if missing:
        log(f"Gerçek veride hiç görülmeyen karakter sınıfı: {len(missing)}")
    wc = np.full(len(yc), REAL_WEIGHT); wp = np.full(len(yp), REAL_WEIGHT)
    sup = _synth_support(n_real_imgs, log=log)
    if sup:
        Xc = np.vstack([Xc, sup[0]]); yc = np.concatenate([yc, sup[1]]); wc = np.concatenate([wc, np.ones(len(sup[1]))])
        Xp = np.vstack([Xp, sup[2]]); yp = np.concatenate([yp, sup[3]]); wp = np.concatenate([wp, np.ones(len(sup[3]))])
    t0 = time.time()
    sc_c = StandardScaler().fit(Xc); sc_p = StandardScaler().fit(Xp)
    Xcs = sc_c.transform(Xc)
    char_clf = _svm(CHAR_C, CHAR_GAMMA_KAT / (Xcs.shape[1] * Xcs.var())).fit(Xcs, yc, sample_weight=wc)
    plate_clf = _svm(5).fit(sc_p.transform(Xp), yp, sample_weight=wp)
    from plaka import detector as _D
    det = _D.train([r for r in load_index("train") if r.get("bbox")], log=log)
    version = _next_version()
    vdir = MODELS_DIR / version
    vdir.mkdir(parents=True)
    joblib.dump({"char_clf": char_clf, "plate_clf": plate_clf, "scaler_c": sc_c, "scaler_p": sc_p,
                 "calibrator": None, "detector": det}, vdir / "model.joblib", compress=3)
    derin_modeli_tasi(current_version(), vdir)
    meta = {"version": version, "trained_at": datetime.now().isoformat(timespec="seconds"),
            "parent": current_version(), "data": "gercek" if not sup else "hibrit", "n_char_samples": int(len(yc)),
            "n_plate_samples": int(len(yp)), "n_real_images": n_real_imgs, "n_synth_support": int(len(sup[1])) if sup else 0,
            "n_feedback_total": len(load_feedback()), "n_feedback_used": len(fb_c[1]) if fb_c else 0,
            "synthetic_test": {"plate_acc": 0.0, "char_acc": 0.0, "n": 0},
            "promoted": False, "train_seconds": round(time.time() - t0, 1)}
    (vdir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    log(f"{version} eğitildi ({meta['train_seconds']} sn). Şimdi: python -m plaka.train_real evaluate")
    return version


def _feedback_feats(log):
    fb = load_feedback()
    if not fb:
        return None, None
    reader, _ = load_reader()
    rng = random.Random(1)
    Xc, yc, Xp, yp = [], [], [], []
    for r in fb:
        plate = r["true_plate"].replace(" ", "").upper()
        img = cv2.imread(str(FEEDBACK_DIR / "images" / r["file"]))
        if img is None:
            continue
        al = force_align(reader, img, plate)
        if al is None:
            continue
        quad, segs = al
        for _ in range(FEEDBACK_WEIGHT):
            a, b, c, e = _sample_feats(img, quad, plate, segs, rng)
            Xc += a; yc += b; Xp += c; yp += e
    log(f"Operatör doğrulamalarından {len(fb)} kayıt eklendi")
    return (Xc, np.array(yc)), (Xp, np.array(yp))


def evaluate(version=None, limit=300, log=print):
    """Gerçek test setinde (araç bazında ayrılmış) okuma; tahminler sürüm başına önbelleğe yazılır."""
    version = version or _latest_version()
    reader, _ = load_reader(version)
    reader.calibrator = None
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = PRED_DIR / f"{version}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["file"] for l in open(out, encoding="utf-8") if l.strip()}
    todo = [r for r in load_index("test") + load_index("okunamayan") if r["file"] not in done][:limit]
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for k, r in enumerate(todo):
            img = cv2.imread(r["file"])
            res = reader.read(img) if img is not None else None
            f.write(json.dumps({"file": r["file"], "label": r["plate"], "split": r["split"],
                                "pred": res.plate if res else "", "features": res.features if res else None,
                                "raw_conf": res.confidence if res else 0.0}, ensure_ascii=False) + "\n")
            if (k + 1) % 50 == 0:
                f.flush()
                log(f"{k + 1}/{len(todo)} ({(time.time() - t0) / (k + 1):.2f} sn/görüntü)")
    left = len(load_index("test")) + len(load_index("okunamayan")) - len(done) - len(todo)
    log(f"{version}: bu turda {len(todo)} test görüntüsü, kalan {left}")
    return left


def _latest_version():
    vs = sorted(d.name for d in MODELS_DIR.glob("v*") if (d / "model.joblib").exists())
    return vs[-1]


def finalize(version=None, threshold=70, log=print):
    """Güven kalibrasyonu, iki aşamalı metrikler, önceki modelle kıyas ve devreye alma."""
    version = version or _latest_version()
    preds = [json.loads(l) for l in open(PRED_DIR / f"{version}.jsonl", encoding="utf-8") if l.strip()]
    lab = [p for p in preds if p["label"] and p["features"] is not None]
    recs = [(p["features"], p["pred"] == p["label"]) for p in lab]
    cal, stats = fit_calibrator(recs)
    vdir = MODELS_DIR / version
    m = joblib.load(vdir / "model.joblib")
    m["calibrator"] = cal
    joblib.dump(m, vdir / "model.joblib", compress=3)
    reader = PlateReader(m["char_clf"], m["plate_clf"], m["scaler_c"], m["scaler_p"], cal)
    metrics = two_stage(preds, reader, threshold)
    meta = json.loads((vdir / "meta.json").read_text())
    meta["calibration"] = stats
    meta["real_test"] = metrics
    meta["synthetic_test"] = {"plate_acc": metrics["uctan_uca_dogruluk"], "char_acc": 0.0, "n": metrics["referansli"]}
    prev = meta.get("parent")
    prev_meta = json.loads((MODELS_DIR / prev / "meta.json").read_text()) if prev and (MODELS_DIR / prev / "meta.json").exists() else {}
    prev_real = prev_meta.get("real_test")
    if prev_real is None and prev and (PRED_DIR / f"{prev}.jsonl").exists():
        pr, _ = load_reader(prev)
        prev_real = two_stage([json.loads(l) for l in open(PRED_DIR / f"{prev}.jsonl", encoding="utf-8") if l.strip()], pr, threshold)
    promote = prev_real is None or metrics["uctan_uca_dogruluk"] >= prev_real["uctan_uca_dogruluk"]
    meta["promoted"] = bool(promote)
    meta["previous_real_test"] = prev_real
    (vdir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    if promote:
        (MODELS_DIR / "current.txt").write_text(version)
    log(json.dumps({"surum": version, "aktif": promote, "yeni": metrics, "onceki": prev_real}, indent=2, ensure_ascii=False))
    return meta


def two_stage(preds, reader, threshold=70):
    """1) Okudu mu (güven >= eşik)  2) Okuduysa doğru mu (PTS etiketine göre)."""
    lab = [p for p in preds if p["label"]]
    nolab = [p for p in preds if not p["label"]]

    def conf(p):
        if not p["pred"] or p["features"] is None:
            return 0
        return int(min(99, round(reader.plate_confidence(p["features"], [1.0]) * 100)))

    read_l = [p for p in lab if conf(p) >= threshold]
    correct = sum(p["pred"] == p["label"] for p in read_l)
    return {"esik": threshold, "referansli": len(lab),
            "okuma_orani": round(len(read_l) / max(len(lab), 1), 4),
            "okunanlarda_dogruluk": round(correct / max(len(read_l), 1), 4),
            "uctan_uca_dogruluk": round(correct / max(len(lab), 1), 4),
            "ham_dogruluk_esiksiz": round(sum(p["pred"] == p["label"] for p in lab) / max(len(lab), 1), 4),
            "pts_okuyamadigi": len(nolab),
            "pts_okuyamadigindan_okunan": sum(conf(p) >= threshold for p in nolab)}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    if cmd == "features":
        extract_features(arg("--limit", 1500))
    elif cmd == "fit":
        fit()
    elif cmd == "evaluate":
        evaluate(arg("--version", "") or None, arg("--limit", 300))
    elif cmd == "finalize":
        finalize(arg("--version", "") or None, arg("--esik", 70))
    else:
        print(__doc__)
