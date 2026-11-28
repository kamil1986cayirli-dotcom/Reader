"""Geri bildirim döngüsü simülasyonu.

Gerçek saha fotoğrafları yerine, modelin eğitimde HİÇ görmediği yazı tipleriyle ve
daha ağır bozulmalarla üretilmiş "saha" görüntüleri kullanır (alan kayması / domain shift).
Arayüzdeki True/False akışının birebir aynısını kod üzerinden çalıştırır:

  tur 0: mevcut modelin saha doğruluğu ölçülür
  tur k: N görüntü okunur, kullanıcı gibi doğru etiketle işaretlenir -> yeniden eğitim
         -> ayrı tutulan saha test setinde doğruluk tekrar ölçülür

Kullanım: python simulate_feedback.py --rounds 2 --per-round 60 --holdout 100
"""
import argparse
import hashlib
import json
import random
from datetime import datetime

import cv2

from plaka.config import FEEDBACK_DIR, FONTS_DIR
from plaka.synth import make_scene, random_plate_text
from plaka.train import append_feedback, current_version, evaluate, load_reader, train

FIELD_FONTS = sorted(str(p) for p in (FONTS_DIR / "field").glob("*.*tf"))


def field_set(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        t = random_plate_text(rng)
        img, _ = make_scene(t, rng, strength=1.2, fonts=FIELD_FONTS)
        out.append((img, t))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--per-round", type=int, default=60)
    ap.add_argument("--holdout", type=int, default=100)
    a = ap.parse_args()

    tmp = FEEDBACK_DIR.parent / "field_holdout"
    tmp.mkdir(parents=True, exist_ok=True)
    holdout = []
    for i, (img, t) in enumerate(field_set(a.holdout, seed=999)):
        p = tmp / f"h_{i:04d}.jpg"
        cv2.imwrite(str(p), img)
        holdout.append((p, t, None))

    history = []
    reader, v = load_reader()
    m = evaluate(reader, holdout)
    history.append({"round": 0, "version": v, "field_holdout_acc": m["plate_acc"], "live_acc": None})
    print(f"Tur 0 ({v}) saha doğruluğu: {m['plate_acc']:.1%}")

    stream = field_set(a.rounds * a.per_round, seed=2026)
    (FEEDBACK_DIR / "images").mkdir(parents=True, exist_ok=True)
    for r in range(1, a.rounds + 1):
        batch = stream[(r - 1) * a.per_round: r * a.per_round]
        correct = 0
        for img, t in batch:
            res = reader.read(img)
            ok = res.plate == t
            correct += ok
            key = hashlib.md5(img.tobytes()).hexdigest()[:16]
            cv2.imwrite(str(FEEDBACK_DIR / "images" / f"{key}.jpg"), img)
            append_feedback({"file": f"{key}.jpg", "true_plate": t, "predicted": res.plate, "correct": str(ok),
                             "model_version": current_version(), "timestamp": datetime.now().isoformat(timespec="seconds"),
                             "quad": json.dumps(res.quad.round(1).tolist()) if res.quad is not None else ""})
        live = correct / len(batch)
        print(f"Tur {r}: kullanıcı işaretlerine göre canlı doğruluk {live:.1%} — yeniden eğitiliyor")
        meta = train()
        reader, v = load_reader()
        m = evaluate(reader, holdout)
        history.append({"round": r, "version": v, "field_holdout_acc": m["plate_acc"], "live_acc": live,
                        "synthetic_test_acc": meta["synthetic_test"]["plate_acc"]})
        print(f"Tur {r} ({v}) saha doğruluğu: {m['plate_acc']:.1%}")

    (FEEDBACK_DIR.parent / "simulation_history.json").write_text(json.dumps(history, indent=2))
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
