"""İSPARK gerçek verisinin içe alınması ve temizlenmesi.

Veri: dosya adı = PTS'nin okuduğu plaka (doğrulanmamış). Okunamayan fotoğrafların adında plaka yoktur.

Akış:
  1) index  : klasörü tara, dosya adından plakayı çıkar, aynı fotoğrafları ele, araç (plaka) bazında
              eğitim / test olarak böl. Plakası olmayanlar "okunamayan" grubuna girer.
  2) align  : eğitim fotoğraflarını mevcut modelle etikete göre hizala (plaka konumu + karakter kutuları).
              Model etiketi desteklemiyorsa (PTS büyük olasılıkla yanlış okumuş) kayıt "şüpheli" sayılır
              ve eğitime alınmaz. Parça parça çalışır, kaldığı yerden devam eder.

Kullanım:
  python -m plaka.realdata index  <fotoğraf_klasörü>
  python -m plaka.realdata align  [--limit 500]       (bitene kadar tekrar çalıştırın)
  python -m plaka.realdata pseudo <çıkış_klasörü>   (okunamayanları modelle oku, PLAKA.jpg olarak çıkar)
  python -m plaka.realdata report
"""
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .config import DATA_DIR, CLS2IDX
from .pipeline import (generate_candidates, is_valid_plate, segment_chars, warp_plate, expand_quad,
                       mask_overlays, quad_iou, uncovered_ink)

REAL_DIR = DATA_DIR / "real"
INDEX = REAL_DIR / "index.csv"
ALIGN = REAL_DIR / "align.jsonl"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
TEST_RATIO = 0.15
CORRECTIONS = REAL_DIR / "duzeltmeler.csv"   # dosya_oneki;dogru_plaka  (HARIC = eğitim/testten çıkar)

_TR = str.maketrans("İIıiÖöÜüŞşÇçĞğ", "IIIIOOUUSSCCGG")


def plate_from_name(name: str):
    """Dosya adından plaka: '34ABC123.jpg', '34 ABC 123_2.jpg', '34abc123-20261128.jpg' gibi adları çözer."""
    stem = Path(name).stem.translate(_TR).upper()
    tokens = [t for t in re.split(r"[^A-Z0-9]+", stem) if t]
    best = None
    for i in range(len(tokens)):
        for j in range(i + 1, min(i + 4, len(tokens)) + 1):
            cand = "".join(tokens[i:j])
            if is_valid_plate(cand) and (best is None or len(cand) > len(best[1])):
                best = (i, cand)
        if best:
            return best[1]
    # ayraçsız uzun adlar: '34ABC123_2' zaten yakalanır; '34ABC1232' gibi bitişikleri dene
    compact = "".join(tokens)
    for n in (8, 7):
        if len(compact) >= n and is_valid_plate(compact[:n]):
            return compact[:n]
    return None


_NAME_RE = re.compile(r"^(?:E\d+_)?([A-Z0-9]+)_(\d{14})_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)$")  # "e2_" gibi önekler


def parse_name(name: str):
    """HobiPTS dosya adı: PLAKA_GGAAYYYYSSDDSS_n_x_y_w_h  ->  plaka, zaman, plaka yazı kutusu (x, y, w, h)."""
    stem = Path(name).stem.translate(_TR).upper()
    m = _NAME_RE.match(stem)
    out = {"plate": plate_from_name(name), "time": "", "bbox": None}
    if m:
        out["time"] = m.group(2)
        bb = [int(m.group(i)) for i in (4, 5, 6, 7)]
        out["bbox"] = bb if bb[2] > 4 and bb[3] > 4 else None  # 0_0_0_0: PTS kutu vermemiş
    return out


def bbox_quads(bbox):
    """PTS'nin verdiği yazı kutusundan tam plaka dörtgeni adayları (TR şeridi ve kenar boşluklarıyla)."""
    x, y, w, h = bbox
    out = []
    for sx, shift in ((1.12, -0.04), (1.12, -0.07), (1.2, -0.04), (1.2, -0.07), (1.28, -0.04), (1.28, -0.07),
                      (1.3, 0.04), (1.42, 0.08)):  # son ikisi: PTS'nin atladığı karakteri görebilmek için sağa uzanır
            for sy in (1.25, 1.45):
                cx, cy = x + w / 2 + shift * w, y + h / 2
                W2, H2 = w * sx / 2, h * sy / 2
                out.append(np.float32([[cx - W2, cy - H2], [cx + W2, cy - H2], [cx + W2, cy + H2], [cx - W2, cy + H2]]))
    return out


def _split_of(plate: str) -> str:
    """Aynı plakanın tüm fotoğrafları aynı tarafa düşer (araç ezberlenmesin)."""
    h = int(hashlib.md5(plate.encode()).hexdigest(), 16) % 1000
    return "test" if h < TEST_RATIO * 1000 else "train"


def load_corrections():
    """Gözle / operatörle doğrulanmış etiketler. Anahtar: dosya adının başı (ör. '04TUG92_28112026111732')."""
    if not CORRECTIONS.exists():
        return {}
    out = {}
    for line in open(CORRECTIONS, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or ";" not in line:
            continue
        k, v = [t.strip() for t in line.split(";", 1)]
        out[k.upper()] = v.replace(" ", "").upper()
    return out


def build_index(folder, log=print, test_ratio=None):
    global TEST_RATIO
    if test_ratio:
        TEST_RATIO = test_ratio
    folder = Path(folder)
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    corr = load_corrections()
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)
    seen, rows = set(), []
    stats = {"dosya": len(files), "tekrar": 0, "bozuk": 0, "etiketli": 0, "okunamayan": 0}
    for p in files:
        data = p.read_bytes()
        md5 = hashlib.md5(data).hexdigest()
        if md5 in seen:
            stats["tekrar"] += 1
            continue
        seen.add(md5)
        if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_4) is None:
            stats["bozuk"] += 1
            continue
        pts = plate_from_name(p.name) or ""
        plate = pts
        key = next((k for k in corr if p.stem.upper().startswith(k)), None)
        if key:
            if corr[key] == "HARIC":
                stats["haric"] = stats.get("haric", 0) + 1
                continue
            plate = corr[key]
            stats["duzeltilen"] = stats.get("duzeltilen", 0) + 1
        if plate:
            stats["etiketli"] += 1
            split = _split_of(plate)
        else:
            stats["okunamayan"] += 1
            split = "okunamayan"
        bb = parse_name(p.name)["bbox"]
        rows.append({"file": str(p.resolve()), "plate": plate or "", "pts_plate": pts, "split": split, "md5": md5,
                     "bbox": json.dumps(bb) if bb else ""})
    with open(INDEX, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "plate", "pts_plate", "split", "md5", "bbox"])
        w.writeheader()
        w.writerows(rows)
    stats["egitim"] = sum(r["split"] == "train" for r in rows)
    stats["test"] = sum(r["split"] == "test" for r in rows)
    stats["farkli_plaka"] = len({r["plate"] for r in rows if r["plate"]})
    (REAL_DIR / "index_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    log(json.dumps(stats, ensure_ascii=False))
    return stats


def add_folder(folder, log=print):
    """Yeni bir klasördeki görüntüleri mevcut indekse eğitim kaydı olarak ekler (indeksi yeniden kurmaz).
    Aynı içerikteki görüntüler (md5) tekrar eklenmez. Etiket dosya adındaki plakadan alınır."""
    rows = load_index()
    seen = {r["md5"] for r in rows}
    yeni = []
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        data = p.read_bytes()
        md5 = hashlib.md5(data).hexdigest()
        if md5 in seen or cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_4) is None:
            continue
        seen.add(md5)
        plate = plate_from_name(p.name) or ""
        bb = parse_name(p.name)["bbox"]
        yeni.append({"file": str(p.resolve()), "plate": plate, "pts_plate": plate,
                     "split": "train" if plate else "okunamayan", "md5": md5, "bbox": json.dumps(bb) if bb else ""})
    if yeni:
        with open(INDEX, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=["file", "plate", "pts_plate", "split", "md5", "bbox"]).writerows(yeni)
    log(f"{len(yeni)} yeni görüntü eklendi. Sonraki adımlar: align, features, fit")
    return len(yeni)


def load_index(split=None):
    if not INDEX.exists():
        return []
    rows = list(csv.DictReader(open(INDEX, encoding="utf-8")))
    return [r for r in rows if split is None or r["split"] == split]


def load_align():
    if not ALIGN.exists():
        return {}
    out = {}
    for line in open(ALIGN, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            out[d["file"]] = d
    return out


def align_one(reader, path, plate, top_k=6, bbox=None, strict=False):
    """Etiketi en iyi açıklayan plaka konumu ve karakter kutuları + etiketin model tarafından desteklenme düzeyi.

    Dosya adında PTS'nin plaka kutusu varsa yalnızca o bölge ve çevresi denenir (hem hızlı hem güvenilir)."""
    img = cv2.imread(path)
    if img is None:
        return {"file": path, "plate": plate, "status": "bozuk"}
    img = mask_overlays(img)
    quads = generate_candidates(img)
    if bbox:
        x, y, w, h = bbox
        ref = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
        near = [q for q in quads if quad_iou(q, ref) > 0.15 or quad_iou(expand_quad(ref, 1.2, 1.35), q) > 0.3]
        quads = bbox_quads(bbox) + near
    if not quads:
        return {"file": path, "plate": plate, "status": "plaka_bulunamadi"}
    scores = reader.plate_scores(img, quads)
    if bbox:
        scores = np.maximum(scores, 0.5)  # konum PTS'den biliniyor; plaka skoru eleme için kullanılmaz
    best = None
    for i in np.argsort(-scores)[:(len(quads) if bbox else top_k)]:
        for sx, sy in (((1.0, 1.0),) if bbox else ((1.0, 1.0), (1.08, 1.06))):
            q = expand_quad(quads[i], sx, sy)
            warp = warp_plate(img, q)
            for segs in segment_chars(warp):
                if len(segs) != len(plate):
                    continue
                P = reader.char_probs(segs)
                p = np.array([P[k, CLS2IDX[c]] for k, c in enumerate(plate)])
                unc = uncovered_ink(warp, segs)
                lp = float(np.mean(np.log(np.clip(p, 1e-6, 1))) + 0.3 * np.log(max(scores[i], 1e-3)) - 0.5 * unc)
                if best is None or lp > best[0]:
                    best = (lp, q, segs, p, float(scores[i]), unc)
    if best is None:
        return {"file": path, "plate": plate, "status": "hizalanamadi"}
    lp, q, segs, p, ps, unc = best
    gm = float(np.exp(np.mean(np.log(np.clip(p, 1e-6, 1)))))
    # PTS'nin karakter atlaması: geniş kırpımda etiketsiz okuma, etiketi içeren daha uzun bir plaka veriyorsa
    longer = _longer_reading(reader, img, q, plate)
    if longer:
        unc = max(unc, 1.0)
    # 1) Yapısal kontrol: kutulanmamış karakter kalmamalı (PTS'nin karakter atlaması burada yakalanır)
    # 2) Karakter kontrolü: gerçek veriyle eğitilmiş modelde sıkı, ilk turda gevşek
    if unc >= 0.6:
        status = "supheli_eksik_karakter"
    elif strict:
        status = "uyumlu" if (float(p.min()) >= 0.15 and gm >= 0.45) else "supheli"
    else:
        status = "uyumlu" if gm >= 0.12 else "supheli"
    return {"file": path, "plate": plate, "status": status, "unc": round(float(unc), 3),
            "min_p": round(float(p.min()), 4), "gm_p": round(float(np.exp(np.mean(np.log(np.clip(p, 1e-6, 1))))), 4),
            "plate_score": round(ps, 4), "quad": np.round(q, 1).tolist(),
            "segs": [[int(s.x), int(s.y), int(s.w), int(s.h)] for s in segs]}


_W = {}


def _worker_init(version):
    from .train import load_reader, MODELS_DIR
    _W["reader"], _ = load_reader(version)
    meta = MODELS_DIR / version / "meta.json"
    _W["strict"] = meta.exists() and json.loads(meta.read_text()).get("data") in ("gercek", "hibrit")


def _worker_align(r):
    return align_one(_W["reader"], r["file"], r["plate"], bbox=json.loads(r["bbox"]) if r.get("bbox") else None,
                     strict=_W["strict"])


def _longer_reading(reader, img, quad, plate):
    from .pipeline import _is_subsequence
    best = None
    for sx, shift in ((1.25, 0.06), (1.4, 0.1)):
        q = expand_quad(quad, sx, 1.15)
        c = q.mean(0)
        ux = (q[1] - q[0] + q[2] - q[3]) / 2
        q = q + ux * shift
        for h in reader.plate_hypotheses(warp_plate(img, q)):
            sc = reader._score(h, 1.0)
            if best is None or sc > best[0]:
                best = (sc, h["text"])
    # Model henüz zayıfken karakterler tam tutmayabilir; uzunluk farkı tek başına yeterli kabul edilir
    # (sonuç yalnızca kaydı eğitimden çıkarır, yanlış alarm maliyeti düşüktür).
    if best and len(best[1]) > len(plate):
        return best[1]
    return None


def run_align(reader, limit=500, log=print, workers=2):
    """Eğitim fotoğraflarını parça parça hizalar; her çağrıda en çok `limit` yeni kayıt işler (çok çekirdekli)."""
    from multiprocessing import get_context
    from .train import current_version
    done = load_align()
    todo = [r for r in load_index("train") if r["file"] not in done][:limit]
    t0 = time.time()
    with open(ALIGN, "a", encoding="utf-8") as f, \
            get_context("fork").Pool(workers, _worker_init, (current_version(),)) as pool:
        for k, d in enumerate(pool.imap_unordered(_worker_align, todo, chunksize=4)):
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            if (k + 1) % 100 == 0:
                f.flush()
                log(f"{k + 1}/{len(todo)} ({(time.time() - t0) / (k + 1):.2f} sn/görüntü)")
    remaining = len(load_index("train")) - len(load_align())
    log(f"Bu turda {len(todo)} kayıt işlendi, kalan: {remaining}")
    return remaining


def pseudo_label(reader, out_dir, min_score=90, log=print):
    """PTS'nin okuyamadığı fotoğrafları modelle okur; güveni yüksek olanları PLAKA.jpg adıyla
    ayrı klasöre kopyalar. Operatör kontrolünden sonra bu klasör eğitime eklenebilir."""
    import shutil
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, r in enumerate(load_index("okunamayan")):
        img = cv2.imread(r["file"])
        res = reader.read(img) if img is not None else None
        score = int(min(99, round(res.confidence * 100))) if res and res.plate else 0
        row = {"kaynak_dosya": Path(r["file"]).name, "okunan": res.plate if res else "", "guven": score}
        if res and res.plate and score >= min_score:
            name = f"{res.plate}.jpg"
            if (out_dir / name).exists():
                name = f"{res.plate}_{k}.jpg"
            shutil.copy(r["file"], out_dir / name)
            row["yeni_ad"] = name
        rows.append(row)
        if (k + 1) % 50 == 0:
            log(f"{k + 1} okunamayan fotoğraf işlendi")
    with open(out_dir / "_okunamayan_sonuclari.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["kaynak_dosya", "okunan", "guven", "yeni_ad"], delimiter=";")
        w.writeheader()
        w.writerows(rows)
    n = sum(1 for r in rows if r.get("yeni_ad"))
    log(f"{len(rows)} okunamayan fotoğraftan {n} tanesi {min_score}+ güvenle okundu -> {out_dir}")
    return rows


def report():
    idx = load_index()
    al = load_align()
    st = {}
    for d in al.values():
        st[d["status"]] = st.get(d["status"], 0) + 1
    out = {"toplam_kayit": len(idx),
           "egitim": sum(r["split"] == "train" for r in idx),
           "test": sum(r["split"] == "test" for r in idx),
           "okunamayan": sum(r["split"] == "okunamayan" for r in idx),
           "hizalanan": len(al), "hizalama_durumu": st}
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "index":
        build_index(sys.argv[2])
    elif cmd == "ekle":
        add_folder(sys.argv[2])
    elif cmd == "align":
        from .train import load_reader
        lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 500
        if "--reset" in sys.argv and ALIGN.exists():
            ALIGN.rename(ALIGN.with_suffix(".jsonl.bak"))
            import shutil
            shutil.rmtree(REAL_DIR / "features", ignore_errors=True)
        reader, _ = load_reader()
        run_align(reader, lim)
    elif cmd == "pseudo":
        from .train import load_reader
        reader, _ = load_reader()
        pseudo_label(reader, sys.argv[2] if len(sys.argv) > 2 else "okunamayan_okunanlar")
    else:
        print(json.dumps(report(), indent=2, ensure_ascii=False))
