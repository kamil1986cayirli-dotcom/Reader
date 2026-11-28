"""Plaka konum tespiti ölçümü: PTS dosya adındaki yazı kutusu (x,y,w,h) ile modelin seçtiği dörtgen karşılaştırılır."""
import json, sys
from multiprocessing import Pool
import cv2, numpy as np

_R = None


def _box_quad(bb):
    x, y, w, h = bb
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)


def coverage(quad, bb):
    """bbox alanının dörtgen tarafından kapsanan oranı ve dörtgen/bbox alan oranı."""
    b = _box_quad(bb)
    q = np.asarray(quad, np.float32)
    inter, _ = cv2.intersectConvexConvex(b, q)
    ab = bb[2] * bb[3]
    aq = abs(cv2.contourArea(q))
    return inter / max(ab, 1), aq / max(ab, 1)


def located_ok(quad, bb):
    if quad is None:
        return False
    cov, ratio = coverage(quad, bb)
    return cov >= 0.85 and ratio <= 4.0


def _init(version):
    global _R
    from plaka.train import load_reader
    _R, _ = load_reader(version)


def _one(row):
    img = cv2.imread(row["file"])
    bb = json.loads(row["bbox"])
    res = _R.read(img)
    q = None if res.quad is None else res.quad.tolist()
    return {"file": row["file"], "plate": row["plate"], "pred": res.plate, "conf": res.confidence,
            "quad": q, "ok": located_ok(res.quad, bb), "cov": coverage(res.quad, bb) if q else (0, 0)}


def run(version=None, split=None, procs=2):
    from plaka.realdata import load_index
    rows = [r for r in load_index(split) if r["bbox"] and r["plate"]]
    with Pool(procs, initializer=_init, initargs=(version,)) as p:
        out = p.map(_one, rows, chunksize=4)
    return out


if __name__ == "__main__":
    v = sys.argv[1] if len(sys.argv) > 1 else None
    sp = sys.argv[2] if len(sys.argv) > 2 else None
    out = run(v, sp)
    ok = sum(o["ok"] for o in out)
    rd = sum(o["pred"] == o["plate"] for o in out)
    print(f"{v} konum doğru: {ok}/{len(out)} ({ok/len(out):.1%}) | plaka doğru: {rd}/{len(out)} ({rd/len(out):.1%})")
    json.dump(out, open(f"/tmp/loc_{v}_{sp}.json", "w"))
