"""Öğrenilmiş plaka konum dedektörü (HOG + doğrusal SVM, kayan pencere).

İSPARK gerçek kamera görüntülerindeki PTS plaka kutularıyla eğitilir. Görüntünün her
yerinde, her ölçekte plaka arar; bulduğu kutular klasik aday üretimine eklenir ve
plaka sınıflandırıcısı ile birlikte değerlendirilir. Böylece plakanın konumu, boyutu
ve kamera açısı değişse de doğru bölge bulunur.
"""
import json
import random

import cv2
import numpy as np

WIN = (96, 24)
UPSCALE = 1.25          # küçük (uzak) plakalar için görüntü önce büyütülür
SCALE_STEP = 1.1
_hog = cv2.HOGDescriptor(WIN, (16, 8), (8, 4), (8, 4), 9)


def prep(img):
    from plaka.pipeline import mask_overlays
    g = cv2.cvtColor(mask_overlays(img), cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(2.0, (8, 8)).apply(g)


def target_rect(bb):
    """PTS yazı kutusundan (x,y,w,h) plakanın tamamını kapsayan dikdörtgen."""
    x, y, w, h = bb
    cx, cy = x + w / 2, y + h / 2
    W, H = w * 1.14, h * 1.45
    return cx - W / 2, cy - H / 2, W, H


def _crop_feat(gray, r):
    x, y, w, h = [int(round(v)) for v in r]
    H0, W0 = gray.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W0, x + w), min(H0, y + h)
    if x1 - x0 < 12 or y1 - y0 < 4:
        return None
    c = cv2.resize(gray[y0:y1, x0:x1], WIN, interpolation=cv2.INTER_AREA)
    return _hog.compute(c).ravel()


def rect_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / max(aw * ah + bw * bh - inter, 1e-6)


def _jitter(r, rng, s=0.06):
    x, y, w, h = r
    k = rng.uniform(0.92, 1.1)
    return (x + rng.uniform(-s, s) * w, y + rng.uniform(-s, s) * h * 2, w * k, h * k * rng.uniform(0.9, 1.1))


def sample_image(path, bb, seed, n_pos=6, n_neg=40):
    rng = random.Random(seed)
    img = cv2.imread(path)
    g = prep(img)
    H, W = g.shape
    t = target_rect(bb)
    P, N = [], []
    for k in range(n_pos):
        f = _crop_feat(g, t if k == 0 else _jitter(t, rng))
        if f is not None:
            P.append(f)
    tries = 0
    while len(N) < n_neg and tries < n_neg * 6:
        tries += 1
        w = rng.uniform(60, min(W * 0.7, 520))
        h = w / rng.uniform(2.8, 5.2)
        r = (rng.uniform(0, W - w), rng.uniform(0, H - h), w, h)
        if rect_iou(r, t) > 0.2:
            continue
        f = _crop_feat(g, r)
        if f is not None:
            N.append(f)
    # yarım plaka / plaka parçası / plakadan çok büyük pencereler: zor negatifler
    x, y, w, h = t
    for r in ((x + 0.35 * w, y, w, h), (x - 0.35 * w, y, w, h), (x, y - 0.8 * h, w, h), (x, y + 0.8 * h, w, h),
              (x - 0.5 * w, y - h, 2 * w, 3 * h), (x + 0.1 * w, y + 0.2 * h, 0.5 * w, 0.6 * h)):
        f = _crop_feat(g, r)
        if f is not None:
            N.append(f)
    return P, N


def _pyramid_detect(gray, w, b, thr=-0.3, max_keep=60):
    hog = cv2.HOGDescriptor(WIN, (16, 8), (8, 4), (8, 4), 9)
    hog.setSVMDetector(np.append(w, b).astype(np.float32))
    big = cv2.resize(gray, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_LINEAR)
    rects, weights = hog.detectMultiScale(big, hitThreshold=thr, winStride=(8, 4), padding=(0, 0),
                                          scale=SCALE_STEP, groupThreshold=0)
    if len(rects) == 0:
        return []
    weights = np.asarray(weights).ravel()
    out = [((x / UPSCALE, y / UPSCALE, ww / UPSCALE, hh / UPSCALE), float(s))
           for (x, y, ww, hh), s in zip(rects, weights)]
    out.sort(key=lambda t: -t[1])
    keep = []
    for r, s in out:  # açgözlü NMS
        if all(rect_iou(r, k[0]) < 0.3 for k in keep):
            keep.append((r, s))
        if len(keep) >= max_keep:
            break
    return keep


def detect(img, det, top=6, gray=None):
    """Görüntüde plaka kutuları: [(x,y,w,h), skor] (en iyiden kötüye)."""
    if det is None:
        return []
    g = prep(img) if gray is None else gray
    return _pyramid_detect(g, np.asarray(det["w"], np.float32), float(det["b"]))[:top]


def rect_to_quad(r):
    x, y, w, h = r
    return np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])


def refine_quad(img, r):
    """Dedektör kutusu içinde plakanın beyaz zeminini bulup eğik (döndürülmüş) dörtgeni çıkarır."""
    x, y, w, h = r
    H0, W0 = img.shape[:2]
    x0, y0 = int(max(0, x - 0.1 * w)), int(max(0, y - 0.3 * h))
    x1, y1 = int(min(W0, x + 1.1 * w)), int(min(H0, y + 1.3 * h))
    if x1 - x0 < 20 or y1 - y0 < 8:
        return None
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(w * 0.08)), 3)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(th, 8)
    if n < 2:
        return None
    cx, cy = (x + w / 2) - x0, (y + h / 2) - y0
    best = None
    for i in range(1, n):
        bx, by, bw, bh, a = st[i]
        if bx <= cx <= bx + bw and by <= cy <= by + bh and 0.55 * w <= bw <= 1.25 * w and 0.4 * h <= bh <= 1.5 * h:
            if best is None or a > st[best][4]:
                best = i
    if best is None:
        return None
    pts = np.column_stack(np.where(lab == best))[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(pts)
    (rw, rh) = rect[1]
    if min(rw, rh) < 4 or not (2.0 <= max(rw, rh) / min(rw, rh) <= 6.5):
        return None
    from plaka.pipeline import order_quad
    q = order_quad(cv2.boxPoints(rect)) + np.float32([x0, y0])
    return q


def candidate_quads(img, det, top=4, hits=None):
    """Dedektör kutularından plaka aday dörtgenleri (kutunun kendisi + eğiklik düzeltilmiş hali)."""
    from plaka.pipeline import expand_quad
    out = []
    for r, s in (hits if hits is not None else detect(img, det, top=top))[:top]:
        q = rect_to_quad(r)
        out += [q, expand_quad(q, 1.06, 1.1)]
        rq = refine_quad(img, r)
        if rq is not None:
            out += [rq, expand_quad(rq, 1.04, 1.12)]
    return out


# ---------------------------------------------------------------- eğitim
MAX_EASY_NEG = 36000
MAX_TOTAL_NEG = 46000
MAX_POS = 10000

def _fit_svm(P, N, C=0.01):
    from sklearn.svm import LinearSVC
    X = np.vstack([P, N]).astype(np.float32, copy=False)
    y = np.r_[np.ones(len(P)), np.zeros(len(N))]
    clf = LinearSVC(C=C, class_weight={1: 3.0, 0: 1.0}, max_iter=20000).fit(X, y)
    return clf.coef_.ravel().astype(np.float32), float(clf.intercept_[0])


def _mine(args):
    path, bb, w, b = args
    img = cv2.imread(path)
    g = prep(img)
    t = target_rect(bb)
    hits = _pyramid_detect(g, w, b, thr=-0.2, max_keep=40)
    out = []
    for r, s in hits:
        if rect_iou(r, t) < 0.25:
            f = _crop_feat(g, r)
            if f is not None:
                out.append(f)
        if len(out) >= 12:
            break
    top_ok = bool(hits) and rect_iou(hits[0][0], t) >= 0.4
    return out, top_ok


def train(rows, rounds=2, procs=2, log=print):
    """rows: [{'file', 'bbox'(json)}] — PTS kutusu olan eğitim görüntüleri."""
    from multiprocessing import Pool
    items = [(r["file"], json.loads(r["bbox"])) for r in rows if r.get("bbox")]
    with Pool(procs) as p:
        res = p.starmap(sample_image, [(f, bb, i) for i, (f, bb) in enumerate(items)], chunksize=8)
    P = np.asarray([f for a, _ in res for f in a], np.float32)
    N = np.asarray([f for _, b in res for f in b], np.float32)
    del res
    if len(P) > MAX_POS:
        P = P[np.random.default_rng(1).choice(len(P), MAX_POS, replace=False)]
    if len(N) > MAX_EASY_NEG:  # bellek sınırı: rastgele kolay negatiflerden örnekle, zor negatiflerin hepsi kalır
        N = N[np.random.default_rng(0).choice(len(N), MAX_EASY_NEG, replace=False)]
    log(f"Dedektör: {len(P)} pozitif, {len(N)} negatif pencere")
    w, b = _fit_svm(P, N)
    for k in range(rounds):
        with Pool(procs) as p:
            mined = p.map(_mine, [(f, bb, w, b) for f, bb in items], chunksize=8)
        hard = [f for m, _ in mined for f in m]
        acc = np.mean([ok for _, ok in mined])
        log(f"  tur {k + 1}: eğitim kümesinde ilk tespit doğru %{acc * 100:.1f}; {len(hard)} zor negatif eklendi")
        if hard:
            H = np.asarray(hard, np.float32)
            keep = max(0, MAX_TOTAL_NEG - len(H))
            if len(N) > keep:  # bellek sınırı: yeni zor negatiflerin hepsi kalır, eskilerden örneklenir
                N = N[np.random.default_rng(k + 1).choice(len(N), keep, replace=False)]
            N = np.vstack([N, H])
        del mined, hard
        w, b = _fit_svm(P, N)
    return {"w": w, "b": b, "win": WIN}
