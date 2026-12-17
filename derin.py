"""Derin öğrenme ile plaka okuma (CRNN, ONNX).

Model: evrişim katmanları + iki katmanlı çift yönlü LSTM + CTC. PyTorch ile eğitilir,
sunucuda yalnızca onnxruntime ile çalışır. Klasik okuyucunun bulduğu plaka dörtgenleri
üç farklı payla düzleştirilip okunur; geçerli plaka biçimindeki okumalar oylanır.

Güven: yol olasılığı ve oy payı, ölçüm setinde kalibre edilmiş lojistik bir fonksiyonla
"bu okuma tamamen doğru" olasılığına çevrilir (katsayılar modelle birlikte derin.json'da).
"""
import json
from pathlib import Path

import cv2
import numpy as np

from .pipeline import is_valid_plate, order_quad

ALFABE = "0123456789ABCDEFGHIJKLMNOPRSTUVYZQWX"   # 0: CTC boşluğu, 1..: karakterler
H, W = 32, 128
PAYLAR = ((1.0, 1.0), (1.08, 1.15), (1.16, 1.3))
DOSYA_ADI = "derin.onnx"
AYAR_ADI = "derin.json"


def _duzlestir(gri, quad):
    hedef = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    M = cv2.getPerspectiveTransform(np.float32(quad), hedef)
    p = cv2.warpPerspective(gri, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p = p.astype(np.float32)
    return (p - p.mean()) / (p.std() + 1e-3)


def _coz(logit, karakter=False):
    """Açgözlü CTC çözümü: (metin, yol olasılığı[, karakter güvenleri])."""
    e = np.exp(logit - logit.max(-1, keepdims=True))
    pr = e / e.sum(-1, keepdims=True)
    yol = pr.argmax(-1)
    metin, kg, onceki = [], [], 0
    for t, k in enumerate(yol):
        if k != 0 and k != onceki:
            metin.append(ALFABE[k - 1])
            kg.append(float(pr[t, k]))
        elif k != 0 and kg:
            kg[-1] = max(kg[-1], float(pr[t, k]))
        onceki = k
    yol_g = float(np.exp(np.log(pr.max(-1) + 1e-9).sum()))
    return ("".join(metin), yol_g, kg) if karakter else ("".join(metin), yol_g)


class DerinOkuyucu:
    def __init__(self, model_dizini):
        import onnxruntime as ort
        model_dizini = Path(model_dizini)
        secenek = ort.SessionOptions()
        secenek.intra_op_num_threads = 2
        self.oturum = ort.InferenceSession(str(model_dizini / DOSYA_ADI), secenek,
                                           providers=["CPUExecutionProvider"])
        ayar = json.loads((model_dizini / AYAR_ADI).read_text(encoding="utf-8"))
        self.katsayi = np.array(ayar["kalibrasyon"]["katsayi"], dtype=np.float64)
        self.sabit = float(ayar["kalibrasyon"]["sabit"])
        self.surum = ayar.get("surum", "")

    @classmethod
    def yukle(cls, model_dizini):
        """Model klasöründe derin.onnx yoksa None döner (derin okuma devre dışı)."""
        if not (Path(model_dizini) / DOSYA_ADI).exists():
            return None
        return cls(model_dizini)

    def guven(self, yol_guven, oy):
        if yol_guven <= 0:
            return 0.0
        x = np.array([np.log(yol_guven + 1e-6), np.log(oy + 1e-6)])
        return float(1.0 / (1.0 + np.exp(-(x @ self.katsayi + self.sabit))))

    def oku(self, img, dortgenler):
        """dortgenler: aday plaka dörtgenleri (en olası önce). Dönüş: plaka, guven, alternatifler."""
        gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        X = []
        for q in dortgenler:
            q = order_quad(np.float32(q))
            c = q.mean(0)
            for sx, sy in PAYLAR:
                X.append(_duzlestir(gri, c + (q - c) * [sx, sy]))
        if not X:
            return dict(plaka="", guven=0.0, alternatifler=[], ham=[])
        logit = self.oturum.run(None, {"goruntu": np.stack(X)[:, None].astype(np.float32)})[0]
        oy, en_iyi_yol, ham = {}, {}, {}
        for metin, g, kg in (_coz(l, karakter=True) for l in logit):
            if len(metin) >= 3 and (metin not in ham or g > ham[metin][0]):
                ham[metin] = (g, kg)
            if is_valid_plate(metin):
                oy[metin] = oy.get(metin, 0.0) + g
                en_iyi_yol[metin] = max(en_iyi_yol.get(metin, 0.0), g)
        # geçerli biçimde olmasa da okunan tüm metinler: plakanın bir kısmı görünmediğinde kısmi eşleştirme için
        ham = [dict(metin=m, guven=g, karakter_guven=kg)
               for m, (g, kg) in sorted(ham.items(), key=lambda kv: -kv[1][0])][:8]
        if not oy:
            return dict(plaka="", guven=0.0, alternatifler=[], ham=ham)
        sirali = sorted(oy, key=oy.get, reverse=True)
        plaka = sirali[0]
        return dict(plaka=plaka, guven=self.guven(en_iyi_yol[plaka], oy[plaka] / len(X)),
                    alternatifler=sirali[1:4], ham=ham)
