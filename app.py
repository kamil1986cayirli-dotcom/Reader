"""İSPARK otopark giriş / çıkış ve HGS tahsilat arayüzü (Streamlit).

Çalıştırma: streamlit run app.py
Sayfalar: Otopark (giriş, çıkış, hareketler), Plaka Modeli (okuma, test, doğrulama, model), Yönetim (ayarlar).
"""
import hashlib
import html
import json
import shutil
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st


def _install_base_model(root):
    """GitHub'a yeni bir model.joblib yüklendiyse onu yeni bir sürüm olarak kurar ve devreye alır."""
    import hashlib as _h
    models = root / "models"
    models.mkdir(exist_ok=True)
    ek = [f for f in ("derin.onnx", "derin.json") if (root / f).exists()]  # derin model klasik modelle birlikte kurulur
    digest = _h.md5(b"".join((root / f).read_bytes() for f in ["model.joblib"] + ek)).hexdigest()
    marker = models / ".base_model_hash"
    if marker.exists() and marker.read_text().strip() == digest:
        return
    nums = [int(d.name[1:]) for d in models.glob("v*") if d.name[1:].isdigit()]
    ver = f"v{(max(nums) + 1 if nums else 1):03d}"
    (models / ver).mkdir()
    shutil.copy(root / "model.joblib", models / ver / "model.joblib")
    for f in ek:
        shutil.copy(root / f, models / ver / f)
    meta = json.loads((root / "meta.json").read_text()) if (root / "meta.json").exists() else {}
    meta.update({"version": ver, "promoted": True, "note": "GitHub'dan yüklenen temel model"})
    meta.setdefault("n_feedback_used", 0)
    meta.setdefault("n_feedback_total", 0)
    meta.setdefault("trained_at", datetime.now().isoformat(timespec="seconds"))
    (models / ver / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (models / "current.txt").write_text(ver)
    marker.write_text(digest)


def _restore_layout():
    """Dosyalar GitHub'a klasörsüz (hepsi kökte) yüklendiyse klasör yapısını yeniden kurar."""
    root = Path(__file__).resolve().parent
    if not (root / "config.py").exists():
        return
    (root / "plaka").mkdir(exist_ok=True)
    for f in ("__init__.py", "config.py", "pipeline.py", "synth.py", "train.py", "realistic.py", "realdata.py", "batch.py", "train_real.py", "detector.py", "loc_eval.py", "square.py", "otopark.py", "arac_tipi.py", "derin.py"):
        if (root / f).exists():
            shutil.copy(root / f, root / "plaka" / f)
    (root / "plaka" / "__init__.py").touch()
    (root / "fonts" / "field").mkdir(parents=True, exist_ok=True)
    for f in list(root.glob("*.ttf")) + list(root.glob("*.otf")):
        field = f.name.startswith(("Carlito", "GilliusADF"))
        shutil.copy(f, root / "fonts" / ("field" if field else "") / f.name)
    if (root / "model.joblib").exists():
        _install_base_model(root)

_restore_layout()

from plaka.config import AUTO_RETRAIN_EVERY, FEEDBACK_DIR, MODELS_DIR  # noqa: E402
from plaka.pipeline import draw_result, draw_segments, format_plate, is_valid_plate, uclu_sonuc  # noqa: E402
from plaka.realdata import parse_name  # noqa: E402
from plaka.arac_tipi import (ARAC_TIPLERI, GUVEN_ESIGI, AracTipiTahminci, egit as arac_tipi_egit,  # noqa: E402
                             etiket_kaydet as arac_tipi_etiket_kaydet, plaka_kutusu)
from plaka.otopark import (giris_eslestir, otopark_listesi, DILIM_ADLARI, OTOPARK_DILIMLERI,  # noqa: E402
                           TARIFE_DONEMI, TARIFE_NOTU,
                           HGSHatasi, hgs_canli_mi, hgs_istemcisi, Kayitlar, islem_no_uret, kamera_zamani, sure_yazi,
                           ucret_hesapla)
from plaka.train import (append_feedback, current_version, list_versions,  # noqa: E402
                         load_feedback, load_reader, train)

LOGO = Path(__file__).resolve().parent / "ispark_logo.png"  # kurumsal logo dosyası (repo kökü)
st.set_page_config(page_title="İSPARK Plaka Doğrulama ve HGS Çıkış",
                   page_icon=str(LOGO) if LOGO.exists() else None, layout="wide")
if LOGO.exists():
    st.logo(str(LOGO), size="large")

# Güven eşikleri (gerçek veriyle yeniden belirlenecek)
HIGH, MID = 90, 70

# ------------------------------------------------------------------ stil
st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 3.5rem; max-width: 1280px;}
.app-header {background: #111111; border-left: 8px solid #FFDA00; border-radius: 10px; padding: 16px 22px;
  margin-bottom: 20px; display: flex; gap: 8px; align-items: center; flex-wrap: wrap;}
.app-header > div:first-child {flex: 1; min-width: 240px;}
.app-header h1 {font-size: 1.45rem; margin: 0; padding: 0; font-weight: 700; color: #ffffff; line-height: 1.3;}
.app-header p {margin: 3px 0 0; color: #d4d4d4; font-size: .88rem;}
.badge {background: #FFDA00; border-radius: 999px; padding: 4px 12px; font-size: .78rem; color: #111111;
  font-weight: 600; white-space: nowrap;}
.badge.test {background: #ffffff; color: #b45309;}
[data-testid="stSidebar"] {border-right: 4px solid #FFDA00;}
.banner {border-radius: 10px; padding: 14px 18px; margin: 4px 0 14px; border-left: 6px solid;}
.banner .b1 {font-size: 1.15rem; font-weight: 700;}
.banner .b2 {font-size: .88rem; margin-top: 2px;}
.banner.ok {background: #ecfdf3; border-color: #16a34a; color: #14532d;}
.banner.bad {background: #fef2f2; border-color: #dc2626; color: #7f1d1d;}
.banner.warn {background: #fffbeb; border-color: #d97706; color: #78350f;}
.banner.info {background: #eff6ff; border-color: #2563eb; color: #1e3a8a;}
.stepper {display: flex; gap: 6px; flex-wrap: wrap; margin: 14px 0 10px;}
.stepper .st {display: flex; align-items: center; gap: 6px; font-size: .78rem; padding: 4px 10px 4px 4px;
  border-radius: 999px; background: #f3f4f6; color: #9ca3af;}
.stepper .st span {width: 18px; height: 18px; border-radius: 50%; display: grid; place-items: center;
  font-size: .7rem; font-weight: 700; background: #e5e7eb;}
.stepper .st.ok {background: #ecfdf3; color: #14532d;} .stepper .st.ok span {background: #16a34a; color: #fff;}
.stepper .st.bad {background: #fef2f2; color: #7f1d1d;} .stepper .st.bad span {background: #dc2626; color: #fff;}
.empty {border: 1px dashed #d1d5db; border-radius: 10px; padding: 22px; color: #6b7280; font-size: .9rem;
  text-align: center; margin: 8px 0 16px;}
.tr-plate {display: inline-flex; align-items: stretch; border: 3px solid #111; border-radius: 8px; background: #fff;
  height: 66px; box-shadow: 0 1px 3px rgba(0,0,0,.15); overflow: hidden;}
.tr-plate .band {background: #1e4fae; width: 34px; display: flex; align-items: flex-end; justify-content: center;
  color: #fff; font-weight: 700; font-size: .72rem; padding-bottom: 6px;}
.tr-plate .txt {font-family: "DIN Alternate", "Arial Narrow", Arial, sans-serif; font-weight: 700; font-size: 2.3rem;
  color: #111; padding: 0 20px; display: flex; align-items: center; letter-spacing: 2px; white-space: nowrap;}
.tr-plate.empty .txt {color: #9aa3ae; font-size: 1.3rem; letter-spacing: 0;}
.conf-wrap {display: flex; align-items: center; gap: 16px; margin: 16px 0 6px;}
.ring {width: 86px; height: 86px; border-radius: 50%; display: grid; place-items: center; flex: none;}
.ring > div {width: 66px; height: 66px; border-radius: 50%; background: var(--background-color, #fff);
  display: grid; place-items: center; font-weight: 700; font-size: 1.35rem;}
.ring small {font-size: .6rem; font-weight: 500; color: #6b7280; display: block; margin-top: -6px;}
.verdict {font-weight: 650; font-size: .95rem;}
.verdict-sub {color: #6b7280; font-size: .8rem;}
.chips {display: flex; gap: 6px; flex-wrap: wrap; margin: 8px 0 4px;}
.chip {border: 1px solid #d9dde3; border-radius: 6px; width: 40px; text-align: center; padding: 4px 0 3px;}
.chip b {display: block; font-size: 1.05rem;}
.chip span {font-size: .66rem; font-weight: 600;}
.sec-title {font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; color: #111111; font-weight: 700;
  margin: 16px 0 6px; padding-left: 8px; border-left: 3px solid #FFDA00;}
.kpi {border: 1px solid #e3e6ea; border-top: 4px solid #FFDA00; border-radius: 10px; padding: 12px 16px;
  background: #ffffff;}
.kpi .l {font-size: .75rem; color: #6b7280;}
.kpi .v {font-size: 1.6rem; font-weight: 700; margin-top: 2px;}
.kpi .s {font-size: .72rem; color: #6b7280;}
.muted {color: #6b7280; font-size: .82rem;}
table.fis {width: 100%; border-collapse: collapse; font-size: .9rem;}
table.fis td {padding: 6px 4px; border-bottom: 1px solid #e5e7eb;}
table.fis td:first-child {color: #6b7280; width: 40%;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ yardımcılar
@st.cache_resource(show_spinner="Model yükleniyor...")
def get_reader(version):
    reader, _ = load_reader(version)
    return reader


ARAC_ETIKET_DIR = FEEDBACK_DIR.parent / "arac_tipi"
# Arayüzden yeniden eğitilen araç tipi modeli veri klasörüne yazılır (kalıcı); yoksa paketle gelen model kullanılır.
ARAC_MODEL_YOLU = ARAC_ETIKET_DIR / "arac_tipi.joblib"


@st.cache_resource
def get_arac_tahminci():
    return AracTipiTahminci(ARAC_MODEL_YOLU if ARAC_MODEL_YOLU.exists() else MODELS_DIR / "arac_tipi.joblib")


@st.cache_resource
def get_kayitlar():
    return Kayitlar(FEEDBACK_DIR.parent / "otopark.db")


def score(conf):
    """0-1 olasılık -> 0-100 güven puanı (tam kesinlik iddia etmemek için en çok 99)."""
    return int(min(99, max(0, round(conf * 100))))


def level(s):
    if s >= HIGH:
        return "#15803d", "Yüksek güven", "Otomatik kabul edilebilir"
    if s >= MID:
        return "#b45309", "Orta güven", "Kontrol önerilir"
    return "#b91c1c", "Düşük güven", "Operatör kontrolü gerekli"


def plate_html(text):
    if not text:
        return '<div class="tr-plate empty"><div class="band">TR</div><div class="txt">Okunamadı</div></div>'
    return f'<div class="tr-plate"><div class="band">TR</div><div class="txt">{html.escape(format_plate(text))}</div></div>'


def confidence_html(s):
    color, title, sub = level(s)
    return (f'<div class="conf-wrap"><div class="ring" style="background:conic-gradient({color} {s * 3.6}deg,#e5e7eb 0)">'
            f'<div style="color:{color}">{s}<small>/ 100</small></div></div>'
            f'<div><div class="verdict" style="color:{color}">{title}</div>'
            f'<div class="verdict-sub">{sub}</div>'
            f'<div class="verdict-sub">Plakanın bütün olarak doğru okunduğuna dair güven puanı</div></div></div>')


def chips_html(text, confs):
    out = []
    for ch, c in zip(text, confs):
        s = int(round(c * 100))
        color = level(s)[0]
        out.append(f'<div class="chip" style="border-color:{color}55"><b>{html.escape(ch)}</b>'
                   f'<span style="color:{color}">{s}</span></div>')
    return '<div class="chips">' + "".join(out) + "</div>"


def kpi(label, value, sub=""):
    return f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_upload(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def pending_feedback_count():
    fb = load_feedback()
    last_used = max((v.get("n_feedback_total", 0) for v in list_versions()), default=0)
    return len(fb), max(0, len(fb) - last_used)


def save_feedback(key, img, result, true_plate, correct):
    FEEDBACK_DIR.joinpath("images").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FEEDBACK_DIR / "images" / f"{key}.jpg"), img)
    append_feedback({
        "file": f"{key}.jpg", "true_plate": true_plate, "predicted": result.plate,
        "correct": str(bool(correct)), "model_version": current_version(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "quad": json.dumps(result.quad.round(1).tolist()) if result.quad is not None else "",
        "confidence": f"{result.confidence:.4f}",
    })


def _real_model_active():
    try:
        m = json.loads((MODELS_DIR / current_version() / "meta.json").read_text())
        return m.get("data") in ("gercek", "hibrit")
    except Exception:
        return False


def run_training():
    if _real_model_active():
        st.info("Aktif model İSPARK gerçek kamera görüntüleriyle eğitildi. Bu ortamda gerçek veri bulunmadığı için "
                "otomatik eğitim modeli geriletir, bu yüzden atlandı. Doğrulamalar kaydedildi; bir sonraki "
                "gerçek veri eğitiminde yüksek ağırlıkla kullanılacak.")
        return None
    with st.status("Model yeniden eğitiliyor...", expanded=True) as s:
        meta = train(log=st.write)
        get_reader.clear()
        s.update(label=f"Eğitim tamamlandı: {meta['version']}"
                       + (" (devreye alındı)" if meta["promoted"] else " (önceki model korundu)"), state="complete")
    return meta


# ------------------------------------------------------------------ ilk kurulum
# Yalnızca İSPARK gerçek fotoğraflarıyla eğitilmiş model kullanılır; sentetik veri üretilmez.
if current_version() is None:
    st.error("Model bulunamadı. GitHub reposunun köküne model.joblib ve meta.json dosyalarını yükleyin.")
    st.stop()

version = current_version()
try:
    reader = get_reader(version)
except Exception as e:  # farklı scikit-learn sürümüyle kaydedilmiş model vb.
    st.error(f"Model yüklenemedi ({e}). Güncel model.joblib dosyasını yeniden yükleyin.")
    st.stop()

versions = list_versions()
cur_meta = next((v for v in versions if v["version"] == version), {})
total_fb, pending = pending_feedback_count()

# ------------------------------------------------------------------ ortak
kayit = get_kayitlar()
ZAMAN_SECENEK = ["Canlı saat (görüntünün yüklendiği an)", "Dosya adındaki kamera zamanı", "Elle girilen zaman"]
_TZ = ZoneInfo("Europe/Istanbul")


def simdi():
    """İstanbul saatiyle şu an (sunucu UTC'de çalışsa da)."""
    return datetime.now(_TZ).replace(tzinfo=None, microsecond=0)

HGS_SENARYO = {"Başarılı": "basarili", "Bakiye yetersiz": "bakiye_yetersiz",
               "HGS etiketi yok": "etiket_yok", "Zaman aşımı": "zaman_asimi"}
VARSAYILAN = {"park_id": None, "grup_elle": None, "hgs_senaryo": "Başarılı",
              "giris_zaman_kaynagi": ZAMAN_SECENEK[0], "cikis_zaman_kaynagi": ZAMAN_SECENEK[0],
              "giris_elle": None, "cikis_elle": None}
_auto_default = not _real_model_active()
auto = st.session_state.get("auto_train", _auto_default)


OTOPARKLAR = otopark_listesi(Path(__file__).resolve().parent / "otoparklar.json")
OTOPARK = {p["id"]: p for p in OTOPARKLAR}


def otopark_etiketi(p):
    return f'{p["ad"]} · {p["ilce"]} · {p["tip"]}'


def ayar():
    """Kayıtlı ayarlar + seçili otoparkın bilgileri (ilçe, tip, ücretsiz süre, tarife grubu)."""
    a = kayit.ayarlar(VARSAYILAN)
    p = OTOPARK.get(a["park_id"])
    a["otopark"] = p
    a["ilce"] = p["ilce"] if p else None
    a["tip"] = p["tip"] if p else None
    a["ucretsiz_dk"] = p["ucretsiz_dk"] if p else 0
    a["grup"] = (a["grup_elle"] or p["grup"]) if p else None
    a["park_adi"] = p["ad"] if p else None
    for k in ("giris_zaman_kaynagi", "cikis_zaman_kaynagi"):
        if a[k] not in ZAMAN_SECENEK:
            a[k] = ZAMAN_SECENEK[0]
    return a


def otopark_secici(a, key):
    """Aranabilir otopark listesi; seçilen otoparkın id'sini döndürür."""
    ids = [p["id"] for p in OTOPARKLAR]
    return st.selectbox("Otopark", ids, index=ids.index(a["park_id"]) if a["park_id"] in OTOPARK else None,
                        format_func=lambda i: otopark_etiketi(OTOPARK[i]), placeholder="Otopark adı yazarak arayın",
                        key=key)


def sayfa_basligi(baslik, alt=""):
    a = ayar()
    rozet = []
    if a["otopark"]:
        rozet.append(f'{html.escape(a["park_adi"])} · {a["grup"]}. grup')
    test_hgs = not hgs_canli_mi() and a["hgs_senaryo"] != "Başarılı"
    test_zaman = any(a[k] != ZAMAN_SECENEK[0] for k in ("giris_zaman_kaynagi", "cikis_zaman_kaynagi"))
    if test_hgs or test_zaman:
        rozet.append("Test ayarı açık")
    st.markdown(f'<div class="app-header"><div><h1>{baslik}</h1><p>{alt}</p></div>'
                + "".join(f'<div class="badge{" test" if r.startswith("Test") else ""}">{r}</div>' for r in rozet)
                + "</div>", unsafe_allow_html=True)


def oku_ve_dogrula(name, data, pts_elle=""):
    """Görüntüyü model ile okur ve PTS okumasıyla karşılaştırır. Okuma oturumda saklanır."""
    key = hashlib.md5(name.encode() + data).hexdigest()[:16]  # PTS bilgisi dosya adında, ad da anahtara girer
    cache = st.session_state.setdefault("_okuma", {})
    if key not in cache:
        img = decode_upload(data)
        if img is None:
            return None
        meta = parse_name(name)
        with st.spinner("Plaka okunuyor..."):
            res, cands = reader.read(img, return_all="raw", pts_bbox=meta["bbox"])
        cache[key] = (img, meta, res, cands)
    img, meta, res, cands = cache[key]
    pts = (meta["plate"] or pts_elle or "").replace(" ", "").upper()
    t = uclu_sonuc(res, cands, pts, reader, reader.derin, img)
    alternatifler = list(dict.fromkeys(h["text"] for h in cands[:12] if h["text"]))[:5]
    return {"key": key, "alternatifler": alternatifler, "img": img, "res": res, "pts": pts, "model": res.plate or "", "nihai": t["plaka"],
            "kaynak": t["kaynak"], "guven": t["guven"], "model_guven": t["model_guven"], "pts_guven": t["pts_guven"],
            "derin": t["derin_plaka"], "derin_guven": t["derin_guven"],
            "kismi": t["kismi_desenler"], "kismi_okuma": t["kismi_okuma"],
            "dogrulandi": t["kaynak"] == "ortak" or "+" in t["kaynak"], "kamera_zamani": kamera_zamani(meta["time"]),
            "kutu": plaka_kutusu(meta["bbox"], res.quad)}


def arac_tipi_alani(o, plaka, dosya):
    """Çıkış ekranındaki araç tipi: model tahmini gösterilir, operatör onaylar veya düzeltir."""
    tahminci = get_arac_tahminci()
    tahmin, guven = tahminci.tahmin(o["img"], o["kutu"])
    kayitli = st.session_state.setdefault("_arac_tipi", {}).get(o["key"])
    st.markdown('<div class="sec-title">Araç tipi</div>', unsafe_allow_html=True)
    varsayilan = kayitli or (tahmin if tahmin and guven >= GUVEN_ESIGI else None)
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    secim = c1.selectbox("Araç tipi", ARAC_TIPLERI, label_visibility="collapsed", placeholder="Araç tipini seçin",
                         index=ARAC_TIPLERI.index(varsayilan) if varsayilan else None, key=f"tip_{o['key']}")
    if c2.button("Kaydet", key=f"tipk_{o['key']}", disabled=secim is None or secim == kayitli, width="stretch"):
        kaynak = "onay" if secim == tahmin else ("duzeltme" if tahmin else "operator")
        kayit.arac_tipi_yaz(plaka, dosya, secim, tahmin, kaynak)
        arac_tipi_etiket_kaydet(ARAC_ETIKET_DIR, o["key"], o["img"], o["kutu"], secim, tahmin)
        st.session_state["_arac_tipi"][o["key"]] = secim
        st.rerun()
    if kayitli:
        not_ = "model tahminiyle aynı" if kayitli == tahmin else (f"model {tahmin} demişti, düzeltildi" if tahmin else
                                                                    "operatör seçimi")
        st.caption(f"Kaydedildi: {kayitli} ({not_})")
    elif tahmin and guven >= GUVEN_ESIGI:
        st.caption(f"Görüntüden tahmin: {tahmin} · güven %{guven * 100:.0f}. Yanlışsa düzeltip kaydedin.")
    elif tahmin:
        st.caption(f"Tahmin belirsiz ({tahmin}, %{guven * 100:.0f}). Lütfen araç tipini seçin.")
    else:
        st.caption("Araç tipi modeli henüz eğitilmedi. Seçimleriniz modeli eğitmek için kaydedilir.")


def islem_zamani(tur, okuma):
    """tur: 'giris' | 'cikis'. Zaman kaynağı Ayarlar sayfasından gelir."""
    a = ayar()
    sabit = st.session_state.setdefault("_zaman", {})
    anahtar = (tur, okuma["key"])
    if anahtar not in sabit:  # aynı görüntü için zaman bir kez alınır, sayfa yenilense de değişmez
        sabit[anahtar] = _islem_zamani(a, tur, okuma)
    return sabit[anahtar]


def _islem_zamani(a, tur, okuma):
    kaynak = a[f"{tur}_zaman_kaynagi"]
    if kaynak == ZAMAN_SECENEK[1] and okuma["kamera_zamani"]:
        return okuma["kamera_zamani"]
    if kaynak == ZAMAN_SECENEK[2] and a[f"{tur}_elle"]:
        return datetime.fromisoformat(a[f"{tur}_elle"])
    return simdi()


def banner(tur, baslik, detay=""):
    st.markdown(f'<div class="banner {tur}"><div class="b1">{baslik}</div>'
                + (f'<div class="b2">{detay}</div>' if detay else "") + "</div>", unsafe_allow_html=True)


def adimlar_html(adimlar):
    """adimlar: [(başlık, durum)] durum: ok | bad | off"""
    ikon = {"ok": "✓", "bad": "✕", "off": ""}
    return '<div class="stepper">' + "".join(
        f'<div class="st {d}"><span>{ikon[d]}</span>{b}</div>' for b, d in adimlar) + "</div>"


def fis_html(r):
    return '<table class="fis">' + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in r) + "</table>"


KAYNAK_ADI = {"model": "klasik model", "pts": "PTS", "derin": "derin model"}


def kaynak_aciklamasi(kaynak):
    """uclu_sonuc/tek_sonuc kaynak alanının ekranda gösterilecek açıklaması."""
    if kaynak == "okunamadi":
        return "okumalar birbirini tutmuyor ve güvenleri çok düşük, plaka okunamadı kabul edildi"
    if kaynak == "ortak":
        return "tüm okumalar aynı"
    parcalar = kaynak.split("+")
    if len(parcalar) > 1:
        return " ve ".join(KAYNAK_ADI[p] for p in parcalar) + " aynı okudu"
    return f"okumalar farklı, güveni en yüksek olan {KAYNAK_ADI[kaynak]} seçildi"


def okuma_detayi(o):
    with st.expander("Okuma detayı"):
        st.image(to_rgb(draw_result(o["img"], o["res"])), width="stretch")
        pg = f' (güven %{o["pts_guven"] * 100:.0f})' if o.get("pts_guven") is not None else ""
        dg = (f' · Derin model: <b>{html.escape(format_plate(o["derin"]) or "yok")}</b> '
              f'(güven %{o["derin_guven"] * 100:.0f})') if o.get("derin_guven") is not None else ""
        st.markdown(f'<div class="muted">PTS okuması: <b>{html.escape(format_plate(o["pts"]) or "yok")}</b>{pg} · '
                    f'Klasik model: <b>{html.escape(format_plate(o["model"]) or "yok")}</b> '
                    f'(güven %{o["model_guven"] * 100:.0f}){dg}<br>Sonuç: <b>{html.escape(format_plate(o["nihai"]) or "okunamadı")}</b>, '
                    f'{kaynak_aciklamasi(o["kaynak"])}.'
                    + (f'<br>Görüntüde okunabilen kısım: <b>{html.escape(o["kismi_okuma"].replace("?", "_"))}</b>'
                       if not o["nihai"] and o.get("kismi_okuma") else "")
                    + '</div>', unsafe_allow_html=True)


def pts_eksik_girdisi(o, onek):
    if not o["pts"]:
        st.text_input("PTS okuması dosya adında bulunamadı. PTS'nin okuduğu plakayı girin",
                      key=f"{onek}pts_{o['key']}", placeholder="34 ABC 123")


# ------------------------------------------------------------------ Giriş
def sayfa_giris():
    sayfa_basligi("Araç Girişi", "Giriş kamerası okuması ve giriş kaydı")
    files = st.file_uploader("Giriş kamerası görüntüsü", type=["jpg", "jpeg", "png", "bmp"],
                             accept_multiple_files=True, key="giris_up", label_visibility="collapsed")
    if not files:
        st.markdown('<div class="empty">Giriş kamerasından gelen görüntüyü yükleyin. PTS, klasik model ve derin modelden '
                    'en az ikisi aynı plakayı okursa giriş kaydı otomatik açılır.</div>', unsafe_allow_html=True)
    islenen = st.session_state.setdefault("_giris_islenen", {})
    for f in files or []:
        data = f.getvalue()
        k0 = hashlib.md5(f.name.encode() + data).hexdigest()[:16]
        o = oku_ve_dogrula(f.name, data, st.session_state.get(f"gpts_{k0}", ""))
        if o is None:
            st.error(f"{f.name}: görüntü okunamadı")
            continue
        with st.container(border=True):
            sol, sag = st.columns([3, 2], gap="large", vertical_alignment="center")
            sol.image(to_rgb(draw_result(o["img"], o["res"])), width="stretch")
            with sag:
                st.markdown(plate_html(o["nihai"]), unsafe_allow_html=True)
                zaman = islem_zamani("giris", o)
                if k0 in islenen:
                    banner(*islenen[k0])
                elif o["dogrulandi"]:
                    gid, yeni = kayit.giris_ekle(o["nihai"], zaman, o["pts"], o["model"], "otomatik", f.name)
                    islenen[k0] = (("ok", "Giriş kaydı açıldı", f"Kayıt No {gid} · {zaman:%d.%m.%Y %H:%M}") if yeni
                                   else ("info", "Araç zaten içeride", f"Açık kayıt No {gid}"))
                    banner(*islenen[k0])
                else:
                    if o["nihai"]:
                        banner("warn", "Operatör onayı gerekli", "Okumalar birbirinden farklı")
                    else:
                        gorunen = (o.get("kismi_okuma") or "").replace("?", "_")
                        banner("warn", "Plaka okunamadı, operatör onayı gerekli",
                               f"Görüntüde okunabilen kısım: {html.escape(gorunen)}" if gorunen
                               else "Görüntüde plaka okunamadı")
                    pts_eksik_girdisi(o, "g")
                    onay = st.text_input("Teyit edilen plaka", value=format_plate(o["nihai"]), key=f"gonay_{k0}")
                    if st.button("Onayla ve girişi aç", key=f"gbtn_{k0}", type="primary", width="stretch"):
                        p = onay.replace(" ", "").upper()
                        if not is_valid_plate(p):
                            st.error("Geçerli bir Türk plakası değil.")
                        else:
                            gid, yeni = kayit.giris_ekle(p, zaman, o["pts"], o["model"], "operatör", f.name)
                            islenen[k0] = (("ok", "Giriş kaydı açıldı", f"Operatör onayıyla · Kayıt No {gid}")
                                           if yeni else ("info", "Araç zaten içeride", f"Açık kayıt No {gid}"))
                            st.rerun()
                okuma_detayi(o)

    acik = kayit.girisler(sadece_acik=True)
    st.markdown(f'<div class="sec-title">İçerideki araçlar · {len(acik)}</div>', unsafe_allow_html=True)
    if acik:
        st.dataframe(pd.DataFrame([{"Plaka": format_plate(a["plaka"]),
                                    "Giriş zamanı": a["giris_zamani"].replace("T", " "),
                                    "Doğrulama": "Otomatik" if a["dogrulama"] == "otomatik" else "Operatör"}
                                   for a in acik]), hide_index=True, width="stretch")
    else:
        st.caption("Şu an içeride kayıtlı araç yok.")


# ------------------------------------------------------------------ Çıkış
def hgs_tahsil(o, giris, plaka, gz, cz, dakika, tutar, a, dosya):
    """HGS tahsilatını yürütür ve sonucu kaydeder. Aynı giriş için işlem numarası hep aynıdır."""
    grup = a["grup"]
    islem_no = islem_no_uret(giris["id"], plaka)
    otopark_kodu = f"ISPARK-{a['park_id']}"
    istek = {"islem_no": islem_no, "plaka": plaka, "tutar": tutar, "para_birimi": "TRY",
             "otopark_kodu": otopark_kodu, "giris_zamani": gz.isoformat(timespec="seconds"),
             "cikis_zamani": cz.isoformat(timespec="seconds"), "sure_dk": int(round(dakika))}
    ortak = dict(giris_id=giris["id"], plaka=plaka, pts_plaka=o["pts"], model_plaka=o["model"],
                 cikis_zamani=istek["cikis_zamani"], sure_dk=dakika, tutar=tutar, grup=grup,
                 otopark=a["park_adi"], islem_no=islem_no, dosya=dosya, hgs_istek=istek)
    if tutar == 0:
        kayit.cikis_ekle(**ortak, hgs_durum="UCRETSIZ", sonuc="ODENDI", aciklama="Ücretsiz süre içinde çıkış")
        return
    hgs = hgs_istemcisi(HGS_SENARYO[a["hgs_senaryo"]])
    cevap, hata = None, None
    with st.status("HGS'ye tahsilat isteği gönderiliyor...", expanded=True) as s:
        for deneme in (1, 2):
            try:
                s.update(label="Ödeme alınıyor..." if deneme == 1 else "Yanıt gelmedi, yeniden deneniyor...")
                cevap = hgs.tahsil_et(plaka, tutar, islem_no, otopark_kodu)
                break
            except HGSHatasi as e:
                hata = str(e)
        if cevap and cevap["durum"] == "ONAY":
            s.update(label="Ödeme alındı", state="complete", expanded=False)
        else:
            s.update(label="Tahsilat yapılamadı", state="error", expanded=False)
    basarili = bool(cevap and cevap["durum"] == "ONAY")
    kayit.cikis_ekle(**ortak, hgs_durum=cevap["durum"] if cevap else "YANIT_YOK",
                     hgs_referans=(cevap or {}).get("hgs_referans"), hgs_cevap=cevap or {"hata": hata},
                     sonuc="ODENDI" if basarili else "GISE", aciklama=(cevap or {}).get("mesaj") or hata)


def sayfa_cikis():
    sayfa_basligi("Araç Çıkışı ve HGS Tahsilat", "Çıkış okuması, ücret hesabı ve HGS ile otomatik tahsilat")
    a = ayar()
    if not a["otopark"]:
        with st.container(border=True):
            st.markdown("##### Bu çıkış hangi otoparka ait?")
            st.caption(f"İSPARK'ın {len(OTOPARKLAR)} bariyerli otoparkı listelenmiştir. İlçe, otopark tipi, ücretsiz "
                       "süre ve tarife grubu seçilen otoparktan alınır. Seçim daha sonra Ayarlar'dan değiştirilebilir.")
            c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
            with c1:
                pid = otopark_secici(a, "ilk_otopark")
            if c2.button("Devam", type="primary", disabled=pid is None, width="stretch"):
                kayit.ayar_yaz(park_id=pid, grup_elle=None)
                st.rerun()
        return
    f = st.file_uploader("Çıkış kamerası görüntüsü", type=["jpg", "jpeg", "png", "bmp"], key="cikis_up",
                         label_visibility="collapsed")
    if not f:
        st.markdown('<div class="empty">Çıkış kamerasından gelen görüntüyü yükleyin. Plaka doğrulanır, giriş '
                    'kaydıyla eşleştirilir, ücret hesaplanır ve HGS üzerinden tahsil edilir.</div>',
                    unsafe_allow_html=True)
        return
    data = f.getvalue()
    k0 = hashlib.md5(f.name.encode() + data).hexdigest()[:16]
    o = oku_ve_dogrula(f.name, data, st.session_state.get(f"cpts_{k0}", ""))
    if o is None:
        st.error("Görüntü okunamadı")
        return

    grup = a["grup"]
    eslesen = st.session_state.setdefault("_cikis", {})
    cz = islem_zamani("cikis", o)
    if k0 in eslesen:  # bu çıkış daha önce eşleştirildi (otomatik veya operatör onayıyla)
        giris, durum, adaylar = kayit.giris_getir(eslesen[k0]["giris"]), eslesen[k0]["durum"], []
    else:
        durum, adaylar = giris_eslestir(o["pts"], o["model"], o["alternatifler"], kayit.acik_plakalar(),
                                         o.get("derin") or "", o.get("kismi") or [])
        giris = kayit.acik_giris(adaylar[0]) if durum in ("kesin", "teyit") else None
    if st.session_state.get(f"red_{k0}"):
        giris, durum = None, "yok"
    plaka = giris["plaka"] if giris else o["nihai"]
    eslesme_notu = {"kesin": "En az iki okuma aynı plakayı verdi", "teyit": "Okumalar farklı; yalnızca biri giriş kaydıyla eşleşti",
                    "operator": "Benzer giriş kaydı operatör onayıyla eşleştirildi"}.get(durum, "")
    adim = [("Plaka doğrulama", "ok" if giris else "bad"), ("Giriş eşleştirme", "off"),
            ("Ücret hesabı", "off"), ("HGS tahsilat", "off")]
    sonuc, detay, fis, onay_adaylari = None, "", [], []

    if giris is None and durum == "benzer":
        adim[1] = ("Giriş eşleştirme", "bad")
        onay_adaylari = adaylar
        sonuc = ("warn", "Operatör onayı gerekli",
                 f"Okunan plaka ({format_plate(o['nihai']) or 'okunamadı'}) için birebir giriş kaydı yok. "
                 f"Benzer giriş kaydı: {', '.join(format_plate(p) for p in adaylar)}")
    elif giris is None and durum == "kismi":
        adim[1] = ("Giriş eşleştirme", "bad")
        onay_adaylari = adaylar
        gorunen = o["kismi_okuma"].replace("?", "_")
        sonuc = ("warn", "Plaka tam okunamadı, operatör onayı gerekli",
                 f"Görüntüde okunabilen kısım: {html.escape(gorunen)}. Bu kısma uyan içerideki araç: "
                 f"{', '.join(format_plate(p) for p in adaylar)}. Bu araç mı?")
    elif giris is None:
        adim[1] = ("Giriş eşleştirme", "bad")
        neden = "Okunan plakaya ait açık giriş kaydı bulunamadı"
        if o["pts"] and o["model"] and o["pts"] != o["model"]:
            neden += " (okumalar birbirinden farklı)"
        sonuc = ("bad", "Gişeye yönlendirildi", neden)
    else:
        adim[1] = ("Giriş eşleştirme", "ok")
        gz = datetime.fromisoformat(giris["giris_zamani"])
        dakika = (cz - gz).total_seconds() / 60
        if dakika < 0:
            adim[2] = ("Ücret hesabı", "bad")
            sonuc = ("warn", "Çıkış zamanı giriş zamanından önce",
                     f"Giriş {gz:%d.%m.%Y %H:%M}, çıkış {cz:%d.%m.%Y %H:%M}. Test için çıkış zamanını "
                     "Ayarlar sayfasından elle girebilirsiniz.")
        else:
            adim[2] = ("Ücret hesabı", "ok")
            tutar, aciklama = ucret_hesapla(dakika, grup, a["ucretsiz_dk"])
            islem_no = islem_no_uret(giris["id"], plaka)
            eslesen[k0] = {"giris": giris["id"], "durum": durum}
            if kayit.odenmis_cikis(islem_no) is None and not st.session_state.get(f"hgs_{islem_no}"):
                st.session_state[f"hgs_{islem_no}"] = True
                hgs_tahsil(o, giris, plaka, gz, cz, dakika, tutar, a, f.name)
            son = kayit.son_cikis(islem_no)
            odendi = son is not None and son["sonuc"] == "ODENDI"
            adim[3] = ("HGS tahsilat", "ok" if odendi else "bad")
            if odendi and not son["tutar"]:
                sonuc = ("ok", "Ücretsiz çıkış", f"{a['ucretsiz_dk']} dakikalık ücretsiz süre içinde. Bariyer açıldı.")
            elif odendi:
                sonuc = ("ok", f"Ödeme alındı · {son['tutar']:.0f} TL", "Bariyer açıldı, araç çıkış yapabilir")
            else:
                sonuc = ("bad", "Gişeye yönlendirildi", f"HGS tahsilatı yapılamadı: {son['aciklama'] if son else ''}")
            fis = [("Otopark", html.escape(a["park_adi"])), ("Eşleşme", eslesme_notu), ("Giriş", f"{gz:%d.%m.%Y %H:%M}"), ("Çıkış", f"{cz:%d.%m.%Y %H:%M}"),
                   ("Kalma süresi", sure_yazi(dakika)), ("Tarife", "; ".join(aciklama)),
                   ("Ücret", f"<b>{tutar} TL</b>"),
                   ("Ödeme", "HGS" if tutar else "Ücretsiz süre"), ("İşlem no", islem_no)]
            if son is not None and son["hgs_referans"]:
                fis.append(("HGS referans", son["hgs_referans"]))

    banner(*sonuc)
    with st.container(border=True):
        sol, sag = st.columns([3, 2], gap="large")
        sol.image(to_rgb(draw_result(o["img"], o["res"])), width="stretch")
        with sag:
            st.markdown(plate_html(plaka) + adimlar_html(adim), unsafe_allow_html=True)
            pts_eksik_girdisi(o, "c")
            if o["dogrulandi"] or o["model"]:
                arac_tipi_alani(o, plaka, f.name)
            if fis:
                st.markdown(fis_html(fis), unsafe_allow_html=True)
            for p in onay_adaylari:
                g_ = kayit.acik_giris(p)
                if g_ and st.button(f"Bu araç {format_plate(p)} (giriş {g_['giris_zamani'][11:16]}): onayla ve tahsil et",
                                    key=f"onay_{k0}_{p}", type="primary", width="stretch"):
                    eslesen[k0] = {"giris": g_["id"], "durum": "operator"}
                    st.rerun()
            if onay_adaylari and st.button("Hiçbiri değil, gişeye yönlendir", key=f"red_{k0}", width="stretch"):
                st.session_state[f"red_{k0}"] = True
                st.rerun()
            if sonuc[0] == "bad" and giris is not None and adim[3][1] == "bad":
                if st.button("HGS'yi yeniden dene", key=f"tekrar_{k0}", width="stretch"):
                    st.session_state.pop(f"hgs_{islem_no_uret(giris['id'], plaka)}", None)
                    st.rerun()
    if sonuc[0] == "bad" and not st.session_state.get(f"gise_{k0}") and adim[3][1] != "bad":
        st.session_state[f"gise_{k0}"] = True
        kayit.cikis_ekle(giris_id=giris["id"] if giris else None, plaka=plaka, pts_plaka=o["pts"],
                         model_plaka=o["model"], cikis_zamani=cz.isoformat(timespec="seconds"), grup=grup,
                         otopark=a["park_adi"], sonuc="GISE", aciklama=sonuc[2], dosya=f.name)
    okuma_detayi(o)
    if giris is not None and fis:
        son = kayit.son_cikis(islem_no_uret(giris["id"], plaka))
        if son is not None and son["hgs_istek"]:
            with st.expander("HGS işlem detayı"):
                c1, c2 = st.columns(2)
                c1.caption("Gönderilen istek")
                c1.json(json.loads(son["hgs_istek"]))
                c2.caption("HGS yanıtı")
                c2.json(json.loads(son["hgs_cevap"] or "{}"))


# ------------------------------------------------------------------ Hareketler
def sayfa_hareketler():
    sayfa_basligi("Otopark Hareketleri", "Giriş, çıkış ve tahsilat kayıtları")
    cik, tum = kayit.cikislar(), kayit.girisler()
    odenen = [c for c in cik if c["sonuc"] == "ODENDI"]
    sonradan_odenen = {c["islem_no"] for c in odenen if c["islem_no"]}
    gise = [c for c in cik if c["sonuc"] == "GISE" and c["islem_no"] not in sonradan_odenen]
    k = st.columns(4)
    k[0].markdown(kpi("İçerideki araç", sum(1 for g in tum if g["durum"] == "ACIK"), f"toplam {len(tum)} giriş"),
                  unsafe_allow_html=True)
    k[1].markdown(kpi("Otomatik çıkış", len(odenen),
                      f"%{100 * len(odenen) / max(1, len(odenen) + len(gise)):.0f} otomatik oran"),
                  unsafe_allow_html=True)
    k[2].markdown(kpi("Gişeye yönlenen", len(gise), "personel gerektirdi"), unsafe_allow_html=True)
    k[3].markdown(kpi("HGS tahsilatı", f"{sum(c['tutar'] or 0 for c in odenen):,.0f} TL".replace(",", "."),
                      "otomatik tahsil edilen"), unsafe_allow_html=True)
    secim = st.segmented_control("Liste", ["Çıkışlar", "Girişler"], default="Çıkışlar",
                                 label_visibility="collapsed")
    if secim == "Girişler":
        rows = [{"Plaka": format_plate(g["plaka"]), "Giriş zamanı": g["giris_zamani"].replace("T", " "),
                 "Doğrulama": "Otomatik" if g["dogrulama"] == "otomatik" else "Operatör",
                 "Durum": "İçeride" if g["durum"] == "ACIK" else "Çıktı"} for g in tum]
    else:
        rows = [{"Çıkış zamanı": (c["cikis_zamani"] or "").replace("T", " "), "Plaka": format_plate(c["plaka"]),
                 "Kalma süresi": sure_yazi(c["sure_dk"]) if c["sure_dk"] is not None else "",
                 "Araç tipi": c.get("arac_tipi") or "",
                 "Tutar (TL)": c["tutar"], "Sonuç": "HGS ile ödendi" if c["sonuc"] == "ODENDI" else "Gişe",
                 "Açıklama": c["aciklama"] or ""} for c in cik]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.markdown('<div class="empty">Henüz kayıt yok.</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ Ayarlar
def sayfa_ayarlar():
    sayfa_basligi("Ayarlar", "Otopark tanımı, tarife ve test ayarları")
    a = ayar()
    with st.container(border=True):
        st.markdown("##### Otopark")
        pid = otopark_secici(a, "ayar_otopark")
        p = OTOPARK.get(pid)
        if p:
            c = st.columns(4)
            c[0].markdown(kpi("İlçe", p["ilce"], p["tip"]), unsafe_allow_html=True)
            c[1].markdown(kpi("Kapasite", p["kapasite"], "araç"), unsafe_allow_html=True)
            c[2].markdown(kpi("Çalışma saatleri", p["calisma"]), unsafe_allow_html=True)
            c[3].markdown(kpi("Ücretsiz süre", f"{p['ucretsiz_dk']} dk"), unsafe_allow_html=True)
            gruplar = [1, 2, 3, 4]
            varsayilan = (a["grup_elle"] if pid == a["park_id"] and a["grup_elle"] else p["grup"])
            grup_sec = st.selectbox("Tarife grubu", gruplar, index=gruplar.index(varsayilan),
                                    format_func=lambda g: f"{g}. grup", key="ayar_grup")
            if p["grup_varsayim"]:
                st.caption("Bu otoparkın tarife grubu ilçe tablosundan kesin çıkarılamadı, varsayılan grup atandı. "
                           "Resmi tarife grubuna göre kontrol edin.")
        st.caption("Otopark listesi: İBB Açık Veri Portalı, İSPARK otopark listesi web servisi. Yol üstü otoparklar "
                   "bariyersiz olduğu için listede yer almaz.")
        if st.button("Kaydet", type="primary", disabled=p is None, key="otopark_kaydet"):
            kayit.ayar_yaz(park_id=pid, grup_elle=grup_sec if grup_sec != p["grup"] else None)
            st.toast("Otopark ayarları kaydedildi")
            st.rerun()

    if a["otopark"]:
        grup = a["grup"]
        with st.container(border=True):
            st.markdown(f"##### Tarife · {grup}. grup")
            st.dataframe(pd.DataFrame([{"Süre": DILIM_ADLARI[i], "Ücret (TL)": d[grup]}
                                       for i, d in enumerate(OTOPARK_DILIMLERI)]), hide_index=True)
            st.caption(f"24 saati aşan her tam gün için 12-24 saat ücreti uygulanır. {TARIFE_NOTU}")

    with st.form("test_form", border=True):
        st.markdown("##### Test ve simülasyon")
        st.caption("Bu ayarlar yalnızca deneme içindir; sahada zaman kamera kaydından, tahsilat sonucu HGS'den gelir.")
        hgs = st.selectbox("HGS yanıtı (simülasyon)", list(HGS_SENARYO), disabled=hgs_canli_mi(),
                           index=list(HGS_SENARYO).index(a["hgs_senaryo"]))
        if hgs_canli_mi():
            st.caption("HGS canlı modda; tahsilat sonucu HGS servisinden gelir.")
        c1, c2 = st.columns(2)
        gk = c1.selectbox("Giriş zamanı", ZAMAN_SECENEK, index=ZAMAN_SECENEK.index(a["giris_zaman_kaynagi"]))
        ck = c2.selectbox("Çıkış zamanı", ZAMAN_SECENEK, index=ZAMAN_SECENEK.index(a["cikis_zaman_kaynagi"]))
        ge = datetime.fromisoformat(a["giris_elle"]) if a["giris_elle"] else simdi().replace(second=0)
        ce = datetime.fromisoformat(a["cikis_elle"]) if a["cikis_elle"] else simdi().replace(second=0)
        d1, t1, d2, t2 = st.columns(4)
        gd = d1.date_input("Elle giriş tarihi", ge.date(), format="DD.MM.YYYY")
        gt = t1.time_input("Elle giriş saati", ge.time(), step=60)
        cd = d2.date_input("Elle çıkış tarihi", ce.date(), format="DD.MM.YYYY")
        ct = t2.time_input("Elle çıkış saati", ce.time(), step=60)
        if st.form_submit_button("Kaydet", type="primary"):
            kayit.ayar_yaz(hgs_senaryo=hgs, giris_zaman_kaynagi=gk, cikis_zaman_kaynagi=ck,
                           giris_elle=datetime.combine(gd, gt).isoformat(),
                           cikis_elle=datetime.combine(cd, ct).isoformat())
            st.toast("Test ayarları kaydedildi")
            st.rerun()

    with st.container(border=True):
        st.markdown("##### Kayıtlar")
        st.caption("Deneme sırasında oluşan tüm giriş ve çıkış kayıtlarını siler.")
        if st.button("Hareket kayıtlarını temizle"):
            kayit.temizle()
            for k_ in [k_ for k_ in st.session_state if k_.startswith(("hgs_", "gise_", "_giris_islenen", "_cikis", "_zaman"))]:
                del st.session_state[k_]
            st.toast("Kayıtlar silindi")


def model_ozeti():
    k = st.columns(3)
    if cur_meta:
        _rt = cur_meta.get("real_test")
        if _rt:
            k[0].markdown(kpi("Gerçek kamera testi", f"%{_rt['ham_dogruluk_esiksiz'] * 100:.0f}",
                              f"{version} · {_rt['referansli']} görüntü · {cur_meta['trained_at'][:10]}"),
                          unsafe_allow_html=True)
        else:
            k[0].markdown(kpi("Test doğruluğu", f"%{cur_meta['synthetic_test']['plate_acc'] * 100:.0f}",
                              f"{version} · {cur_meta['trained_at'][:10]}"), unsafe_allow_html=True)
    k[1].markdown(kpi("Doğrulama kaydı", total_fb, "operatör etiketleri"), unsafe_allow_html=True)
    k[2].markdown(kpi("Eğitim bekleyen", pending, "yeni etiket"), unsafe_allow_html=True)
    with st.container(border=True):
        _real = _real_model_active()
        st.toggle(f"Her {AUTO_RETRAIN_EVERY} etikette otomatik eğit", value=auto, disabled=_real, key="auto_train")
        if _real:
            st.caption("Gerçek veriyle eğitilmiş model aktif. Doğrulamalar biriktirilir, "
                       "yeniden eğitim gerçek veriyle yerelde yapılır.")
        elif st.button("Modeli şimdi yeniden eğit", disabled=pending == 0):
            run_training()
            st.rerun()
        st.caption(f"Güven puanı: {HIGH}-100 otomatik kabul · {MID}-{HIGH - 1} kontrol önerilir · "
                   f"0-{MID - 1} operatör kontrolü.")
    with st.container(border=True):
        st.markdown("##### Araç tipi modeli")
        tahminci = get_arac_tahminci()
        sayi = 0
        if (ARAC_ETIKET_DIR / "etiketler.jsonl").exists():
            sayi = len({json.loads(x)["kesit"] for x in (ARAC_ETIKET_DIR / "etiketler.jsonl").read_text().splitlines()
                        if x.strip()})
        if tahminci.hazir:
            b = tahminci.bilgi
            st.caption(f"Devrede · {b['etiket']} etiketle eğitildi ({b['egitim'][:10]}) · çapraz doğrulama "
                       f"doğruluğu %{b['dogruluk'] * 100:.0f} (en sık tip oranı %{b['taban'] * 100:.0f})")
        else:
            st.caption("Henüz devrede değil. Model, çıkış ekranında operatörün onayladığı araç tipleriyle eğitilir.")
        st.caption(f"Toplanan etiket: {sayi}")
        if st.button("Araç tipi modelini eğit", disabled=sayi == 0):
            with st.spinner("Eğitiliyor..."):
                r = arac_tipi_egit(ARAC_ETIKET_DIR, ARAC_MODEL_YOLU)
            get_arac_tahminci.clear()
            (st.success if r["devrede"] else st.warning)(
                "Model devreye alındı." if r["devrede"] else r.get("neden", "Devreye alınmadı."))


# ------------------------------------------------------------------ 1) Okuma
def sayfa_okuma():
    sayfa_basligi("Tekil Plaka Okuma", "Model okuması, güven puanı ve doğrulama")
    files = st.file_uploader("Kamera görüntüsü veya plaka kırpımı yükleyin (birden fazla seçilebilir)",
                             type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True)
    inputs = [(f.name, f.getvalue()) for f in (files or [])]
    if not inputs:
        st.markdown('<div class="muted" style="padding:28px 0">Okuma yapmak için kamera görüntüsü yükleyin.</div>',
                    unsafe_allow_html=True)

    results = []
    for name, data in inputs:
        img = decode_upload(data)
        if img is None:
            st.error(f"{name}: görüntü okunamadı")
            continue
        meta = parse_name(name)  # PTS dosya adı: okunan plaka + plaka kutusu
        res, cands = reader.read(img, return_all="raw", pts_bbox=meta["bbox"])
        alts, seen = [], set()
        for h in cands:
            if h["text"] not in seen:
                seen.add(h["text"])
                alts.append((h["text"], h["score"]))
        t = uclu_sonuc(res, cands, meta["plate"], reader, reader.derin, img)
        final, src, conf = t["plaka"], t["kaynak"], t["guven"]
        res.model_plate, res.pts_plate, res.source = res.plate, meta["plate"] or "", src
        res.model_guven, res.pts_guven = t["model_guven"], t["pts_guven"]
        res.derin_plate, res.derin_guven = t["derin_plaka"], t["derin_guven"]
        res.kismi_okuma = t["kismi_okuma"]
        if final and final != res.plate:
            alts = [(final, 0.0)] + [a for a in alts if a[0] != final]
        res.plate, res.confidence = final, conf
        results.append((name, data, img, res, alts))

    if len(results) > 1:
        summary = pd.DataFrame([{
            "Dosya": n, "Plaka": format_plate(r.plate) or "Okunamadı", "Güven": score(r.confidence),
            "Durum": level(score(r.confidence))[2] if r.plate else "Operatör kontrolü gerekli",
        } for n, _, _, r, _ in results])
        st.markdown('<div class="sec-title">Toplu okuma özeti</div>', unsafe_allow_html=True)
        st.dataframe(summary, hide_index=True, width="stretch", column_config={
            "Güven": st.column_config.ProgressColumn("Güven (0-100)", min_value=0, max_value=100, format="%d")})

    for name, data, img, res, alts in results:
        key = hashlib.md5(data).hexdigest()[:16]
        s = score(res.confidence) if res.plate else 0
        with st.container(border=True):
            left, right = st.columns([5, 4], gap="large")
            with left:
                st.image(to_rgb(draw_result(img, res)), caption=name, width="stretch")
                if res.plate_img is not None:
                    st.image(to_rgb(draw_segments(res.plate_img, res.segments)),
                             caption="Düzeltilmiş plaka ve karakter kesitleri", width="stretch")
            with right:
                st.markdown('<div class="sec-title">Okunan plaka</div>' + plate_html(res.plate), unsafe_allow_html=True)
                if not res.plate and getattr(res, "kismi_okuma", ""):
                    st.markdown(f'<div class="muted">Görüntüde okunabilen kısım: '
                                f'<b>{html.escape(res.kismi_okuma.replace("?", "_"))}</b></div>', unsafe_allow_html=True)
                st.markdown(confidence_html(s), unsafe_allow_html=True)
                if getattr(res, "pts_plate", "") or res.derin_guven is not None:
                    kaynak = kaynak_aciklamasi(res.source).capitalize()
                    dg = (f" · Derin model: {html.escape(format_plate(res.derin_plate) or '-')} "
                          f"(%{res.derin_guven * 100:.0f})") if res.derin_guven is not None else ""
                    pg = f" (%{res.pts_guven * 100:.0f})" if res.pts_guven is not None else ""
                    st.markdown(f'<div class="muted">PTS: {html.escape(format_plate(res.pts_plate) or "-")}{pg} · '
                                f'Klasik model: {html.escape(format_plate(res.model_plate) or "-")} '
                                f'(%{res.model_guven * 100:.0f}){dg} · {kaynak}</div>', unsafe_allow_html=True)
                if res.char_conf:
                    st.markdown('<div class="sec-title">Karakter bazında güven</div>'
                                + chips_html(res.plate, res.char_conf), unsafe_allow_html=True)
                if len(alts) > 1:
                    st.markdown('<div class="sec-title">Alternatif okumalar</div><div class="muted">'
                                + " · ".join(html.escape(format_plate(a)) for a, _ in alts[1:4]) + "</div>",
                                unsafe_allow_html=True)

                st.markdown('<div class="sec-title">Doğrulama</div>', unsafe_allow_html=True)
                done = st.session_state.get(f"done_{key}")
                if done:
                    st.success(f"Kaydedildi: {done}")
                    continue
                b1, b2 = st.columns(2)
                if b1.button("Doğru", key=f"t_{key}", type="primary", disabled=not res.plate, width="stretch"):
                    save_feedback(key, img, res, res.plate, True)
                    st.session_state[f"done_{key}"] = f"{format_plate(res.plate)} (doğru)"
                    st.rerun()
                if b2.button("Yanlış", key=f"f_{key}", width="stretch"):
                    st.session_state[f"wrong_{key}"] = True
                if st.session_state.get(f"wrong_{key}"):
                    options = [format_plate(a) for a, _ in alts[1:4]]
                    pick = st.radio("Doğru plaka alternatiflerden biri mi?", options + ["Hiçbiri, elle gireceğim"],
                                    key=f"r_{key}") if options else "Hiçbiri, elle gireceğim"
                    manual = st.text_input("Doğru plaka", key=f"m_{key}", placeholder="34 ABC 123",
                                           value="" if pick.startswith("Hiçbiri") else pick)
                    if st.button("Kaydet", key=f"s_{key}", type="primary"):
                        tp = manual.replace(" ", "").upper()
                        if not is_valid_plate(tp):
                            st.error("Geçerli bir Türk plakası değil (il kodu 01-81, 1-3 harf, 2-5 rakam).")
                        else:
                            save_feedback(key, img, res, tp, False)
                            st.session_state[f"done_{key}"] = f"{format_plate(tp)} (düzeltildi)"
                            st.rerun()

    _, pending_now = pending_feedback_count()
    if auto and pending_now >= AUTO_RETRAIN_EVERY and not _real_model_active():
        st.info(f"{pending_now} yeni etiket birikti, otomatik yeniden eğitim başlıyor.")
        run_training()
        st.rerun()

# ------------------------------------------------------------------ Toplu test
def sayfa_toplu():
    sayfa_basligi("Toplu Test", "Çok sayıda görüntüde okuma ve doğruluk ölçümü")
    import io as _io
    import zipfile as _zip
    from plaka.batch import run as batch_run, summarize as batch_summary, to_excel as batch_excel
    from plaka.realdata import IMG_EXT
    st.markdown('<div class="muted">Fotoğrafları veya bir zip dosyasını yükleyin. Dosya adı plaka ise '
                '(ör. <b>34ABC123.jpg</b>) okumanın doğruluğu da ölçülür. Sonuç iki aşamalıdır: '
                '<b>1. Okudu mu?</b> ve <b>2. Doğru mu?</b></div>', unsafe_allow_html=True)
    bfiles = st.file_uploader("Fotoğraflar veya zip", type=["jpg", "jpeg", "png", "bmp", "zip"],
                              accept_multiple_files=True, key="batch_up")
    th = st.slider("Okundu sayılması için en düşük güven puanı", 0, 99, 70, key="batch_th")
    if st.button("Toplu testi başlat", type="primary", disabled=not bfiles):
        items = []
        for f in bfiles:
            if f.name.lower().endswith(".zip"):
                with _zip.ZipFile(_io.BytesIO(f.getvalue())) as z:
                    for n in z.namelist():
                        if Path(n).suffix.lower() in IMG_EXT and not n.startswith("__MACOSX"):
                            items.append((Path(n).name, z.read(n)))
            else:
                items.append((f.name, f.getvalue()))
        bar = st.progress(0.0)
        df = batch_run(reader, items, th, progress=lambda fr, n: bar.progress(fr, text=f"{n}"))
        bar.empty()
        st.session_state["batch_df"], st.session_state["batch_th_used"] = df, th
    if "batch_df" in st.session_state:
        df = st.session_state["batch_df"]
        summ = batch_summary(df, st.session_state["batch_th_used"])
        k = st.columns(4)
        get = lambda label: summ.loc[summ["Gösterge"] == label].iloc[0]
        k[0].markdown(kpi("Toplam", len(df)), unsafe_allow_html=True)
        r1 = get("1. ÇIKTI: Okundu")
        k[1].markdown(kpi("1. Okundu", r1["Değer"], r1["Oran"] + " okuma oranı"), unsafe_allow_html=True)
        r2 = get("2. ÇIKTI: Okunanlarda doğru")
        k[2].markdown(kpi("2. Okunanlarda doğru", r2["Değer"], r2["Oran"] + " doğruluk"), unsafe_allow_html=True)
        r3 = get("Referanssızlardan bizim okuduğumuz")
        k[3].markdown(kpi("PTS'nin okuyamadığı", r3["Değer"], r3["Oran"] + " tarafımızdan okundu"), unsafe_allow_html=True)
        st.markdown('<div class="sec-title">Özet</div>', unsafe_allow_html=True)
        st.dataframe(summ, hide_index=True, width="stretch")
        st.markdown('<div class="sec-title">Detay</div>', unsafe_allow_html=True)
        st.dataframe(df, hide_index=True, width="stretch", column_config={
            "guven": st.column_config.ProgressColumn("Güven", min_value=0, max_value=100, format="%d")})
        st.download_button("Excel raporunu indir", batch_excel(df, summ), file_name="toplu_test_raporu.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ------------------------------------------------------------------ 2) Doğrulama kayıtları
def sayfa_dogrulama():
    sayfa_basligi("Doğrulama Kayıtları", "Operatörün işaretlediği okumalar")
    fb = load_feedback()
    if not fb:
        st.markdown('<div class="muted" style="padding:28px 0">Henüz doğrulama kaydı yok. Plaka Okuma ekranında '
                    'okumaları Doğru / Yanlış olarak işaretleyin.</div>', unsafe_allow_html=True)
    else:
        df = pd.DataFrame(fb)
        df["correct"] = df["correct"] == "True"
        df["guven"] = (pd.to_numeric(df.get("confidence"), errors="coerce") * 100).clip(0, 99).round()
        k = st.columns(4)
        k[0].markdown(kpi("Toplam kayıt", len(df)), unsafe_allow_html=True)
        k[1].markdown(kpi("Plaka doğruluğu", f"%{df['correct'].mean() * 100:.0f}", "tüm kayıtlar"), unsafe_allow_html=True)
        k[2].markdown(kpi("Son 20 kayıt", f"%{df.tail(20)['correct'].mean() * 100:.0f}", "plaka doğruluğu"), unsafe_allow_html=True)
        k[3].markdown(kpi("Ortalama güven", f"{df['guven'].mean():.0f}" if df["guven"].notna().any() else "-",
                          "0-100"), unsafe_allow_html=True)
        st.markdown('<div class="sec-title">Kayıtlar</div>', unsafe_allow_html=True)
        view = df.assign(Okunan=df["predicted"].map(format_plate), Doğru=df["true_plate"].map(format_plate))
        view = view[["timestamp", "Okunan", "Doğru", "correct", "guven", "model_version"]].iloc[::-1]
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "timestamp": "Zaman", "correct": st.column_config.CheckboxColumn("Doğru mu"),
            "guven": st.column_config.ProgressColumn("Güven", min_value=0, max_value=100, format="%d"),
            "model_version": "Model"})

# ------------------------------------------------------------------ 3) Model performansı
def sayfa_model():
    sayfa_basligi("Model Durumu", "Aktif model, eğitim ve sürüm geçmişi")
    model_ozeti()
    fb = pd.DataFrame(load_feedback())
    st.markdown('<div class="sec-title">Güven puanı ne kadar güvenilir?</div>', unsafe_allow_html=True)
    st.markdown('<div class="muted">Her güven aralığında, okumaların gerçekte ne kadarının doğru çıktığı. '
                'İyi kalibre edilmiş bir modelde iki sütun birbirine yakın olur.</div>', unsafe_allow_html=True)
    rows = []
    if len(fb) and "confidence" in fb:
        fb["c"] = pd.to_numeric(fb["confidence"], errors="coerce")
        fb = fb.dropna(subset=["c"])
        for lo, hi, lbl in ((0, MID, f"0-{MID - 1}"), (MID, HIGH, f"{MID}-{HIGH - 1}"), (HIGH, 101, f"{HIGH}-100")):
            m = (fb["c"] * 100 >= lo) & (fb["c"] * 100 < hi)
            if m.any():
                rows.append({"Güven aralığı": lbl, "Kayıt": int(m.sum()), "Ortalama güven": fb.loc[m, "c"].mean() * 100,
                             "Gerçek doğruluk (%)": (fb.loc[m, "correct"] == "True").mean() * 100, "Kaynak": "Doğrulama kayıtları"})
    if not rows and cur_meta.get("calibration"):
        for b in cur_meta["calibration"]["bins"]:
            rows.append({"Güven aralığı": b["aralik"], "Kayıt": b["n"], "Ortalama güven": b["ort_guven"] * 100,
                         "Gerçek doğruluk (%)": b["gercek_dogruluk"] * 100, "Kaynak": "Test seti"})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Ortalama güven": st.column_config.NumberColumn(format="%.0f"),
            "Gerçek doğruluk (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")})
    else:
        st.markdown('<div class="muted">Kalibrasyon bilgisi henüz yok.</div>', unsafe_allow_html=True)

    st.markdown('<div class="sec-title">Model sürümleri</div>', unsafe_allow_html=True)
    hist = []
    for v in versions:
        live = None
        if len(fb):
            sub = fb[fb["model_version"] == v["version"]]
            live = (sub["correct"] == "True").mean() * 100 if len(sub) else None
        hist.append({
            "Sürüm": v["version"], "Eğitim tarihi": v["trained_at"].replace("T", " ")[:16],
            "Test doğruluğu (%)": v["synthetic_test"]["plate_acc"] * 100,
            "Sahada doğruluk (%)": live,
            "Kullanılan etiket": v["n_feedback_used"],
            "Durum": "Aktif" if v["version"] == version else ("Arşiv" if v["promoted"] else "Reddedildi"),
        })
    hdf = pd.DataFrame(hist)
    if len(hdf) > 1:
        st.line_chart(hdf.set_index("Sürüm")[["Test doğruluğu (%)", "Sahada doğruluk (%)"]], height=240)
    st.dataframe(hdf, hide_index=True, width="stretch", column_config={
        "Test doğruluğu (%)": st.column_config.NumberColumn(format="%.1f"),
        "Sahada doğruluk (%)": st.column_config.NumberColumn(format="%.1f")})
    cs1, cs2 = st.columns([3, 1], vertical_alignment="bottom")
    sel = cs1.selectbox("Önceki bir sürüme dön", [v["version"] for v in versions][::-1])
    if cs2.button("Sürümü etkinleştir", width="stretch") and sel != version:
        (MODELS_DIR / "current.txt").write_text(sel)
        get_reader.clear()
        st.rerun()


# ------------------------------------------------------------------ gezinme
PAGE_AYAR = st.Page(sayfa_ayarlar, title="Ayarlar", icon=":material/settings:", url_path="ayarlar")
sayfalar = {
    "Otopark": [
        st.Page(sayfa_giris, title="Araç Girişi", icon=":material/login:", url_path="giris", default=True),
        st.Page(sayfa_cikis, title="Araç Çıkışı", icon=":material/logout:", url_path="cikis"),
        st.Page(sayfa_hareketler, title="Hareketler", icon=":material/receipt_long:", url_path="hareketler"),
    ],
    "Plaka Modeli": [
        st.Page(sayfa_okuma, title="Tekil Okuma", icon=":material/document_scanner:", url_path="okuma"),
        st.Page(sayfa_toplu, title="Toplu Test", icon=":material/fact_check:", url_path="toplu-test"),
        st.Page(sayfa_dogrulama, title="Doğrulama Kayıtları", icon=":material/rule:", url_path="dogrulama"),
        st.Page(sayfa_model, title="Model Durumu", icon=":material/monitoring:", url_path="model"),
    ],
    "Yönetim": [PAGE_AYAR],
}
nav = st.navigation(sayfalar)
with st.sidebar:
    st.caption(f"İSPARK · Plaka Doğrulama ve HGS Çıkış  \nPlaka modeli {version} · Tarife {TARIFE_DONEMI}")
nav.run()
