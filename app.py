"""İSPARK Plaka Tanıma — Streamlit arayüzü

Çalıştırma:  streamlit run app.py
"""
import hashlib
import html
import json
import random
import shutil
import time
from datetime import datetime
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
    digest = _h.md5((root / "model.joblib").read_bytes()).hexdigest()
    marker = models / ".base_model_hash"
    if marker.exists() and marker.read_text().strip() == digest:
        return
    nums = [int(d.name[1:]) for d in models.glob("v*") if d.name[1:].isdigit()]
    ver = f"v{(max(nums) + 1 if nums else 1):03d}"
    (models / ver).mkdir()
    shutil.copy(root / "model.joblib", models / ver / "model.joblib")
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
    for f in ("__init__.py", "config.py", "pipeline.py", "synth.py", "train.py", "realistic.py", "realdata.py", "batch.py", "train_real.py", "detector.py", "loc_eval.py", "square.py", "otopark.py"):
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

from plaka.config import AUTO_RETRAIN_EVERY, FEEDBACK_DIR, MODELS_DIR, SYNTH_DIR  # noqa: E402
from plaka.pipeline import draw_result, draw_segments, format_plate, is_valid_plate, fuse_decision  # noqa: E402
from plaka.realdata import parse_name  # noqa: E402
from plaka.otopark import (DILIM_ADLARI, ILCE_GRUP, OTOPARK_DILIMLERI, TARIFE_DONEMI, TARIFE_NOTU,  # noqa: E402
                           HGSHatasi, HGSSimulasyon, Kayitlar, islem_no_uret, kamera_zamani, sure_yazi,
                           ucret_hesapla)
from plaka.train import (append_feedback, current_version, list_versions,  # noqa: E402
                         load_feedback, load_reader, load_synthetic, train)

st.set_page_config(page_title="İSPARK Plaka Tanıma", page_icon="🅿️", layout="wide")

# Güven eşikleri (gerçek veriyle yeniden belirlenecek)
HIGH, MID = 90, 70

# ------------------------------------------------------------------ stil
st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.2rem; max-width: 1280px;}
.app-header {background: #0f2747; color: #fff; border-radius: 10px; padding: 18px 24px; margin-bottom: 18px;
  display: flex; justify-content: space-between; align-items: center;}
.app-header h1 {font-size: 1.35rem; margin: 0; color: #fff; font-weight: 650; letter-spacing: .2px;}
.app-header p {margin: 2px 0 0; color: #b9c7da; font-size: .85rem;}
.badge {background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.25); border-radius: 999px;
  padding: 4px 12px; font-size: .78rem; color: #fff; white-space: nowrap;}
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
.sec-title {font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; color: #6b7280; font-weight: 650; margin: 14px 0 4px;}
.kpi {border: 1px solid #e3e6ea; border-radius: 10px; padding: 14px 16px;}
.kpi .l {font-size: .75rem; color: #6b7280;}
.kpi .v {font-size: 1.6rem; font-weight: 700; margin-top: 2px;}
.kpi .s {font-size: .72rem; color: #6b7280;}
.muted {color: #6b7280; font-size: .82rem;}
.ok {color: #15803d; font-weight: 600;}
.bad {color: #b91c1c; font-weight: 600;}
.step {display: flex; gap: 12px; align-items: flex-start; padding: 10px 12px; margin: 6px 0;
       border: 1px solid #e5e7eb; border-radius: 8px; background: #fff;}
.step .ico {width: 26px; height: 26px; border-radius: 50%; display: flex; align-items: center;
            justify-content: center; font-weight: 700; flex: none; background: #f3f4f6; color: #6b7280;}
.step.ok .ico {background: #dcfce7; color: #15803d;}
.step.bad .ico {background: #fee2e2; color: #b91c1c;}
.step.bad {border-color: #fecaca;}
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

st.markdown(f"""
<div class="app-header">
  <div><h1>Plaka Tanıma ve Doğrulama</h1><p>İSPARK · PTS ikinci okuma katmanı</p></div>
  <div class="badge">Aktif model {version} · {total_fb} etiket</div>
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ yan panel
with st.sidebar:
    st.markdown("#### Model")
    if cur_meta:
        _rt = cur_meta.get("real_test")
        if _rt:
            st.markdown(kpi("Gerçek kamera testi (ham)", f"%{_rt['ham_dogruluk_esiksiz'] * 100:.0f}",
                            f"{version} · {_rt['referansli']} görüntü · {cur_meta['trained_at'][:10]}"), unsafe_allow_html=True)
        else:
            st.markdown(kpi("Test doğruluğu (plaka)", f"%{cur_meta['synthetic_test']['plate_acc'] * 100:.0f}",
                            f"{version} · {cur_meta['trained_at'][:10]}"), unsafe_allow_html=True)
    st.markdown("")
    c1, c2 = st.columns(2)
    c1.metric("Etiket", total_fb)
    c2.metric("Eğitim bekleyen", pending)
    _real = _real_model_active()
    auto = st.toggle(f"Her {AUTO_RETRAIN_EVERY} etikette otomatik eğit", value=not _real, disabled=_real)
    if _real:
        st.caption("Gerçek veriyle eğitilmiş model aktif. Doğrulamalar biriktirilir, "
                   "yeniden eğitim gerçek veriyle yerelde yapılır.")
    elif st.button("Modeli şimdi yeniden eğit", width="stretch", disabled=pending == 0):
        run_training()
        st.rerun()
    st.markdown("#### Güven seviyeleri")
    st.markdown(f"""<div class="muted">
    <b style="color:#15803d">{HIGH}-100</b> otomatik kabul<br>
    <b style="color:#b45309">{MID}-{HIGH - 1}</b> kontrol önerilir<br>
    <b style="color:#b91c1c">0-{MID - 1}</b> operatör kontrolü<br><br>
    Puan, "100 benzer okumadan kaçı tamamen doğru" sorusunun karşılığıdır.
    Eşikler gerçek veriyle yeniden belirlenecektir.</div>""", unsafe_allow_html=True)

tab_giris, tab_cikis, tab_hareket, tab_read, tab_batch, tab_fb, tab_perf = st.tabs(
    ["Giriş", "Çıkış ve HGS", "Hareketler", "Plaka Okuma", "Toplu Test", "Doğrulama Kayıtları", "Model Performansı"])

# ------------------------------------------------------------------ Giriş / Çıkış ortak
kayit = get_kayitlar()
ZAMAN_SECENEK = ["Dosya adındaki kamera zamanı", "Şu an", "Elle gir"]


def oku_ve_dogrula(name, data, pts_elle=""):
    """Görüntüyü model ile okur, PTS okumasıyla karşılaştırır. Okuma sonucu oturumda saklanır."""
    key = hashlib.md5(name.encode() + data).hexdigest()[:16]  # PTS bilgisi dosya adında, ad da anahtara girer
    cache = st.session_state.setdefault("_okuma", {})
    if key not in cache:
        img = decode_upload(data)
        if img is None:
            return None
        meta = parse_name(name)
        res, cands = reader.read(img, return_all="raw", pts_bbox=meta["bbox"])
        cache[key] = (img, meta, res, cands)
    img, meta, res, cands = cache[key]
    pts = (meta["plate"] or pts_elle or "").replace(" ", "").upper()
    final, src, conf = fuse_decision(res, cands, pts)
    return {"key": key, "img": img, "res": res, "pts": pts, "model": res.plate or "", "nihai": final,
            "kaynak": src, "dogrulandi": src == "ortak", "kamera_zamani": kamera_zamani(meta["time"])}


def zaman_sec(prefix, okuma):
    secim = st.session_state.get(f"{prefix}_zk", ZAMAN_SECENEK[0])
    if secim == ZAMAN_SECENEK[0] and okuma["kamera_zamani"]:
        return okuma["kamera_zamani"], "kamera"
    if secim == ZAMAN_SECENEK[2]:
        t = datetime.combine(st.session_state[f"{prefix}_tarih"], st.session_state[f"{prefix}_saat"])
        return t, "elle"
    return datetime.now().replace(microsecond=0), "şu an"


def zaman_girdisi(prefix, baslik):
    secim = st.radio(baslik, ZAMAN_SECENEK, horizontal=True, key=f"{prefix}_zk")
    if secim == ZAMAN_SECENEK[2]:
        c1, c2 = st.columns(2)
        c1.date_input("Tarih", key=f"{prefix}_tarih", format="DD.MM.YYYY")
        c2.time_input("Saat", key=f"{prefix}_saat", step=60)


def okuma_ozeti(o):
    durum = ('<span class="ok">Doğrulandı: PTS ve model aynı okudu</span>' if o["dogrulandi"]
             else '<span class="bad">Doğrulanamadı: PTS ve model farklı</span>' if o["pts"]
             else '<span class="bad">PTS okuması yok</span>')
    return (plate_html(o["nihai"]) + f'<div class="muted" style="margin-top:8px">PTS: '
            f'<b>{html.escape(format_plate(o["pts"]) or "-")}</b> · Model: '
            f'<b>{html.escape(format_plate(o["model"]) or "-")}</b><br>{durum}</div>')


def adim(no, baslik, durum, detay=""):
    ikon = {"ok": "✓", "bad": "✕", "wait": "…", "off": "·"}[durum]
    return (f'<div class="step {durum}"><div class="ico">{ikon}</div><div><b>{no}. {baslik}</b>'
            f'<div class="muted">{detay}</div></div></div>')


def fis_html(r):
    satir = "".join(f'<tr><td>{k}</td><td>{v}</td></tr>' for k, v in r)
    return f'<table class="fis">{satir}</table>'


# ------------------------------------------------------------------ Giriş
with tab_giris:
    st.markdown('<div class="muted">Giriş kamerasından gelen görüntüyü yükleyin. Plaka PTS ve model tarafından '
                'aynı okunursa giriş kaydı otomatik açılır. Farklı okunursa kayıt operatör onayına düşer.</div>',
                unsafe_allow_html=True)
    zaman_girdisi("g", "Giriş zamanı")
    gfiles = st.file_uploader("Giriş kamerası görüntüsü", type=["jpg", "jpeg", "png", "bmp"],
                              accept_multiple_files=True, key="giris_up")
    for f in gfiles or []:
        data = f.getvalue()
        pkey = hashlib.md5(f.name.encode() + data).hexdigest()[:16]
        o = oku_ve_dogrula(f.name, data, st.session_state.get(f"gpts_{pkey}", ""))
        if o is None:
            st.error(f"{f.name}: görüntü okunamadı")
            continue
        with st.container(border=True):
            sol, sag = st.columns([5, 4], gap="large")
            sol.image(to_rgb(draw_result(o["img"], o["res"])), caption=f.name, width="stretch")
            with sag:
                st.markdown('<div class="sec-title">Giriş okuması</div>' + okuma_ozeti(o), unsafe_allow_html=True)
                if not o["pts"]:
                    st.text_input("Dosya adında PTS okuması yok. PTS'nin okuduğu plakayı girin",
                                  key=f"gpts_{pkey}", placeholder="34 ABC 123")
                giris_zamani, zk = zaman_sec("g", o)
                islenen = st.session_state.setdefault("_giris_islenen", {})
                if pkey in islenen:
                    st.success(islenen[pkey])
                elif o["dogrulandi"]:
                    gid, yeni = kayit.giris_ekle(o["nihai"], giris_zamani, o["pts"], o["model"], "otomatik", f.name)
                    acik = kayit.acik_giris(o["nihai"])
                    mesaj = (f"Giriş kaydı açıldı (No {gid}) · {giris_zamani:%d.%m.%Y %H:%M:%S} ({zk})" if yeni else
                             f"Bu plaka için açık giriş zaten var (No {gid}, {acik['giris_zamani'].replace('T', ' ')})")
                    islenen[pkey] = mesaj
                    st.success(mesaj)
                else:
                    st.warning("Okuma doğrulanamadı. Kayıt operatör onayı bekliyor.")
                    onay = st.text_input("Operatörün teyit ettiği plaka", value=format_plate(o["nihai"]),
                                         key=f"gonay_{pkey}")
                    if st.button("Operatör onayıyla girişi aç", key=f"gbtn_{pkey}", type="primary"):
                        p = onay.replace(" ", "").upper()
                        if not is_valid_plate(p):
                            st.error("Geçerli bir Türk plakası değil.")
                        else:
                            gid, yeni = kayit.giris_ekle(p, giris_zamani, o["pts"], o["model"], "operatör", f.name)
                            islenen[pkey] = (f"Giriş kaydı operatör onayıyla açıldı (No {gid}) · "
                                             f"{giris_zamani:%d.%m.%Y %H:%M:%S}" if yeni else
                                             f"Bu plaka için açık giriş zaten var (No {gid})")
                            st.rerun()

    acik = kayit.girisler(sadece_acik=True)
    st.markdown(f'<div class="sec-title">İçerideki araçlar ({len(acik)})</div>', unsafe_allow_html=True)
    if acik:
        st.dataframe(pd.DataFrame([{"No": a["id"], "Plaka": format_plate(a["plaka"]),
                                    "Giriş": a["giris_zamani"].replace("T", " "), "Doğrulama": a["dogrulama"]}
                                   for a in acik]), hide_index=True, width="stretch")
    else:
        st.markdown('<div class="muted">Açık giriş kaydı yok.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ Çıkış ve HGS
HGS_SENARYO = {"Başarılı": "basarili", "Bakiye yetersiz": "bakiye_yetersiz",
               "HGS etiketi yok": "etiket_yok", "Zaman aşımı": "zaman_asimi"}

with tab_cikis:
    st.markdown('<div class="muted">Çıkış kamerasından gelen görüntüyü yükleyin. Plaka doğrulanır, açık giriş '
                'kaydıyla eşleştirilir, kalma süresi ve ücret İSPARK tarifesinden hesaplanır ve tahsilat HGS '
                'üzerinden alınır. Koşullardan biri sağlanmazsa araç gişeye yönlendirilir.</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    ilce = c1.selectbox("Otopark ilçesi", sorted(ILCE_GRUP, key=lambda x: x.translate(str.maketrans("ÇĞİÖŞÜ", "CGIOSU"))),
                        index=None, placeholder="İlçe seçin", key="ilce")
    tip = c2.selectbox("Otopark tipi", ["Kapalı otopark", "Açık otopark"], key="otopark_tip")
    grup = ILCE_GRUP.get(ilce) if ilce else None
    with st.expander("Tarife ve test ayarları"):
        ucretsiz = st.number_input("Ücretsiz süre (dakika)", 0, 60, 0, step=5,
                                   help="Otoparkın uyguladığı ücretsiz kullanım süresi varsa girin.")
        senaryo = st.selectbox("HGS yanıtı (simülasyon)", list(HGS_SENARYO), key="hgs_senaryo")
        if grup:
            st.dataframe(pd.DataFrame([{"Süre": DILIM_ADLARI[i], "Ücret (TL)": d[grup]}
                                       for i, d in enumerate(OTOPARK_DILIMLERI)]), hide_index=True)
        st.caption(TARIFE_NOTU)
    if grup:
        st.markdown(f'<div class="muted">{html.escape(ilce)} · {grup}. grup · {tip} · '
                    f'Tarife: {TARIFE_DONEMI}</div>', unsafe_allow_html=True)
    zaman_girdisi("c", "Çıkış zamanı")
    cfile = st.file_uploader("Çıkış kamerası görüntüsü", type=["jpg", "jpeg", "png", "bmp"], key="cikis_up")

    if cfile and not grup:
        st.info("Ücret hesabı için önce otopark ilçesini seçin.")
    elif cfile:
        data = cfile.getvalue()
        pkey = hashlib.md5(cfile.name.encode() + data).hexdigest()[:16]
        o = oku_ve_dogrula(cfile.name, data, st.session_state.get(f"cpts_{pkey}", ""))
        if o is None:
            st.error("Görüntü okunamadı")
    if cfile and grup and o is not None:
        with st.container(border=True):
            sol, sag = st.columns([5, 4], gap="large")
            sol.image(to_rgb(draw_result(o["img"], o["res"])), caption=cfile.name, width="stretch")
            with sag:
                st.markdown('<div class="sec-title">Çıkış okuması</div>' + okuma_ozeti(o), unsafe_allow_html=True)
                if not o["pts"]:
                    st.text_input("Dosya adında PTS okuması yok. PTS'nin okuduğu plakayı girin",
                                  key=f"cpts_{pkey}", placeholder="34 ABC 123")

            plaka = o["nihai"]
            giris = kayit.acik_giris(plaka) if o["dogrulandi"] else None
            onceki = st.session_state.setdefault("_cikis", {}).get(pkey)
            if o["dogrulandi"] and onceki:  # bu çıkış zaten işlendi: aynı giriş kaydını göster
                giris = kayit.giris_getir(onceki) or giris
            cikis_zamani, zk = zaman_sec("c", o)
            adimlar, sonuc = [], None

            if not o["dogrulandi"]:
                adimlar.append(adim(1, "Plaka doğrulama", "bad", "PTS ve model aynı plakayı okumadı"))
                sonuc = ("GISE", "Okuma doğrulanamadı. Araç gişeye yönlendirildi.")
            else:
                adimlar.append(adim(1, "Plaka doğrulama", "ok", f"{format_plate(plaka)} · PTS ve model aynı"))
                if giris is None:
                    adimlar.append(adim(2, "Giriş kaydı eşleştirme", "bad", "Bu plakaya ait açık giriş kaydı yok"))
                    sonuc = ("GISE", "Açık giriş kaydı bulunamadı. Araç gişeye yönlendirildi.")
                else:
                    gz = datetime.fromisoformat(giris["giris_zamani"])
                    adimlar.append(adim(2, "Giriş kaydı eşleştirme", "ok",
                                        f"Giriş No {giris['id']} · {gz:%d.%m.%Y %H:%M:%S}"))
                    dakika = (cikis_zamani - gz).total_seconds() / 60
                    if dakika < 0:
                        adimlar.append(adim(3, "Kalma süresi", "bad",
                                            f"Çıkış zamanı ({cikis_zamani:%d.%m.%Y %H:%M}) giriş zamanından önce. "
                                            "Çıkış zamanını elle girin."))
                        sonuc = ("BEKLE", "")
                    else:
                        tutar, aciklama = ucret_hesapla(dakika, grup, ucretsiz)
                        adimlar.append(adim(3, "Kalma süresi ve ücret", "ok",
                                            f"{sure_yazi(dakika)} · {'; '.join(aciklama)} · <b>{tutar} TL</b>"))
            st.markdown("".join(adimlar), unsafe_allow_html=True)

            if sonuc and sonuc[0] == "GISE":
                st.error(sonuc[1])
                kkey = f"gise_{pkey}"
                if not st.session_state.get(kkey):
                    kayit.cikis_ekle(giris_id=giris["id"] if giris else None, plaka=plaka, pts_plaka=o["pts"],
                                     model_plaka=o["model"], cikis_zamani=cikis_zamani.isoformat(timespec="seconds"),
                                     grup=grup, otopark=f"{ilce} / {tip}", sonuc="GISE", aciklama=sonuc[1],
                                     dosya=cfile.name)
                    st.session_state[kkey] = True
            elif sonuc is None:
                islem_no = islem_no_uret(giris["id"], plaka)
                st.session_state["_cikis"][pkey] = giris["id"]
                otopark_kodu = f"G{grup}-" + ilce[:3].translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")).upper()
                istek = {"islem_no": islem_no, "plaka": plaka, "tutar": tutar, "para_birimi": "TRY",
                         "otopark_kodu": otopark_kodu, "giris_zamani": gz.isoformat(timespec="seconds"),
                         "cikis_zamani": cikis_zamani.isoformat(timespec="seconds"), "sure_dk": int(round(dakika))}
                odenmis = kayit.odenmis_cikis(islem_no)
                deneme_key = f"hgs_{islem_no}"
                if odenmis is None and tutar == 0:
                    kayit.cikis_ekle(giris_id=giris["id"], plaka=plaka, pts_plaka=o["pts"], model_plaka=o["model"],
                                     cikis_zamani=istek["cikis_zamani"], sure_dk=dakika, tutar=0, grup=grup,
                                     otopark=f"{ilce} / {tip}", islem_no=islem_no, hgs_durum="UCRETSIZ",
                                     sonuc="ODENDI", aciklama="Ücretsiz süre içinde çıkış", dosya=cfile.name)
                    odenmis = kayit.odenmis_cikis(islem_no)
                elif odenmis is None and not st.session_state.get(deneme_key):
                    st.session_state[deneme_key] = True
                    hgs = HGSSimulasyon(HGS_SENARYO[senaryo])
                    cevap, hata = None, None
                    with st.status("HGS tahsilat süreci", expanded=True) as s:
                        st.write("HGS'ye tahsilat isteği gönderiliyor")
                        st.json(istek)
                        for deneme in (1, 2):
                            try:
                                s.update(label="Ödeme alınıyor...")
                                st.write("Ödeme alınıyor..." if deneme == 1 else
                                         "Yanıt gelmedi, aynı işlem numarasıyla yeniden deneniyor")
                                cevap = hgs.tahsil_et(plaka, tutar, islem_no, otopark_kodu)
                                break
                            except HGSHatasi as e:
                                hata = str(e)
                        if cevap:
                            st.write("HGS yanıtı")
                            st.json(cevap)
                        if cevap and cevap["durum"] == "ONAY":
                            st.write("Ödeme alındı")
                            time.sleep(0.4)
                            st.write("Bariyer açıldı")
                            s.update(label=f"Ödeme alındı · {tutar} TL · bariyer açıldı", state="complete")
                        else:
                            s.update(label="HGS tahsilatı yapılamadı", state="error")
                    basarili = bool(cevap and cevap["durum"] == "ONAY")
                    kayit.cikis_ekle(giris_id=giris["id"], plaka=plaka, pts_plaka=o["pts"], model_plaka=o["model"],
                                     cikis_zamani=istek["cikis_zamani"], sure_dk=dakika, tutar=tutar, grup=grup,
                                     otopark=f"{ilce} / {tip}", islem_no=islem_no,
                                     hgs_durum=cevap["durum"] if cevap else "YANIT_YOK",
                                     hgs_referans=(cevap or {}).get("hgs_referans"),
                                     sonuc="ODENDI" if basarili else "GISE",
                                     aciklama=(cevap or {}).get("mesaj") or hata, dosya=cfile.name)
                    if basarili:
                        odenmis = kayit.odenmis_cikis(islem_no)
                    else:
                        st.session_state[f"hgs_hata_{islem_no}"] = (cevap or {}).get("mesaj") or hata

                if odenmis is not None:
                    st.markdown(adim(4, "HGS tahsilat", "ok",
                                     f"Ödeme alındı · Ref {odenmis['hgs_referans'] or '-'} · Bariyer açıldı"),
                                unsafe_allow_html=True)
                    st.markdown('<div class="sec-title">Çıkış fişi</div>' + fis_html([
                        ("Plaka", format_plate(plaka)), ("Otopark", f"{html.escape(ilce)} · {tip} · {grup}. grup"),
                        ("Giriş", f"{gz:%d.%m.%Y %H:%M:%S}"), ("Çıkış", f"{cikis_zamani:%d.%m.%Y %H:%M:%S}"),
                        ("Kalma süresi", sure_yazi(dakika)), ("Ücret", f"<b>{odenmis['tutar']:.0f} TL</b>"),
                        ("Ödeme", "HGS" if odenmis["hgs_durum"] != "UCRETSIZ" else "Ücretsiz süre"),
                        ("İşlem no", islem_no), ("HGS referans", odenmis["hgs_referans"] or "-")]),
                        unsafe_allow_html=True)
                else:
                    neden = st.session_state.get(f"hgs_hata_{islem_no}", "")
                    st.markdown(adim(4, "HGS tahsilat", "bad", html.escape(neden)), unsafe_allow_html=True)
                    st.error("HGS tahsilatı yapılamadı. Araç gişeye yönlendirildi (kart veya nakit ödeme).")
                    if st.button("HGS'yi yeniden dene", key=f"tekrar_{islem_no}"):
                        st.session_state.pop(deneme_key, None)
                        st.rerun()

# ------------------------------------------------------------------ Hareketler
with tab_hareket:
    cik = kayit.cikislar()
    tum = kayit.girisler()
    odenen = [c for c in cik if c["sonuc"] == "ODENDI"]
    gise = [c for c in cik if c["sonuc"] == "GISE"]
    k = st.columns(4)
    k[0].markdown(kpi("Giriş", len(tum), f"{sum(1 for g in tum if g['durum'] == 'ACIK')} araç içeride"),
                  unsafe_allow_html=True)
    k[1].markdown(kpi("Otomatik çıkış", len(odenen), "HGS ile tahsil edildi"), unsafe_allow_html=True)
    k[2].markdown(kpi("Gişeye yönlenen", len(gise), "operatör gerektirdi"), unsafe_allow_html=True)
    k[3].markdown(kpi("HGS tahsilatı", f"{sum(c['tutar'] or 0 for c in odenen):,.0f} TL".replace(",", "."),
                      f"otomatik oran %{100 * len(odenen) / max(1, len(odenen) + len(gise)):.0f}"),
                  unsafe_allow_html=True)
    st.markdown('<div class="sec-title">Çıkış işlemleri</div>', unsafe_allow_html=True)
    if cik:
        st.dataframe(pd.DataFrame([{
            "Zaman": c["cikis_zamani"].replace("T", " ") if c["cikis_zamani"] else "",
            "Plaka": format_plate(c["plaka"]), "Süre": sure_yazi(c["sure_dk"]) if c["sure_dk"] is not None else "",
            "Tutar (TL)": c["tutar"], "Sonuç": {"ODENDI": "HGS ile ödendi", "GISE": "Gişeye yönlendirildi"}[c["sonuc"]],
            "Açıklama": c["aciklama"] or "", "İşlem no": c["islem_no"] or "", "HGS ref": c["hgs_referans"] or "",
        } for c in cik]), hide_index=True, width="stretch")
    else:
        st.markdown('<div class="muted">Henüz çıkış işlemi yok.</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-title">Giriş kayıtları</div>', unsafe_allow_html=True)
    if tum:
        st.dataframe(pd.DataFrame([{"No": g["id"], "Plaka": format_plate(g["plaka"]),
                                    "Giriş": g["giris_zamani"].replace("T", " "), "Doğrulama": g["dogrulama"],
                                    "Durum": "İçeride" if g["durum"] == "ACIK" else "Çıktı"} for g in tum]),
                     hide_index=True, width="stretch")
    if st.button("Tüm hareket kayıtlarını sil"):
        kayit.temizle()
        for k_ in [k_ for k_ in st.session_state if k_.startswith(("hgs_", "gise_", "_giris_islenen", "_cikis"))]:
            del st.session_state[k_]
        st.rerun()

# ------------------------------------------------------------------ 1) Okuma
with tab_read:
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
        final, src, conf = fuse_decision(res, cands, meta["plate"])
        res.model_plate, res.pts_plate, res.source = res.plate, meta["plate"] or "", src
        if src == "pts" and final != res.plate:
            res.plate, res.confidence = final, conf
            alts = [(final, 0.0)] + [a for a in alts if a[0] != final]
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
                st.markdown(confidence_html(s), unsafe_allow_html=True)
                if getattr(res, "pts_plate", ""):
                    kaynak = {"ortak": "Model ve PTS aynı okudu", "pts": "PTS okuması seçildi (görüntüyle uyumlu)",
                              "model": "Model okuması seçildi"}[res.source]
                    st.markdown(f'<div class="muted">PTS: {html.escape(format_plate(res.pts_plate))} · '
                                f'Model: {html.escape(format_plate(res.model_plate) or "-")} · {kaynak}</div>',
                                unsafe_allow_html=True)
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
with tab_batch:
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
with tab_fb:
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
with tab_perf:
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
