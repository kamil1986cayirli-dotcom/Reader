"""İSPARK Plaka Tanıma — Streamlit arayüzü

Çalıştırma:  streamlit run app.py
"""
import hashlib
import html
import json
import random
import shutil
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
    for f in ("__init__.py", "config.py", "pipeline.py", "synth.py", "train.py", "realistic.py", "realdata.py", "batch.py", "train_real.py", "detector.py", "loc_eval.py", "square.py"):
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
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ yardımcılar
@st.cache_resource(show_spinner="Model yükleniyor...")
def get_reader(version):
    reader, _ = load_reader(version)
    return reader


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

tab_read, tab_batch, tab_fb, tab_perf = st.tabs(["Plaka Okuma", "Toplu Test", "Doğrulama Kayıtları", "Model Performansı"])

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
