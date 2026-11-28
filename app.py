"""İSPARK Plaka Tanıma — Streamlit arayüzü

Çalıştırma:  streamlit run app.py
"""
import hashlib
import json
import random
from datetime import datetime

import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st


def _restore_layout():
    """Dosyalar GitHub'a klasörsüz (hepsi kökte) yüklendiyse klasör yapısını yeniden kurar."""
    root = Path(__file__).resolve().parent
    if (root / "plaka" / "config.py").exists() or not (root / "config.py").exists():
        return
    (root / "plaka").mkdir(exist_ok=True)
    for f in ("__init__.py", "config.py", "pipeline.py", "synth.py", "train.py"):
        if (root / f).exists():
            shutil.copy(root / f, root / "plaka" / f)
    (root / "plaka" / "__init__.py").touch()
    (root / "fonts" / "field").mkdir(parents=True, exist_ok=True)
    for f in list(root.glob("*.ttf")) + list(root.glob("*.otf")):
        field = f.name.startswith(("Carlito", "GilliusADF"))
        shutil.copy(f, root / "fonts" / ("field" if field else "") / f.name)
    if (root / "model.joblib").exists() and not (root / "models" / "v001").exists():
        (root / "models" / "v001").mkdir(parents=True)
        shutil.copy(root / "model.joblib", root / "models" / "v001" / "model.joblib")
        if (root / "meta.json").exists():
            shutil.copy(root / "meta.json", root / "models" / "v001" / "meta.json")
        (root / "models" / "current.txt").write_text("v001")


_restore_layout()

from plaka.config import AUTO_RETRAIN_EVERY, FEEDBACK_DIR, MODELS_DIR, SYNTH_DIR
from plaka.pipeline import draw_result, draw_segments, format_plate, is_valid_plate
from plaka.train import (append_feedback, current_version, list_versions,
                         load_feedback, load_reader, load_synthetic, train)

st.set_page_config(page_title="İSPARK Plaka Tanıma", page_icon="🚗", layout="wide")


# ------------------------------------------------------------------ yardımcılar
@st.cache_resource(show_spinner="Model yükleniyor...")
def get_reader(version):
    reader, _ = load_reader(version)
    return reader


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_upload(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def pending_feedback_count():
    fb = load_feedback()
    vs = list_versions()
    last_used = max((v.get("n_feedback_total", 0) for v in vs), default=0)
    return len(fb), max(0, len(fb) - last_used)


def save_feedback(key, img_bytes, img, result, true_plate, correct):
    FEEDBACK_DIR.joinpath("images").mkdir(parents=True, exist_ok=True)
    fname = f"{key}.jpg"
    cv2.imwrite(str(FEEDBACK_DIR / "images" / fname), img)
    append_feedback({
        "file": fname,
        "true_plate": true_plate,
        "predicted": result.plate,
        "correct": str(bool(correct)),
        "model_version": current_version(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "quad": json.dumps(result.quad.round(1).tolist()) if result.quad is not None else "",
    })


def run_training():
    with st.status("Model yeniden eğitiliyor (sentetik + geri bildirim verisi)...", expanded=True) as s:
        meta = train(log=st.write)
        get_reader.clear()
        s.update(label=f"Eğitim tamamlandı: {meta['version']}"
                       + (" (aktif)" if meta["promoted"] else " (aktif edilmedi)"), state="complete")
    return meta


# ------------------------------------------------------------------ ilk kurulum
if not (SYNTH_DIR / "labels.csv").exists():
    # Repoya veri klasörü yüklenmediyse (ör. Streamlit Cloud) aynı veriyi otomatik üret
    from plaka.synth import generate
    with st.spinner("İlk açılış: 1000 sentetik plaka görüntüsü üretiliyor (yaklaşık 1 dk)..."):
        generate(1000, seed=42)
if current_version() is None:
    st.info("Henüz eğitilmiş model yok. İlk eğitim birkaç dakika sürer.")
    if st.button("İlk modeli eğit", type="primary"):
        run_training()
        st.rerun()
    st.stop()

version = current_version()
try:
    reader = get_reader(version)
except Exception as e:  # farklı scikit-learn sürümüyle kaydedilmiş model vb.
    st.error(f"Model yüklenemedi ({e}). Bu bilgisayarda yeniden eğitmeniz gerekiyor.")
    if st.button("Modeli bu bilgisayarda yeniden eğit", type="primary"):
        (MODELS_DIR / "current.txt").unlink(missing_ok=True)
        run_training()
        st.rerun()
    st.stop()

# ------------------------------------------------------------------ yan panel
with st.sidebar:
    st.header("🚗 Plaka Tanıma")
    total_fb, pending = pending_feedback_count()
    vs = list_versions()
    cur_meta = next((v for v in vs if v["version"] == version), {})
    st.metric("Aktif model", version)
    c1, c2 = st.columns(2)
    c1.metric("Geri bildirim", total_fb)
    c2.metric("Eğitimde olmayan", pending)
    if cur_meta:
        st.caption(f"Sentetik test doğruluğu: **{cur_meta['synthetic_test']['plate_acc']:.1%}**")
    auto = st.toggle(f"Her {AUTO_RETRAIN_EVERY} yeni etikette otomatik eğit", value=True)
    if st.button("🔁 Modeli şimdi yeniden eğit", width="stretch", disabled=pending == 0):
        run_training()
        st.rerun()
    if pending == 0:
        st.caption("Yeni geri bildirim gelince yeniden eğitim açılır.")

tab_read, tab_fb, tab_hist = st.tabs(["📷 Plaka Oku", "🗂️ Geri Bildirimler", "📈 Model Gelişimi"])

# ------------------------------------------------------------------ 1) Okuma
with tab_read:
    st.subheader("Fotoğraf yükleyin")
    col_u, col_s = st.columns([3, 1])
    files = col_u.file_uploader("PTS kamera görüntüsü veya plaka kırpımı (birden fazla seçilebilir)",
                                type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True)
    if col_s.button("🎲 Sentetik test görüntüsüyle dene"):
        p, plate, _ = random.choice(load_synthetic("test"))
        st.session_state["demo"] = (p.name, p.read_bytes())

    inputs = [(f.name, f.getvalue()) for f in (files or [])]
    if not inputs and "demo" in st.session_state:
        inputs = [st.session_state["demo"]]

    for name, data in inputs:
        key = hashlib.md5(data).hexdigest()[:16]
        img = decode_upload(data)
        if img is None:
            st.error(f"{name}: görüntü okunamadı")
            continue
        res, alts = reader.read(img, return_all=True)
        st.divider()
        left, right = st.columns([3, 2])
        left.image(to_rgb(draw_result(img, res)), caption=name, width="stretch")
        with right:
            if res.plate:
                st.markdown(f"### Okunan plaka: `{format_plate(res.plate)}`")
                st.progress(min(1.0, res.confidence), text=f"Güven: {res.confidence:.0%}")
            else:
                st.markdown("### Plaka okunamadı")
            if res.plate_img is not None:
                st.image(to_rgb(draw_segments(res.plate_img, res.segments)),
                         caption="Düzeltilmiş plaka + karakter kesitleri", width="stretch")
            if res.char_conf:
                st.caption("Karakter güvenleri: " + "  ".join(
                    f"{c}:{p:.0%}" for c, p in zip(res.plate, res.char_conf)))
            if len(alts) > 1:
                st.caption("Alternatif okumalar: " + ", ".join(format_plate(a) for a, _ in alts[1:4]))

            done = st.session_state.get(f"done_{key}")
            if done:
                st.success(f"Kaydedildi: {done}")
                continue
            st.markdown("**Okuma doğru mu?**")
            b1, b2 = st.columns(2)
            if b1.button("✅ True — doğru", key=f"t_{key}", disabled=not res.plate, width="stretch"):
                save_feedback(key, data, img, res, res.plate, True)
                st.session_state[f"done_{key}"] = f"{format_plate(res.plate)} (doğru)"
                st.rerun()
            if b2.button("❌ False — yanlış", key=f"f_{key}", width="stretch"):
                st.session_state[f"wrong_{key}"] = True
            if st.session_state.get(f"wrong_{key}"):
                options = [format_plate(a) for a, _ in alts[1:4]]
                pick = st.radio("Doğrusu alternatiflerden biri mi?", options + ["Hiçbiri — elle gireceğim"],
                                key=f"r_{key}") if options else "Hiçbiri — elle gireceğim"
                manual = st.text_input("Doğru plaka (ör. 34 ABC 123)", key=f"m_{key}",
                                       value="" if pick.startswith("Hiçbiri") else pick)
                if st.button("Kaydet", key=f"s_{key}", type="primary"):
                    tp = manual.replace(" ", "").upper()
                    if not is_valid_plate(tp):
                        st.error("Geçerli bir Türk plakası değil (il kodu 01-81 + 1-3 harf + 2-5 rakam).")
                    else:
                        save_feedback(key, data, img, res, tp, False)
                        st.session_state[f"done_{key}"] = f"{format_plate(tp)} (düzeltildi)"
                        st.rerun()

    # otomatik yeniden eğitim
    _, pending_now = pending_feedback_count()
    if auto and pending_now >= AUTO_RETRAIN_EVERY:
        st.info(f"{pending_now} yeni etiket birikti — otomatik yeniden eğitim başlıyor.")
        run_training()
        st.rerun()

# ------------------------------------------------------------------ 2) Geri bildirimler
with tab_fb:
    fb = load_feedback()
    if not fb:
        st.info("Henüz geri bildirim yok. 'Plaka Oku' sekmesinde fotoğraf yükleyip True/False işaretleyin.")
    else:
        df = pd.DataFrame(fb)
        df["correct"] = df["correct"] == "True"
        c1, c2, c3 = st.columns(3)
        c1.metric("Toplam etiket", len(df))
        c2.metric("Canlı doğruluk (tüm zamanlar)", f"{df['correct'].mean():.1%}")
        last = df.tail(20)
        c3.metric("Son 20 görüntüde doğruluk", f"{last['correct'].mean():.1%}")
        st.caption("Canlı doğruluk, modelin daha önce görmediği fotoğraflarda kullanıcı işaretlerinden hesaplanır "
                   "— gerçek saha performansının en dürüst ölçüsüdür.")
        by_v = df.groupby("model_version")["correct"].agg(["mean", "count"]).rename(
            columns={"mean": "doğruluk", "count": "görüntü"})
        st.dataframe(by_v.style.format({"doğruluk": "{:.1%}"}), width="stretch")
        st.dataframe(df[["timestamp", "file", "predicted", "true_plate", "correct", "model_version"]]
                     .iloc[::-1], width="stretch", hide_index=True)

# ------------------------------------------------------------------ 3) Model gelişimi
with tab_hist:
    vs = list_versions()
    fb = pd.DataFrame(load_feedback())
    rows = []
    for v in vs:
        live = None
        if len(fb):
            sub = fb[fb["model_version"] == v["version"]]
            live = (sub["correct"] == "True").mean() if len(sub) else None
        rows.append({
            "versiyon": v["version"], "tarih": v["trained_at"],
            "sentetik test": v["synthetic_test"]["plate_acc"],
            "canlı doğruluk": live,
            "kullanılan geri bildirim": f"{v['n_feedback_used']}/{v['n_feedback_total']}",
            "aktif": "✅" if v["version"] == version else ("" if v["promoted"] else "reddedildi"),
        })
    hist = pd.DataFrame(rows)
    if len(hist):
        st.line_chart(hist.set_index("versiyon")[["sentetik test", "canlı doğruluk"]])
        st.dataframe(hist.style.format({"sentetik test": "{:.1%}", "canlı doğruluk": lambda x: "-" if pd.isna(x) else f"{x:.1%}"}),
                     width="stretch", hide_index=True)
        sel = st.selectbox("Başka bir versiyona dön (rollback)", [v["version"] for v in vs][::-1])
        if st.button("Bu versiyonu aktif yap") and sel != version:
            (MODELS_DIR / "current.txt").write_text(sel)
            get_reader.clear()
            st.rerun()
