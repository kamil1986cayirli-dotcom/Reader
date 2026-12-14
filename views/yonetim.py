import hmac
from datetime import datetime

import pandas as pd
import streamlit as st

from core import db, ust_bant

ust_bant()
st.markdown('<div class="bolum">Yönetim (İK / Kurumsal İletişim)</div>', unsafe_allow_html=True)


def _sifre():
    try:
        return st.secrets["ADMIN_PASSWORD"]
    except Exception:
        return None


if not st.session_state.get("yonetici"):
    if _sifre() is None:
        st.warning("Yönetici şifresi tanımlı değil. Streamlit Cloud > Settings > Secrets alanına "
                   "`ADMIN_PASSWORD = \"...\"` ekleyiniz.")
        st.stop()
    s = st.text_input("Yönetici şifresi", type="password")
    if s:
        if hmac.compare_digest(s, _sifre()):
            st.session_state["yonetici"] = True
            st.rerun()
        else:
            st.error("Şifre hatalı.")
    st.stop()

con = db()
t1, t2, t3, t4 = st.tabs(["Duyuru ekle", "Öneri / şikâyetler", "İzin talepleri", "Test geri bildirimleri"])

with t1:
    with st.form("duyuru", clear_on_submit=True):
        baslik = st.text_input("Başlık")
        metin = st.text_area("Metin")
        c1, c2, c3 = st.columns(3)
        kat = c1.selectbox("Kategori", ["Genel", "İnsan Kaynakları", "İdari İşler", "Bilgi Sistemleri", "Sosyal"])
        yazan = c2.text_input("Yayınlayan birim", "İnsan Kaynakları")
        onemli = c3.checkbox("Önemli olarak işaretle")
        if st.form_submit_button("Yayınla") and baslik.strip():
            con.execute("INSERT INTO duyurular (baslik,metin,kategori,onemli,yazan,tarih) VALUES (?,?,?,?,?,?)",
                        (baslik, metin, kat, int(onemli), yazan, datetime.now().strftime("%Y-%m-%d %H:%M")))
            con.commit()
            st.success("Duyuru ana sayfada yayınlandı.")
    duy = pd.read_sql("SELECT id, baslik, kategori, tarih FROM duyurular ORDER BY id DESC", con)
    sil = st.selectbox("Duyuru kaldır", ["—"] + [f"{r.id} · {r.baslik}" for r in duy.itertuples()])
    if sil != "—" and st.button("Seçili duyuruyu kaldır"):
        con.execute("DELETE FROM duyurular WHERE id=?", (int(sil.split(" · ")[0]),))
        con.commit()
        st.rerun()


def durum_tablosu(tablo, sutunlar, durumlar, anahtar):
    df = pd.read_sql(f"SELECT * FROM {tablo} ORDER BY id DESC", con)
    if tablo == "oneriler" and not df.empty:
        df.loc[df["anonim"] == 1, "gonderen"] = "(anonim)"
    if df.empty:
        st.caption("Kayıt yok.")
        return
    duz = st.data_editor(
        df[sutunlar], hide_index=True, use_container_width=True, key=anahtar,
        disabled=[c for c in sutunlar if c != "durum"],
        column_config={"durum": st.column_config.SelectboxColumn("durum", options=durumlar)})
    if st.button("Durumları kaydet", key=f"k_{anahtar}"):
        for r in duz.itertuples():
            con.execute(f"UPDATE {tablo} SET durum=? WHERE id=?", (r.durum, r.id))
        con.commit()
        st.success("Kaydedildi.")
    st.download_button("Excel için CSV indir", df.to_csv(index=False).encode("utf-8-sig"),
                       f"{tablo}.csv", "text/csv", key=f"d_{anahtar}")


with t2:
    durum_tablosu("oneriler", ["id", "tur", "konu", "birim", "metin", "gonderen", "durum", "tarih"],
                  ["Alındı", "İnceleniyor", "Çözüldü", "Kapatıldı"], "oneri_ed")
with t3:
    durum_tablosu("izinler", ["id", "personel", "tur", "baslangic", "bitis", "gun", "aciklama", "durum", "tarih"],
                  ["Onay Bekliyor", "Onaylandı", "Reddedildi"], "izin_ed")
with t4:
    gb = pd.read_sql("SELECT sayfa, puan, metin, gonderen, tarih FROM geri_bildirim ORDER BY id DESC", con)
    if gb.empty:
        st.caption("Henüz geri bildirim yok.")
    else:
        c1, c2 = st.columns(2)
        c1.metric("Geri bildirim sayısı", len(gb))
        c2.metric("Ortalama puan", f"{gb['puan'].mean():.1f} / 5")
        st.dataframe(gb, hide_index=True, use_container_width=True)
        st.download_button("CSV indir", gb.to_csv(index=False).encode("utf-8-sig"), "geri_bildirim.csv")
con.close()
