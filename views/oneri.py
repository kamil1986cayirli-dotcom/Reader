from datetime import datetime

import pandas as pd
import streamlit as st

from core import db, ust_bant, kullanici, geri_bildirim_kutusu

ust_bant()
st.markdown('<div class="bolum">Öneri / Şikâyet</div>', unsafe_allow_html=True)
st.caption("İletiniz ilgili birime yönlendirilir. İsterseniz adınızı paylaşmadan gönderebilirsiniz.")

k = kullanici()
with st.form("oneri", clear_on_submit=True):
    c1, c2 = st.columns(2)
    tur = c1.radio("Tür", ["Öneri", "Şikâyet", "Teşekkür"], horizontal=True)
    birim = c2.selectbox("İlgili birim", ["Genel", "İnsan Kaynakları", "Bilgi Sistemleri", "İdari İşler",
                                          "Saha Operasyon", "Yemekhane", "Servis / Ulaşım", "İSG"])
    konu = st.text_input("Konu")
    metin = st.text_area("Açıklama", height=140)
    anonim = st.checkbox("Adım görünmesin (anonim)", value=not k)
    if st.form_submit_button("Gönder"):
        if not konu.strip() or not metin.strip():
            st.error("Konu ve açıklama boş bırakılamaz.")
        else:
            con = db()
            cur = con.execute(
                "INSERT INTO oneriler (tur,konu,birim,metin,gonderen,anonim,tarih) VALUES (?,?,?,?,?,?,?)",
                (tur, konu.strip(), birim, metin.strip(), k["ad"] if k else "Misafir", int(anonim),
                 datetime.now().strftime("%Y-%m-%d %H:%M")))
            con.commit()
            con.close()
            st.success(f"İletiniz alındı. Takip numarası: **ÖŞ-{cur.lastrowid:05d}**")

if k:
    con = db()
    df = pd.read_sql("SELECT 'ÖŞ-' || printf('%05d', id) AS 'No', tur AS 'Tür', konu AS 'Konu', "
                     "birim AS 'Birim', durum AS 'Durum', tarih AS 'Tarih' FROM oneriler "
                     "WHERE gonderen=? ORDER BY id DESC", con, params=(k["ad"],))
    con.close()
    if not df.empty:
        st.markdown("**Gönderdiklerim**")
        st.dataframe(df, hide_index=True, use_container_width=True)

geri_bildirim_kutusu("Öneri-Şikâyet")
