import html
from datetime import datetime

import streamlit as st

from core import db, ust_bant, kullanici, geri_bildirim_kutusu

ust_bant()
st.markdown('<div class="bolum">Çalışan Paylaşımları</div>', unsafe_allow_html=True)

k = kullanici()
if k:
    with st.form("yeni_paylasim", clear_on_submit=True):
        metin = st.text_area("Ne paylaşmak istersiniz?", max_chars=600,
                             placeholder="Bir başarı, teşekkür, etkinlik ya da bilgi…")
        if st.form_submit_button("Paylaş") and metin.strip():
            con = db()
            con.execute("INSERT INTO paylasimlar (yazan,birim,metin,tarih) VALUES (?,?,?,?)",
                        (k["ad"], k["birim"], metin.strip(), datetime.now().strftime("%Y-%m-%d %H:%M")))
            con.commit()
            con.close()
            st.rerun()
else:
    st.info("Paylaşım yapmak ve yorum yazmak için soldaki menüden giriş yapınız.")

con = db()
for p in con.execute("SELECT * FROM paylasimlar ORDER BY id DESC").fetchall():
    with st.container(border=True):
        st.markdown(f'**{html.escape(p["yazan"])}** '
                    f'<span style="color:#777;font-size:12px">· {html.escape(p["birim"])} · {p["tarih"]}</span>',
                    unsafe_allow_html=True)
        st.write(p["metin"])
        yorumlar = con.execute("SELECT * FROM yorumlar WHERE paylasim_id=? ORDER BY id",
                               (p["id"],)).fetchall()
        c1, c2 = st.columns([1, 6])
        begendi = f"beg_{p['id']}" in st.session_state
        if c1.button(f"👍 {p['begeni']}", key=f"b_{p['id']}", disabled=begendi or not k):
            con.execute("UPDATE paylasimlar SET begeni=begeni+1 WHERE id=?", (p["id"],))
            con.commit()
            st.session_state[f"beg_{p['id']}"] = True
            st.rerun()
        c2.caption(f"{len(yorumlar)} yorum")
        for y in yorumlar:
            st.markdown(f'<div style="font-size:13.5px;margin-left:12px;border-left:2px solid #dde2ea;'
                        f'padding-left:8px"><b>{html.escape(y["yazan"])}</b>: {html.escape(y["metin"])}</div>',
                        unsafe_allow_html=True)
        if k:
            with st.form(f"yorum_{p['id']}", clear_on_submit=True, border=False):
                cc1, cc2 = st.columns([5, 1])
                ym = cc1.text_input("Yorum", label_visibility="collapsed", placeholder="Yorum yazın…")
                if cc2.form_submit_button("Gönder") and ym.strip():
                    con.execute("INSERT INTO yorumlar (paylasim_id,yazan,metin,tarih) VALUES (?,?,?,?)",
                                (p["id"], k["ad"], ym.strip(), datetime.now().strftime("%Y-%m-%d %H:%M")))
                    con.commit()
                    st.rerun()
con.close()

geri_bildirim_kutusu("Paylaşımlar")
