import streamlit as st

from core import ust_bant, geri_bildirim_kutusu
from uygulama_listesi import UYGULAMALAR, uygulama_butonu

ust_bant()
st.markdown('<div class="bolum">Kurumsal Uygulamalar</div>', unsafe_allow_html=True)
st.caption("Kurumsal hesabınızla bir kez giriş yaptığınızda aşağıdaki uygulamalara "
           "tekrar şifre girmeden geçebilirsiniz (tek oturum açma).")
ara = st.text_input("Uygulama ara", placeholder="Örn. bordro, Jira, rapor…")
for g in sorted({u["grup"] for u in UYGULAMALAR}):
    liste = [u for u in UYGULAMALAR if u["grup"] == g and
             (not ara or ara.lower() in (u["ad"] + u["aciklama"]).lower())]
    if not liste:
        continue
    st.markdown(f"**{g}**")
    cols = st.columns(3)
    for i, u in enumerate(liste):
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(f"**{u['ad']}**  \n<span style='font-size:13px;color:#666'>"
                            f"{u['aciklama']}</span>", unsafe_allow_html=True)
                uygulama_butonu(u, key=f"ac_{u['ad']}")
geri_bildirim_kutusu("Uygulamalar")
