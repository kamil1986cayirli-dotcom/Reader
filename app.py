import streamlit as st

from core import init_db, kullanici

st.set_page_config(page_title="İSPARK Kurumsal Portal", page_icon="🅿️", layout="wide")
init_db()

BIRIMLER = ["Bilgi Sistemleri", "İnsan Kaynakları", "Saha Operasyon", "Mali İşler", "Satın Alma",
            "Hukuk", "Kurumsal İletişim", "İdari İşler", "Müşteri Hizmetleri", "Diğer"]

with st.sidebar:
    st.markdown("### İSPARK Portal")
    k = kullanici()
    if k:
        st.markdown(f"**{k['ad']}**  \n{k['birim']}")
        if st.button("Çıkış yap", use_container_width=True):
            st.session_state.pop("kullanici", None)
            st.rerun()
    else:
        with st.form("giris"):
            st.caption("Test girişi (gerçek sistemde kurumsal hesap / SSO ile açılacak)")
            ad = st.text_input("Ad Soyad")
            birim = st.selectbox("Birim", BIRIMLER)
            if st.form_submit_button("Giriş", use_container_width=True) and ad.strip():
                st.session_state["kullanici"] = {"ad": ad.strip(), "birim": birim}
                st.rerun()

sayfalar = [
    st.Page("views/ana_sayfa.py", title="Ana Sayfa", default=True),
    st.Page("views/paylasimlar.py", title="Çalışan Paylaşımları"),
    st.Page("views/uygulamalar.py", title="Uygulamalar"),
    st.Page("views/ik.py", title="İK İşlemleri"),
    st.Page("views/oneri.py", title="Öneri / Şikâyet"),
    st.Page("views/yonetim.py", title="Yönetim"),
]
st.navigation(sayfalar).run()
