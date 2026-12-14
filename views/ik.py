from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

from core import db, ust_bant, giris_gerekli, kullanici, geri_bildirim_kutusu
from uygulama_listesi import UYGULAMALAR, uygulama_butonu

ust_bant()
st.markdown('<div class="bolum">İnsan Kaynakları İşlemleri</div>', unsafe_allow_html=True)

if giris_gerekli():
    k = kullanici()
    con = db()
    kullanilan = con.execute(
        "SELECT COALESCE(SUM(gun),0) FROM izinler WHERE personel=? AND tur='Yıllık İzin' "
        "AND durum!='Reddedildi'", (k["ad"],)).fetchone()[0]
    hak = 14.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Yıllık izin hakkı", f"{hak:g} gün")
    m2.metric("Kullanılan / talep edilen", f"{kullanilan:g} gün")
    m3.metric("Kalan", f"{hak - kullanilan:g} gün")
    m4.metric("Son bordro", "Kasım 2026")

    t1, t2, t3 = st.tabs(["İzin talebi", "Taleplerim", "Personel rehberi"])

    with t1:
        with st.form("izin", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            tur = c1.selectbox("İzin türü", ["Yıllık İzin", "Mazeret İzni", "Ücretsiz İzin",
                                             "Babalık İzni", "Evlilik İzni"])
            bas = c2.date_input("Başlangıç", date.today() + timedelta(days=1), format="DD.MM.YYYY")
            bit = c3.date_input("Bitiş", date.today() + timedelta(days=1), format="DD.MM.YYYY")
            aciklama = st.text_input("Açıklama / vekil", placeholder="Örn. yerime Ahmet Bey bakacak")
            if st.form_submit_button("Talebi gönder"):
                if bit < bas:
                    st.error("Bitiş tarihi başlangıçtan önce olamaz.")
                else:
                    gun = sum(1 for i in range((bit - bas).days + 1)
                              if (bas + timedelta(days=i)).weekday() < 5)
                    con.execute("INSERT INTO izinler (personel,tur,baslangic,bitis,gun,aciklama,tarih) "
                                "VALUES (?,?,?,?,?,?,?)",
                                (k["ad"], tur, bas.isoformat(), bit.isoformat(), gun, aciklama,
                                 datetime.now().strftime("%Y-%m-%d %H:%M")))
                    con.commit()
                    st.success(f"{gun} iş günlük talebiniz yöneticinizin onayına gönderildi.")

    with t2:
        df = pd.read_sql("SELECT tur AS 'Tür', baslangic AS 'Başlangıç', bitis AS 'Bitiş', gun AS 'Gün', "
                         "durum AS 'Durum', tarih AS 'Talep tarihi' FROM izinler WHERE personel=? "
                         "ORDER BY id DESC", con, params=(k["ad"],))
        if df.empty:
            st.caption("Henüz izin talebiniz yok.")
        else:
            st.dataframe(df, hide_index=True, use_container_width=True)

    with t3:
        rehber = pd.DataFrame([
            ["Ayşe Demir", "İnsan Kaynakları", "İK Uzmanı", "1204"],
            ["Murat Kaya", "Saha Operasyon", "Bölge Sorumlusu", "2310"],
            ["Selin Aydın", "Bilgi Sistemleri", "Yazılım Uzmanı", "1502"],
            ["Elif Yıldız", "Mali İşler", "Muhasebe Uzmanı", "1108"],
            ["Hakan Arslan", "Saha Operasyon", "Otopark Şefi", "2316"],
            ["Zeynep Koç", "Müşteri Hizmetleri", "Müşteri Temsilcisi", "1900"],
            ["Burak Şahin", "Satın Alma", "Satın Alma Uzmanı", "1402"],
            ["Deniz Öztürk", "Hukuk", "Avukat", "1301"],
        ], columns=["Ad Soyad", "Birim", "Unvan", "Dahili"])
        ara = st.text_input("Kişi ya da birim ara")
        if ara:
            m = rehber.apply(lambda r: ara.lower() in " ".join(r).lower(), axis=1)
            rehber = rehber[m]
        st.dataframe(rehber, hide_index=True, use_container_width=True)
        st.caption("Örnek kayıtlardır.")
    con.close()

    st.markdown('<div class="bolum" style="margin-top:14px">İK Sistemleri</div>', unsafe_allow_html=True)
    c1, c2, _ = st.columns([1, 1, 2])
    with c1:
        uygulama_butonu(next(u for u in UYGULAMALAR if u["ad"] == "İK Portalı"),
                        etiket="İK Portalı / Bordro", key="ik_portal", genis=True)
    with c2:
        if st.button("Eğitimlerim", use_container_width=True):
            st.toast("Eğitim sistemi bağlantısı test sürümünde tanımlı değil.")

geri_bildirim_kutusu("İK İşlemleri")
