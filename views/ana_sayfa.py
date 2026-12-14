import html
from datetime import date

import streamlit as st

from core import (db, ust_bant, haber_bandi, hava_durumu, WMO, GUNLER, geri_bildirim_kutusu)
from uygulama_listesi import UYGULAMALAR, uygulama_butonu

ust_bant()
haber_bandi()

sol, sag = st.columns([2.2, 1], gap="large")

with sol:
    st.markdown('<div class="bolum">Duyurular</div>', unsafe_allow_html=True)
    con = db()
    kategoriler = ["Tümü"] + [r[0] for r in con.execute("SELECT DISTINCT kategori FROM duyurular")]
    secim = st.radio("Kategori", kategoriler, horizontal=True, label_visibility="collapsed")
    sql = "SELECT * FROM duyurular"
    params = ()
    if secim != "Tümü":
        sql += " WHERE kategori=?"
        params = (secim,)
    sql += " ORDER BY onemli DESC, id DESC"
    for d in con.execute(sql, params):
        sinif = "kart onemli" if d["onemli"] else "kart"
        rozet = '<span class="rozet" style="color:#C62828">Önemli</span>' if d["onemli"] else ""
        st.markdown(
            f'<div class="{sinif}"><h4>{html.escape(d["baslik"])}</h4>'
            f'<div>{html.escape(d["metin"])}</div>'
            f'<div class="alt">{rozet}<span class="rozet">{html.escape(d["kategori"])}</span>'
            f'{html.escape(d["yazan"])} · {d["tarih"]}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="bolum">Son Paylaşımlar</div>', unsafe_allow_html=True)
    for p in con.execute("SELECT * FROM paylasimlar ORDER BY id DESC LIMIT 3"):
        st.markdown(
            f'<div class="kart"><b>{html.escape(p["yazan"])}</b> '
            f'<span style="color:#777;font-size:12px">· {html.escape(p["birim"])}</span>'
            f'<div style="margin-top:4px">{html.escape(p["metin"])}</div>'
            f'<div class="alt">{p["begeni"]} beğeni · {p["tarih"]}</div></div>', unsafe_allow_html=True)
    con.close()
    st.page_link("views/paylasimlar.py", label="Tüm paylaşımlar →")

with sag:
    st.markdown('<div class="bolum">İstanbul Hava Durumu</div>', unsafe_allow_html=True)
    h = hava_durumu()
    if h:
        c = h["current"]
        st.markdown(
            f'<div class="hava"><div class="derece">{round(c["temperature_2m"])}°C</div>'
            f'<div>{WMO.get(c["weather_code"], "")}</div>'
            f'<div style="font-size:12px;color:#666">Nem %{c["relative_humidity_2m"]} · '
            f'Rüzgâr {round(c["wind_speed_10m"])} km/s</div></div>', unsafe_allow_html=True)
        g = h["daily"]
        cols = st.columns(3)
        for i, col in enumerate(cols, start=1):
            gun = date.fromisoformat(g["time"][i])
            col.markdown(
                f'<div style="text-align:center;font-size:12.5px;padding-top:6px">'
                f'<b>{GUNLER[gun.weekday()][:3]}</b><br>{WMO.get(g["weather_code"][i], "")}<br>'
                f'{round(g["temperature_2m_max"][i])}° / {round(g["temperature_2m_min"][i])}°</div>',
                unsafe_allow_html=True)
    else:
        st.caption("Hava durumu bilgisine şu an ulaşılamıyor.")

    st.markdown('<div class="bolum" style="margin-top:18px">Hızlı Erişim</div>', unsafe_allow_html=True)
    for u in UYGULAMALAR[:6]:
        uygulama_butonu(u, etiket=u["ad"], key=f"hizli_{u['ad']}", genis=True)

    st.markdown('<div class="bolum" style="margin-top:18px">Bu Hafta</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="kart" style="font-size:13.5px">'
        '<b>Doğum günleri</b><br>Elif Yıldız (Mali İşler) · Hakan Arslan (Saha Operasyon)<br><br>'
        '<b>Aramıza katılanlar</b><br>Zeynep Koç — Müşteri Hizmetleri<br><br>'
        '<b>Yemek menüsü (bugün)</b><br>Mercimek çorbası, orman kebabı, pirinç pilavı, ayran'
        '</div>', unsafe_allow_html=True)

geri_bildirim_kutusu("Ana Sayfa")
