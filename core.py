"""Ortak yardımcılar: veritabanı, stil, üst bant, hava durumu, haber bandı."""
import sqlite3
import html
from datetime import datetime, date
from pathlib import Path

import requests
import streamlit as st

BASE = Path(__file__).parent
DB_PATH = BASE / "intranet.db"
LOGO_PATH = BASE / "assets" / "ispark_logo.png"

# Kurumsal renkler — gerekirse kurumsal kimlik kılavuzundaki kodlarla değiştirin
LACIVERT = "#0B3C74"
SARI = "#F5B400"
ACIK_GRI = "#F3F5F8"

# ---------------------------------------------------------------------------
# Veritabanı (SQLite — test amaçlı; uygulama yeniden başlarsa sıfırlanabilir)
# ---------------------------------------------------------------------------

def db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    con = db()
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS duyurular (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            baslik TEXT, metin TEXT, kategori TEXT, onemli INTEGER DEFAULT 0,
            yazan TEXT, tarih TEXT);
        CREATE TABLE IF NOT EXISTS paylasimlar (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            yazan TEXT, birim TEXT, metin TEXT, begeni INTEGER DEFAULT 0, tarih TEXT);
        CREATE TABLE IF NOT EXISTS yorumlar (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            paylasim_id INTEGER, yazan TEXT, metin TEXT, tarih TEXT);
        CREATE TABLE IF NOT EXISTS oneriler (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tur TEXT, konu TEXT, birim TEXT, metin TEXT, gonderen TEXT,
            anonim INTEGER, durum TEXT DEFAULT 'Alındı', tarih TEXT);
        CREATE TABLE IF NOT EXISTS izinler (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            personel TEXT, tur TEXT, baslangic TEXT, bitis TEXT, gun REAL,
            aciklama TEXT, durum TEXT DEFAULT 'Onay Bekliyor', tarih TEXT);
        CREATE TABLE IF NOT EXISTS geri_bildirim (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sayfa TEXT, puan INTEGER, metin TEXT, gonderen TEXT, tarih TEXT);
        """
    )
    if con.execute("SELECT COUNT(*) FROM duyurular").fetchone()[0] == 0:
        _ornek_veri(con)
    con.commit()
    con.close()


def _ornek_veri(con):
    simdi = datetime.now().strftime("%Y-%m-%d %H:%M")
    duyurular = [
        ("Yılsonu sayım çalışması hakkında",
         "Tüm otopark birimlerinde yılsonu demirbaş sayımı 22-26 Aralık tarihleri arasında yapılacaktır. "
         "Birim sorumlularının sayım listelerini Satın Alma Müdürlüğü'nden teslim almaları rica olunur.",
         "Genel", 1, "İnsan Kaynakları"),
        ("Yeni yıl servis saatleri",
         "31 Aralık günü personel servisleri 16:00'da hareket edecektir. 1 Ocak resmi tatildir.",
         "İdari İşler", 0, "İdari İşler"),
        ("Bilgi güvenliği farkındalık eğitimi",
         "Zorunlu bilgi güvenliği e-eğitimi Ocak ayı sonuna kadar tamamlanmalıdır. "
         "Eğitim linki İK Portalı > Eğitimlerim menüsündedir.",
         "Bilgi Sistemleri", 1, "Bilgi Sistemleri Müdürlüğü"),
        ("Kan bağışı kampanyası",
         "Kızılay ile birlikte 18 Aralık Perşembe günü Genel Müdürlük otoparkında kan bağışı aracı bulunacaktır.",
         "Sosyal", 0, "Kurumsal İletişim"),
    ]
    for b, m, k, o, y in duyurular:
        con.execute("INSERT INTO duyurular (baslik,metin,kategori,onemli,yazan,tarih) VALUES (?,?,?,?,?,?)",
                    (b, m, k, o, y, simdi))
    paylasimlar = [
        ("Ayşe Demir", "İnsan Kaynakları",
         "Ekim-Kasım dönemi iç eğitim programına katılan tüm arkadaşlara teşekkürler. Sertifikalar bu hafta dağıtılacak."),
        ("Murat Kaya", "Saha Operasyon",
         "Yenikapı otoparkında bu sabah ziyaretçi yoğunluğu çok yüksekti, ekip arkadaşlarımın eline sağlık."),
        ("Selin Aydın", "Bilgi Sistemleri",
         "Yeni intranet test sürümü yayında. Gördüğünüz eksikleri sayfanın altındaki geri bildirim alanından iletebilirsiniz."),
    ]
    for y, b, m in paylasimlar:
        con.execute("INSERT INTO paylasimlar (yazan,birim,metin,begeni,tarih) VALUES (?,?,?,?,?)",
                    (y, b, m, 3, simdi))


# ---------------------------------------------------------------------------
# Stil ve sayfa iskeleti
# ---------------------------------------------------------------------------

CSS = f"""
<style>
  .block-container {{ padding-top: 1.2rem; max-width: 1250px; }}
  [data-testid="stSidebar"] {{ background: {LACIVERT}; }}
  [data-testid="stSidebar"] * {{ color: #fff !important; }}
  [data-testid="stSidebar"] input {{ color: #222 !important; }}
  [data-testid="stSidebar"] [data-baseweb="select"] * {{ color: #222 !important; }}
  [data-testid="stSidebar"] button {{ border-color: rgba(255,255,255,.5); }}
  [data-testid="stSidebar"] button p {{ color: {LACIVERT} !important; }}
  .ust-bant {{ display:flex; align-items:center; justify-content:space-between;
      border-bottom: 3px solid {SARI}; padding: 4px 0 10px 0; margin-bottom: 6px; }}
  .ust-bant .marka {{ font-size: 22px; font-weight: 700; color: {LACIVERT}; letter-spacing:.3px; }}
  .ust-bant .marka span {{ color: #555; font-weight: 400; font-size: 15px; margin-left: 8px; }}
  .ust-bant .sag {{ font-size: 13px; color: #555; text-align:right; }}
  .bant {{ background: {LACIVERT}; color:#fff; overflow:hidden; white-space:nowrap;
      border-radius: 4px; margin: 4px 0 16px 0; display:flex; align-items:center; }}
  .bant .etiket {{ background:{SARI}; color:{LACIVERT}; font-weight:700; padding:7px 12px;
      font-size:13px; flex: 0 0 auto; z-index:2; }}
  .bant .kayan {{ display:inline-block; padding-left:100%; animation: kay 90s linear infinite;
      font-size:13.5px; }}
  .bant .kayan a {{ color:#fff; text-decoration:none; margin-right:42px; }}
  .bant .kayan a:hover {{ text-decoration:underline; }}
  .bant:hover .kayan {{ animation-play-state: paused; }}
  @keyframes kay {{ 0% {{ transform: translateX(0); }} 100% {{ transform: translateX(-100%); }} }}
  .kart {{ background:#fff; border:1px solid #dde2ea; border-radius:6px; padding:12px 14px;
      margin-bottom:10px; }}
  .kart h4 {{ margin:0 0 4px 0; font-size:15.5px; color:{LACIVERT}; }}
  .kart .alt {{ font-size:12px; color:#777; margin-top:6px; }}
  .onemli {{ border-left: 4px solid #C62828; }}
  .rozet {{ display:inline-block; font-size:11px; padding:1px 7px; border-radius:3px;
      background:{ACIK_GRI}; color:#445; border:1px solid #d5dae2; margin-right:6px; }}
  .bolum {{ font-size:13px; font-weight:700; color:{LACIVERT}; text-transform:uppercase;
      letter-spacing:.5px; border-bottom:1px solid #dde2ea; padding-bottom:4px; margin:6px 0 10px 0; }}
  .hava {{ background:{ACIK_GRI}; border:1px solid #dde2ea; border-radius:6px; padding:10px 14px; }}
  .hava .derece {{ font-size:30px; font-weight:700; color:{LACIVERT}; }}
  .test-uyari {{ background:#FFF8E1; border:1px solid #F5D36B; color:#6b5200; font-size:12.5px;
      padding:6px 10px; border-radius:4px; margin-bottom:8px; }}
  footer {{ visibility:hidden; }}
</style>
"""

GUNLER = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
AYLAR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos",
         "Eylül", "Ekim", "Kasım", "Aralık"]


def tarih_tr(d: date | None = None) -> str:
    d = d or date.today()
    return f"{d.day} {AYLAR[d.month-1]} {d.year}, {GUNLER[d.weekday()]}"


def kullanici():
    return st.session_state.get("kullanici")


def ust_bant():
    st.markdown(CSS, unsafe_allow_html=True)
    k = kullanici()
    sag = f"{html.escape(k['ad'])} · {html.escape(k['birim'])}<br>{tarih_tr()}" if k else tarih_tr()
    c1, c2 = st.columns([1, 9]) if LOGO_PATH.exists() else (None, st.container())
    if c1 is not None:
        c1.image(str(LOGO_PATH), width=70)
    with c2:
        st.markdown(
            f'<div class="ust-bant"><div class="marka">İSPARK<span>Kurumsal Portal</span></div>'
            f'<div class="sag">{sag}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="test-uyari">Test sürümü — ekranlardaki kişi ve kayıtlar örnek veridir. '
                'Gerçek kişisel veri girmeyiniz.</div>', unsafe_allow_html=True)


def giris_gerekli() -> bool:
    if kullanici():
        return True
    st.info("Bu sayfayı kullanmak için soldaki menüden giriş yapınız.")
    return False


# ---------------------------------------------------------------------------
# Hava durumu (Open-Meteo, anahtar gerektirmez)
# ---------------------------------------------------------------------------

WMO = {0: "Açık", 1: "Az bulutlu", 2: "Parçalı bulutlu", 3: "Kapalı", 45: "Sisli", 48: "Kırağılı sis",
       51: "Hafif çisenti", 53: "Çisenti", 55: "Yoğun çisenti", 61: "Hafif yağmur", 63: "Yağmurlu",
       65: "Kuvvetli yağmur", 71: "Hafif kar", 73: "Karlı", 75: "Yoğun kar", 80: "Sağanak",
       81: "Kuvvetli sağanak", 82: "Şiddetli sağanak", 95: "Gök gürültülü", 96: "Dolu", 99: "Dolu"}


@st.cache_data(ttl=1800, show_spinner=False)
def hava_durumu():
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": 41.01, "longitude": 28.98, "timezone": "Europe/Istanbul",
                    "current": "temperature_2m,weather_code,wind_speed_10m,relative_humidity_2m",
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min", "forecast_days": 4},
            timeout=6)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Haber bandı (RSS)
# ---------------------------------------------------------------------------

RSS_KAYNAKLARI = [
    "https://www.trthaber.com/manset_articles.rss",
    "https://www.aa.com.tr/tr/rss/default?cat=guncel",
]

ORNEK_HABERLER = [
    ("İBB ulaşım yatırımlarında yeni dönem", "#"),
    ("İstanbul'da hafta sonu hava sıcaklıkları düşüyor", "#"),
    ("Akıllı şehir uygulamalarına yoğun ilgi", "#"),
    ("Toplu taşımada yeni hat düzenlemesi", "#"),
]


@st.cache_data(ttl=900, show_spinner=False)
def haberler(adet: int = 12):
    try:
        import feedparser
    except ImportError:
        return ORNEK_HABERLER, False
    sonuc = []
    for url in RSS_KAYNAKLARI:
        try:
            r = requests.get(url, timeout=6, headers={"User-Agent": "Mozilla/5.0"})
            f = feedparser.parse(r.content)
            for e in f.entries[: adet // len(RSS_KAYNAKLARI) + 2]:
                sonuc.append((e.get("title", "").strip(), e.get("link", "#")))
        except Exception:
            continue
    if not sonuc:
        return ORNEK_HABERLER, False
    return sonuc[:adet], True


def haber_bandi():
    liste, canli = haberler()
    linkler = "".join(
        f'<a href="{html.escape(l)}" target="_blank">• {html.escape(t)}</a>' for t, l in liste)
    st.markdown(
        f'<div class="bant"><div class="etiket">GÜNDEM</div>'
        f'<div style="overflow:hidden;flex:1"><div class="kayan">{linkler}</div></div></div>',
        unsafe_allow_html=True)


def geri_bildirim_kutusu(sayfa: str):
    """Her sayfanın altında test geri bildirimi."""
    st.divider()
    with st.expander("Bu ekranla ilgili görüşünüz (test geri bildirimi)"):
        with st.form(f"gb_{sayfa}", clear_on_submit=True):
            puan = st.radio("Ekranı nasıl buldunuz?", [1, 2, 3, 4, 5], index=3, horizontal=True,
                            format_func=lambda x: "★" * x)
            metin = st.text_area("Eksik, hatalı ya da eklenmesini istediğiniz bir şey var mı?")
            if st.form_submit_button("Gönder"):
                k = kullanici()
                con = db()
                con.execute("INSERT INTO geri_bildirim (sayfa,puan,metin,gonderen,tarih) VALUES (?,?,?,?,?)",
                            (sayfa, puan, metin, k["ad"] if k else "Misafir",
                             datetime.now().strftime("%Y-%m-%d %H:%M")))
                con.commit()
                con.close()
                st.success("Teşekkürler, geri bildiriminiz kaydedildi.")
