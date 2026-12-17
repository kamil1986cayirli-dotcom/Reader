"""Otopark giriş / çıkış kayıtları, İSPARK tarifesi ve HGS tahsilat arayüzü.

Çıkışta otomatik tahsilat kuralı:
  1) Çıkış plakası PTS ve model tarafından aynı okunmuş olmalı (doğrulanmış okuma).
  2) Bu plakaya ait açık bir giriş kaydı bulunmalı.
  3) Ücret tarifeden hesaplanır, HGS'ye tek bir işlem numarasıyla tahsilat isteği gider.
Bu koşullardan biri sağlanmazsa araç gişeye yönlendirilir.

HGS tarafı şimdilik HGSSimulasyon sınıfıyla taklit ediliyor. Canlı entegrasyonda aynı
arayüzü (tahsil_et) uygulayan bir istemci yazılıp devreye alınması yeterli.
"""
import hashlib
import json
import os
import math
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

def _simdi():
    return datetime.now(ZoneInfo("Europe/Istanbul")).replace(tzinfo=None, microsecond=0)


# ------------------------------------------------------------------ tarife
# Kaynak: basında yayımlanan İSPARK 2026 tarifesi (1 Ocak 2026'dan itibaren geçerli).
# Canlıya almadan önce İSPARK'ın resmi tarife tablosuyla teyit edilmeli.
TARIFE_DONEMI = "1 Ocak 2026"
TARIFE_NOTU = ("Basında yayımlanan 1 Ocak 2026 tarifesi kullanılmıştır; "
               "canlı kullanım öncesinde resmi tarifeyle teyit edilmelidir.")

# Kapalı ve açık otoparklar, (üst sınır saat, G1, G2, G3, G4) TL
OTOPARK_DILIMLERI = [
    (1, 200, 140, 110, 80),
    (2, 240, 180, 140, 90),
    (4, 300, 230, 170, 110),
    (8, 380, 280, 220, 140),
    (12, 450, 370, 260, 210),
    (24, 550, 450, 370, 260),
]
DILIM_ADLARI = ["0-1 saat", "1-2 saat", "2-4 saat", "4-8 saat", "8-12 saat", "12-24 saat"]

ILCE_GRUPLARI = {
    1: ["Fatih (Tarihi Yarımada)", "Kadıköy (Rıhtım)"],
    2: ["Beşiktaş", "Beyoğlu", "Şişli", "Üsküdar"],
    3: ["Ataşehir", "Bakırköy", "Bahçelievler", "Bayrampaşa", "Beykoz", "Eyüpsultan", "Güngören", "Kağıthane",
        "Kartal", "Maltepe", "Pendik", "Sarıyer", "Tuzla", "Ümraniye", "Zeytinburnu"],
    4: ["Adalar", "Arnavutköy", "Avcılar", "Bağcılar", "Başakşehir", "Beylikdüzü", "Büyükçekmece", "Çatalca",
        "Çekmeköy", "Esenler", "Esenyurt", "Gaziosmanpaşa", "Küçükçekmece", "Sancaktepe", "Silivri", "Sultanbeyli",
        "Sultangazi", "Şile"],
}
ILCE_GRUP = {ilce: g for g, ilceler in ILCE_GRUPLARI.items() for ilce in ilceler}

_TR_UST = str.maketrans("abcçdefgğhıijklmnoöprsştuüvyz", "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZ")


def _ust(t):
    return t.translate(_TR_UST).upper()


# İBB açık veri ilçe yazımı -> tarife tablosundaki ilçe adı
_ILCE_ADI = {_ust(i.split(" (")[0]): i for i in ILCE_GRUP}
_ILCE_ADI.update({"EYÜP": "Eyüpsultan", "KADIKÖY": "Kadıköy"})


def otopark_listesi(yol: Path):
    """İBB açık veri İSPARK otopark listesinden bariyerli (kapalı / açık) otoparklar.
    Her kayda tarife grubu eklenir. Grup belirsizse 'grup_varsayim' True olur."""
    if not Path(yol).exists():
        return []
    liste = []
    for p in json.loads(Path(yol).read_text(encoding="utf-8")):
        ilce = _ILCE_ADI.get(_ust(p["district"]), p["district"].title())
        varsayim = False
        if ilce == "Kadıköy":  # tabloda yalnızca Kadıköy Rıhtım 1. grup; diğerleri için resmi grup teyit edilmeli
            grup, varsayim = (1, False) if "RIHTIM" in _ust(p["parkName"]) else (2, True)
        else:
            grup = ILCE_GRUP.get(ilce)
            if grup is None:
                grup, varsayim = 4, True
        liste.append({
            "id": p["parkID"], "ad": " ".join(p["parkName"].split()), "ilce": ilce.split(" (")[0],
            "tip": "Kapalı otopark" if p["parkType"].startswith("KAPALI") else "Açık otopark",
            "kapasite": p["capacity"], "calisma": p["workHours"], "ucretsiz_dk": int(p["freeTime"] or 0),
            "grup": grup, "grup_varsayim": varsayim, "lat": p["lat"], "lng": p["lng"],
        })
    return sorted(liste, key=lambda x: _ust(x["ad"]))


def ucret_hesapla(dakika, grup, ucretsiz_dk=0):
    """Kalma süresine göre otopark ücreti. 24 saati aşan her tam gün için günlük (12-24 saat) ücret,
    kalan süre için ilgili dilim uygulanır. Dönüş: (tutar, açıklama satırları)."""
    if ucretsiz_dk and dakika <= ucretsiz_dk:
        return 0, [f"{ucretsiz_dk} dakikalık ücretsiz süre içinde"]
    gun, kalan = divmod(int(math.ceil(dakika)), 24 * 60)
    gunluk = OTOPARK_DILIMLERI[-1][grup]
    tutar, satirlar = 0, []
    if gun:
        tutar += gun * gunluk
        satirlar.append(f"{gun} gün x {gunluk} TL (12-24 saat dilimi)")
    if kalan or not gun:
        saat = kalan / 60
        for i, dilim in enumerate(OTOPARK_DILIMLERI):
            if saat <= dilim[0]:
                tutar += dilim[grup]
                satirlar.append(f"{DILIM_ADLARI[i]} dilimi: {dilim[grup]} TL")
                break
    return tutar, satirlar


def sure_yazi(dakika):
    dakika = int(round(dakika))
    g, kalan = divmod(dakika, 24 * 60)
    s, d = divmod(kalan, 60)
    parca = ([f"{g} gün"] if g else []) + ([f"{s} sa"] if s else []) + [f"{d} dk"]
    return " ".join(parca)


def kamera_zamani(ptszaman):
    """PTS dosya adındaki GGAAYYYYSSDDSS alanını datetime'a çevirir, yoksa None."""
    try:
        return datetime.strptime(ptszaman, "%d%m%Y%H%M%S")
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ HGS
class HGSHatasi(Exception):
    pass


class HGSSimulasyon:
    """HGS tahsilat servisinin taklidi. Canlı istemci de aynı imzayla tahsil_et() sunmalı.
    senaryo: 'basarili' | 'bakiye_yetersiz' | 'etiket_yok' | 'zaman_asimi'"""

    def __init__(self, senaryo="basarili", gecikme=0.8):
        self.senaryo = senaryo
        self.gecikme = gecikme

    def tahsil_et(self, plaka, tutar, islem_no, otopark_kodu):
        time.sleep(self.gecikme)
        if self.senaryo == "zaman_asimi":
            raise HGSHatasi("HGS servisi 10 sn içinde yanıt vermedi")
        cevap = {"islem_no": islem_no, "plaka": plaka, "tutar": tutar, "otopark_kodu": otopark_kodu,
                 "zaman": _simdi().isoformat(timespec="seconds")}
        if self.senaryo == "etiket_yok":
            cevap.update(durum="RED", kod="E101", mesaj="Plakaya tanımlı aktif HGS etiketi bulunamadı")
        elif self.senaryo == "bakiye_yetersiz":
            cevap.update(durum="RED", kod="E201", mesaj="HGS hesabında yeterli bakiye yok")
        else:
            cevap.update(durum="ONAY", kod="0000", mesaj="Tahsilat başarılı",
                         hgs_referans="HGS" + uuid.uuid4().hex[:10].upper())
        return cevap


class HGSServisi:
    """Canlı HGS tahsilat istemcisi.

    Uç nokta, kimlik doğrulama ve alan adları HGS hizmet sağlayıcısının entegrasyon dokümanına göre
    düzenlenmelidir. Uygulamanın beklediği sözleşme şudur: tahsil_et() bir sözlük döndürür;
    'durum' alanı 'ONAY' ise ödeme alınmıştır, 'hgs_referans' ve 'mesaj' alanları kayda yazılır.
    Yanıt gelmezse HGSHatasi fırlatılır; aynı islem_no ile tekrar denenir (HGS tarafı mükerrer
    işlem numarasını tekrar çekmemelidir).
    """

    def __init__(self, url, anahtar, zaman_asimi=10):
        self.url = url.rstrip("/")
        self.anahtar = anahtar
        self.zaman_asimi = zaman_asimi

    def tahsil_et(self, plaka, tutar, islem_no, otopark_kodu):
        import urllib.error
        import urllib.request
        govde = json.dumps({"islemNo": islem_no, "plaka": plaka, "tutar": tutar, "paraBirimi": "TRY",
                            "otoparkKodu": otopark_kodu}).encode()
        istek = urllib.request.Request(f"{self.url}/tahsilat", data=govde, method="POST",
                                       headers={"Content-Type": "application/json",
                                                "Authorization": f"Bearer {self.anahtar}"})
        try:
            with urllib.request.urlopen(istek, timeout=self.zaman_asimi) as y:
                ham = json.loads(y.read())
        except (urllib.error.URLError, TimeoutError) as e:
            raise HGSHatasi(f"HGS servisine ulaşılamadı: {e}") from e
        return {"islem_no": islem_no, "plaka": plaka, "tutar": tutar, "otopark_kodu": otopark_kodu,
                "durum": "ONAY" if ham.get("basarili") else "RED", "kod": ham.get("kod"),
                "mesaj": ham.get("mesaj"), "hgs_referans": ham.get("referansNo"),
                "zaman": _simdi().isoformat(timespec="seconds")}


def hgs_istemcisi(senaryo="basarili"):
    """HGS_MOD=canli ise canlı istemci (HGS_URL, HGS_ANAHTAR), aksi halde simülasyon."""
    if os.environ.get("HGS_MOD", "simulasyon") == "canli":
        return HGSServisi(os.environ["HGS_URL"], os.environ.get("HGS_ANAHTAR", ""),
                          int(os.environ.get("HGS_ZAMAN_ASIMI", "10")))
    return HGSSimulasyon(senaryo)


def hgs_canli_mi():
    return os.environ.get("HGS_MOD", "simulasyon") == "canli"


def plaka_farki(a, b):
    """İki plaka arasındaki düzenleme uzaklığı (karakter değişimi, eksik veya fazla karakter)."""
    onceki = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        simdiki = [i]
        for j, cb in enumerate(b, 1):
            simdiki.append(min(onceki[j] + 1, simdiki[j - 1] + 1, onceki[j - 1] + (ca != cb)))
        onceki = simdiki
    return onceki[-1]


def _desen_eslesmesi(desen, plaka):
    """Kısmi okuma deseninin ('?' bilinmeyen) plakayla sıralı eşleşen bilinen karakter sayısı (LCS)."""
    n, m = len(desen), len(plaka)
    t = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a = desen[i - 1]
            esit = t[i - 1][j - 1] + (a != "?") if (a == "?" or a == plaka[j - 1]) else -1
            t[i][j] = max(t[i - 1][j], t[i][j - 1], esit)
    return t[n][m]


def kismi_eslestir(desenler, acik_plakalar, en_az=4, en_cok=5):
    """Plakanın bir kısmı okunabildiğinde açık giriş kayıtları içinde uyanları bulur.

    desenler: '34KJ?' gibi kısmi okumalar ('?' emin olunmayan karakter). Bir kayıt, desenin bilinen
    karakterlerinden en az en_az tanesi aynı sırayla plakada geçiyorsa ve il kodu tutuyorsa aday olur.
    En çok karakteri tutan kayıtlar döner (eşitlikte hepsi, en fazla en_cok).
    """
    puan = {}
    for d in desenler:
        bilinen = sum(c != "?" for c in d)
        if bilinen < en_az:
            continue
        izin = 0 if bilinen < 6 else 1   # uzun okumada bir karakter hatası tolere edilir
        for p in acik_plakalar:
            if d[:2].isdigit() and p[:2] != d[:2]:
                continue
            k = _desen_eslesmesi(d, p)
            if k >= en_az and bilinen - k <= izin:
                puan[p] = max(puan.get(p, 0), k)
    if not puan:
        return []
    en_iyi = max(puan.values())
    return sorted(p for p, k in puan.items() if k == en_iyi)[:en_cok]


def giris_eslestir(pts, model, alternatifler, acik_plakalar, derin="", kismi=()):
    """Çıkış okumasını içerideki araçlarla eşleştirir.

    Okumalar: PTS, klasik model ve (varsa) derin model.
    Dönüş: (durum, adaylar)
      'kesin'  en az iki okuma aynı plakayı verdi ve bu plakanın açık giriş kaydı var
      'teyit'  okumalar farklı, ama bunlardan yalnızca biri açık bir giriş kaydıyla birebir eşleşiyor
               (giriş kaydı da girişte doğrulandığı için bu eşleşme kabul edilir)
      'benzer' birebir eşleşme yok; bir karakter farkla eşleşen kayıt(lar) var, operatör onayı gerekir
      'kismi'  plaka tam okunamadı; görünen kısmı (kismi desenleri) uyan kayıt(lar) var, operatör onayı gerekir
      'yok'    eşleşen kayıt yok
    adaylar: eşleşen giriş plakaları
    """
    acik = set(acik_plakalar)
    tum = [p for p in (pts, model, derin) if p]
    okunan = list(dict.fromkeys(tum))
    for p in okunan:
        if tum.count(p) >= 2 and p in acik:
            return "kesin", [p]
    birebir = [p for p in okunan if p in acik]
    if len(okunan) >= 2 and len(birebir) == 1:
        return "teyit", birebir
    if len(birebir) >= 2:  # okumalar farklı araçlara denk geliyor: karar operatörün
        return "benzer", birebir
    if len(okunan) == 1 and birebir:  # tek sistem okudu (ör. PTS okuyamadı)
        return "benzer", birebir
    bakilan = list(dict.fromkeys(okunan + [p for p in alternatifler if p]))
    benzer = sorted({g for g in acik for p in bakilan if plaka_farki(p, g) == 1 or p == g})
    if benzer:
        return "benzer", benzer
    uyan = kismi_eslestir([k for k in kismi if k], acik)
    return ("kismi", uyan) if uyan else ("yok", [])


def islem_no_uret(giris_id, plaka):
    """Aynı giriş için her denemede aynı numara: HGS tarafında mükerrer çekimi engeller."""
    return "ISP-" + hashlib.sha1(f"{giris_id}|{plaka}".encode()).hexdigest()[:12].upper()


# ------------------------------------------------------------------ kayıtlar
class Kayitlar:
    def __init__(self, yol: Path):
        yol.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(yol), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS giris (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plaka TEXT NOT NULL, giris_zamani TEXT NOT NULL, pts_plaka TEXT, model_plaka TEXT,
            dogrulama TEXT, dosya TEXT, durum TEXT NOT NULL DEFAULT 'ACIK', olusturma TEXT);
        CREATE TABLE IF NOT EXISTS cikis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            giris_id INTEGER, plaka TEXT, pts_plaka TEXT, model_plaka TEXT, cikis_zamani TEXT,
            sure_dk REAL, tutar REAL, grup INTEGER, otopark TEXT, islem_no TEXT, hgs_durum TEXT,
            hgs_referans TEXT, sonuc TEXT, aciklama TEXT, dosya TEXT, olusturma TEXT);
        CREATE TABLE IF NOT EXISTS ayar (anahtar TEXT PRIMARY KEY, deger TEXT);
        """)
        for kolon in ("hgs_istek", "hgs_cevap", "arac_tipi", "arac_tipi_tahmin", "arac_tipi_kaynak"):  # önceki sürümle oluşmuş veritabanları için
            try:
                self.db.execute(f"ALTER TABLE cikis ADD COLUMN {kolon} TEXT")
            except sqlite3.OperationalError:
                pass
        self.db.commit()

    def ayarlar(self, varsayilan):
        kayitli = {r["anahtar"]: json.loads(r["deger"]) for r in self.db.execute("SELECT * FROM ayar")}
        return {**varsayilan, **{k: v for k, v in kayitli.items() if k in varsayilan}}

    def ayar_yaz(self, **k):
        self.db.executemany("INSERT OR REPLACE INTO ayar VALUES (?, ?)",
                            [(a, json.dumps(d, ensure_ascii=False)) for a, d in k.items()])
        self.db.commit()

    def giris_ekle(self, plaka, zaman, pts, model, dogrulama, dosya):
        acik = self.acik_giris(plaka)
        if acik:
            return acik["id"], False
        cur = self.db.execute(
            "INSERT INTO giris (plaka, giris_zamani, pts_plaka, model_plaka, dogrulama, dosya, olusturma) "
            "VALUES (?,?,?,?,?,?,?)",
            (plaka, zaman.isoformat(timespec="seconds"), pts, model, dogrulama, dosya,
             _simdi().isoformat(timespec="seconds")))
        self.db.commit()
        return cur.lastrowid, True

    def acik_plakalar(self):
        return [r["plaka"] for r in self.db.execute("SELECT plaka FROM giris WHERE durum='ACIK'")]

    def acik_giris(self, plaka):
        return self.db.execute("SELECT * FROM giris WHERE plaka=? AND durum='ACIK' ORDER BY id DESC LIMIT 1",
                               (plaka,)).fetchone()

    def giris_getir(self, giris_id):
        return self.db.execute("SELECT * FROM giris WHERE id=?", (giris_id,)).fetchone()

    def cikis_ekle(self, **k):
        for a in ("hgs_istek", "hgs_cevap"):
            if isinstance(k.get(a), dict):
                k[a] = json.dumps(k[a], ensure_ascii=False)
        k.setdefault("olusturma", _simdi().isoformat(timespec="seconds"))
        alanlar = ",".join(k)
        self.db.execute(f"INSERT INTO cikis ({alanlar}) VALUES ({','.join('?' * len(k))})", tuple(k.values()))
        if k.get("sonuc") == "ODENDI" and k.get("giris_id"):
            self.db.execute("UPDATE giris SET durum='KAPALI' WHERE id=?", (k["giris_id"],))
        self.db.commit()

    def arac_tipi_yaz(self, plaka, dosya, tip, tahmin, kaynak):
        """Bu çıkış görüntüsüne ait en son çıkış kaydına araç tipini yazar."""
        r = self.db.execute("SELECT id FROM cikis WHERE plaka=? AND dosya=? ORDER BY id DESC LIMIT 1",
                            (plaka, dosya)).fetchone()
        if r:
            self.db.execute("UPDATE cikis SET arac_tipi=?, arac_tipi_tahmin=?, arac_tipi_kaynak=? WHERE id=?",
                            (tip, tahmin, kaynak, r["id"]))
            self.db.commit()

    def son_cikis(self, islem_no):
        return self.db.execute("SELECT * FROM cikis WHERE islem_no=? ORDER BY id DESC LIMIT 1", (islem_no,)).fetchone()

    def odenmis_cikis(self, islem_no):
        return self.db.execute("SELECT * FROM cikis WHERE islem_no=? AND sonuc='ODENDI'", (islem_no,)).fetchone()

    def girisler(self, sadece_acik=False):
        q = "SELECT * FROM giris" + (" WHERE durum='ACIK'" if sadece_acik else "") + " ORDER BY id DESC"
        return [dict(r) for r in self.db.execute(q)]

    def cikislar(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM cikis ORDER BY id DESC")]

    def temizle(self):
        self.db.executescript("DELETE FROM giris; DELETE FROM cikis;")
        self.db.commit()
