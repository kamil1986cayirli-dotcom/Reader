"""İSPARK otopark listesi: il / ilçe / otopark seçim alanlarını gerçek veriyle besler.

Kaynak: İBB Açık Veri Portalı - İSPARK Otopark Listesi Web Servisi
        https://api.ibb.gov.tr/ispark/Park  (kimlik doğrulama gerektirmez)

api.ibb.gov.tr yalnızca Türkiye'deki ağlardan yanıt verir. Streamlit Cloud gibi yurt dışı
sunucularda canlı çağrı zaman aşımına düşer; bu durumda repodaki data/ispark_otoparklar.json
anlık görüntüsü kullanılır. O da yoksa ilçe listesi tarife tablosundan gelir, otopark seçimi
boş kalır ve uygulama eskisi gibi çalışmaya devam eder.

Anlık görüntüyü güncellemek için Türkiye'deki bir makinede repo kökünde:
    python otopark_listesi.py
"""
import json
from pathlib import Path

import requests

API_URL = "https://api.ibb.gov.tr/ispark/Park"
IL = "İstanbul"  # İSPARK yalnızca İstanbul'da hizmet veriyor
_KOK = Path(__file__).resolve().parent
# Modül çalışma anında plaka/ klasörüne kopyalanır; veri dosyası her zaman repo kökündeki data/ altındadır
_REPO = _KOK if (_KOK / "app.py").exists() else _KOK.parent
ANLIK_GORUNTU = _REPO / "data" / "ispark_otoparklar.json"

_TR = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
# Servisteki eski veya farklı yazılan ilçe adları
_TAKMA_AD = {"EYUP": "EYUPSULTAN"}


def _katla(metin):
    """Türkçe karakterleri sadeleştirip büyük harfe çevirir; eşleştirme için kullanılır."""
    s = (metin or "").replace("i̇", "i").translate(_TR).upper()
    s = "".join(ch for ch in s if ch.isalpha())
    return _TAKMA_AD.get(s, s)


def _servisten_cek(zaman_asimi=8):
    r = requests.get(API_URL, timeout=zaman_asimi)
    r.raise_for_status()
    return r.json()


def _tip_cevir(park_tipi):
    """Servisteki park tipini uygulamadaki tarife tipine çevirir; bilinmiyorsa None."""
    t = _katla(park_tipi)
    if "KAPALI" in t:
        return "Kapalı otopark"
    if "ACIK" in t:
        return "Açık otopark"
    return None


def _duzenle(ham, ilce_adlari):
    """Ham servis kayıtlarını uygulamanın ilçe adlarıyla (tarife grubu anahtarları) eşleştirir."""
    sozluk = {_katla(ad.split(" (")[0]): ad for ad in ilce_adlari}
    otoparklar = []
    for p in ham:
        ilce = sozluk.get(_katla(p.get("district")))
        ad = (p.get("parkName") or "").strip()
        if not ilce or not ad:
            continue
        otoparklar.append({"park_id": str(p.get("parkID")), "park_adi": ad, "ilce": ilce,
                           "park_tipi": (p.get("parkType") or "").strip(), "tip": _tip_cevir(p.get("parkType"))})
    return sorted(otoparklar, key=lambda p: _katla(p["park_adi"]))


def otoparklari_yukle(ilce_adlari):
    """(otoparklar, kaynak) döndürür. kaynak: 'canlı servis' | 'kayıtlı liste' | None"""
    try:
        return _duzenle(_servisten_cek(), ilce_adlari), "canlı servis"
    except Exception:
        pass
    try:
        ham = json.loads(ANLIK_GORUNTU.read_text(encoding="utf-8"))
        return _duzenle(ham, ilce_adlari), "kayıtlı liste"
    except Exception:
        return [], None


if __name__ == "__main__":
    veri = _servisten_cek(zaman_asimi=30)
    ANLIK_GORUNTU.parent.mkdir(parents=True, exist_ok=True)
    ANLIK_GORUNTU.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(veri)} otopark kaydedildi: {ANLIK_GORUNTU}")
