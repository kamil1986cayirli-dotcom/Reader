# İSPARK Kurumsal Portal (İK intraneti) — Test Sürümü

Ekranlar: Ana Sayfa (duyurular, gündem bandı, İstanbul hava durumu, hızlı erişim, bu hafta),
Çalışan Paylaşımları (paylaşım, beğeni, yorum), Uygulamalar (SSO bağlantıları),
İK İşlemleri (izin bakiyesi, izin talebi, taleplerim, personel rehberi),
Öneri / Şikâyet (anonim gönderim, takip no), Yönetim (duyuru yayınlama, talep durumları,
test geri bildirimleri + CSV).

## Streamlit Cloud'a yayınlama (~10 dk)
1. Kod `Reader` reposunun `ispark-portal` dalında hazır (plaka uygulamasının `main` dalı etkilenmez).
2. https://share.streamlit.io → **Create app** → repo: `kamil1986cayirli-dotcom/Reader`, branch: `ispark-portal`, dosya: `app.py`.
3. **Advanced settings → Secrets** alanına:
   ```
   ADMIN_PASSWORD = "buraya-güçlü-bir-şifre"
   ```
4. Deploy. Çıkan linki test grubuyla paylaş.

## Bilmen gerekenler
- Kayıtlar SQLite'ta (`intranet.db`) tutulur; Streamlit Cloud uygulamayı yeniden başlatırsa
  (yeni commit, uzun süre kullanılmama) sıfırlanır. Test bitince **Yönetim** ekranından
  CSV'leri indir.
- Link herkese açıktır: yalnızca örnek veri kullanılmalı.
- Logo: `assets/ispark_logo.png` eklenirse üst bantta otomatik görünür.
- Kurumsal renkler: `core.py` içindeki `LACIVERT` / `SARI` ve `.streamlit/config.toml`.
- Uygulama adresleri: `uygulama_listesi.py` içindeki `url` alanları (şimdilik hepsi https://ispark.istanbul).
- Haber bandı TRT Haber ve AA RSS'inden, hava durumu Open-Meteo'dan gelir; ulaşılamazsa örnek içerik gösterilir.

Yerelde çalıştırma: `pip install -r requirements.txt && streamlit run app.py`
