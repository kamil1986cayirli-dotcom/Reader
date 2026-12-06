# İSPARK Plaka Tanıma (PTS ikinci okuyucu)

PTS kameralarının okuyamadığı ya da yanlış okuduğu plakalar için, kamera sisteminden bağımsız çalışan
bir plaka okuma modeli ve Streamlit arayüzü. Kullanıcı her okumayı **True / False** olarak işaretler;
işaretlenen fotoğraflar sonraki eğitimde kullanılır ve model sürekli kendini geliştirir.

## Kurulum ve çalıştırma

**Windows:** klasörde `calistir.bat` dosyasına çift tıklayın (ilk seferde sanal ortam kurar).

**Elle:**
```bash
python -m venv .venv && .venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Tarayıcıda `http://localhost:8501` açılır.

Paket içinde 1000 sentetik görüntü ve eğitilmiş ilk model (`models/v001`) hazır gelir.
Model farklı bir scikit-learn sürümü yüzünden yüklenemezse, arayüz "Modeli bu bilgisayarda yeniden eğit"
butonunu gösterir (yaklaşık 10 dk).

Sıfırdan üretmek isterseniz:
```bash
python -m plaka.synth --n 1000     # sentetik veri
python -m plaka.train              # ilk model
```

## Arayüz

Uygulama sol menüde üç bölüme ayrılmıştır. Operasyon ekranlarında ayar bulunmaz; otopark tanımı,
tarife ve test seçenekleri yalnızca Ayarlar sayfasından değiştirilir.

| Bölüm | Sayfa | İçerik |
|---|---|---|
| Otopark | Araç Girişi | Giriş görüntüsü okunur. PTS ve model aynı okursa giriş kaydı otomatik açılır; farklıysa operatör plakayı teyit edip girişi açar. |
| Otopark | Araç Çıkışı | Araç tipi (otomobil, SUV, hafif ticari/kamyonet, kamyon, minibüs/otobüs, motosiklet) görüntüden tahmin edilir; operatör onaylar veya düzeltir, her kayıt araç tipi modelini eğitmek için saklanır. Çıkış görüntüsü doğrulanır, giriş kaydıyla eşleştirilir, ücret hesaplanır ve HGS'den tahsil edilir. Sonuç ekranın üstünde tek satırda görünür: "Ödeme alındı" veya "Gişeye yönlendirildi". |
| Otopark | Hareketler | İçerideki araç, otomatik çıkış oranı, gişeye yönlenen araç ve HGS tahsilat toplamı; giriş ve çıkış listeleri. |
| Plaka Modeli | Tekil Okuma, Toplu Test, Doğrulama Kayıtları, Model Durumu | Modelin okuma, ölçüm, etiketleme ve sürüm yönetimi ekranları. |
| Yönetim | Ayarlar | Otopark ilçesi ve tipi, ücretsiz süre, tarife tablosu, test ayarları (HGS yanıtı, giriş/çıkış zamanı) ve kayıtların temizlenmesi. |

Araç tipi modeli (`arac_tipi.py`, `models/arac_tipi.joblib`) plakanın çevresindeki araç ön yüzünden
HOG özellikleriyle tahmin yapar. İlk sürüm 96 gerçek PTS görüntüsüyle eğitilmiştir ve yalnızca otomobil /
SUV ayrımı yapar; güveni %80'in altındaki tahminler gösterilmez, tip operatörden istenir. Model Durumu
sayfasından toplanan etiketlerle yeniden eğitilir ve en sık görülen tipi söylemekten anlamlı şekilde iyi
değilse devreye alınmaz.

HGS entegrasyonu şu an `otopark.py` içindeki `HGSSimulasyon` sınıfıyla taklit edilir. Canlı geçişte
aynı `tahsil_et(plaka, tutar, islem_no, otopark_kodu)` imzasını uygulayan bir istemci yazılması yeterlidir.
İşlem numarası giriş kaydından türetildiği için tekrar denemelerde HGS tarafında mükerrer çekim oluşmaz.
Tarife, basında yayımlanan 1 Ocak 2026 tablosudur; canlı kullanım öncesinde resmi tarifeyle teyit edilmelidir.

Yan panelde aktif model, birikmiş etiket sayısı, "her 10 etikette otomatik eğit" anahtarı ve
"Modeli şimdi yeniden eğit" butonu bulunur.

## Algoritma

```
Fotoğraf
 └─ 1. Aday bölge üretimi (OpenCV): blackhat + dikey kenar + morfolojik kapama,
       parlak dikdörtgen bölgeler, aynı satırdaki metin bloklarını birleştirme
 └─ 2. Plaka skoru: HOG + RBF-SVM (plaka / plaka değil)
 └─ 3. Perspektif düzeltme → 416x88 düz plaka
 └─ 4. Karakter bölütleme: 4 farklı eşikleme × 3 karakter genişliği hipotezi,
       yapışık karakterleri dikey izdüşümle ayırma
 └─ 5. Karakter tanıma: HOG + piksel özellikleri, RBF-SVM (33 karakter + "karakter değil" sınıfı)
 └─ 6. Türk plaka grameri ile çözümleme: il kodu 01–81, 1–3 harf, 2–5 rakam,
       sadece plakada kullanılan 23 harf → 0/O, 1/I, 8/B, 5/S karışıklıkları kendiliğinden düzelir
 └─ En yüksek toplam skorlu hipotez = sonuç, sonraki 3 hipotez = alternatifler
```

Derin öğrenme kütüphanesi gerektirmez; CPU'da görüntü başına ~1 sn.

## Sürekli öğrenme döngüsü

1. True/False işaretleri `data/feedback/labels.csv`, fotoğraflar `data/feedback/images/` altına kaydedilir.
2. Yeniden eğitimde kullanıcı sadece plaka metnini vermiştir; sistem, mevcut modelle
   **etikete zorlanmış hizalama** yaparak plakanın yerini ve karakter kutularını kendisi bulur.
3. Gerçek fotoğraflar sentetik veriden 3 kat ağırlıklı sayılır ve çoğaltılır (augmentation).
4. Etiketlerin ~%20'si eğitime **girmez**; yeni modeli gerçek veride sınamak için ayrılır.
5. Yeni model (`models/vNNN`) bu gerçek doğrulama setinde eskisinden kötü değilse ve sentetik
   testte 3 puandan fazla düşmüyorsa aktif edilir; değilse eski model çalışmaya devam eder.

Ayarlar: `plaka/config.py` (`FEEDBACK_WEIGHT`, `AUTO_RETRAIN_EVERY`).

## Ölçülen sonuçlar

**Sentetik test seti (200 görüntü, ilk model v001):** plaka doğruluğu **%91**, karakter doğruluğu %92.

**Geri bildirim döngüsü simülasyonu** (`python simulate_feedback.py --rounds 3 --per-round 60`):
"Saha" fotoğrafları, modelin eğitimde hiç görmediği iki yazı tipiyle ve daha ağır bozulmalarla üretildi
(gerçek kameraya geçişteki alan kaymasını taklit etmek için). Her turda 60 fotoğraf arayüzdeki True/False
akışıyla etiketlendi, ardından model yeniden eğitildi. Ölçüm, eğitimde hiç kullanılmayan ayrı 100 saha
fotoğrafında yapıldı.

| Tur | Toplam etiket | Aktif model | Saha test doğruluğu | O turdaki canlı doğruluk |
|---|---|---|---|---|
| 0 | 0 | v001 | %81 | – |
| 1 | 60 | v002 | **%90** | %85,0 |
| 2 | 120 | v003 | %88 | %86,7 |
| 3 | 180 | v003 (v004 reddedildi) | %88 | %88,3 |

- İlk 60 etiket, yeni kamera/yazı tipi koşulunda en büyük sıçramayı sağladı (+9 puan).
- 2. ve 3. turda doğruluk %88–90 bandında kaldı. 100 fotoğraflık testte ±3 puanlık fark istatistiksel gürültü aralığındadır.
- v004 gerçek doğrulama setinde v003'ten kötü çıktı (%92,3'e karşı %96,2). Bu yüzden otomatik olarak devreye
  alınmadı; koruma mekanizması amaçlandığı gibi çalıştı.


## Klasör yapısı

```
app.py                  Streamlit arayüzü
calistir.bat            Windows hızlı başlatma
simulate_feedback.py    Geri bildirim döngüsü simülasyonu
plaka/config.py         Ayarlar, karakter seti, plaka formatları
plaka/synth.py          Sentetik plaka + sahne üreteci
plaka/pipeline.py       Tespit, düzeltme, bölütleme, tanıma, gramer çözümleme
plaka/train.py          Eğitim, hizalama, değerlendirme, versiyonlama
fonts/                  Açık lisanslı yazı tipleri (fonts/field: sadece simülasyon için)
data/synthetic/         1000 sentetik görüntü + labels.csv
models/                 vNNN model versiyonları, current.txt = aktif versiyon
```

## Sahaya geçiş için notlar

- Sentetik veri başlangıç içindir; asıl başarı İSPARK kameralarından gelen gerçek etiketlerle artar.
  İlk hedef: PTS'nin okuyamadığı ~200–300 fotoğrafı arayüzden etiketlemek.
- PTS'nin zaten doğru okuduğu kayıtlar da (plaka metni + fotoğraf) toplu olarak
  `data/feedback/labels.csv` formatında eklenebilir. Bu, etiketleme yapmadan büyük gerçek eğitim seti sağlar.
- Gerçek veri birkaç bini geçtiğinde karakter modeli küçük bir CNN/CRNN ile değiştirilebilir;
  arayüz, geri bildirim ve versiyonlama yapısı aynı kalır.

## Otopark listesi (il / ilçe / otopark seçimi)

Çıkış ekranındaki ilk seçim ve Ayarlar sayfasındaki il, ilçe ve otopark alanları İSPARK'ın gerçek otopark
listesinden gelir (İBB Açık Veri: `https://api.ibb.gov.tr/ispark/Park`, kimlik doğrulama gerektirmez).
Liste günde bir kez yüklenir. İl alanı İstanbul olarak sabittir; ilçe seçilince yalnızca o ilçedeki
otoparklar listelenir. Otoparkın tipi (kapalı/açık) servisten biliniyorsa otomatik gelir.

`api.ibb.gov.tr` yalnızca Türkiye'deki ağlardan yanıt verir. Streamlit Cloud'da canlı çağrı çalışmayacağı için
uygulama repodaki `data/ispark_otoparklar.json` dosyasını kullanır. Bu dosyayı oluşturmak veya güncellemek için
Türkiye'deki bir makinede repo kökünde şu komutu çalıştırıp dosyayı commit edin:

```
python otopark_listesi.py
```

Dosya yoksa ilçe listesi tarife tablosundan gelir ve otopark seçimi boş kalır; uygulama yine çalışır.
