"""Ortak ayarlar: klasörler, karakter seti, Türk plaka formatları."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PLAKA_VERI_DIZINI", ROOT / "data"))  # sunucuda kalıcı bir klasöre bağlanır
SYNTH_DIR = DATA_DIR / "synthetic"          # sentetik sahne görüntüleri + labels.csv
FEEDBACK_DIR = DATA_DIR / "feedback"        # arayüzden gelen etiketli gerçek görüntüler
MODELS_DIR = ROOT / "models"                # versiyonlanmış modeller (v001, v002 ...)
FONTS_DIR = ROOT / "fonts"

# Türk plakalarında kullanılan harfler (Ç, Ğ, İ, Ö, Ş, Ü, Q, W, X kullanılmaz)
LETTERS = list("ABCDEFGHIJKLMNOPRSTUVYZ")
DIGITS = list("0123456789")
CLASSES = DIGITS + LETTERS
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}

# (harf sayısı, rakam sayısı): 2252 sayılı yönetmelikteki sivil plaka grupları
PLATE_FORMATS = [(1, 4), (1, 5), (2, 3), (2, 4), (3, 2), (3, 3)]

# Karakter sınıflandırıcı giriş boyutu
CHAR_W, CHAR_H = 20, 36
# Düzeltilmiş plaka boyutu
PLATE_W, PLATE_H = 416, 88

# Geri bildirim örneklerinin eğitimdeki ağırlık katsayısı (gerçek veri > sentetik)
FEEDBACK_WEIGHT = 3
# Kaç yeni geri bildirimde bir otomatik yeniden eğitim yapılsın
AUTO_RETRAIN_EVERY = 10
