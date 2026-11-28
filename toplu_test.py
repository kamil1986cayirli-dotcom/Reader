"""Toplu test (komut satırı). Bir klasördeki fotoğrafları okur, Excel raporu üretir.

Kullanım: python toplu_test.py <fotoğraf_klasörü> [--esik 70] [--cikti rapor.xlsx]

Rapor iki aşamalıdır:
  1. Okudu mu?  (güven puanı eşiğin üstünde mi)
  2. Doğru mu?  (okunan plaka dosya adındaki plaka ile aynı mı)
"""
import argparse
import sys

from plaka.batch import folder_items, run, summarize, to_excel
from plaka.train import load_reader

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor")
    ap.add_argument("--esik", type=int, default=70)
    ap.add_argument("--cikti", default="toplu_test_raporu.xlsx")
    a = ap.parse_args()
    reader, version = load_reader()
    items = folder_items(a.klasor)
    print(f"Model {version}, {len(items)} fotoğraf okunuyor...")
    df = run(reader, items, a.esik, progress=lambda f, n: sys.stdout.write(f"\r%{f * 100:.0f} {n[:40]:<40}"))
    s = summarize(df, a.esik)
    open(a.cikti, "wb").write(to_excel(df, s))
    print("\n" + s.to_string(index=False))
    print(f"\nRapor: {a.cikti}")
