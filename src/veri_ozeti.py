"""
IP2 - Adim 1: Veriye bak.

Hicbir sey egitmez. data/processed/ icindeki dosyalari acar ve
icinde ne oldugunu anlatir: kac ornek, hangi kelimeler, sayilar
hangi araliklarda, ne kadari eksik.

Calistirma (proje kokunden, .venv aktifken):
    python src\\veri_ozeti.py
"""
import csv
import pathlib
import sys
from collections import Counter

import numpy as np

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from src.config import AYAR                     # noqa: E402

POZ_SON = AYAR["oznitelik"]["poz_nokta"] * 3            # 75
SOL_SON = POZ_SON + AYAR["oznitelik"]["el_nokta"] * 3   # 138
BOYUT   = AYAR["oznitelik"]["boyut"]                    # 201
SOL_OMUZ, SAG_OMUZ = 11, 12


def kelime_tablosu():
    """Sinif numarasi -> kelime. Bulunamazsa bos sozluk doner."""
    yol = KOK / "data" / "raw" / "secilen_60_kelime.csv"
    if not yol.exists():
        return {}
    with open(yol, encoding="utf-8-sig", newline="") as f:
        return {int(s["ClassId"]): s["TR"] for s in csv.DictReader(f)}


def yukle(bolme):
    yol = KOK / "data" / "processed" / f"veri_{bolme}.npz"
    if not yol.exists():
        print(f"[HATA] bulunamadi: {yol}")
        print("       once 'python src\\on_isleme.py' calistir.")
        sys.exit(1)
    return np.load(yol, allow_pickle=True)


def main():
    kelimeler = kelime_tablosu()
    veriler = {b: yukle(b) for b in ("train", "val", "test")}

    # ---------- 1. Genel tablo ----------
    print("=" * 62)
    print("1. GENEL")
    print("=" * 62)
    print(f"{'bolme':8s}{'ornek':>7s}{'sekil':>20s}{'isaretci':>11s}{'sinif':>7s}")
    for b, d in veriler.items():
        X, y, s = d["X"], d["y"], d["isaretci"]
        print(f"{b:8s}{len(X):7d}{str(X.shape):>20s}"
              f"{len(set(s.tolist())):11d}{len(set(y.tolist())):7d}")

    # ---------- 2. Sinif dagilimi ----------
    print()
    print("=" * 62)
    print("2. HANGI KELIMEDEN KAC ORNEK VAR")
    print("=" * 62)
    print(f"{'no':>5s}  {'kelime':<12s}{'train':>7s}{'val':>6s}{'test':>6s}")
    sayac = {b: Counter(veriler[b]["y"].tolist()) for b in veriler}
    for sinif in sorted(sayac["train"]):
        ad = kelimeler.get(sinif, "?")
        print(f"{sinif:5d}  {ad:<12s}"
              f"{sayac['train'][sinif]:7d}{sayac['val'][sinif]:6d}{sayac['test'][sinif]:6d}")

    # ---------- 3. Sayilar nasil gorunuyor ----------
    print()
    print("=" * 62)
    print("3. SAYILAR HANGI ARALIKTA  (normalizasyon sonrasi, train)")
    print("=" * 62)
    X = veriler["train"]["X"]
    bloklar = [("govde ", 0, POZ_SON), ("sol el", POZ_SON, SOL_SON), ("sag el", SOL_SON, BOYUT)]
    for ad, bas, son in bloklar:
        p = X[:, :, bas:son]
        dolu = p[p != 0]
        print(f"{ad}: en kucuk {dolu.min():7.2f}   en buyuk {dolu.max():7.2f}   "
              f"ortalama {dolu.mean():6.2f}")

    # ---------- 4. Ne kadari eksik ----------
    print()
    print("=" * 62)
    print("4. EKSIK VERI  (blok tamamen sifirsa o karede bulunamamis)")
    print("=" * 62)
    for ad, bas, son in bloklar:
        bos = np.all(X[:, :, bas:son] == 0, axis=2)        # (ornek, kare)
        print(f"{ad}: karelerin %{100*bos.mean():5.1f}'inde yok")
    hic_el = (np.all(X[:, :, POZ_SON:SOL_SON] == 0, axis=2) &
              np.all(X[:, :, SOL_SON:BOYUT] == 0, axis=2))
    print(f"hic el yok    : karelerin %{100*hic_el.mean():5.1f}'inde")

    # ---------- 5. Normalizasyon dogru mu ----------
    print()
    print("=" * 62)
    print("5. NORMALIZASYON KONTROLU")
    print("=" * 62)
    sol = X[:, :, SOL_OMUZ*3 : SOL_OMUZ*3+2]
    sag = X[:, :, SAG_OMUZ*3 : SAG_OMUZ*3+2]
    merkez = (sol + sag) / 2
    genislik = np.linalg.norm(sol - sag, axis=2)
    print(f"omuz orta noktasi : {np.abs(merkez).max():.2e}   (0 olmali)")
    print(f"omuz genisligi    : {genislik.min():.4f} - {genislik.max():.4f}   (1 olmali)")

    # ---------- 6. Tek bir ornege yakindan bak ----------
    print()
    print("=" * 62)
    print("6. BIR ORNEK")
    print("=" * 62)
    i = 0
    d = veriler["train"]
    print(f"video    : {d['video'][i]}")
    print(f"kelime   : {kelimeler.get(int(d['y'][i]), '?')}  (sinif {d['y'][i]})")
    print(f"isaretci : {d['isaretci'][i]}")
    print(f"sekil    : {d['X'][i].shape}  = 48 kare x 201 sayi")
    print()
    print("ilk karenin ilk 6 sayisi (burun ve sol goz, x/y/z):")
    print("  ", np.round(d["X"][i][0][:6], 3))
    print("sol omuz (sutun 33,34,35) ilk 3 karede:")
    print("  ", np.round(d["X"][i][:3, 33:36], 3).tolist())


if __name__ == "__main__":
    main()
