"""
IP2 - Adim 2: Aynalama (veri artirma).

Normalize edilmis bir diziyi (kare, 201) ayna goruntusune cevirir.
Amac: veri setindeki 43 isaretcinin yalnizca 2'si solak oldugundan
modelin "isaretler sag elle yapilir" diye ogrenmesini engellemek.

Dogrudan calistirilirsa kendi testlerini yapar:
    python src\\aynalama.py
"""
import csv
import pathlib
import sys

import numpy as np

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from src.config import AYAR                     # noqa: E402

POZ_NOKTA = AYAR["oznitelik"]["poz_nokta"]              # 25
EL_NOKTA  = AYAR["oznitelik"]["el_nokta"]               # 21
BOYUT     = AYAR["oznitelik"]["boyut"]                  # 201
POZ_SON   = POZ_NOKTA * 3                               # 75
SOL_SON   = POZ_SON + EL_NOKTA * 3                      # 138

# MediaPipe Pose'da birbirinin sol/sag esi olan nokta ciftleri.
# 0 (burun) esi olmayan tek noktadir.
POZ_CIFTLERI = [
    (1, 4), (2, 5), (3, 6),     # gozler
    (7, 8),                     # kulaklar
    (9, 10),                    # agiz koseleri
    (11, 12),                   # omuzlar
    (13, 14),                   # dirsekler
    (15, 16),                   # bilekler
    (17, 18), (19, 20), (21, 22),   # el ucu noktalari
    (23, 24),                   # kalcalar
]


def aynala(dizi):
    """(kare, 201) diziyi ayna goruntusune cevirir.

    Uc islem:
      1. Butun x koordinatlari isaret degistirir (orijin omuz ortasi)
      2. Sol el blogu ile sag el blogu yer degistirir
      3. Govdedeki sol/sag nokta ciftleri yer degistirir
    """
    c = dizi.copy()

    # 1. x -> -x   (y ve z'ye dokunulmaz: ayna sag-solu cevirir)
    c[:, 0::3] = -c[:, 0::3]

    # 2. el bloklari yer degistirir
    sol = c[:, POZ_SON:SOL_SON].copy()
    c[:, POZ_SON:SOL_SON] = c[:, SOL_SON:BOYUT]
    c[:, SOL_SON:BOYUT] = sol

    # 3. govdedeki sol/sag esler yer degistirir
    for a, b in POZ_CIFTLERI:
        ga, gb = slice(a*3, a*3+3), slice(b*3, b*3+3)
        gecici = c[:, ga].copy()
        c[:, ga] = c[:, gb]
        c[:, gb] = gecici

    c[c == 0] = 0.0          # -0.0 -> 0.0
    return c


def aynalanabilir_siniflar(uyar=True):
    """CSV'den 'aynalanabilir' sutunu 'evet' olan siniflarin kumesi."""
    yol = KOK / "data" / "raw" / "secilen_60_kelime.csv"
    if not yol.exists():
        if uyar:
            print(f"[UYARI] {yol} yok; butun siniflar aynalanabilir sayiliyor.")
        return None
    evet, bekleyen = set(), []
    with open(yol, encoding="utf-8-sig", newline="") as f:
        for s in csv.DictReader(f):
            deger = (s.get("aynalanabilir") or "").strip().lower()
            if deger == "evet":
                evet.add(int(s["ClassId"]))
            elif deger != "hayir":
                bekleyen.append(s["TR"])
    if bekleyen and uyar:
        print(f"[UYARI] {len(bekleyen)} kelimenin aynalama karari verilmemis: "
              f"{', '.join(bekleyen)}")
        print("        Karar verilene kadar bu kelimeler aynalanmayacak.")
    return evet


# --------------------------------------------------------------------
#  Testler
# --------------------------------------------------------------------
def _testler():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (4, BOYUT)).astype(np.float32)
    X[1, 75:138] = 0                     # bir karede sol el yok
    X[2, :] = 0                          # bir kare tamamen bos

    A = aynala(X)
    gecti = []

    # 1. Iki kez aynalamak basa dondurmeli
    gecti.append(("iki kez aynalama basa doner", np.allclose(aynala(A), X)))

    # 2. x isaret degistirmis olmali (bos olmayan noktalarda)
    d = X[0]; a = A[0]
    gecti.append(("burun x isaret degistirdi", np.isclose(a[0], -d[0])))

    # 3. y ve z degismemis olmali
    gecti.append(("burun y ayni", np.isclose(a[1], d[1])))
    gecti.append(("burun z ayni", np.isclose(a[2], d[2])))

    # 4. omuzlar yer degistirmis olmali
    gecti.append(("sol omuz -> sag omuz yuvasi",
                  np.isclose(a[12*3+1], d[11*3+1])))

    # 5. el bloklari yer degistirmis olmali
    gecti.append(("sol el blogu -> sag el yuvasi",
                  np.allclose(a[138:201:3], -d[75:138:3])))

    # 6. bos kare bos kalmali
    gecti.append(("tamamen bos kare bos kaldi", np.all(A[2] == 0)))

    # 7. eksik sol el, aynalandiktan sonra eksik sag el olmali
    gecti.append(("eksik el karsi tarafa gecti", np.all(A[1, 138:201] == 0)))

    print("AYNALAMA TESTLERI")
    for ad, ok in gecti:
        print(f"  [{'OK ' if ok else 'HATA'}] {ad}")
    if not all(o for _, o in gecti):
        sys.exit(1)
    print("\nButun testler gecti.")


def sorted_abs(dizi, kaydirma):
    """Bir koordinatin butun degerlerini siralar; yer degistirmeler elenir."""
    return np.sort(dizi[:, kaydirma::3].ravel())


def _gercek_veriyle():
    yol = KOK / "data" / "processed" / "veri_train.npz"
    if not yol.exists():
        print("\n(data/processed/veri_train.npz yok, gercek veri testi atlandi)")
        return
    d = np.load(yol, allow_pickle=True)
    X = d["X"]
    print("\nGERCEK VERIYLE KONTROL")
    print(f"  ornek: {d['video'][0]}")
    A = aynala(X[0])
    print(f"  iki kez aynalama basa doner : {np.allclose(aynala(A), X[0])}")
    # bilekler (15 sol, 16 sag) isaret sirasinda simetrik degildir,
    # bu yuzden aynalamanin etkisi en iyi orada gorulur
    print(f"  sol bilek x  once -> sonra  : {X[0,0,15*3]:+.3f} -> {A[0,15*3]:+.3f}")
    print(f"  sag bilek x  once -> sonra  : {X[0,0,16*3]:+.3f} -> {A[0,16*3]:+.3f}")
    print(f"    (sol bilegin yeni degeri, eski SAG bilegin x'inin eksilisi olmali: "
          f"{-X[0,0,16*3]:+.3f})")
    y_ayni = np.allclose(sorted_abs(A, 1), sorted_abs(X[0], 1))
    z_ayni = np.allclose(sorted_abs(A, 2), sorted_abs(X[0], 2))
    print(f"  y degerleri korundu         : {y_ayni}")
    print(f"  z degerleri korundu         : {z_ayni}")
    sol_bos_once  = np.all(X[0][:, POZ_SON:SOL_SON] == 0, axis=1).mean()
    sag_bos_sonra = np.all(A[:, SOL_SON:BOYUT] == 0, axis=1).mean()
    print(f"  sol el eksik orani (once)   : %{100*sol_bos_once:.1f}")
    print(f"  sag el eksik orani (sonra)  : %{100*sag_bos_sonra:.1f}   <- ayni olmali")

    print()
    aynalanabilir_siniflar()


if __name__ == "__main__":
    _testler()
    _gercek_veriyle()
