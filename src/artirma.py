"""
IP2: Veri artirma (aynalama disindaki yontemler).

Egitim sirasinda her ornegi her seferinde azicik degistirir:
  1. dondurme            en fazla +-10 derece
  2. olcekleme           0.9 - 1.1 kat
  3. oteleme             omuz genisliginin en fazla %10'u
  4. gauss gurultusu     cok kucuk titresim
  5. zamanda kirpma      hareketin rastgele %80-100'luk kismi
Dogrulama ve test videolarina ASLA uygulanmaz. Ayarlar: config.yaml -> artirma

Dogrudan calistirilirsa kendi testlerini yapar:
    python src\\artirma.py
"""
import pathlib
import sys

import numpy as np

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from src.config import AYAR                     # noqa: E402

A = AYAR["artirma"]


def artir(dizi, rng):
    """(kare, 201) -> (kare, 201). Bulunamayan (sifir) noktalar sifir kalir."""
    t = len(dizi)

    # zamanda rastgele kirpma, sonra yine ayni kare sayisina getirme
    uzunluk = max(2, int(round(t * rng.uniform(A["zaman_en_az"], 1.0))))
    bas = int(rng.integers(0, t - uzunluk + 1))
    indis = np.linspace(bas, bas + uzunluk - 1, t).round().astype(int)
    p = dizi[indis].reshape(t, -1, 3).copy()            # (kare, nokta, xyz)
    var = (p != 0).any(axis=2)

    # dondurme + olcekleme (orijin: omuz ortasi)
    aci = np.deg2rad(rng.uniform(-A["dondurme_derece"], A["dondurme_derece"]))
    c, s = np.cos(aci), np.sin(aci)
    x, y = p[..., 0].copy(), p[..., 1].copy()
    p[..., 0], p[..., 1] = c * x - s * y, s * x + c * y
    p *= rng.uniform(*A["olcekleme"])

    # oteleme (butun video ayni miktarda) + gurultu (her nokta ayri)
    p[..., :2] += rng.uniform(-A["oteleme"], A["oteleme"], size=2)
    p += rng.normal(0.0, A["gurultu"], size=p.shape)

    p[~var] = 0.0
    return p.reshape(t, -1).astype(np.float32)


def _testler():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(48, 201)).astype(np.float32)
    d[10:20, 75:138] = 0                                # sol el 10 kare yok
    d[:, 138:201] = 0                                   # sag el hic yok
    once = d.copy()
    a, b = artir(d, rng), artir(d, rng)
    kontrol = [
        ("sekil ayni", a.shape == (48, 201) and a.dtype == np.float32),
        ("asil veri degismedi", np.array_equal(d, once)),
        ("her seferinde farkli", not np.array_equal(a, b)),
        ("hic olmayan el sifir kaldi", (a[:, 138:201] == 0).all()),
        ("eksik kareler sifir kaldi", 5 <= (a[:, 75:138] == 0).all(axis=1).sum() <= 15),
        ("NaN yok", np.isfinite(a).all()),
    ]
    for ad, ok in kontrol:
        print(f"  [{'OK ' if ok else 'HATA'}] {ad}")
    return all(ok for _, ok in kontrol)


if __name__ == "__main__":
    ok = _testler()
    print("TUM TESTLER GECTI" if ok else "[HATA] bazi testler basarisiz")
    sys.exit(0 if ok else 1)
