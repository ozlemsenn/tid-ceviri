"""
IP2 - Adim 5: Degerlendirme.

Egitimde kaydedilen en iyi modeli yukler ve TEST kumesinde bir kez olcer.
Urettigi sayilar:
  - top-1 ve top-5 dogruluk
  - sinif bazinda kesinlik / duyarlilik / F1
  - karisiklik matrisi (hangi kelime hangisiyle karistiriliyor)
  - H3 olcumu: aynalanmis test kumesindeki dusus

Calistirma (proje kokunden, .venv aktifken):
    python src\\degerlendirme.py
"""
import csv
import pathlib
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from src.config import AYAR                                   # noqa: E402
from src.aynalama import aynala, aynalanabilir_siniflar       # noqa: E402
from src.model import TidVeriKumesi, BiGRU                    # noqa: E402

RAPOR = KOK / "outputs" / "raporlar"


def kelime_adlari():
    yol = KOK / "data" / "raw" / "secilen_60_kelime.csv"
    if not yol.exists():
        return {}
    with open(yol, encoding="utf-8-sig", newline="") as f:
        return {int(s["ClassId"]): s["TR"] for s in csv.DictReader(f)}


def tahmin_et(model, X, cihaz, yigin=64):
    """X: (n, T, 201) numpy -> olasiliklar (n, sinif)"""
    model.eval()
    cikti = []
    with torch.no_grad():
        for i in range(0, len(X), yigin):
            p = torch.from_numpy(np.ascontiguousarray(X[i:i+yigin])).to(cihaz)
            cikti.append(torch.softmax(model(p), dim=1).cpu().numpy())
    return np.concatenate(cikti)


def topk(olasilik, y, k):
    ustler = np.argsort(-olasilik, axis=1)[:, :k]
    return float(np.mean([y[i] in ustler[i] for i in range(len(y))]))


def main():
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kayit_yolu = KOK / "outputs" / "models" / "bigru_en_iyi.pt"
    if not kayit_yolu.exists():
        print(f"[HATA] model yok: {kayit_yolu}\n       once 'python src\\egitim.py'")
        sys.exit(1)

    kayit = torch.load(kayit_yolu, map_location=cihaz, weights_only=False)
    harita, siniflar = kayit["harita"], kayit["siniflar"]
    adlar = kelime_adlari()
    etiket = [adlar.get(s, str(s)) for s in siniflar]

    model = BiGRU(sinif=len(siniflar)).to(cihaz)
    model.load_state_dict(kayit["model"])

    kume = TidVeriKumesi("test", harita, aynalama_orani=0.0)
    X, y, ham_y = kume.X, kume.y, kume.ham_y

    print("=" * 70)
    print(f"model      : {kayit['donem']}. donem, dogrulama %{100*kayit['dogrulama_dog']:.1f}")
    print(f"test kumesi: {len(X)} ornek, {len(siniflar)} sinif, "
          f"{len(set(kume.isaretci.tolist()))} isaretci")
    print("=" * 70)

    # ---------- 1. Genel dogruluk ----------
    ol = tahmin_et(model, X, cihaz)
    tahmin = ol.argmax(1)
    t1, t5 = topk(ol, y, 1), topk(ol, y, 5)
    print(f"\n1. GENEL")
    print(f"   top-1 dogruluk : %{100*t1:.1f}   ({int(t1*len(y))}/{len(y)})")
    print(f"   top-5 dogruluk : %{100*t5:.1f}   ({len(siniflar)} sinif)")

    # ---------- 2. Sinif bazinda ----------
    print(f"\n2. SINIF BAZINDA")
    print(f"   {'kelime':<12}{'ornek':>6}{'dogru':>7}{'kesinlik':>10}"
          f"{'duyarlilik':>12}{'F1':>7}")
    f1ler = []
    for i, ad in enumerate(etiket):
        gercek = (y == i)
        bulunan = (tahmin == i)
        dogru = int((gercek & bulunan).sum())
        kesinlik = dogru / max(bulunan.sum(), 1)
        duyarlilik = dogru / max(gercek.sum(), 1)
        f1 = 2 * kesinlik * duyarlilik / max(kesinlik + duyarlilik, 1e-9)
        f1ler.append(f1)
        print(f"   {ad:<12}{int(gercek.sum()):6d}{dogru:7d}"
              f"{kesinlik:10.3f}{duyarlilik:12.3f}{f1:7.3f}")
    print(f"   {'ORTALAMA':<12}{len(y):6d}{int(t1*len(y)):7d}"
          f"{'':10}{'':12}{np.mean(f1ler):7.3f}")

    # ---------- 3. Karisiklik matrisi ----------
    n = len(siniflar)
    M = np.zeros((n, n), dtype=int)
    for g, t in zip(y, tahmin):
        M[g, t] += 1
    print(f"\n3. KARISIKLIK MATRISI  (satir = gercek, sutun = tahmin)")
    if n > 15:
        print("   ekrana sigmaz -> outputs/raporlar/karisiklik_matrisi.csv")
    else:
        print("   " + " " * 12 + "".join(f"{a[:6]:>7}" for a in etiket))
    for i, ad in enumerate(etiket if n <= 15 else []):
        print(f"   {ad:<12}" + "".join(
            f"{M[i, j]:>7}" if i != j else f"{'['+str(M[i, j])+']':>7}"
            for j in range(n)))
    np.savetxt(RAPOR / "karisiklik_matrisi.csv", M, fmt="%d", delimiter=",",
               header=",".join(etiket), comments="")

    hatalar = [(etiket[i], etiket[j], M[i, j])
               for i in range(n) for j in range(n) if i != j and M[i, j] > 0]
    if hatalar:
        print(f"\n   en cok karisanlar:")
        for g, t, s in sorted(hatalar, key=lambda h: -h[2])[:15]:
            print(f"     {g} -> {t}  ({s} kez)")
    else:
        print("\n   hic hata yok")

    # ---------- 4. H3: aynalanmis test ----------
    serbest = aynalanabilir_siniflar(uyar=False)
    if serbest is None:
        secim = np.ones(len(y), bool)
    else:
        secim = np.array([int(v) in serbest for v in ham_y])

    print(f"\n4. H3 OLCUMU  (aynalanmis test kumesi)")
    if secim.sum() == 0:
        print("   aynalanabilir ornek yok, atlandi")
    else:
        Xa = np.stack([aynala(x) for x in X[secim]])
        normal = topk(tahmin_et(model, X[secim], cihaz), y[secim], 1)
        ayna = topk(tahmin_et(model, Xa, cihaz), y[secim], 1)
        print(f"   kapsam          : {int(secim.sum())}/{len(y)} ornek "
              f"(aynalanmasi serbest siniflar)")
        print(f"   normal          : %{100*normal:.1f}")
        print(f"   aynalanmis      : %{100*ayna:.1f}")
        print(f"   DUSUS           : {100*(normal-ayna):.1f} puan   "
              f"(H3 hedefi: < 5 puan)")

    # ---------- 5. Guven esigi ----------
    esik = AYAR["cikarim"]["guven_esigi"]
    guven = ol.max(1)
    kabul = guven >= esik
    print(f"\n5. GUVEN ESIGI ({esik})")
    print(f"   kabul edilen    : {int(kabul.sum())}/{len(y)} "
          f"(%{100*kabul.mean():.1f})")
    if kabul.sum():
        print(f"   kabul edilenlerde dogruluk: "
              f"%{100*(tahmin[kabul] == y[kabul]).mean():.1f}")
    if (~kabul).sum():
        print(f"   reddedilenlerde dogruluk  : "
              f"%{100*(tahmin[~kabul] == y[~kabul]).mean():.1f}  "
              f"(dusuk olmali: dogru reddediyor)")

    print("\n" + "=" * 70)
    print(f"karisiklik matrisi -> outputs/raporlar/karisiklik_matrisi.csv")


if __name__ == "__main__":
    main()
