"""
IP1 - Adim 3/4/5: On isleme, bolme dogrulamasi ve kalite ozeti.

Ne yapar:
  1. data/interim/ icindeki ham oznitelikleri okur
  2. Bas ve sondaki bos kareleri kirpar
  3. Her diziyi 48 kareye sabitler
  4. Omuz orta noktasi = orijin, omuz genisligi = 1 birim olacak sekilde normalize eder
  5. Isaretci bazinda ayrikligi KOD ICINDE dogrular (assert)
  6. data/processed/ icine modele hazir dosyalari yazar

Calistirma (proje kokunden, .venv aktifken):
    python src\\on_isleme.py
"""
import re
import sys
import pathlib

import numpy as np

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from src.config import AYAR                     # noqa: E402

# ---- ayarlar config.yaml'dan ----
T          = AYAR["on_isleme"]["kare_sayisi"]           # 48
POZ_NOKTA  = AYAR["oznitelik"]["poz_nokta"]             # 25
EL_NOKTA   = AYAR["oznitelik"]["el_nokta"]              # 21
BOYUT      = AYAR["oznitelik"]["boyut"]                 # 201
KIRP       = AYAR["on_isleme"]["bos_kare_kirp"]

POZ_SON    = POZ_NOKTA * 3            # 75  -> poz blogu [0:75]
SOL_SON    = POZ_SON + EL_NOKTA * 3   # 138 -> sol el   [75:138]
# sag el [138:201]

SOL_OMUZ, SAG_OMUZ = 11, 12           # MediaPipe Pose indisleri


def _blok_var(kare, bas, son):
    """O blokta gercek veri var mi? (tamami sifirsa yok demektir)"""
    return not np.all(kare[bas:son] == 0)


def kirp(dizi):
    """Bas ve sonda, hic el bulunmamis kareleri atar."""
    el_var = np.array([
        _blok_var(k, POZ_SON, SOL_SON) or _blok_var(k, SOL_SON, BOYUT)
        for k in dizi
    ])
    if not el_var.any():
        return dizi, 0                      # hic el yok: dokunma
    ilk, son = np.argmax(el_var), len(el_var) - np.argmax(el_var[::-1])
    return dizi[ilk:son], len(dizi) - (son - ilk)


def sabitle(dizi, t=T):
    """Diziyi tam t kareye indirger/uzatir (indis ornekleme)."""
    n = len(dizi)
    if n == t:
        return dizi
    indisler = np.linspace(0, n - 1, t).round().astype(int)
    return dizi[indisler]


def normalize(dizi):
    """Omuz orta noktasi = orijin, omuz genisligi = 1 birim.

    Merkez her kare icin ayri hesaplanir (govde kaymasini siler),
    olcek ise dizinin tamami icin medyan alinir (tek bir kotu karenin
    butun diziyi bozmasini engeller).
    """
    cikti = dizi.copy()
    sol = dizi[:, SOL_OMUZ*3 : SOL_OMUZ*3+2]      # (n,2)  x,y
    sag = dizi[:, SAG_OMUZ*3 : SAG_OMUZ*3+2]

    poz_var = np.array([_blok_var(k, 0, POZ_SON) for k in dizi])
    if not poz_var.any():
        return cikti, False                        # poz hic yok

    merkez = (sol + sag) / 2.0                     # (n,2)
    genislik = np.linalg.norm(sol - sag, axis=1)   # (n,)
    olcek = np.median(genislik[poz_var & (genislik > 1e-6)]) if (genislik > 1e-6).any() else 0.0
    if olcek < 1e-6:
        return cikti, False

    # z'nin sifir noktasi poz modelinde kalcalarin ortasidir; ust govdedeki
    # her sey kameraya daha yakin oldugu icin z sistematik olarak negatiftir.
    # Omuz hizasini sifir kabul edip z'yi de merkezliyoruz (x ve y gibi).
    # El modelinin z'si zaten kendi bilegine gore uretildigi icin ona dokunulmaz.
    merkez_z = (dizi[:, SOL_OMUZ*3 + 2] + dizi[:, SAG_OMUZ*3 + 2]) / 2.0

    for i in range(0, BOYUT, 3):
        nokta_var = ~np.all(dizi[:, i:i+3] == 0, axis=1)   # bu nokta hangi karelerde var
        cikti[nokta_var, i]   = (dizi[nokta_var, i]   - merkez[nokta_var, 0]) / olcek
        cikti[nokta_var, i+1] = (dizi[nokta_var, i+1] - merkez[nokta_var, 1]) / olcek
        if i < POZ_SON:
            cikti[nokta_var, i+2] = (dizi[nokta_var, i+2] - merkez_z[nokta_var]) / olcek
        else:
            cikti[nokta_var, i+2] =  dizi[nokta_var, i+2] / olcek
    return cikti, True


def isaretci_no(ad):
    e = re.search(r"signer(\d+)_", ad)
    if not e:
        raise ValueError(f"isaretci numarasi okunamadi: {ad}")
    return int(e.group(1))


def bolme_isle(bolme, etiketler):
    kaynak = KOK / "data" / "interim" / f"ozellik_{bolme}.npz"
    if not kaynak.exists():
        print(f"[HATA] bulunamadi: {kaynak}")
        sys.exit(1)

    ham = np.load(kaynak)
    X, y, isaretciler, adlar = [], [], [], []
    kirpilan, normalsiz = [], 0

    for ad in ham.files:
        dizi = ham[ad].astype(np.float32)
        if KIRP:
            dizi, atilan = kirp(dizi)
            kirpilan.append(atilan)
        if len(dizi) == 0:
            continue
        dizi = sabitle(dizi)
        dizi, ok = normalize(dizi)
        if not ok:
            normalsiz += 1
        X.append(dizi)
        y.append(etiketler[ad])
        isaretciler.append(isaretci_no(ad))
        adlar.append(ad)

    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.int64)
    isaretciler = np.array(isaretciler, dtype=np.int64)

    assert X.shape[1:] == (T, BOYUT), f"beklenmeyen sekil: {X.shape}"
    print(f"{bolme:6s}  {X.shape}  sinif:{len(set(y.tolist())):2d}  "
          f"isaretci:{len(set(isaretciler.tolist())):2d}  "
          f"ort. kirpilan kare:{np.mean(kirpilan):.1f}  normalize edilemeyen:{normalsiz}")

    hedef = KOK / "data" / "processed" / f"veri_{bolme}.npz"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(hedef, X=X, y=y, isaretci=isaretciler, video=np.array(adlar))
    return set(isaretciler.tolist())


def etiket_tablosu():
    """train.csv/val.csv/test.csv yerine kalite raporundan etiketleri okuruz."""
    import csv
    yol = KOK / "outputs" / "raporlar" / "kalite_raporu.csv"
    if not yol.exists():
        print(f"[HATA] kalite raporu yok: {yol}")
        sys.exit(1)
    tablo = {}
    with open(yol, encoding="utf-8-sig", newline="") as f:
        for s in csv.DictReader(f):
            tablo[s["video"]] = int(s["sinif"])
    return tablo


def main():
    print(f"T={T}  boyut={BOYUT}  kirpma={KIRP}\n")
    etiketler = etiket_tablosu()

    gruplar = {}
    for bolme in ("train", "val", "test"):
        gruplar[bolme] = bolme_isle(bolme, etiketler)

    # ---- IP1-4: isaretci bazinda ayriklik dogrulamasi ----
    print("\n--- isaretciden bagimsizlik dogrulamasi ---")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ortak = gruplar[a] & gruplar[b]
        print(f"{a:5s} ∩ {b:5s} = {sorted(ortak) if ortak else '[] (ayrik)'}")
        assert not ortak, f"SIZINTI: {a} ile {b} ayni isaretciyi paylasiyor: {ortak}"
    print("\nTUM KONTROLLER GECTI -> data/processed/ hazir")


if __name__ == "__main__":
    main()
