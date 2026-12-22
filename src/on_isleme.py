"""
IP1 - Adim 3/4/5: On isleme, bolme dogrulamasi ve kalite ozeti.

Ne yapar:
  1. data/interim/ icindeki ham oznitelikleri okur (uc parcayi kendisi birlestirir)
  2. Bas ve sondaki bos kareleri kirpar
  3. Her diziyi 48 kareye sabitler
  4. Omuz orta noktasi = orijin, omuz genisligi = 1 birim olacak sekilde normalize eder
  5. Isaretci bazinda ayrikligi KOD ICINDE dogrular (assert)
  6. data/processed/ icine modele hazir dosyalari yazar

Calistirma (proje kokunden, .venv aktifken):
    python src\\on_isleme.py
"""
import csv
import pathlib
import re
import shutil
import sys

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


def kaynaklari_bul(bolme):
    """Bir bolmenin ham dosyalarini bulur.

    Parca dosyalari (ozellik_parca1_train.npz ...) varsa hepsini,
    yoksa 10 kelimelik pilot dosyasini (ozellik_train.npz) dondurur.
    """
    klasor = KOK / "data" / "interim"
    parcalar = sorted(klasor.glob(f"ozellik_parca*_{bolme}.npz"))
    if parcalar:
        return parcalar
    tek = klasor / f"ozellik_{bolme}.npz"
    return [tek] if tek.exists() else []


def etiket_tablosu():
    """Kalite raporlarindan  {bolme: {video adi: sinif no}}  tablosu kurar."""
    klasor = KOK / "outputs" / "raporlar"
    raporlar = (sorted(klasor.glob("kalite_parca*.csv"))
                if list((KOK / "data" / "interim").glob("ozellik_parca*.npz"))
                else [klasor / "kalite_raporu.csv"])
    tablo = {"train": {}, "val": {}, "test": {}}
    for yol in raporlar:
        if not yol.exists():
            print(f"[HATA] kalite raporu yok: {yol}")
            sys.exit(1)
        with open(yol, encoding="utf-8-sig", newline="") as f:
            for s in csv.DictReader(f):
                tablo[s["bolme"]][s["video"]] = int(s["sinif"])
    return tablo


def eksik_kontrolu(etiketler):
    """Islemeye baslamadan once: her sey yerinde mi?"""
    sorun = []
    parcali = bool(list((KOK / "data" / "interim").glob("ozellik_parca*.npz")))
    for bolme in ("train", "val", "test"):
        yollar = kaynaklari_bul(bolme)
        if not yollar:
            sorun.append(f"data/interim icinde {bolme} dosyasi yok")
            continue
        videolar = []
        for y in yollar:
            with np.load(y) as d:
                videolar += d.files
        if len(videolar) != len(set(videolar)):
            sorun.append(f"{bolme}: ayni video birden fazla dosyada var")
        fazla = set(videolar) - set(etiketler[bolme])
        eksik = set(etiketler[bolme]) - set(videolar)
        if fazla:
            sorun.append(f"{bolme}: {len(fazla)} videonun etiketi yok "
                         f"(kalite_parcaN.csv eksik olabilir)")
        if eksik:
            sorun.append(f"{bolme}: etiketi olan {len(eksik)} videonun verisi yok "
                         f"(ozellik_parcaN_{bolme}.npz eksik olabilir)")
    if parcali:
        beklenen = AYAR["veri"]["secilen_sinif_sayisi"]
        bulunan = len(set(etiketler["train"].values()))
        if bulunan != beklenen:
            sorun.append(f"{beklenen} kelime bekleniyor, {bulunan} bulundu "
                         f"(bir parca eksik)")
    if sorun:
        print("[HATA] Eksik var, hicbir dosya degistirilmedi:")
        for s in sorun:
            print("   -", s)
        sys.exit(1)


def eskiyi_yedekle(yeni_sinif):
    """Onceki (or. 10 kelimelik) sonuclari, ustune yazilmadan once kopyalar."""
    eski = KOK / "data" / "processed" / "veri_test.npz"
    if not eski.exists():
        return
    with np.load(eski) as d:
        n = len(set(d["y"].tolist()))
    if n == yeni_sinif:
        return
    hedef = KOK / "outputs" / "models" / f"yedek_{n}kelime"
    hedef.mkdir(parents=True, exist_ok=True)
    dosyalar = [KOK / "data" / "processed" / f"veri_{b}.npz" for b in ("train", "val", "test")]
    dosyalar += [KOK / "outputs" / "models" / "bigru_en_iyi.pt",
                 KOK / "outputs" / "raporlar" / "egitim_gecmisi.json",
                 KOK / "outputs" / "raporlar" / "karisiklik_matrisi.csv"]
    for d in dosyalar:
        if d.exists() and not (hedef / d.name).exists():
            shutil.copy2(d, hedef / d.name)
    print(f"{n} kelimelik eski sonuclar yedeklendi -> outputs/models/{hedef.name}/\n")


def bolme_isle(bolme, etiketler, el_kaydi):
    X, y, isaretciler, adlar = [], [], [], []
    kirpilan, normalsiz = [], 0

    for kaynak in kaynaklari_bul(bolme):
        with np.load(kaynak) as ham:
            for ad in ham.files:
                dizi = ham[ad].astype(np.float32)

                # Karede sol VEYA sag el var mi? (kirpmadan once, ham dizide)
                el_var = ((dizi[:, POZ_SON:SOL_SON] != 0).any(axis=1)
                          | (dizi[:, SOL_SON:BOYUT] != 0).any(axis=1))
                el_kaydi.append((ad, etiketler[ad], bolme, float(el_var.mean())))

                if KIRP:
                    dizi, atilan = kirp(dizi)
                    kirpilan.append(atilan)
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
          f"ort. kirpilan kare:{np.mean(kirpilan) if kirpilan else 0:.1f}  "
          f"normalize edilemeyen:{normalsiz}")

    hedef = KOK / "data" / "processed" / f"veri_{bolme}.npz"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(hedef, X=X, y=y, isaretci=isaretciler, video=np.array(adlar))
    return set(isaretciler.tolist())


def main():
    print(f"T={T}  boyut={BOYUT}  kirpma={KIRP}\n")
    etiketler = etiket_tablosu()
    eksik_kontrolu(etiketler)
    eskiyi_yedekle(len(set(etiketler["test"].values())))

    gruplar, el_kaydi = {}, []
    for bolme in ("train", "val", "test"):
        gruplar[bolme] = bolme_isle(bolme, etiketler[bolme], el_kaydi)

    # ---- IP1-4: isaretci bazinda ayriklik dogrulamasi ----
    print("\n--- isaretciden bagimsizlik dogrulamasi ---")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ortak = gruplar[a] & gruplar[b]
        print(f"{a:5s} - {b:5s} ortak isaretci: {sorted(ortak) if ortak else 'yok (ayrik)'}")
        assert not ortak, f"SIZINTI: {a} ile {b} ayni isaretciyi paylasiyor: {ortak}"

    # ---- IP1 olcutu: karede en az bir el var mi? ----
    yol = KOK / "outputs" / "raporlar" / "el_tespit_video.csv"
    with open(yol, "w", encoding="utf-8-sig", newline="") as f:
        yazici = csv.writer(f)
        yazici.writerow(["video", "sinif", "bolme", "el_var_oran"])
        yazici.writerows(el_kaydi)
    oran = np.mean([k[3] for k in el_kaydi])
    print(f"\nEn az bir el (sol VEYA sag, kare kare): %{100*oran:.1f}   (IP1 olcutu: >= %90)")
    print("\nTUM KONTROLLER GECTI -> data/processed/ hazir")


if __name__ == "__main__":
    main()
