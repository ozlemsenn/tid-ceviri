"""
Tek seferlik onarim: ayiklanmis .npy klasorlerini tekrar .npz dosyasina paketler.

Windows, .npz dosyalarini zip sanip "Tumunu ayikla" teklif eder.
Ayiklanirsa icindeki tek tek .npy dosyalari ortaya cikar; bu betik
onlari orijinal haline geri cevirir.

Calistirma (proje kokunden):
    python scripts\\npz_onar.py
"""
import pathlib
import shutil
import sys

import numpy as np

KOK = pathlib.Path(__file__).resolve().parents[1]
ARA = KOK / "data" / "interim"


def main():
    bulundu = False
    for bolme in ("train", "val", "test"):
        klasor = ARA / f"ozellik_{bolme}"
        hedef  = ARA / f"ozellik_{bolme}.npz"

        if hedef.exists():
            print(f"{bolme:6s} zaten paketli, atlandi ({hedef.stat().st_size/1e6:.1f} MB)")
            continue
        if not klasor.is_dir():
            print(f"{bolme:6s} [UYARI] ne klasor ne npz bulundu: {klasor}")
            continue

        bulundu = True
        parcalar = sorted(klasor.glob("*.npy"))
        if not parcalar:
            print(f"{bolme:6s} [UYARI] klasor bos: {klasor}")
            continue

        icerik = {}
        for p in parcalar:
            anahtar = p.name[:-4] if p.name.endswith(".npy") else p.name
            icerik[anahtar] = np.load(p)

        np.savez_compressed(hedef, **icerik)
        print(f"{bolme:6s} {len(icerik):5d} dosya -> {hedef.name}  "
              f"({hedef.stat().st_size/1e6:.1f} MB)")

    if not bulundu:
        print("\nYapacak bir sey yok.")
        return

    print("\nPaketleme bitti. Kontrol icin ornek bir dizi okunuyor...")
    ornek = np.load(ARA / "ozellik_train.npz")
    ilk = ornek.files[0]
    print(f"  {ilk}  ->  sekil {ornek[ilk].shape}  (ikinci sayi 201 olmali)")

    print("\nArtik ayiklanmis klasorleri silebilirsin:")
    for bolme in ("train", "val", "test"):
        k = ARA / f"ozellik_{bolme}"
        if k.is_dir():
            print(f"  {k}")
    print("\nSilmek icin bu betigi 'sil' parametresiyle calistir:")
    print("    python scripts\\npz_onar.py sil")


def sil():
    for bolme in ("train", "val", "test"):
        k = ARA / f"ozellik_{bolme}"
        if k.is_dir():
            shutil.rmtree(k)
            print(f"silindi: {k}")
    print("temizlik bitti.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sil":
        sil()
    else:
        main()
