"""
IP2 - Adim 4: Egitim.

Modeli egitim kumesinde egitir, her donem sonunda dogrulama kumesinde
olcer, iyilesme durunca kendiliginden durur ve en iyi modeli kaydeder.

TEST KUMESINE HIC BAKILMAZ. Test, butun kararlar bittikten sonra
Adim 5'te bir kez kullanilacak.

Calistirma (proje kokunden, .venv aktifken):
    python src\\egitim.py deney2_artirma --artirma
"""
import argparse
import csv
import json
import pathlib
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from src.config import AYAR                              # noqa: E402
from src.aynalama import aynalanabilir_siniflar          # noqa: E402
from src.model import TidVeriKumesi, BiGRU, etiket_haritasi, parametre_sayisi  # noqa: E402

E = AYAR["egitim"]
TOHUM = AYAR["bolme"]["tohum"]


def tohumla(t=TOHUM):
    random.seed(t)
    np.random.seed(t)
    torch.manual_seed(t)
    torch.cuda.manual_seed_all(t)


def bir_donem(model, yukleyici, kayip_fn, cihaz, iyilestirici=None):
    """iyilestirici verilirse egitir, verilmezse sadece olcer."""
    egitim = iyilestirici is not None
    model.train() if egitim else model.eval()

    toplam_kayip, dogru, adet = 0.0, 0, 0
    with torch.set_grad_enabled(egitim):
        for xb, yb in yukleyici:
            xb, yb = xb.to(cihaz), yb.to(cihaz)
            cikti = model(xb)
            kayip = kayip_fn(cikti, yb)

            if egitim:
                iyilestirici.zero_grad()
                kayip.backward()
                nn.utils.clip_grad_norm_(model.parameters(), E["gradyan_kirpma"])
                iyilestirici.step()

            toplam_kayip += kayip.item() * len(yb)
            dogru += (cikti.argmax(1) == yb).sum().item()
            adet += len(yb)
    return toplam_kayip / adet, dogru / adet


def tek_egitim(tohum, artirma, klasor, cihaz):
    """Bir kez egitir, en iyi modeli ve gecmisi klasore yazar, dogrulama sonucunu dondurur."""
    tohumla(tohum)
    harita, siniflar = etiket_haritasi()
    serbest = aynalanabilir_siniflar()

    egitim_k = TidVeriKumesi("train", harita,
                             aynalama_orani=AYAR["artirma"]["aynalama_orani"],
                             aynalanabilir=serbest, tohum=tohum, artirma=artirma)
    dogrulama_k = TidVeriKumesi("val", harita, aynalama_orani=0.0)

    # num_workers=0: Windows'ta cok islemcili yukleme sorun cikarabiliyor
    egitim_y = DataLoader(egitim_k, batch_size=E["yigin_boyutu"],
                          shuffle=True, num_workers=0, drop_last=False)
    dogrulama_y = DataLoader(dogrulama_k, batch_size=E["yigin_boyutu"],
                             shuffle=False, num_workers=0)

    model = BiGRU(sinif=len(siniflar)).to(cihaz)
    kayip_fn = nn.CrossEntropyLoss(label_smoothing=E["etiket_yumusatma"])
    iyilestirici = torch.optim.AdamW(model.parameters(), lr=E["ogrenme_orani"])

    print("=" * 72)
    print(f"cihaz: {cihaz}   sinif: {len(siniflar)}   "
          f"egitim/dogrulama: {len(egitim_k)}/{len(dogrulama_k)}   "
          f"parametre: {parametre_sayisi(model):,}")
    print(f"tohum: {tohum}   aynalama: {AYAR['artirma']['aynalama_orani']}   "
          f"diger veri artirma: {'ACIK' if artirma else 'kapali'}")
    print("=" * 72)
    print(f"{'donem':>6}{'eg.kayip':>11}{'eg.dog':>9}"
          f"{'dog.kayip':>12}{'dog.dog':>10}{'sure':>8}")

    en_iyi, en_iyi_donem, sabir, gecmis = 0.0, 0, 0, []
    klasor.mkdir(parents=True, exist_ok=True)

    for donem in range(1, E["azami_donem"] + 1):
        t0 = time.time()
        e_kayip, e_dog = bir_donem(model, egitim_y, kayip_fn, cihaz, iyilestirici)
        d_kayip, d_dog = bir_donem(model, dogrulama_y, kayip_fn, cihaz)
        sure = time.time() - t0
        gecmis.append({"donem": donem, "egitim_kayip": e_kayip, "egitim_dog": e_dog,
                       "dogrulama_kayip": d_kayip, "dogrulama_dog": d_dog})

        yildiz = ""
        if d_dog > en_iyi:
            en_iyi, en_iyi_donem, sabir = d_dog, donem, 0
            torch.save({"model": model.state_dict(), "harita": harita,
                        "siniflar": siniflar, "donem": donem, "dogrulama_dog": d_dog,
                        "tohum": tohum, "artirma": artirma},
                       klasor / "bigru_en_iyi.pt")
            yildiz = "  *"
        else:
            sabir += 1

        print(f"{donem:6d}{e_kayip:11.4f}{e_dog:9.3f}"
              f"{d_kayip:12.4f}{d_dog:10.3f}{sure:7.1f}s{yildiz}")
        if sabir >= E["erken_durdurma_sabir"]:
            print(f"{E['erken_durdurma_sabir']} donemdir iyilesme yok, duruluyor.")
            break

    with open(klasor / "egitim_gecmisi.json", "w", encoding="utf-8") as f:
        json.dump(gecmis, f, ensure_ascii=False, indent=2)
    print(f"-> en iyi dogrulama: %{100*en_iyi:.1f}  ({en_iyi_donem}. donem)\n")
    return en_iyi


def main():
    a = argparse.ArgumentParser(description="BiGRU egitimi; her deney kendi klasorune yazilir")
    a.add_argument("deney", help="deney adi, or. deney2_artirma")
    a.add_argument("--artirma", action="store_true", help="dondurme, olcekleme vb. acik")
    a.add_argument("--tekrar", type=int, default=3, help="kac kez egitilsin (varsayilan 3)")
    a = a.parse_args()

    kok = KOK / "outputs" / "models" / a.deney
    if kok.exists():
        print(f"[HATA] '{a.deney}' zaten var, ustune yazilmadi. Baska bir ad ver.")
        sys.exit(1)

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sonuclar = []
    for i in range(a.tekrar):
        # ilk tekrar deneyin ana klasorune, digerleri alt klasorlere
        klasor = kok if i == 0 else kok / f"tekrar{i + 1}"
        print(f"\n##### {a.deney}   tekrar {i + 1}/{a.tekrar}")
        sonuclar.append(tek_egitim(TOHUM + i, a.artirma, klasor, cihaz))

    ort, sapma = 100 * np.mean(sonuclar), 100 * np.std(sonuclar)
    tablo = KOK / "outputs" / "raporlar" / "deneyler.csv"
    yeni = not tablo.exists()
    with open(tablo, "a", encoding="utf-8-sig" if yeni else "utf-8", newline="") as f:
        w = csv.writer(f)
        if yeni:
            w.writerow(["tarih", "deney", "model", "artirma", "tekrar",
                        "dogrulama_ortalama", "dogrulama_sapma", "tek_tek"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), a.deney, "bigru",
                    "evet" if a.artirma else "hayir", a.tekrar,
                    f"{ort:.1f}", f"{sapma:.1f}",
                    " / ".join(f"{100*s:.1f}" for s in sonuclar)])

    print("=" * 72)
    print(f"DENEY BITTI: {a.deney}")
    print(f"tek tek  : " + "   ".join(f"%{100*s:.1f}" for s in sonuclar))
    print(f"ORTALAMA : %{ort:.1f}   (oynama: +-{sapma:.1f})")
    print("tablo    : outputs/raporlar/deneyler.csv")
    print("Test kumesine bakilmadi.")
    print("=" * 72)


if __name__ == "__main__":
    main()
