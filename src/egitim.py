"""
IP2 - Adim 4: Egitim.

Modeli egitim kumesinde egitir, her donem sonunda dogrulama kumesinde
olcer, iyilesme durunca kendiliginden durur ve en iyi modeli kaydeder.

TEST KUMESINE HIC BAKILMAZ. Test, butun kararlar bittikten sonra
Adim 5'te bir kez kullanilacak.

Calistirma (proje kokunden, .venv aktifken):
    python src\\egitim.py
"""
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


def main():
    tohumla()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    harita, siniflar = etiket_haritasi()
    serbest = aynalanabilir_siniflar()

    egitim_k = TidVeriKumesi("train", harita,
                             aynalama_orani=AYAR["artirma"]["aynalama_orani"],
                             aynalanabilir=serbest, tohum=TOHUM)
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
    print(f"cihaz            : {cihaz}"
          f"{' (' + torch.cuda.get_device_name(0) + ')' if cihaz.type == 'cuda' else ''}")
    print(f"sinif sayisi     : {len(siniflar)}")
    print(f"egitim / dogrulama: {len(egitim_k)} / {len(dogrulama_k)} ornek")
    print(f"aynalama orani   : {AYAR['artirma']['aynalama_orani']}"
          f"   (serbest sinif: {len(serbest) if serbest else 'hepsi'})")
    print(f"parametre        : {parametre_sayisi(model):,}")
    print(f"ogrenme orani    : {E['ogrenme_orani']}   yigin: {E['yigin_boyutu']}")
    print(f"erken durdurma   : {E['erken_durdurma_sabir']} donem iyilesme yoksa")
    print("=" * 72)
    print(f"{'donem':>6}{'eg.kayip':>11}{'eg.dog':>9}"
          f"{'dog.kayip':>12}{'dog.dog':>10}{'sure':>8}")

    en_iyi, en_iyi_donem, sabir = 0.0, 0, 0
    gecmis = []
    hedef = KOK / "outputs" / "models"
    hedef.mkdir(parents=True, exist_ok=True)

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
                        "siniflar": siniflar, "donem": donem,
                        "dogrulama_dog": d_dog},
                       hedef / "bigru_en_iyi.pt")
            yildiz = "  *"
        else:
            sabir += 1

        print(f"{donem:6d}{e_kayip:11.4f}{e_dog:9.3f}"
              f"{d_kayip:12.4f}{d_dog:10.3f}{sure:7.1f}s{yildiz}")

        if sabir >= E["erken_durdurma_sabir"]:
            print(f"\n{E['erken_durdurma_sabir']} donemdir iyilesme yok, duruluyor.")
            break

    with open(KOK / "outputs" / "raporlar" / "egitim_gecmisi.json", "w",
              encoding="utf-8") as f:
        json.dump(gecmis, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print(f"en iyi dogrulama dogrulugu : %{100*en_iyi:.1f}  ({en_iyi_donem}. donem)")
    print(f"kaydedildi                 : outputs/models/bigru_en_iyi.pt")
    print(f"gecmis                     : outputs/raporlar/egitim_gecmisi.json")
    print("\nTest kumesine henuz bakilmadi. Adim 5'te bir kez olculecek.")


if __name__ == "__main__":
    main()
