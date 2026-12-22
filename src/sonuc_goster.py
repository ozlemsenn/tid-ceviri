"""
Bir deneyin sonucunu gosterir (SADECE dogrulama kumesi; teste bakmaz).

Calistirma (proje kokunden, .venv aktifken):
    python src\\sonuc_goster.py deney1_bigru

Okur : outputs/models/<deney>/bigru_en_iyi.pt ve egitim_gecmisi.json
Yazar: outputs/raporlar/<deney>/sonuc.txt, kelimeler.csv, ogrenme_grafigi.png
"""
import csv
import json
import os
import pathlib
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from src.aynalama import aynala                                # noqa: E402
from src.degerlendirme import kelime_adlari, tahmin_et, topk   # noqa: E402
from src.model import BiGRU, TidVeriKumesi                     # noqa: E402


def main():
    modeller = KOK / "outputs" / "models"
    deney = sys.argv[1] if len(sys.argv) > 1 else "deney1_bigru"
    klasor = modeller / deney
    if not (klasor / "bigru_en_iyi.pt").exists():
        print(f"[HATA] Bulunamadi: {klasor / 'bigru_en_iyi.pt'}")
        print("Var olan deneyler:",
              ", ".join(p.name for p in modeller.iterdir() if p.is_dir()) or "yok")
        sys.exit(1)

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kayit = torch.load(klasor / "bigru_en_iyi.pt", map_location=cihaz, weights_only=False)
    model = BiGRU(sinif=len(kayit["siniflar"])).to(cihaz)
    model.load_state_dict(kayit["model"])
    adlar = kelime_adlari()
    ad = [adlar.get(s, str(s)) for s in kayit["siniflar"]]

    kume = TidVeriKumesi("val", kayit["harita"])
    y = kume.y
    olasilik = tahmin_et(model, kume.X, cihaz)
    tahmin = olasilik.argmax(1)
    dogru = tahmin == y
    ayna = topk(tahmin_et(model, np.stack([aynala(x) for x in kume.X]), cihaz), y, 1)

    kelimeler = sorted((float(dogru[y == i].mean()), ad[i],
                        int(dogru[y == i].sum()), int((y == i).sum()))
                       for i in range(len(ad)))
    n = len(ad)
    M = np.zeros((n, n), dtype=int)
    np.add.at(M, (y, tahmin), 1)
    np.fill_diagonal(M, 0)

    s = [f"DENEY: {deney}   (dogrulama kumesi, test DEGIL)", "=" * 56,
         f"En iyi donem            : {kayit['donem']}",
         f"Dogruluk                : %{100*dogru.mean():.1f}  ({dogru.sum()}/{len(y)})",
         f"Dogru cevap ilk 3'te    : %{100*topk(olasilik, y, 3):.1f}",
         f"Aynalanmis videolarda   : %{100*ayna:.1f}",
         "", "KISI BAZINDA"]
    for k in np.unique(kume.isaretci):
        m = kume.isaretci == k
        s.append(f"  isaretci {k:<3} %{100*dogru[m].mean():.1f}  ({dogru[m].sum()}/{m.sum()})")
    s += ["", "EN COK KARISANLAR (gercek -> modelin dedigi)"]
    for j in np.argsort(-M.ravel(), kind="stable")[:10]:
        a, b = divmod(int(j), n)
        if M[a, b]:
            s.append(f"  {ad[a]} -> {ad[b]}  ({M[a, b]} kez)")
    s += ["", "KELIMELER (en zordan en kolaya)"]
    s += [f"  {a:<16} {d:>2}/{t:<2}  %{100*o:.0f}" for o, a, d, t in kelimeler]
    metin = "\n".join(s)
    print(metin)

    hedef = KOK / "outputs" / "raporlar" / deney
    hedef.mkdir(parents=True, exist_ok=True)
    (hedef / "sonuc.txt").write_text(metin, encoding="utf-8-sig")
    with open(hedef / "kelimeler.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kelime", "dogru", "toplam", "oran"])
        w.writerows([a, d, t, round(o, 3)] for o, a, d, t in kelimeler)

    gecmis_yolu = klasor / "egitim_gecmisi.json"
    if gecmis_yolu.exists():
        shutil.copy2(gecmis_yolu, hedef / gecmis_yolu.name)
        g = json.loads(gecmis_yolu.read_text(encoding="utf-8"))
        x = [r["donem"] for r in g]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for anahtar, renk, isim in (("egitim_dog", "#8a9aa5", "Çalıştığı videolar (eğitim)"),
                                    ("dogrulama_dog", "#b4413c", "Görmediği kişiler (doğrulama)")):
            v = [100 * r[anahtar] for r in g]
            ax.plot(x, v, color=renk, lw=2, label=isim)
        e = kayit["donem"]
        ax.scatter([e], [100 * kayit["dogrulama_dog"]], color="#b4413c", zorder=3)
        ax.annotate(f"en iyi: %{100*kayit['dogrulama_dog']:.1f} ({e}. tur)".replace(".", ",", 1),
                    (e, 100 * kayit["dogrulama_dog"]), textcoords="offset points",
                    xytext=(0, -22), ha="center", color="#b4413c")
        ax.set(xlabel="Tur (dönem)", ylabel="Doğruluk (%)", ylim=(0, 102))
        ax.legend(frameon=False, loc="lower right")
        ax.grid(alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(hedef / "ogrenme_grafigi.png", dpi=160)

    print("\nKaydedildi: outputs/raporlar/" + deney + "/")
    if os.name == "nt":                       # Windows: klasoru ac
        os.startfile(hedef)


if __name__ == "__main__":
    main()
