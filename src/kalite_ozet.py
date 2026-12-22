"""
kalite_ozet.py — Oznitelik cikarimi kalite raporlarini ozetler ve sekil uretir.

Ne yapar:
  1. outputs/raporlar/ icindeki tum kalite_parca*.csv dosyalarini bulur
  2. secilen_60_kelime.csv ile birlestirip her sinifa Turkce adini verir
  3. Parca parca ve toplam ozeti ekrana yazar
  4. Sinif basina el tespit oranini yatay cubuk grafik olarak cizer
     -> outputs/figures/el_tespit_siniflar.png
  5. Sinif basina ozeti CSV olarak kaydeder
     -> outputs/raporlar/sinif_kalite_ozeti.csv

"""

import glob
import os

import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")           
    import matplotlib.pyplot as plt
except ImportError:
    print("HATA: matplotlib kurulu degil. Once sunu calistir:")
    print("    pip install matplotlib")
    raise SystemExit(1)

# ---------------------------------------------------------------- ayarlar
RAPOR_KLASORU  = "outputs/raporlar"
SEKIL_KLASORU  = "outputs/figures"
KELIME_DOSYASI = "data/raw/secilen_60_kelime.csv"
ESIK           = 90.0               # IP1 olcutu: en az bir el >= %90


def kalite_dosyalarini_oku():
    """Tum kalite_parcaN.csv dosyalarini okuyup tek tabloda birlestirir."""
    desen = os.path.join(RAPOR_KLASORU, "kalite_parca*.csv")
    yollar = sorted(glob.glob(desen))

    if not yollar:
        print(f"HATA: {desen} desenine uyan dosya yok.")
        print("Kalite raporlarini outputs/raporlar/ icine indirdigini kontrol et.")
        raise SystemExit(1)

    parcalar = []
    for yol in yollar:
        ad = os.path.splitext(os.path.basename(yol))[0]   # kalite_parca1
        parca = ad.replace("kalite_", "")                 # parca1
        d = pd.read_csv(yol)
        d["parca"] = parca
        parcalar.append(d)
        print(f"  okundu: {yol}  ({len(d)} video)")

    return pd.concat(parcalar, ignore_index=True)


def kelime_adlarini_ekle(d):
    """ClassId -> Turkce kelime eslemesini ekler."""
    if not os.path.exists(KELIME_DOSYASI):
        print(f"UYARI: {KELIME_DOSYASI} bulunamadi, kelime adlari bos kalacak.")
        d["TR"] = d["sinif"].astype(str)
        return d

    k = pd.read_csv(KELIME_DOSYASI)
    d = d.merge(k[["ClassId", "TR"]], left_on="sinif", right_on="ClassId", how="left")
    eksik = d["TR"].isna().sum()
    if eksik:
        print(f"UYARI: {eksik} videonun sinifi kelime listesinde yok.")
        d["TR"] = d["TR"].fillna(d["sinif"].astype(str))
    return d


def gercek_orani_kullan(d):
    """on_isleme.py kare kare 'sol VEYA sag el var mi' olcumunu yazdiysa onu kullanir.

    Kaggle raporundaki en_az_bir_el = max(sol, sag); bu bir ALT SINIRDIR,
    cunku sol elin gorunup sagin gorunmedigi kareleri saymaz.
    """
    yol = os.path.join(RAPOR_KLASORU, "el_tespit_video.csv")
    if not os.path.exists(yol):
        print("NOT: el_tespit_video.csv yok; oranlar alt sinirdir. "
              "Once src/on_isleme.py calistir.")
        return d
    e = pd.read_csv(yol)[["video", "el_var_oran"]]
    d = d.merge(e, on="video", how="left")
    eksik = int(d["el_var_oran"].isna().sum())
    if eksik:
        print(f"UYARI: {eksik} videonun kare kare olcumu yok, src/on_isleme.py'yi tekrar calistir.")
        raise SystemExit(1)
    d["en_az_bir_el"] = d["el_var_oran"]
    return d


def parca_ozeti(d):
    """Her parca icin ve toplam icin ozet satirlari uretir."""
    satirlar = []
    for parca, g in d.groupby("parca"):
        satirlar.append({
            "parca":      parca,
            "kelime":     g["sinif"].nunique(),
            "video":      len(g),
            "poz":        round(g["poz_oran"].mean() * 100, 1),
            "sol_el":     round(g["sol_el_oran"].mean() * 100, 1),
            "sag_el":     round(g["sag_el_oran"].mean() * 100, 1),
            "en_az_bir":  round(g["en_az_bir_el"].mean() * 100, 1),
        })

    satirlar.append({
        "parca":      "TOPLAM",
        "kelime":     d["sinif"].nunique(),
        "video":      len(d),
        "poz":        round(d["poz_oran"].mean() * 100, 1),
        "sol_el":     round(d["sol_el_oran"].mean() * 100, 1),
        "sag_el":     round(d["sag_el_oran"].mean() * 100, 1),
        "en_az_bir":  round(d["en_az_bir_el"].mean() * 100, 1),
    })
    return pd.DataFrame(satirlar)


def bolme_ozeti(d):
    """train/val/test basina video sayisi."""
    return (d.groupby(["parca", "bolme"]).size()
             .unstack(fill_value=0)
             .reindex(columns=["train", "val", "test"], fill_value=0))


def sinif_ozeti(d):
    """Sinif basina ortalama oranlar, en kotuden iyiye sirali."""
    g = (d.groupby(["sinif", "TR"])
           .agg(video=("video", "count"),
                poz=("poz_oran", "mean"),
                sol_el=("sol_el_oran", "mean"),
                sag_el=("sag_el_oran", "mean"),
                en_az_bir=("en_az_bir_el", "mean"))
           .reset_index())

    for s in ["poz", "sol_el", "sag_el", "en_az_bir"]:
        g[s] = (g[s] * 100).round(1)

    return g.sort_values("en_az_bir").reset_index(drop=True)


def sekil_ciz(g, yol):
    """Sinif basina el tespit oranini yatay cubuk grafik olarak cizer."""
    os.makedirs(os.path.dirname(yol), exist_ok=True)

    n = len(g)
    yuk = max(4.0, 0.26 * n + 1.4)
    fig, ax = plt.subplots(figsize=(8.5, yuk))

    # olcutun altinda kalanlar koyu -> hangi kelimeler sinirda, bir bakista
    renkler = ["#b4413c" if v < ESIK else "#7a9fb5" for v in g["en_az_bir"]]

    ax.barh(range(n), g["en_az_bir"], color=renkler, height=0.72)
    ax.set_yticks(range(n))
    ax.set_yticklabels(g["TR"], fontsize=9)
    ax.invert_yaxis()                                 # en kotu en ustte

    ax.axvline(ESIK, color="#333333", linestyle="--", linewidth=1.1)
    ax.text(ESIK + 0.4, -0.9, f"IP1 olcutu  %{ESIK:.0f}",
            fontsize=8.5, color="#333333", va="center")

    for i, v in enumerate(g["en_az_bir"]):
        ax.text(v + 0.4, i, f"{v:.1f}", va="center", fontsize=8, color="#444444")

    alt = max(60.0, g["en_az_bir"].min() - 8)
    ax.set_xlim(alt, 103)
    ax.set_xlabel("Karelerin yuzde kacinda en az bir el tespit edildi (%)", fontsize=9.5)
    ax.set_title(f"Sinif basina el tespit orani  ({n} kelime, "
                 f"{int(g['video'].sum())} video)", fontsize=11.5, pad=12)

    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(yol, dpi=160)
    plt.close(fig)


def main():
    print("=" * 62)
    print("KALITE RAPORU OZETI")
    print("=" * 62)

    d = kalite_dosyalarini_oku()
    d = kelime_adlarini_ekle(d)
    d = gercek_orani_kullan(d)

    print("\n--- Parca bazinda ozet (oranlar yuzde) ---")
    print(parca_ozeti(d).to_string(index=False))

    print("\n--- Bolme basina video sayisi ---")
    print(bolme_ozeti(d).to_string())

    g = sinif_ozeti(d)

    print(f"\n--- Sinif basina el tespit orani (en kotuden iyiye) ---")
    print(g[["sinif", "TR", "video", "en_az_bir"]].to_string(index=False))

    esik_alti = g[g["en_az_bir"] < ESIK]
    print(f"\nIP1 olcutunun ({ESIK:.0f}%) altinda kalan sinif: {len(esik_alti)} / {len(g)}")
    if len(esik_alti):
        print("  " + ", ".join(f"{r.TR} (%{r.en_az_bir})" for r in esik_alti.itertuples()))

    print(f"\nGenel ortalama en az bir el : %{d['en_az_bir_el'].mean() * 100:.1f}")
    print(f"Genel ortalama poz          : %{d['poz_oran'].mean() * 100:.1f}")

    # kayitlar
    os.makedirs(RAPOR_KLASORU, exist_ok=True)
    ozet_yolu = os.path.join(RAPOR_KLASORU, "sinif_kalite_ozeti.csv")
    g.to_csv(ozet_yolu, index=False, encoding="utf-8-sig")

    sekil_yolu = os.path.join(SEKIL_KLASORU, "el_tespit_siniflar.png")
    sekil_ciz(g, sekil_yolu)

    print("\n" + "=" * 62)
    print(f"Kaydedildi: {ozet_yolu}")
    print(f"Kaydedildi: {sekil_yolu}")
    print("=" * 62)


if __name__ == "__main__":
    main()
