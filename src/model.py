"""
IP2 - Adim 3: Veri yukleyici ve model.

Iki parca:
  1. TidVeriKumesi  - .npz dosyasini okur, egitimde aynalama uygular
  2. BiGRU          - cift yonlu GRU sinif modeli

Dogrudan calistirilirsa kendi testlerini yapar:
    python src\\model.py
"""
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from src.config import AYAR                              # noqa: E402
from src.aynalama import aynala, aynalanabilir_siniflar  # noqa: E402
from src.artirma import artir                            # noqa: E402

BOYUT = AYAR["oznitelik"]["boyut"]            # 201
T     = AYAR["on_isleme"]["kare_sayisi"]      # 48


# --------------------------------------------------------------------
#  1. Veri kumesi
# --------------------------------------------------------------------
def etiket_haritasi():
    """AUTSL sinif numaralarini 0,1,2,... seklinde sirali indislere cevirir.

    Model '30' veya '212' gibi numaralarla calisamaz; 10 sinif icin
    0-9 arasi indis bekler. Harita egitim kumesinden kurulur.
    """
    y = np.load(KOK / "data" / "processed" / "veri_train.npz",
                allow_pickle=True)["y"]
    siniflar = sorted(set(int(v) for v in y))
    return {s: i for i, s in enumerate(siniflar)}, siniflar


class TidVeriKumesi(Dataset):
    """Bir bolmeyi (train/val/test) okur ve ornekleri tek tek verir.

    aynalama_orani > 0 ise, her ornek istendiginde zar atilir; tutarsa
    ornek aynalanmis haliyle dondurulur. Dosyaya hicbir sey yazilmaz,
    islem anliktir -> her turda farkli bir yarisi aynalanir.
    """

    def __init__(self, bolme, harita, aynalama_orani=0.0,
                 aynalanabilir=None, tohum=None, artirma=False):
        d = np.load(KOK / "data" / "processed" / f"veri_{bolme}.npz",
                    allow_pickle=True)
        self.X = d["X"].astype(np.float32)
        self.ham_y = d["y"].astype(np.int64)
        self.isaretci = d["isaretci"]
        self.video = d["video"]

        bilinmeyen = set(int(v) for v in self.ham_y) - set(harita)
        assert not bilinmeyen, f"{bolme}: egitimde olmayan sinif(lar): {bilinmeyen}"
        self.y = np.array([harita[int(v)] for v in self.ham_y], dtype=np.int64)

        self.aynalama_orani = aynalama_orani
        self.aynalanabilir = aynalanabilir      # None = hepsi serbest
        self.artirma = artirma                  # dondurme, olcekleme, ...
        self.rng = np.random.default_rng(tohum)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i]
        if self.aynalama_orani > 0:
            serbest = (self.aynalanabilir is None
                       or int(self.ham_y[i]) in self.aynalanabilir)
            if serbest and self.rng.random() < self.aynalama_orani:
                x = aynala(x)
        if self.artirma:
            x = artir(x, self.rng)
        return torch.from_numpy(np.ascontiguousarray(x)), int(self.y[i])


# --------------------------------------------------------------------
#  2. Model
# --------------------------------------------------------------------
class BiGRU(nn.Module):
    """Cift yonlu GRU.

    Akis:
        (yigin, 48, 201)
          -> LayerNorm      her ozelligi kendi olcegine getirir
          -> BiGRU          diziyi iki yonde okur
          -> ortalama       zaman ekseni ortalanir
          -> Linear         sinif skorlari
    """

    def __init__(self, boyut=BOYUT, gizli=None, sinif=10,
                 katman=2, dropout=0.3):
        super().__init__()
        gizli = gizli or AYAR["model"]["gizli_boyut"]        # 128
        self.giris_norm = nn.LayerNorm(boyut)
        self.gru = nn.GRU(
            input_size=boyut, hidden_size=gizli, num_layers=katman,
            batch_first=True, bidirectional=True,
            dropout=dropout if katman > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.cikis = nn.Linear(gizli * 2, sinif)     # *2: iki yon birlesiyor

    def forward(self, x):                 # x: (yigin, T, 201)
        x = self.giris_norm(x)
        o, _ = self.gru(x)                # o: (yigin, T, gizli*2)
        o = o.mean(dim=1)                 # (yigin, gizli*2)
        return self.cikis(self.dropout(o))


def parametre_sayisi(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------
#  Testler
# --------------------------------------------------------------------
def _testler():
    print("MODEL TESTLERI")
    m = BiGRU(sinif=10)
    x = torch.randn(4, T, BOYUT)
    y = m(x)
    kontroller = [
        ("cikti sekli (4, 10)", tuple(y.shape) == (4, 10)),
        ("NaN yok", not torch.isnan(y).any().item()),
        ("geri yayilim calisiyor", True),
    ]
    y.sum().backward()
    gradyan_var = any(p.grad is not None and p.grad.abs().sum() > 0
                      for p in m.parameters())
    kontroller[-1] = ("geri yayilim calisiyor", gradyan_var)

    for ad, ok in kontroller:
        print(f"  [{'OK ' if ok else 'HATA'}] {ad}")
    print(f"  egitilebilir parametre: {parametre_sayisi(m):,}")
    return all(o for _, o in kontroller)


def _gercek_veriyle():
    yol = KOK / "data" / "processed" / "veri_train.npz"
    if not yol.exists():
        print("\n(veri_train.npz yok, gercek veri testi atlandi)")
        return True

    harita, siniflar = etiket_haritasi()
    print(f"\nETIKET HARITASI  ({len(siniflar)} sinif)")
    print("  ", {s: i for s, i in list(harita.items())[:5]}, "...")

    serbest = aynalanabilir_siniflar()
    kume = TidVeriKumesi("train", harita, aynalama_orani=0.5,
                         aynalanabilir=serbest, tohum=0)
    print(f"\nVERI KUMESI")
    print(f"  ornek sayisi : {len(kume)}")
    x, e = kume[0]
    print(f"  bir ornek    : {tuple(x.shape)}  etiket {e}")

    # Aynalamanin calistigini gormek icin AYNALANMASI SERBEST bir ornek
    # secmeliyiz; kume[0] tesadufen 'INCELE' isaretli bir kelime olabilir.
    def _surum_sayisi(indis, kac=40):
        return len({kume[indis][0].numpy().tobytes() for _ in range(kac)})

    serbest_i = yasak_i = None
    for i in range(len(kume)):
        s = int(kume.ham_y[i])
        if serbest_i is None and (serbest is None or s in serbest):
            serbest_i = i
        if yasak_i is None and serbest is not None and s not in serbest:
            yasak_i = i
        if serbest_i is not None and (yasak_i is not None or serbest is None):
            break

    ayri = _surum_sayisi(serbest_i)
    print(f"  serbest ornek (indis {serbest_i}, sinif {kume.ham_y[serbest_i]}): "
          f"{ayri} farkli surum  (aynalama calisiyorsa 2)")

    yasak_ok = True
    if yasak_i is not None:
        y_ayri = _surum_sayisi(yasak_i)
        yasak_ok = (y_ayri == 1)
        print(f"  yasak ornek   (indis {yasak_i}, sinif {kume.ham_y[yasak_i]}): "
              f"{y_ayri} farkli surum  (hic aynalanmamali -> 1)")

    yukleyici = DataLoader(kume, batch_size=32, shuffle=True)
    xb, yb = next(iter(yukleyici))
    print(f"\nYIGIN")
    print(f"  girdi : {tuple(xb.shape)}")
    print(f"  etiket: {tuple(yb.shape)}  araligi {yb.min().item()}-{yb.max().item()}")

    m = BiGRU(sinif=len(siniflar))
    with torch.no_grad():
        cikti = m(xb)
    print(f"  cikti : {tuple(cikti.shape)}")
    return ayri == 2 and yasak_ok and tuple(cikti.shape) == (32, len(siniflar))


if __name__ == "__main__":
    a = _testler()
    b = _gercek_veriyle()
    print("\nTUM TESTLER GECTI" if (a and b) else "\n[HATA] bazi testler basarisiz")
    sys.exit(0 if (a and b) else 1)
