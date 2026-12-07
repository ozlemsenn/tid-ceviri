"""
Canli kamera testi  (IP5'in erken provasi)

Kameradan isaret kaydeder, egitilmis modele sorar, tahmini ekranda gosterir.

Tuslar:
    BOSLUK  kaydi baslat / bitir
    Q       cik

Calistirma (proje kokunden, .venv aktifken):
    python src\\canli_test.py

NOT: on isleme adimlari (kirpma, 48 kareye sabitleme, normalizasyon)
on_isleme.py'den ice aktarilir. Egitimle canli sistem arasinda fark
olmamasi icin tek kaynak kullanilir.
"""
import pathlib
import sys
import urllib.request

import cv2
import numpy as np
import torch
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from src.config import AYAR                                   # noqa: E402
from src.on_isleme import kirp, sabitle, normalize            # noqa: E402
from src.model import BiGRU                                   # noqa: E402

POZ_NOKTA = AYAR["oznitelik"]["poz_nokta"]
EL_NOKTA  = AYAR["oznitelik"]["el_nokta"]
BOYUT     = AYAR["oznitelik"]["boyut"]
SOL_BILEK = AYAR["oznitelik"]["sol_bilek_index"]
SAG_BILEK = AYAR["oznitelik"]["sag_bilek_index"]
ESIK      = AYAR["cikarim"]["guven_esigi"]
AZAMI_KARE = 90          # ~3 saniye

MODEL_KLASOR = KOK / "models"
MODELLER = {
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_full.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/1/pose_landmarker_full.task",
}


def modelleri_indir():
    MODEL_KLASOR.mkdir(exist_ok=True)
    for ad, url in MODELLER.items():
        yol = MODEL_KLASOR / ad
        if not yol.exists():
            print(f"indiriliyor: {ad} ...")
            urllib.request.urlretrieve(url, yol)
    return MODEL_KLASOR


def _bos(n):
    return np.zeros(n * 3, dtype=np.float32)


def _duzlestir(noktalar, kac):
    d = np.empty(kac * 3, dtype=np.float32)
    for i in range(kac):
        n = noktalar[i]
        d[i*3 : i*3+3] = (n.x, n.y, n.z)
    return d


def kare_vektoru(poz_sonuc, el_sonuc):
    """Bir karenin 201 sayilik vektorunu uretir.
    ozellik_cikarim.py'deki mantigin aynisi."""
    if poz_sonuc.pose_landmarks:
        pl = poz_sonuc.pose_landmarks[0]
        poz_vek = _duzlestir(pl, POZ_NOKTA)
        sol_b = (pl[SOL_BILEK].x, pl[SOL_BILEK].y)
        sag_b = (pl[SAG_BILEK].x, pl[SAG_BILEK].y)
    else:
        poz_vek, sol_b, sag_b = _bos(POZ_NOKTA), None, None

    eller = el_sonuc.hand_landmarks or []
    sol_vek, sag_vek = _bos(EL_NOKTA), _bos(EL_NOKTA)

    def uz(el, b):
        return (el[0].x - b[0]) ** 2 + (el[0].y - b[1]) ** 2

    if eller and sol_b is not None:
        if len(eller) == 1:
            e = eller[0]
            if uz(e, sol_b) < uz(e, sag_b):
                sol_vek = _duzlestir(e, EL_NOKTA)
            else:
                sag_vek = _duzlestir(e, EL_NOKTA)
        else:
            a, b = eller[0], eller[1]
            if uz(a, sol_b) + uz(b, sag_b) <= uz(a, sag_b) + uz(b, sol_b):
                sol_vek, sag_vek = _duzlestir(a, EL_NOKTA), _duzlestir(b, EL_NOKTA)
            else:
                sol_vek, sag_vek = _duzlestir(b, EL_NOKTA), _duzlestir(a, EL_NOKTA)
    elif eller:
        sol_vek = _duzlestir(eller[0], EL_NOKTA)
        if len(eller) > 1:
            sag_vek = _duzlestir(eller[1], EL_NOKTA)

    return np.concatenate([poz_vek, sol_vek, sag_vek]), poz_vek, eller


def noktalari_ciz(kare, poz_sonuc, el_sonuc):
    """Tespit ham goruntude yapilir, ekran ise aynalanmis gosterilir;
    bu yuzden cizerken x'i ters ceviriyoruz."""
    y, x = kare.shape[:2]
    if poz_sonuc.pose_landmarks:
        for n in poz_sonuc.pose_landmarks[0][:POZ_NOKTA]:
            cv2.circle(kare, (int((1 - n.x) * x), int(n.y * y)), 3, (0, 200, 255), -1)
    for el in (el_sonuc.hand_landmarks or []):
        for n in el:
            cv2.circle(kare, (int((1 - n.x) * x), int(n.y * y)), 3, (0, 255, 120), -1)


def yazi(kare, metin, konum, renk=(255, 255, 255), boyut=0.7, kalin=2):
    cv2.putText(kare, metin, konum, cv2.FONT_HERSHEY_SIMPLEX,
                boyut, (0, 0, 0), kalin + 3, cv2.LINE_AA)
    cv2.putText(kare, metin, konum, cv2.FONT_HERSHEY_SIMPLEX,
                boyut, renk, kalin, cv2.LINE_AA)


def main():
    kayit_yolu = KOK / "outputs" / "models" / "bigru_en_iyi.pt"
    if not kayit_yolu.exists():
        print(f"[HATA] model yok: {kayit_yolu}")
        sys.exit(1)

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kayit = torch.load(kayit_yolu, map_location=cihaz, weights_only=False)
    siniflar = kayit["siniflar"]

    import csv
    adlar = {}
    csv_yol = KOK / "data" / "raw" / "secilen_60_kelime.csv"
    if csv_yol.exists():
        with open(csv_yol, encoding="utf-8-sig", newline="") as f:
            adlar = {int(s["ClassId"]): s["TR"] for s in csv.DictReader(f)}
    etiket = [adlar.get(s, str(s)) for s in siniflar]

    model = BiGRU(sinif=len(siniflar)).to(cihaz)
    model.load_state_dict(kayit["model"])
    model.eval()

    klasor = modelleri_indir()
    el_d = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(klasor / "hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_hands=2))
    poz_d = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(klasor / "pose_landmarker_full.task")),
            running_mode=vision.RunningMode.VIDEO, num_poses=1))

    kamera = cv2.VideoCapture(0)
    if not kamera.isOpened():
        print("[HATA] kamera acilamadi")
        sys.exit(1)

    print("\nBOSLUK = kaydi baslat/bitir      Q = cik")
    print(f"model {len(siniflar)} kelime biliyor: {', '.join(etiket)}\n")

    kaydediyor, tampon, zaman = False, [], 0
    sonuc_metni, sonuc_sayac = "", 0

    while True:
        ok, kare = kamera.read()
        if not ok:
            break
        # ONEMLI: tespit HAM goruntude yapilir (AUTSL videolari da aynalanmamis).
        # Ekrani ayna gibi gostermek sadece kullanici rahatligi icindir.
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        resim = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        zaman += 33

        poz_sonuc = poz_d.detect_for_video(resim, zaman)
        el_sonuc = el_d.detect_for_video(resim, zaman)

        kare = cv2.flip(kare, 1)          # yalnizca gosterim icin ayna
        noktalari_ciz(kare, poz_sonuc, el_sonuc)

        if kaydediyor:
            vek, _, _ = kare_vektoru(poz_sonuc, el_sonuc)
            tampon.append(vek)
            yazi(kare, f"KAYIT  {len(tampon)}/{AZAMI_KARE}", (12, 32), (60, 60, 255))
            if len(tampon) >= AZAMI_KARE:
                kaydediyor = False

        if not kaydediyor and tampon:
            dizi = np.stack(tampon).astype(np.float32)
            tampon = []
            dizi, _ = kirp(dizi)
            if len(dizi) >= 5:
                dizi = sabitle(dizi)
                dizi, ok_n = normalize(dizi)
                if ok_n:
                    with torch.no_grad():
                        o = torch.softmax(
                            model(torch.from_numpy(dizi[None]).to(cihaz)), 1)[0]
                    ust = torch.topk(o, min(3, len(siniflar)))
                    satirlar = [f"{etiket[i]} %{100*p:.0f}"
                                for p, i in zip(ust.values.tolist(), ust.indices.tolist())]
                    if ust.values[0] < ESIK:
                        satirlar.insert(0, "(emin degilim)")
                    sonuc_metni = " | ".join(satirlar)
                else:
                    sonuc_metni = "omuzlar bulunamadi"
            else:
                sonuc_metni = "yeterli kare yok"
            sonuc_sayac = 90
            print("->", sonuc_metni)

        if sonuc_sayac > 0:
            yazi(kare, sonuc_metni, (12, kare.shape[0] - 24), (120, 255, 120), 0.8)
            sonuc_sayac -= 1

        if not kaydediyor and sonuc_sayac == 0:
            yazi(kare, "BOSLUK = kaydet    Q = cik", (12, 32), (220, 220, 220), 0.6, 1)

        cv2.imshow("TID canli test", kare)
        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        if tus == ord(" "):
            if kaydediyor:
                kaydediyor = False
            else:
                kaydediyor, tampon, sonuc_sayac = True, [], 0

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
