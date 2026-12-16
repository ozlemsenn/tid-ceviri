# =====================================================================
#  IP1 - Adim 2: MediaPipe ile oznitelik cikarimi  (60 kelime surumu)
#  Kaggle notebook'unda tek hucreye yapistirilir.
#
#  YENI: ara kayit. Her 300 videoda bir diske yazar; calistirma
#  yarida kesilirse ayni hucreyi tekrar calistirmak kaldigi yerden
#  devam ettirir, bastan islemez.
# =====================================================================

# ----------------------------- AYARLAR -------------------------------
VERI_KOK = "/kaggle/input/datasets/ngphmng/autsl-dataset/AUTSL/"
CIKTI    = "/kaggle/working"
MODEL_KLASOR = "/tmp/mp_modeller"      # cikti klasorune karismasin

# 60 kelime uc parcaya bolundu. Her calistirmada BIRINI sec.
PARCA1 = [2, 7, 13, 14, 15, 20, 21, 22, 27, 29, 30, 34, 35, 38, 42, 43, 52, 55, 58, 64]
PARCA2 = [65, 73, 76, 77, 78, 82, 83, 86, 94, 96, 100, 103, 111, 114, 122, 136, 137, 138, 141, 143]
PARCA3 = [144, 148, 154, 157, 165, 175, 179, 182, 183, 185, 189, 193, 203, 204, 209, 212, 218, 220, 222, 223]

SECILEN_SINIFLAR = PARCA1          # <<<<<< HER CALISTIRMADA BUNU DEGISTIR
PARCA_ADI        = "parca1"        # <<<<<< ve bunu

TEST_MODU   = True     # True iken her bolmeden sadece 3 video isler
ARA_KAYIT   = 300      # kac videoda bir diske yazsin

POZ_NOKTA   = 25
EL_NOKTA    = 21
SOL_BILEK   = 15
SAG_BILEK   = 16
BOYUT       = POZ_NOKTA * 3 + EL_NOKTA * 3 * 2      # = 201
# ---------------------------------------------------------------------

# ---- 0. MediaPipe kurulu mu? -----------------------------------------
import os, subprocess, sys

try:
    import mediapipe  # noqa: F401
except ImportError:
    print("mediapipe bulunamadi, kuruluyor...")
    if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe"]).returncode:
        raise SystemExit(
            "\n*** mediapipe KURULAMADI ***\n"
            "Muhtemelen internet kapali.\n"
            "Sag panel -> Settings -> Internet -> On, sonra tekrar calistir.\n")
    print("mediapipe kuruldu.")

import glob, json, time, urllib.request
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---- 1. Model dosyalari (cikti klasorune degil, /tmp'ye) --------------
os.makedirs(MODEL_KLASOR, exist_ok=True)
MODELLER = {
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_full.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/1/pose_landmarker_full.task",
}
for ad, url in MODELLER.items():
    hedef = os.path.join(MODEL_KLASOR, ad)
    if not os.path.exists(hedef):
        print(f"indiriliyor: {ad}")
        try:
            urllib.request.urlretrieve(url, hedef)
        except Exception as hata:
            raise SystemExit(f"\n*** Model indirilemedi ({type(hata).__name__}) ***\n"
                             "Internet'i acip tekrar dene.\n")
    print(f"  {ad}: {os.path.getsize(hedef)/1e6:.1f} MB")

# ---- 2. Dedektorler ---------------------------------------------------
el_dedektor = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=os.path.join(MODEL_KLASOR, "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2, min_hand_detection_confidence=0.5))
poz_dedektor = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=os.path.join(MODEL_KLASOR, "pose_landmarker_full.task")),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))

_zaman = {"ms": 0}


def _bos(n):
    return np.zeros(n * 3, dtype=np.float32)


def _duzlestir(noktalar, kac):
    d = np.empty(kac * 3, dtype=np.float32)
    for i in range(kac):
        n = noktalar[i]
        d[i*3 : i*3+3] = (n.x, n.y, n.z)
    return d


def video_isle(yol):
    kap = cv2.VideoCapture(yol)
    if not kap.isOpened():
        return None, {"hata": "acilamadi"}
    fps = kap.get(cv2.CAP_PROP_FPS) or 30.0
    kareler, poz_var, sol_var, sag_var = [], 0, 0, 0

    while True:
        ok, kare = kap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        resim = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        _zaman["ms"] += max(1, int(1000 / fps))
        ts = _zaman["ms"]

        poz_sonuc = poz_dedektor.detect_for_video(resim, ts)
        el_sonuc  = el_dedektor.detect_for_video(resim, ts)

        if poz_sonuc.pose_landmarks:
            pl = poz_sonuc.pose_landmarks[0]
            poz_vek = _duzlestir(pl, POZ_NOKTA)
            poz_var += 1
            sol_bilek = (pl[SOL_BILEK].x, pl[SOL_BILEK].y)
            sag_bilek = (pl[SAG_BILEK].x, pl[SAG_BILEK].y)
        else:
            poz_vek, sol_bilek, sag_bilek = _bos(POZ_NOKTA), None, None

        # eller: iki olasi eslesmeden toplam uzakligi kucuk olani sec
        eller = el_sonuc.hand_landmarks or []
        sol_vek, sag_vek = _bos(EL_NOKTA), _bos(EL_NOKTA)

        def _uzaklik(el, bilek):
            return (el[0].x - bilek[0]) ** 2 + (el[0].y - bilek[1]) ** 2

        if eller and sol_bilek is not None:
            if len(eller) == 1:
                e = eller[0]
                if _uzaklik(e, sol_bilek) < _uzaklik(e, sag_bilek):
                    sol_vek = _duzlestir(e, EL_NOKTA); sol_var += 1
                else:
                    sag_vek = _duzlestir(e, EL_NOKTA); sag_var += 1
            else:
                a, b = eller[0], eller[1]
                duz    = _uzaklik(a, sol_bilek) + _uzaklik(b, sag_bilek)
                capraz = _uzaklik(a, sag_bilek) + _uzaklik(b, sol_bilek)
                if duz <= capraz:
                    sol_vek, sag_vek = _duzlestir(a, EL_NOKTA), _duzlestir(b, EL_NOKTA)
                else:
                    sol_vek, sag_vek = _duzlestir(b, EL_NOKTA), _duzlestir(a, EL_NOKTA)
                sol_var += 1; sag_var += 1
        elif eller:
            sol_vek = _duzlestir(eller[0], EL_NOKTA); sol_var += 1
            if len(eller) > 1:
                sag_vek = _duzlestir(eller[1], EL_NOKTA); sag_var += 1

        kareler.append(np.concatenate([poz_vek, sol_vek, sag_vek]))

    kap.release()
    if not kareler:
        return None, {"hata": "kare yok"}
    n = len(kareler)
    return np.stack(kareler), {
        "kare_sayisi": n, "poz_oran": poz_var / n,
        "sol_el_oran": sol_var / n, "sag_el_oran": sag_var / n,
    }


# ---- 3. Ara kayit yardimcilari ---------------------------------------
def ara_dosyalar(bolme):
    return sorted(glob.glob(f"{CIKTI}/_ara_{PARCA_ADI}_{bolme}_*.npz"))


def yapilanlari_yukle(bolme):
    """Onceki calistirmadan kalan ara kayitlari okur."""
    ozellik, kalite = {}, []
    for d in ara_dosyalar(bolme):
        ozellik.update(dict(np.load(d)))
    kyol = f"{CIKTI}/_ara_{PARCA_ADI}_{bolme}_kalite.json"
    if os.path.exists(kyol):
        with open(kyol, encoding="utf-8") as f:
            kalite = json.load(f)
    return ozellik, kalite


def ara_kaydet(bolme, yeni, kalite, no):
    np.savez_compressed(f"{CIKTI}/_ara_{PARCA_ADI}_{bolme}_{no:03d}.npz", **yeni)
    with open(f"{CIKTI}/_ara_{PARCA_ADI}_{bolme}_kalite.json", "w", encoding="utf-8") as f:
        json.dump(kalite, f)


# ---- 4. Bolmeleri isle -----------------------------------------------
def bolme_isle(csv_adi, klasor):
    df = pd.read_csv(VERI_KOK + csv_adi, header=None, names=["video", "sinif"])
    df = df[df["sinif"].isin(SECILEN_SINIFLAR)].reset_index(drop=True)
    if TEST_MODU:
        df = df.head(3)

    ozellik, kalite = yapilanlari_yukle(klasor)
    yapilan = set(ozellik)
    kalan = df[~df["video"].isin(yapilan)]

    print(f"\n=== {csv_adi}: {len(df)} video "
          f"({len(yapilan)} zaten yapilmis, {len(kalan)} kaldi) ===")
    if len(kalan) == 0:
        print("  hepsi hazir, atlandi")
        return pd.DataFrame(kalite), 0.0

    yeni, no, t0 = {}, len(ara_dosyalar(klasor)), time.time()
    for sayac, (_, satir) in enumerate(kalan.iterrows(), 1):
        dizi, ist = video_isle(f"{VERI_KOK}{klasor}/{satir['video']}")
        if dizi is None:
            print(f"  ATLANDI {satir['video']}: {ist.get('hata')}")
            continue
        yeni[satir["video"]] = dizi
        kalite.append({"video": satir["video"], "sinif": int(satir["sinif"]), **ist})

        if sayac % ARA_KAYIT == 0:
            no += 1
            ara_kaydet(klasor, yeni, kalite, no)
            yeni = {}
            print(f"  [ara kayit {no}] {sayac}/{len(kalan)}")

        if sayac % 50 == 0 or sayac == len(kalan):
            gecen = time.time() - t0
            hiz = sayac / gecen
            print(f"  {sayac}/{len(kalan)}  {hiz:.2f} video/sn  "
                  f"kalan ~{(len(kalan)-sayac)/hiz/60:.0f} dk")

    if yeni:
        no += 1
        ara_kaydet(klasor, yeni, kalite, no)

    ozellik, kalite = yapilanlari_yukle(klasor)
    hedef = f"{CIKTI}/ozellik_{PARCA_ADI}_{klasor}.npz"
    np.savez_compressed(hedef, **ozellik)
    print(f"  -> {hedef}  ({os.path.getsize(hedef)/1e6:.1f} MB, {len(ozellik)} video)")
    for d in ara_dosyalar(klasor):          # ara dosyalari temizle
        os.remove(d)
    return pd.DataFrame(kalite), time.time() - t0


print(f"\n{'='*58}\nPARCA: {PARCA_ADI}   ({len(SECILEN_SINIFLAR)} sinif)"
      f"\nTEST_MODU: {TEST_MODU}\n{'='*58}")

tum_kalite, toplam_sure = [], 0
for csv_adi, klasor in [("train.csv", "train"), ("val.csv", "val"), ("test.csv", "test")]:
    k, s = bolme_isle(csv_adi, klasor)
    if len(k):
        k["bolme"] = klasor
        tum_kalite.append(k)
    toplam_sure += s

kalite = pd.concat(tum_kalite, ignore_index=True)
kalite["en_az_bir_el"] = kalite[["sol_el_oran", "sag_el_oran"]].max(axis=1)
kalite.to_csv(f"{CIKTI}/kalite_{PARCA_ADI}.csv", index=False, encoding="utf-8-sig")

print("\n" + "=" * 58)
print(f"Toplam video      : {len(kalite)}")
print(f"Bu oturum suresi  : {toplam_sure/60:.1f} dakika")
if toplam_sure > 0:
    print(f"Ortalama hiz      : {len(kalite)/toplam_sure:.2f} video/saniye")
print(f"Poz tespit orani  : {kalite['poz_oran'].mean():.1%}")
print(f"Sol el orani      : {kalite['sol_el_oran'].mean():.1%}")
print(f"Sag el orani      : {kalite['sag_el_oran'].mean():.1%}")
print(f"En az bir el      : {kalite['en_az_bir_el'].mean():.1%}   (IP1 hedefi: >= %90)")

# kelime bazinda en kotu besli
kb = kalite.groupby("sinif")["en_az_bir_el"].mean().sort_values()
print(f"\nEl tespiti en dusuk 5 sinif:")
for s, v in kb.head(5).items():
    print(f"   sinif {s:>4}: %{100*v:.1f}")
print("=" * 58)
