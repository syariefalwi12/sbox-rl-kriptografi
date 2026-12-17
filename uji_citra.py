"""
uji_citra.py - Uji enkripsi citra AES-128 CBC: S-box hasil RL vs S-box AES.
Citra uji (256x256): Moon (grayscale), Coffee (RGB), dan citra hitam polos (kasus terburuk).

    python uji_citra.py            (~3 menit; butuh matplotlib, scikit-image untuk membuat citra contoh)
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kripto.aes import fips197_check
from kripto.citra import CHI2_LIMIT, analyze, histogram
from kripto.galois import AES_SBOX

OUT, IMG = Path("hasil"), Path("citra_contoh")
KEY = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
IV = bytes.fromhex("f0e1d2c3b4a5968778695a4b3c2d1e0f")


def sample_images():
    IMG.mkdir(exist_ok=True)
    files = {"moon": IMG / "moon.png", "coffee": IMG / "coffee.png", "hitam": IMG / "hitam.png"}
    if not all(f.exists() for f in files.values()):
        from skimage import data
        Image.fromarray(data.moon()).resize((256, 256), Image.LANCZOS).save(files["moon"])
        cof = data.coffee()[:, 100:500]
        Image.fromarray(cof).resize((256, 256), Image.LANCZOS).save(files["coffee"])
        Image.fromarray(np.zeros((256, 256), dtype=np.uint8)).save(files["hitam"])
    return {k: np.array(Image.open(f)) for k, f in files.items()}


def figure(name, img, r):
    cmap = "gray" if img.ndim == 2 else None
    fig, ax = plt.subplots(1, 5, figsize=(20, 4))
    for a, im, t in zip(ax[:3], (img, r["enc"], r["dec"]),
                        ("Citra asli", "Terenkripsi (AES-CBC, S-box RL)", "Hasil dekripsi")):
        a.imshow(im, cmap=cmap, vmin=0, vmax=255)
        a.set_title(t)
        a.axis("off")
    ax[3].bar(range(256), histogram(img), width=1, color="#4c72b0")
    ax[3].set_title("Histogram citra asli")
    ax[4].bar(range(256), histogram(r["enc"]), width=1, color="#dd8452")
    ax[4].set_title("Histogram citra terenkripsi")
    for a in ax[3:]:
        a.set_xlim(0, 255)
        a.set_xlabel("Nilai piksel")
    plt.tight_layout()
    plt.savefig(OUT / f"citra_{name}.png", dpi=100)
    plt.close(fig)


def main():
    print("FIPS-197:", fips197_check())
    sb_rl = np.array(json.loads((OUT / "sbox_terbaik.json").read_text())["sbox"], dtype=np.uint8)
    sboxes = {"RL": sb_rl, "AES": AES_SBOX}
    rng = np.random.default_rng(185)
    keys = [(rng.bytes(16), rng.bytes(16)) for _ in range(5)]

    single, multi = [], []
    for name, img in sample_images().items():
        for lbl, sb in sboxes.items():
            r = analyze(img, KEY, IV, sb)
            k = r["kor_cipher"]
            single.append([name, lbl, f"{r['H_asli']:.5f}", f"{r['H_cipher']:.5f}", f"{r['NPCR']:.4f}",
                           f"{r['UACI']:.4f}", f"{r['NPCR_kunci']:.4f}", f"{r['chi2_cipher']:.2f}",
                           r["chi2_cipher"] < CHI2_LIMIT,
                           f"{k['horizontal']:.4f}/{k['vertikal']:.4f}/{k['diagonal']:.4f}", r["identik"]])
            if lbl == "RL":
                figure(name, img, r)
                Image.fromarray(r["enc"]).save(OUT / f"{name}_terenkripsi.png")
            rs = [analyze(img, kk, iv, sb) for kk, iv in keys]
            multi.append([name, lbl, f"{np.mean([x['H_cipher'] for x in rs]):.5f}",
                          f"{np.mean([x['NPCR'] for x in rs]):.4f}", f"{np.mean([x['UACI'] for x in rs]):.4f}",
                          f"{np.mean([x['NPCR_kunci'] for x in rs]):.4f}",
                          f"{sum(x['chi2_cipher'] < CHI2_LIMIT for x in rs)}/5"])
            print(name, lbl, single[-1][3:9], multi[-1][2:])

    with open(OUT / "uji_citra_kunci_tetap.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["citra", "sbox", "entropi_asli", "entropi_cipher", "NPCR", "UACI", "NPCR_kunci",
                    "chi2_cipher", "lolos_chi2", "korelasi_HVD_cipher", "dekripsi_identik"])
        w.writerows(single)
    with open(OUT / "uji_citra_5_kunci.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["citra", "sbox", "entropi", "NPCR", "UACI", "NPCR_kunci", "lolos_chi2"])
        w.writerows(multi)


if __name__ == "__main__":
    main()
