"""
citra.py - Enkripsi citra dengan AES custom dan metrik analisisnya.

Entropi  H = -sum p(i) log2 p(i)                (ideal 8)
NPCR     = persentase piksel berbeda           (ideal ~99,61 %)
UACI     = rata-rata |C1 - C2| / 255           (ideal ~33,46 %)
Histogram + uji chi-square (df 255, alpha 0,05, batas 293,25)
Korelasi piksel bertetangga (H/V/D) dan sensitivitas kunci (tambahan).

Uji NPCR/UACI: piksel pertama citra asli diubah +1, dienkripsi ulang dengan kunci & IV sama,
lalu dua citra terenkripsi dibandingkan (pada CBC perubahan menjalar ke seluruh blok berikutnya).
Uji sensitivitas kunci: satu bit kunci dibalik, citra yang sama dienkripsi ulang, lalu dibandingkan.
"""
import numpy as np

from .aes import AES128

CHI2_LIMIT = 293.25


def entropy(img):
    p = np.bincount(np.asarray(img, dtype=np.uint8).ravel(), minlength=256) / np.size(img)
    p = p[p > 0]
    return float(abs(-(p * np.log2(p)).sum()))


def histogram(img):
    return np.bincount(np.asarray(img, dtype=np.uint8).ravel(), minlength=256)


def chi_square(img):
    h = histogram(img)
    e = np.size(img) / 256
    return float(((h - e) ** 2).sum() / e)


def npcr(a, b):
    return float(np.mean(np.asarray(a) != np.asarray(b)) * 100)


def uaci(a, b):
    return float(np.mean(np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16))) / 255 * 100)


def correlation(img):
    g = np.asarray(img, dtype=np.float64)
    if g.ndim == 3:
        g = g.mean(axis=2)
    pairs = {"horizontal": (g[:, :-1], g[:, 1:]), "vertikal": (g[:-1], g[1:]),
             "diagonal": (g[:-1, :-1], g[1:, 1:])}
    out = {}
    for k, (a, b) in pairs.items():
        if a.std() == 0 or b.std() == 0:       # citra polos: korelasi tidak terdefinisi
            out[k] = float("nan")
        else:
            out[k] = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return out


def encrypt_image(img, key, iv, sbox, mode="CBC"):
    img = np.asarray(img, dtype=np.uint8)
    ct = AES128(key, sbox).encrypt(img.ravel(), iv, mode)
    return ct, ct[:img.size].reshape(img.shape)


def decrypt_image(ct, shape, key, iv, sbox, mode="CBC"):
    return AES128(key, sbox).decrypt(ct, iv, mode)[:int(np.prod(shape))].reshape(shape)


def analyze(img, key, iv, sbox, mode="CBC"):
    img = np.asarray(img, dtype=np.uint8)
    ct, enc = encrypt_image(img, key, iv, sbox, mode)
    dec = decrypt_image(ct, img.shape, key, iv, sbox, mode)

    tweaked = img.copy()
    tweaked.flat[0] = (int(tweaked.flat[0]) + 1) % 256
    _, enc_plain = encrypt_image(tweaked, key, iv, sbox, mode)

    key2 = bytes([key[0] ^ 0x01]) + key[1:]
    _, enc_key = encrypt_image(img, key2, iv, sbox, mode)

    return {
        "enc": enc, "dec": dec, "identik": bool(np.array_equal(dec, img)),
        "H_asli": entropy(img), "H_cipher": entropy(enc),
        "NPCR": npcr(enc, enc_plain), "UACI": uaci(enc, enc_plain),
        "NPCR_kunci": npcr(enc, enc_key),
        "chi2_asli": chi_square(img), "chi2_cipher": chi_square(enc),
        "kor_asli": correlation(img), "kor_cipher": correlation(enc),
    }
