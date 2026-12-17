"""
kriteria.py - Penilaian kekuatan S-box 8x8.

Wajib   : bijektif, balance
Kekuatan: NL, SAC, BIC-NL, BIC-SAC, LAP, DAP
NL dan LAP dihitung dari spektrum Walsh (matriks Hadamard), DAP dari tabel distribusi diferensial.
"""
from itertools import combinations
import numpy as np

X = np.arange(256)
_PARITY = np.array([bin(v).count("1") & 1 for v in range(256)], dtype=np.int64)
# Matriks Hadamard H[a, x] = (-1)^(a.x)
_H = (1 - 2 * _PARITY[np.bitwise_and.outer(X, X)]).astype(np.int64)
_PAIRS = list(combinations(range(8), 2))


def _bits(s):
    return ((np.asarray(s, dtype=np.int64)[:, None] >> np.arange(8)) & 1)


def _walsh(f):
    return _H @ (1 - 2 * np.asarray(f, dtype=np.int64))


def _nl(f):
    return int(128 - np.abs(_walsh(f)).max() // 2)


def bijective(s):
    return sorted(np.asarray(s).tolist()) == list(range(256))


def balanced(s):
    return bool(np.all(_bits(s).sum(axis=0) == 128))


def nonlinearity(s):
    b = _bits(s)
    return [_nl(b[:, j]) for j in range(8)]


def sac_matrix(s):
    """M[i, j] = peluang bit output j berubah jika bit input i dibalik."""
    s = np.asarray(s, dtype=np.int64)
    b = _bits(s)
    return np.array([(b ^ b[X ^ (1 << i)]).mean(axis=0) for i in range(8)])


def bic_nl(s):
    b = _bits(s)
    return [_nl(b[:, j] ^ b[:, k]) for j, k in _PAIRS]


def bic_sac_values(s):
    s = np.asarray(s, dtype=np.int64)
    b = _bits(s)
    d = np.stack([b ^ b[X ^ (1 << i)] for i in range(8)])          # [input, x, output]
    return np.array([(d[:, :, j] ^ d[:, :, k]).mean(axis=1) for j, k in _PAIRS]).ravel()


def lap(s):
    s = np.asarray(s, dtype=np.int64)
    lat = _H @ (1 - 2 * _PARITY[np.bitwise_and.outer(s, X)])        # [a, b] korelasi * 256
    lat[0, 0] = 0
    return float(np.abs(lat[:, 1:]).max() / 2 / 256)


def dap(s):
    s = np.asarray(s, dtype=np.int64)
    worst = 0
    for dx in range(1, 256):
        worst = max(worst, int(np.bincount(s ^ s[X ^ dx], minlength=256).max()))
    return worst / 256


def full_report(s):
    nl, bnl, m, bs = nonlinearity(s), bic_nl(s), sac_matrix(s), bic_sac_values(s)
    return {
        "Bijektif": bijective(s), "Balance": balanced(s),
        "NL": min(nl), "SAC": float(m.mean()), "SAC min": float(m.min()), "SAC maks": float(m.max()),
        "BIC-NL": min(bnl), "BIC-SAC": float(bs.mean()), "BIC-SAC min": float(bs.min()),
        "BIC-SAC maks": float(bs.max()), "LAP": lap(s), "DAP": dap(s),
    }


def cost(s):
    """Biaya yang diminimalkan agen RL (0 = ideal).

    Rata-rata deviasi |SAC_ij - 0,5| dan |BIC-SAC - 0,5| ditambah setengah deviasi terburuk SAC.
    NL, LAP, DAP tidak dimasukkan karena pada S-box affine nilainya selalu 112 / 0,0625 / 0,015625.
    """
    m = sac_matrix(s)
    bs = bic_sac_values(s)
    return float(np.abs(m - 0.5).mean() + np.abs(bs - 0.5).mean() + 0.5 * np.abs(m - 0.5).max())
