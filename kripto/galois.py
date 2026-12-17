"""
galois.py - Medan hingga GF(2^8) dan konstruksi S-box affine.

S-box dibangun dengan rumus:   S(x) = A * inv_p(x)  XOR  c
  inv_p(x) : invers perkalian x di GF(2^8) modulo polinomial irreducible p (inv(0) = 0)
  A        : matriks biner 8x8 invertible, disimpan sebagai 8 bilangan bulat (satu per baris);
             bit ke-j dari baris i = elemen A[i][j]
  c        : konstanta 8-bit

Konvensi bit: bit 0 = LSB.
"""
from functools import lru_cache
import numpy as np


# --------------------------------------------------------------------------- polinomial
def _deg(a: int) -> int:
    return a.bit_length() - 1


def poly_mod(a: int, m: int) -> int:
    while a and _deg(a) >= _deg(m):
        a ^= m << (_deg(a) - _deg(m))
    return a


def is_irreducible(p: int) -> bool:
    """Polinomial derajat 8 irreducible jika tidak punya faktor berderajat 1 s.d. 4."""
    if _deg(p) != 8:
        return False
    return all(poly_mod(p, f) for f in range(2, 1 << 5))


IRREDUCIBLE = tuple(p for p in range(1 << 8, 1 << 9) if is_irreducible(p))
assert len(IRREDUCIBLE) == 30


# --------------------------------------------------------------------------- medan GF(2^8)
@lru_cache(maxsize=None)
def mul_table(p: int) -> np.ndarray:
    """Tabel perkalian 256 x 256 untuk modulus p."""
    a = np.arange(256, dtype=np.int32)[:, None]
    b = np.arange(256, dtype=np.int32)[None, :]
    hasil = np.zeros((256, 256), dtype=np.int32)
    for bit in range(8):
        hasil ^= np.where((b >> bit) & 1, a, 0)
        a = a << 1
        a = np.where(a & 0x100, a ^ p, a)
    return hasil.astype(np.uint8)


def gf_mul(a: int, b: int, p: int = 0x11B) -> int:
    return int(mul_table(p)[a, b])


@lru_cache(maxsize=None)
def inverse_table(p: int) -> np.ndarray:
    """inv(x) = x^254 (teorema Fermat di GF(2^8)); inv(0) = 0."""
    t = mul_table(p)
    x = np.arange(256)
    hasil = np.ones(256, dtype=np.int64)
    basis = x.copy()
    e = 254
    while e:
        if e & 1:
            hasil = t[hasil, basis]
        basis = t[basis, basis]
        e >>= 1
    hasil = hasil.astype(np.uint8)
    hasil[0] = 0
    return hasil


# --------------------------------------------------------------------------- matriks affine (baris = int 8-bit)
AES_ROWS = (0xF1, 0xE3, 0xC7, 0x8F, 0x1F, 0x3E, 0x7C, 0xF8)   # baris AES: bit j = kolom j
AES_CONST = 0x63

POPCOUNT = np.array([bin(v).count("1") for v in range(256)], dtype=np.uint8)


def rank_gf2(rows) -> int:
    rows = [r for r in rows]
    rank = 0
    for bit in range(8):
        piv = next((i for i in range(rank, len(rows)) if rows[i] >> bit & 1), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for i in range(len(rows)):
            if i != rank and rows[i] >> bit & 1:
                rows[i] ^= rows[rank]
        rank += 1
    return rank


def invertible(rows) -> bool:
    return rank_gf2(rows) == 8


def affine(rows, values: np.ndarray) -> np.ndarray:
    """Kalikan matriks (8 baris) dengan setiap nilai 8-bit: bit_i = paritas(baris_i AND nilai)."""
    out = np.zeros_like(values, dtype=np.uint8)
    for i, r in enumerate(rows):
        out |= ((POPCOUNT[values & r] & 1) << i).astype(np.uint8)
    return out


def make_sbox(rows=AES_ROWS, p: int = 0x11B, c: int = AES_CONST) -> np.ndarray:
    return affine(rows, inverse_table(p)) ^ np.uint8(c)


def invert_sbox(sbox: np.ndarray) -> np.ndarray:
    inv = np.empty(256, dtype=np.uint8)
    inv[np.asarray(sbox, dtype=np.int64)] = np.arange(256, dtype=np.uint8)
    return inv


def fixed_points(sbox) -> tuple:
    s = np.asarray(sbox, dtype=np.int64)
    x = np.arange(256)
    return int(np.sum(s == x)), int(np.sum(s == (x ^ 0xFF)))


def pick_constant(rows, p: int, rng=None) -> int:
    """Konstanta tidak mengubah metrik; dipilih yang tidak menghasilkan fixed point maupun
    opposite fixed point. 0x63 dicoba lebih dulu, lalu kandidat lain dalam urutan acak."""
    order = [AES_CONST] + list((rng or np.random.default_rng(0)).permutation(256))
    for c in order:
        if fixed_points(make_sbox(rows, p, int(c))) == (0, 0):
            return int(c)
    return AES_CONST


def rows_to_matrix(rows) -> np.ndarray:
    return np.array([[(r >> j) & 1 for j in range(8)] for r in rows], dtype=np.uint8)


AES_SBOX = make_sbox()
assert AES_SBOX[0x00] == 0x63 and AES_SBOX[0x01] == 0x7C and AES_SBOX[0x53] == 0xED
assert gf_mul(0xC1, 0x06) == 0xB0 and inverse_table(0x11B)[0xC2] == 0x2F
