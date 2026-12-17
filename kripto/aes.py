"""
aes.py - AES-128 dengan S-box yang dapat diganti.

State disimpan sebagai array (N, 4, 4) berindeks [blok, baris, kolom]; byte input k masuk ke
baris k % 4, kolom k // 4 (urutan kolom seperti FIPS-197).
  - SubBytes dan SubWord (key schedule) memakai S-box custom
  - InvSubBytes memakai inverse S-box
  - ShiftRows, MixColumns (GF(2^8) mod 0x11B) dan AddRoundKey sesuai standar
Mode: CBC dan CTR (ECB tidak disediakan). Padding PKCS#7 untuk CBC.
"""
import numpy as np

from .galois import AES_SBOX, invert_sbox, mul_table

_M = mul_table(0x11B)
_RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]
_MIX = np.array([[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]])
_INV_MIX = np.array([[14, 11, 13, 9], [9, 14, 11, 13], [13, 9, 14, 11], [11, 13, 9, 14]])


def _to_state(flat):
    return np.asarray(flat, dtype=np.uint8).reshape(-1, 4, 4).transpose(0, 2, 1)


def _to_bytes(state):
    return state.transpose(0, 2, 1).reshape(-1)


def _mix(state, matrix):
    out = np.zeros_like(state)
    for r in range(4):
        for k in range(4):
            out[:, r, :] ^= _M[matrix[r, k], state[:, k, :]]
    return out


class AES128:
    def __init__(self, key: bytes, sbox=None):
        if len(key) != 16:
            raise ValueError("kunci AES-128 harus 16 byte")
        self.sbox = np.asarray(AES_SBOX if sbox is None else sbox, dtype=np.uint8)
        if sorted(self.sbox.tolist()) != list(range(256)):
            raise ValueError("S-box tidak bijektif")
        self.inv_sbox = invert_sbox(self.sbox)
        self.round_keys = self._schedule(key)                   # (11, 4, 4)

    def _schedule(self, key):
        words = [list(key[4 * i:4 * i + 4]) for i in range(4)]
        for i in range(4, 44):
            w = list(words[i - 1])
            if i % 4 == 0:
                w = [int(self.sbox[b]) for b in w[1:] + w[:1]]   # RotWord lalu SubWord
                w[0] ^= _RCON[i // 4 - 1]
            words.append([a ^ b for a, b in zip(words[i - 4], w)])
        flat = np.array(words, dtype=np.uint8).reshape(11, 16)
        return _to_state(flat.reshape(-1)).reshape(11, 4, 4)

    @staticmethod
    def _shift(state, direction):
        out = state.copy()
        for r in range(1, 4):
            out[:, r, :] = np.roll(state[:, r, :], -direction * r, axis=1)
        return out

    def encrypt_blocks(self, flat):
        s = _to_state(flat) ^ self.round_keys[0]
        for rnd in range(1, 11):
            s = self._shift(self.sbox[s], +1)
            if rnd < 10:
                s = _mix(s, _MIX)
            s = s ^ self.round_keys[rnd]
        return _to_bytes(s)

    def decrypt_blocks(self, flat):
        s = _to_state(flat) ^ self.round_keys[10]
        for rnd in range(9, -1, -1):
            s = self.inv_sbox[self._shift(s, -1)] ^ self.round_keys[rnd]
            if rnd > 0:
                s = _mix(s, _INV_MIX)
        return _to_bytes(s)

    # ---------------------------------------------------------------- mode operasi
    def encrypt_cbc(self, data, iv: bytes):
        d = np.asarray(data, dtype=np.uint8).ravel()
        pad = 16 - d.size % 16
        d = np.concatenate([d, np.full(pad, pad, dtype=np.uint8)]).reshape(-1, 16)
        out = np.empty_like(d)
        prev = np.frombuffer(iv, dtype=np.uint8)
        for i, block in enumerate(d):
            prev = self.encrypt_blocks(block ^ prev)
            out[i] = prev
        return out.ravel()

    def decrypt_cbc(self, data, iv: bytes):
        c = np.asarray(data, dtype=np.uint8).reshape(-1, 16)
        prev = np.vstack([np.frombuffer(iv, dtype=np.uint8), c[:-1]])
        p = (self.decrypt_blocks(c.ravel()).reshape(-1, 16) ^ prev).ravel()
        pad = int(p[-1])
        if not 1 <= pad <= 16 or np.any(p[-pad:] != pad):
            raise ValueError("padding rusak: kunci atau IV salah")
        return p[:-pad]

    def ctr(self, data, nonce: bytes):
        d = np.asarray(data, dtype=np.uint8).ravel()
        n = -(-d.size // 16)
        counters = np.zeros((n, 16), dtype=np.uint8)
        counters[:, :8] = np.frombuffer(nonce[:8], dtype=np.uint8)
        idx = np.arange(n, dtype=np.uint64)
        for k in range(8):
            counters[:, 15 - k] = ((idx >> np.uint64(8 * k)) & np.uint64(255)).astype(np.uint8)
        return d ^ self.encrypt_blocks(counters.ravel())[:d.size]

    def encrypt(self, data, iv, mode="CBC"):
        return self.encrypt_cbc(data, iv) if mode == "CBC" else self.ctr(data, iv)

    def decrypt(self, data, iv, mode="CBC"):
        return self.decrypt_cbc(data, iv) if mode == "CBC" else self.ctr(data, iv)


def fips197_check() -> str:
    """Vektor uji FIPS-197 Appendix C.1 (S-box AES asli)."""
    aes = AES128(bytes(range(16)))
    pt = np.frombuffer(bytes.fromhex("00112233445566778899aabbccddeeff"), dtype=np.uint8)
    ct = aes.encrypt_blocks(pt)
    assert ct.tobytes().hex() == "69c4e0d86a7b0430d8cdb78070b4c55a", ct.tobytes().hex()
    assert np.array_equal(aes.decrypt_blocks(ct), pt)
    return ct.tobytes().hex()
