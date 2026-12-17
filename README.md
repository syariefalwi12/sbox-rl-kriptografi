# Konstruksi S-box AES dengan Reinforcement Learning untuk Enkripsi Citra

**Syarief Alwi · NIM 2404130185** · Proyek Kriptografi (rekognisi, individu)

## Struktur

```
kripto/galois.py    GF(2^8): 30 polinomial irreducible, tabel perkalian, invers (x^254), matriks affine, S-box
kripto/kriteria.py  bijektif, balance, NL, SAC, BIC-NL, BIC-SAC, LAP, DAP (Walsh-Hadamard, DDT) + fungsi biaya
kripto/agen_rl.py   lingkungan + agen REINFORCE (150 aksi), pembanding random walk dan random sampling
kripto/aes.py       AES-128 S-box custom + inverse S-box, CBC (PKCS#7) dan CTR, uji FIPS-197
kripto/citra.py     enkripsi citra, entropi, NPCR, UACI, histogram, chi-square, korelasi, sensitivitas kunci
run_search.py       pelatihan 5 seed x 3 metode, memilih S-box terbaik      (~1,5 menit)
uji_citra.py        uji 3 citra x 2 S-box, kunci tetap + 5 kunci acak         (~7 menit)
app.py              aplikasi Streamlit (5 halaman)
citra_contoh/       moon.png, coffee.png, hitam.png (256x256)
hasil/              S-box, log pelatihan, tabel dan gambar hasil uji
```

## Menjalankan

```
pip install -r requirements.txt
streamlit run app.py
```
`run_search.py` dan `uji_citra.py` butuh tambahan `matplotlib` dan `scikit-image`.

Deploy: upload isi folder ini ke repository GitHub baru, lalu di share.streamlit.io pilih `app.py`.

## Hasil singkat

S-box terbaik: polinomial 0x139, konstanta 0xED, tanpa fixed point.

| Kriteria | S-box RL | S-box AES |
|---|---|---|
| NL / BIC-NL | 112 / 112 | 112 / 112 |
| SAC (rata-rata, rentang) | 0,49902 (0,469–0,531) | 0,50488 (0,453–0,563) |
| BIC-SAC (rata-rata) | 0,50460 | 0,50460 |
| LAP / DAP | 0,0625 / 0,015625 | 0,0625 / 0,015625 |
| Biaya | 0,05678 | 0,08329 |

Rata-rata 5 seed pada 8.000 evaluasi: RL 0,05954 · random walk 0,06136 · random sampling 0,06825.
