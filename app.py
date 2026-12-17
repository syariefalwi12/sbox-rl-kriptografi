"""
app.py - Aplikasi Streamlit: S-box AES dengan Reinforcement Learning untuk enkripsi citra.
Syarief Alwi (2404130185) - Proyek Kriptografi

    streamlit run app.py
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from kripto.agen_rl import ACTIONS, action_preferences, run
from kripto.citra import CHI2_LIMIT, analyze, histogram
from kripto.galois import (AES_CONST, AES_ROWS, AES_SBOX, IRREDUCIBLE, affine, fixed_points,
                           inverse_table, invert_sbox, make_sbox, pick_constant, rows_to_matrix)
from kripto.kriteria import cost, full_report, sac_matrix

ROOT = Path(__file__).parent
st.set_page_config(page_title="S-box RL · Kriptografi", page_icon="🔐", layout="wide")


@st.cache_data(show_spinner=False)
def load_best():
    return json.loads((ROOT / "hasil" / "sbox_terbaik.json").read_text())


@st.cache_data(show_spinner=False)
def report(sbox_tuple):
    return full_report(np.array(sbox_tuple, dtype=np.uint8))


def grid16(sbox):
    return pd.DataFrame(np.array([f"{int(v):02X}" for v in sbox]).reshape(16, 16),
                        index=[f"{r:X}_" for r in range(16)], columns=[f"_{c:X}" for c in range(16)])


def compare_table(sb):
    a, b = report(tuple(int(v) for v in sb)), report(tuple(int(v) for v in AES_SBOX))
    target = {"Bijektif": "wajib", "Balance": "wajib", "NL": "112", "SAC": "0,5", "SAC min": "", "SAC maks": "",
              "BIC-NL": "112", "BIC-SAC": "0,5", "BIC-SAC min": "", "BIC-SAC maks": "",
              "LAP": "0,0625 (kecil)", "DAP": "0,015625 (kecil)"}
    fmt = lambda v: f"{v:.5f}" if isinstance(v, float) else str(v)
    df = pd.DataFrame({"Target": target, "S-box RL": {k: fmt(v) for k, v in a.items()},
                       "S-box AES": {k: fmt(v) for k, v in b.items()}})
    df.loc["Biaya (kecil = baik)"] = ["", f"{cost(sb):.5f}", f"{cost(AES_SBOX):.5f}"]
    return df


def show_img(col, data, caption):
    try:
        col.image(data, caption=caption, width="stretch")
    except Exception:
        col.image(data, caption=caption, use_container_width=True)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, **kw)


best = load_best()
SBOX_RL = np.array(best["sbox"], dtype=np.uint8)

st.sidebar.title("🔐 S-box RL")
st.sidebar.caption("Syarief Alwi · 2404130185")
page = st.sidebar.radio("Halaman", ["Beranda", "Konstruksi S-box (RL)", "Uji S-box",
                                    "Enkripsi Citra", "Ringkasan Hasil"])
st.sidebar.markdown("---")
st.sidebar.caption("S(x) = A · x⁻¹ ⊕ c di GF(2⁸)\n\nAES-128 · mode CBC/CTR")

# =============================================================================== BERANDA
if page == "Beranda":
    st.title("Konstruksi S-box AES dengan Reinforcement Learning")
    st.write("**Syarief Alwi** · NIM 2404130185 · Proyek Kriptografi")
    st.markdown("""
Agen **reinforcement learning** mengubah matriks affine dan polinomial irreducible langkah demi langkah
untuk mencari S-box 8-bit dengan efek avalanche (SAC) yang lebih merata. S-box terbaik lalu dipakai di
**AES-128 mode CBC** untuk mengenkripsi citra.
""")
    r = report(tuple(best["sbox"]))
    c = st.columns(5)
    c[0].metric("NL", r["NL"])
    c[1].metric("SAC", f"{r['SAC']:.4f}")
    c[2].metric("Rentang SAC", f"{r['SAC min']:.3f}–{r['SAC maks']:.3f}")
    c[3].metric("LAP", f"{r['LAP']:.4f}")
    c[4].metric("DAP", f"{r['DAP']:.6f}")
    st.markdown(f"Polinomial **{best['polinomial'].upper().replace('0X', '0x')}** · konstanta "
                f"**{best['konstanta']}** · fixed point **{best['fixed_point'][0]}**, "
                f"opposite fixed point **{best['fixed_point'][1]}**")
    st.info("Gunakan menu di samping: latih agen sendiri, uji S-box, atau enkripsi citra.")

# =============================================================================== KONSTRUKSI
elif page == "Konstruksi S-box (RL)":
    st.title("Konstruksi S-box dengan Reinforcement Learning")
    st.markdown("""
| Komponen | Isi |
|---|---|
| **Keadaan** | Matriks affine A (8 baris) + polinomial irreducible (30 pilihan) |
| **Observasi** | Bit output yang SAC-nya paling menyimpang dari 0,5 (8 kemungkinan) |
| **Aksi (150)** | XOR dua baris (56), tukar dua baris (28), balik satu bit (64), ganti polinomial (2) |
| **Reward** | Penurunan biaya × 100; aksi yang membuat matriks tidak invertible = −0,1 |
| **Agen** | Kebijakan softmax tabular, dilatih REINFORCE dengan baseline |
| **Biaya** | rata-rata \\|SAC−0,5\\| + rata-rata \\|BIC-SAC−0,5\\| + ½ · maks \\|SAC−0,5\\| |
""")
    st.caption("NL, LAP, DAP tidak dimasukkan ke biaya karena untuk S-box affine nilainya selalu 112, 0,0625, 0,015625.")

    with st.form("latih"):
        a, b, c = st.columns(3)
        eps = a.slider("Jumlah episode", 50, 400, 150, 50)
        seed = b.number_input("Seed", 0, 9999, 2)
        go = c.form_submit_button("Latih agen RL", type="primary")
    if go:
        bar = st.progress(0.0)
        res = run("rl", episodes=int(eps), seed=int(seed),
                  callback=lambda e, n, bc: bar.progress(e / n, f"Episode {e}/{n} · biaya terbaik {bc:.5f}"))
        p = IRREDUCIBLE[res.best_poly]
        cst = pick_constant(res.best_rows, p)
        sb = make_sbox(res.best_rows, p, cst)
        st.session_state["sbox_baru"] = sb
        st.success(f"Biaya terbaik {res.best_cost:.5f} (AES {cost(AES_SBOX):.5f}) · polinomial {hex(p)} · konstanta {hex(cst)}")
        st.line_chart(pd.DataFrame(res.episodes).set_index("episode")[["biaya_terbaik"]])
        st.write("Peluang tiap jenis aksi menurut kebijakan akhir agen:")
        st.bar_chart(pd.Series(action_preferences(res.theta)))
        table(compare_table(sb))
        table(grid16(sb))

    st.subheader("Hasil pelatihan utama (5 seed × 400 episode)")
    kurva = ROOT / "hasil" / "kurva_konvergensi.csv"
    if kurva.exists():
        k = pd.read_csv(kurva).set_index("evaluasi")
        k.columns = ["Agen RL", "Random walk", "Random sampling"]
        st.line_chart(k)
        st.caption("Rata-rata biaya terbaik dari 5 seed terhadap jumlah evaluasi S-box.")
    banding = ROOT / "hasil" / "perbandingan_metode.csv"
    if banding.exists():
        table(pd.read_csv(banding), hide_index=True)
    st.write("Preferensi aksi agen terbaik:", {k: round(v, 3) for k, v in best["preferensi_aksi"].items()})

# =============================================================================== UJI S-BOX
elif page == "Uji S-box":
    st.title("Pengujian S-box")
    pilihan = ["S-box hasil RL (tersimpan)", "S-box AES"]
    if "sbox_baru" in st.session_state:
        pilihan.insert(1, "S-box dari pelatihan terakhir")
    pil = st.selectbox("S-box yang diuji", pilihan)
    sb = (SBOX_RL if pil.startswith("S-box hasil") else
          st.session_state["sbox_baru"] if pil.startswith("S-box dari") else AES_SBOX)

    st.subheader("Perbandingan kriteria")
    table(compare_table(sb))
    t1, t2, t3 = st.tabs(["Tabel S-box 16×16", "Inverse S-box", "Matriks SAC"])
    with t1:
        table(grid16(sb))
    with t2:
        table(grid16(invert_sbox(sb)))
    with t3:
        table(pd.DataFrame(sac_matrix(sb), index=[f"in {i}" for i in range(8)],
                           columns=[f"out {j}" for j in range(8)]).round(4))
    if pil.startswith("S-box hasil"):
        st.write("Matriks affine A (baris i = bit output i, kolom j = bit input j):")
        table(pd.DataFrame(best["matriks_affine"]))

    st.subheader("Kalkulator satu nilai S-box AES")
    x = st.text_input("x (hex)", "53")
    try:
        xv = int(x, 16) & 0xFF
        inv = int(inverse_table(0x11B)[xv])
        pre = int(affine(AES_ROWS, np.array([inv], dtype=np.uint8))[0])
        st.code(f"x            = {xv:02X} = {xv:08b}\n"
                f"invers x     = {inv:02X} = {inv:08b}\n"
                f"A · invers   = {pre:02X} = {pre:08b}\n"
                f"⊕ 63         = {pre ^ AES_CONST:02X} = {pre ^ AES_CONST:08b}   → S(x)")
    except ValueError:
        st.error("Masukkan angka hex 00–FF.")

# =============================================================================== CITRA
elif page == "Enkripsi Citra":
    st.title("Enkripsi Citra AES-128")
    st.caption("NPCR/UACI: piksel pertama citra diubah +1 lalu dienkripsi ulang. "
               "Sensitivitas kunci: satu bit kunci dibalik lalu dienkripsi ulang.")
    a, b = st.columns(2)
    sb_pil = a.radio("S-box", ["Hasil RL", "AES asli"], horizontal=True)
    mode = b.radio("Mode", ["CBC", "CTR"], horizontal=True)
    k1, k2 = st.columns(2)
    key_hex = k1.text_input("Kunci (32 hex)", "000102030405060708090a0b0c0d0e0f")
    iv_hex = k2.text_input("IV (32 hex)", "f0e1d2c3b4a5968778695a4b3c2d1e0f")
    u1, u2 = st.columns([2, 1])
    upload = u1.file_uploader("Unggah citra (opsional)", type=["png", "jpg", "jpeg", "bmp"])
    contoh = u2.selectbox("Atau pilih citra contoh", ["moon.png", "coffee.png", "hitam.png"])
    sisi = u2.select_slider("Ukuran maksimum", [64, 128, 256, 384], 256)

    if st.button("Enkripsi", type="primary"):
        try:
            key, iv = bytes.fromhex(key_hex), bytes.fromhex(iv_hex)
            assert len(key) == 16 and len(iv) == 16
        except Exception:
            st.error("Kunci dan IV harus 32 karakter hex.")
            st.stop()
        im = Image.open(upload) if upload else Image.open(ROOT / "citra_contoh" / contoh)
        im = im.convert("L" if im.mode in ("L", "LA", "1", "I", "I;16") else "RGB")
        im.thumbnail((sisi, sisi))
        img = np.array(im, dtype=np.uint8)
        with st.spinner("Mengenkripsi..."):
            r = analyze(img, key, iv, SBOX_RL if sb_pil == "Hasil RL" else AES_SBOX, mode)

        c1, c2, c3 = st.columns(3)
        show_img(c1, img, f"Asli {img.shape[1]}×{img.shape[0]}")
        show_img(c2, r["enc"], f"Terenkripsi (AES-{mode})")
        show_img(c3, r["dec"], f"Dekripsi · identik: {r['identik']}")
        h1, h2 = st.columns(2)
        h1.caption("Histogram asli")
        h1.bar_chart(pd.DataFrame({"jumlah": histogram(img)}), height=200)
        h2.caption("Histogram terenkripsi")
        h2.bar_chart(pd.DataFrame({"jumlah": histogram(r["enc"])}), height=200, color="#dd8452")

        m = st.columns(5)
        m[0].metric("Entropi (≈ 8)", f"{r['H_cipher']:.5f}", f"asli {r['H_asli']:.3f}", delta_color="off")
        m[1].metric("NPCR (≈ 99,61 %)", f"{r['NPCR']:.4f} %")
        m[2].metric("UACI (≈ 33,46 %)", f"{r['UACI']:.4f} %")
        m[3].metric("NPCR kunci", f"{r['NPCR_kunci']:.4f} %")
        m[4].metric(f"χ² (< {CHI2_LIMIT})", f"{r['chi2_cipher']:.2f}",
                    "rata" if r["chi2_cipher"] < CHI2_LIMIT else "tidak rata", delta_color="off")
        kor = pd.DataFrame({"asli": r["kor_asli"], "terenkripsi": r["kor_cipher"]}).T.round(4)
        st.write("Korelasi piksel bertetangga (kosong = citra polos, tidak terdefinisi):")
        table(kor)
        if mode == "CTR":
            st.warning("Pada CTR, mengubah 1 piksel hanya mengubah 1 piksel cipher, jadi NPCR/UACI mendekati 0. "
                       "Gunakan CBC untuk uji ini.")
        buf = io.BytesIO()
        Image.fromarray(r["enc"]).save(buf, format="PNG")
        st.download_button("Unduh citra terenkripsi", buf.getvalue(), "terenkripsi.png", "image/png")

# =============================================================================== RINGKASAN
else:
    st.title("Ringkasan Hasil")
    st.markdown("""
| Tahap | Status |
|---|---|
| Konstruksi S-box dengan reinforcement learning | ✅ |
| Uji NL, SAC, BIC-NL, BIC-SAC, LAP, DAP vs AES | ✅ |
| AES-128 S-box custom + inverse, mode CBC/CTR, lolos vektor FIPS-197 | ✅ |
| Enkripsi citra + entropi, NPCR, UACI, histogram, chi-square, korelasi, sensitivitas kunci | ✅ |
""")
    for judul, f in [("Uji citra, kunci tetap", "uji_citra_kunci_tetap.csv"),
                     ("Rata-rata 5 kunci acak", "uji_citra_5_kunci.csv")]:
        p = ROOT / "hasil" / f
        if p.exists():
            st.subheader(judul)
            table(pd.read_csv(p), hide_index=True)
    for n in ("moon", "coffee", "hitam"):
        p = ROOT / "hasil" / f"citra_{n}.png"
        if p.exists():
            show_img(st, str(p), n)
