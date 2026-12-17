"""
run_search.py - Menjalankan agen RL dan dua pembanding pada 5 seed, memilih S-box terbaik,
lalu menyimpan semua hasil ke folder hasil/.

    python run_search.py            (~1,5 menit)
"""
import csv
import json
from pathlib import Path

import numpy as np

from kripto.agen_rl import action_preferences, run
from kripto.galois import (AES_SBOX, IRREDUCIBLE, fixed_points, invert_sbox, make_sbox,
                           pick_constant, rows_to_matrix)
from kripto.kriteria import cost, full_report

OUT = Path("hasil")
OUT.mkdir(exist_ok=True)
SEEDS = range(5)
METHODS = {"rl": "Agen RL (REINFORCE)", "walk": "Random walk", "sampling": "Random sampling"}
BUDGET = 8000          # pembandingan pada jumlah evaluasi yang sama
GRID = np.arange(0, BUDGET + 1, 200)


def best_at(curve, n):
    vals = [c for e, c in curve if e <= n]
    return vals[-1] if vals else curve[0][1]


def main():
    runs = {m: [run(m, episodes=400, seed=s) for s in SEEDS] for m in METHODS}

    # --- tabel perbandingan (biaya terbaik pada 8000 evaluasi)
    with open(OUT / "perbandingan_metode.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metode"] + [f"seed {s}" for s in SEEDS] + ["rata-rata", "terbaik"])
        for m, label in METHODS.items():
            v = [best_at(r.curve, BUDGET) for r in runs[m]]
            w.writerow([label] + [f"{x:.5f}" for x in v] + [f"{np.mean(v):.5f}", f"{min(v):.5f}"])
            print(f"{label:22s} rata-rata {np.mean(v):.5f}  terbaik {min(v):.5f}")

    # --- kurva rata-rata biaya terbaik vs evaluasi
    with open(OUT / "kurva_konvergensi.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["evaluasi"] + list(METHODS))
        for g in GRID:
            w.writerow([int(g)] + [f"{np.mean([best_at(r.curve, max(g, 1)) for r in runs[m]]):.5f}"
                                   for m in METHODS])

    # --- log per episode untuk seed terbaik agen RL
    rl_best = min(runs["rl"], key=lambda r: best_at(r.curve, BUDGET))
    seed_best = runs["rl"].index(rl_best)
    with open(OUT / "log_episode_rl.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rl_best.episodes[0]))
        w.writeheader()
        w.writerows(rl_best.episodes)

    # --- S-box akhir
    rows, p = rl_best.best_rows, IRREDUCIBLE[rl_best.best_poly]
    c = pick_constant(rows, p, np.random.default_rng(2404130185))
    sbox = make_sbox(rows, p, c)
    rep, rep_aes = full_report(sbox), full_report(AES_SBOX)
    out = {
        "nama": "Syarief Alwi", "nim": "2404130185",
        "metode": "Reinforcement learning (REINFORCE), seed %d" % seed_best,
        "polinomial": hex(p), "konstanta": hex(c),
        "matriks_affine": rows_to_matrix(rows).tolist(),
        "fixed_point": fixed_points(sbox),
        "biaya": cost(sbox), "biaya_aes": cost(AES_SBOX),
        "preferensi_aksi": action_preferences(rl_best.theta),
        "sbox": sbox.tolist(), "inv_sbox": invert_sbox(sbox).tolist(),
        "kriteria": rep, "kriteria_aes": rep_aes,
    }
    (OUT / "sbox_terbaik.json").write_text(json.dumps(out, indent=1))
    with open(OUT / "sbox_16x16.txt", "w") as fh:
        fh.write("    " + " ".join(f"{k:2X}" for k in range(16)) + "\n")
        for r in range(16):
            fh.write(f"{r:X}0  " + " ".join(f"{sbox[16 * r + k]:02X}" for k in range(16)) + "\n")

    print("polinomial", hex(p), "konstanta", hex(c), "fixed", fixed_points(sbox))
    for k in rep:
        print(f"{k:13s} {rep[k]!s:22s} AES {rep_aes[k]}")
    print("preferensi aksi", action_preferences(rl_best.theta))


if __name__ == "__main__":
    main()
