"""
agen_rl.py - Konstruksi S-box dengan Reinforcement Learning (REINFORCE / policy gradient).

Lingkungan (environment)
  Keadaan internal : matriks affine A (8 baris) + indeks polinomial irreducible
  Observasi        : bit output dengan SAC paling menyimpang dari 0,5 (8 kemungkinan)
  Aksi (150)       : XOR baris i dengan baris j (56) | tukar baris i, j (28)
                     | balik bit (i, k) (64, ditolak jika matriks jadi tidak invertible)
                     | ganti polinomial ke berikutnya / sebelumnya (2)
  Reward           : penurunan biaya (cost lama - cost baru) x 100; aksi ditolak = -0,1

Agen
  Kebijakan softmax tabular theta[observasi, aksi], dilatih per episode dengan REINFORCE
  + baseline rata-rata bergerak. Awal episode: dari solusi terbaik (eksploitasi) atau
  dari matriks acak (eksplorasi).

Pembanding (jumlah evaluasi sama)
  - random walk : aturan episode sama, aksi dipilih acak seragam (tanpa belajar)
  - random sampling : matriks + polinomial acak setiap evaluasi
"""
from dataclasses import dataclass, field
import numpy as np

from .galois import IRREDUCIBLE, invertible, make_sbox
from .kriteria import cost, sac_matrix

ACTIONS = ([("xor", i, j) for i in range(8) for j in range(8) if i != j]
           + [("swap", i, j) for i in range(8) for j in range(i + 1, 8)]
           + [("flip", i, k) for i in range(8) for k in range(8)]
           + [("poly", +1, 0), ("poly", -1, 0)])
N_ACT, N_OBS = len(ACTIONS), 8


def random_matrix(rng):
    while True:
        rows = tuple(int(v) for v in rng.integers(0, 256, 8))
        if invertible(rows):
            return rows


def evaluate(rows, p_idx):
    s = make_sbox(rows, IRREDUCIBLE[p_idx], 0)       # konstanta tidak memengaruhi biaya
    return cost(s), s


def observe(sbox):
    m = sac_matrix(sbox)
    return int(np.abs(m - 0.5).sum(axis=0).argmax())


def apply(action, rows, p_idx):
    kind, a, b = action
    r = list(rows)
    if kind == "xor":
        r[a] ^= r[b]
    elif kind == "swap":
        r[a], r[b] = r[b], r[a]
    elif kind == "flip":
        r[a] ^= 1 << b
        if not invertible(r):
            return None
    else:
        p_idx = (p_idx + a) % len(IRREDUCIBLE)
    return tuple(r), p_idx


@dataclass
class RunResult:
    best_cost: float
    best_rows: tuple
    best_poly: int
    curve: list = field(default_factory=list)     # (evaluasi, biaya terbaik)
    episodes: list = field(default_factory=list)  # log per episode
    theta: np.ndarray = None


def run(method="rl", episodes=400, steps=25, seed=0, alpha=0.05, gamma=0.9,
        explore=0.3, callback=None):
    rng = np.random.default_rng(seed)
    theta = np.zeros((N_OBS, N_ACT))
    baseline = 0.0
    best_rows, best_p = random_matrix(rng), int(rng.integers(len(IRREDUCIBLE)))
    best_c, _ = evaluate(best_rows, best_p)
    evals, curve, ep_log = 1, [(1, best_c)], []

    for ep in range(episodes):
        if method == "sampling":
            for _ in range(steps):
                rows, p = random_matrix(rng), int(rng.integers(len(IRREDUCIBLE)))
                c, _ = evaluate(rows, p)
                evals += 1
                if c < best_c:
                    best_c, best_rows, best_p = c, rows, p
                curve.append((evals, best_c))
            ep_log.append({"episode": ep + 1, "evaluasi": evals, "biaya_terbaik": best_c})
            continue

        if rng.random() < explore:
            rows, p = random_matrix(rng), int(rng.integers(len(IRREDUCIBLE)))
        else:
            rows, p = best_rows, best_p
        c, s = evaluate(rows, p)
        evals += 1
        traj = []
        for _ in range(steps):
            obs = observe(s)
            if method == "rl":
                z = theta[obs] - theta[obs].max()
                pi = np.exp(z) / np.exp(z).sum()
                a = int(rng.choice(N_ACT, p=pi))
            else:                                    # random walk
                a = int(rng.integers(N_ACT))
            nxt = apply(ACTIONS[a], rows, p)
            if nxt is None:
                r = -0.1
            else:
                rows, p = nxt
                c_new, s = evaluate(rows, p)
                evals += 1
                r = (c - c_new) * 100
                c = c_new
                if c < best_c:
                    best_c, best_rows, best_p = c, rows, p
            traj.append((obs, a, r))
            curve.append((evals, best_c))

        G, returns = 0.0, []
        for _, _, r in reversed(traj):
            G = r + gamma * G
            returns.append(G)
        returns.reverse()
        if method == "rl":
            for (obs, a, _), G in zip(traj, returns):
                z = theta[obs] - theta[obs].max()
                pi = np.exp(z) / np.exp(z).sum()
                grad = -pi
                grad[a] += 1
                theta[obs] += alpha * (G - baseline) * grad
            baseline = 0.9 * baseline + 0.1 * float(np.mean(returns))
        ep_log.append({"episode": ep + 1, "evaluasi": evals, "biaya_terbaik": best_c,
                       "return_episode": float(returns[0]) if returns else 0.0})
        if callback:
            callback(ep + 1, episodes, best_c)

    return RunResult(best_c, best_rows, best_p, curve, ep_log, theta)


def action_preferences(theta):
    """Peluang rata-rata tiap jenis aksi menurut kebijakan akhir (untuk analisis)."""
    z = theta - theta.max(axis=1, keepdims=True)
    pi = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    kinds = np.array([a[0] for a in ACTIONS])
    return {k: float(pi[:, kinds == k].sum(axis=1).mean()) for k in ("xor", "swap", "flip", "poly")}
