"""Pembanding: Q-learning dengan tabel biasa, tanpa jaringan saraf.

  python qtable.py --jobs 6      # tuning + hasil akhir, sekitar 10 menit

Buat menjawab "kenapa harus deep RL?". Environment, jumlah step, seed, dan jatah tuning-nya sama dengan tune.py dan train.py.
Di skenario desa, keempat peluang bahaya itu angka kontinu, jadi harus dibagi ke beberapa kotak dulu (`bins`) supaya bisa
jadi baris tabel. Jumlah kotaknya dipilih di desa validasi.
"""
import argparse
import json
import random
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from desa import BASE, LUAR, UJI, VALID, VillageEnv, sample, score
from tune import STAGES
from villager import DEATH, HIDE, WORK, VillagerEnv, exact, read, vanilla

GAMMA = 0.99   # bawaan SB3, sama dengan ketiga algoritma lain
# lr awal, pangkat penurunannya terhadap jumlah kunjungan (0 = turun linear ke 0 seperti di train.py), dan peluang aksi acak
SPACE = {"lr": [0.05, 0.1, 0.2, 0.5, 1.0], "pangkat": [0, 0.6, 0.8, 1.0], "eps_akhir": [0.05, 0.1, 0.2, 0.5, 1.0], "eps_bagian": [0.1, 0.3, 0.5]}
AWAL = {"lr": 0.1, "pangkat": 0, "eps_akhir": 0.05, "eps_bagian": 0.1}


def box(village, bins):
  """Nomor baris tabel untuk satu desa. Bahaya di luar rentang latihan masuk ke kotak terujung."""
  i = np.minimum((np.asarray(village) / (2 * BASE) * bins).astype(int), bins - 1)
  return int(np.ravel_multi_index(i, (bins,) * 4))


def fit(env, seed, steps, bins, scale, lr, pangkat, eps_akhir, eps_bagian):
  """Q-learning buku teks: satu transisi, satu update. Balikin tabel (kotak desa, jam, musuh, health, raid, aksi)."""
  Q, count = ([[0.0, 0.0] for _ in range(bins ** 4 * 192)] for _ in range(2))
  rng = np.random.default_rng(seed)
  chance, coin = rng.random(steps).tolist(), rng.integers(0, 2, steps).tolist()
  env.reset(seed=seed * 100)
  row = box(getattr(env, "village", BASE), bins) * 192 if bins > 1 else 0
  s = row
  for t in range(steps):
    q = Q[s]
    a = coin[t] if chance[t] < max(eps_akhir, 1 - (1 - eps_akhir) * t / (eps_bagian * steps)) else (HIDE if q[1] > q[0] else WORK)
    _, r, over, _, _ = env.step(a)
    if over:
      target = r * scale
      env.reset()
      row = box(env.village, bins) * 192 if bins > 1 else 0
      n = row
    else:
      n = row + env.hour * 8 + env.enemy_near * 4 + (env.health == 0.5) * 2 + env.raid_active
      target = r * scale + GAMMA * max(Q[n])
    count[s][a] += 1
    q[a] += lr * (count[s][a] ** -pangkat if pangkat else 1 - t / steps) * (target - q[a])
    s = n
  return np.array(Q).reshape(-1, 24, 2, 2, 2, 2)


def fixed(advanced, seed, steps, params):
  """Skenario dasar atau lanjutan. Balikin (reward, % mati) eksak."""
  Q = fit(VillagerEnv(advanced), seed, steps, 1, 1 / abs(DEATH[advanced]), **params)[0]
  act = (Q[..., 1] > Q[..., 0]).astype(int)
  return exact(lambda o: int(act[(s := read(o))[0], s[1], int(s[2] == 0.5), s[3]]), advanced)[:2]


def actions(Q, villages, bins):
  act = (Q[..., 1] > Q[..., 0]).astype(int)
  return np.stack([act[box(v, bins)] for v in villages])


def village(bins, seed, steps, params, sets):
  """Skenario desa, tak terbatas. Balikin skor, reward, dan % mati tiap desa di tiap kumpulan desa."""
  Q = fit(VillageEnv(), seed, steps, bins, 1 / abs(DEATH[True]), **params)
  return [score(v, actions(Q, v, bins)) for v in sets]


def configs():
  acak = random.Random("Q-0").sample(list(product(*SPACE.values())), STAGES[0][0] - 1)
  return [AWAL, *(dict(zip(SPACE, c)) for c in acak)]


def tune(jobs):
  """Dua tahap yang sama dengan tune.py: 12 setelan x 2 seed, lalu 3 terbaik x 3 seed baru, di dua skenario."""
  left, base = list(range(len(configs()))), {adv: (exact(vanilla, adv)[0], exact(None, adv)[0]) for adv in (False, True)}
  for n, seeds, steps in STAGES:
    todo = [(no, adv, s) for no in left[:n] for adv in (False, True) for s in seeds]
    out = Parallel(jobs)(delayed(fixed)(adv, s, steps, configs()[no]) for no, adv, s in todo)
    df = pd.DataFrame([(no, adv, (r - base[adv][0]) / (base[adv][1] - base[adv][0])) for (no, adv, _), (r, _) in zip(todo, out)],
                      columns=["setelan", "lanjutan", "skor"])
    t = df.pivot_table(index="setelan", columns="lanjutan", values="skor").assign(rata=lambda t: t.mean(axis=1)).sort_values("rata", ascending=False)
    left = t.index.tolist()
    print(f"\n{len(todo)} run x {steps} step\n{t.round(3).to_string()}", flush=True)
  return configs()[left[0]]


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--jobs", type=int, default=6)
  p.add_argument("--steps", type=int, default=1_000_000)
  p.add_argument("--out", type=Path, default=Path("hasil/qtable.json"))
  a = p.parse_args()
  best = tune(a.jobs)
  tries = [(b, s) for b in (1, 2, 3, 4) for s in range(2400, 2403)]
  valid = Parallel(a.jobs)(delayed(village)(b, s, a.steps, best, [VALID]) for b, s in tries)
  per_bin = pd.Series([v[0][0].mean() for v in valid], [b for b, _ in tries]).groupby(level=0).mean()
  bins = int(per_bin.idxmax())
  print(f"\nTerpilih: {best}\nSkor desa validasi per jumlah kotak: {per_bin.round(3).to_dict()} -> {bins}", flush=True)
  seeds = range(1000, 1010)
  tetap = {("lanjutan" if adv else "dasar"): Parallel(a.jobs)(delayed(fixed)(adv, s, a.steps, best) for s in seeds) for adv in (False, True)}
  desa = Parallel(a.jobs)(delayed(village)(bins, s, a.steps, best, [sample(200, s), UJI, LUAR]) for s in seeds)
  a.out.write_text(json.dumps({"params": best, "bins": bins, "valid_per_bins": per_bin.to_dict(), "tetap": tetap,
                               "desa": [{f"{k}_{label}": np.round(x, 5).tolist() for label, hasil in zip(("latih", "uji", "luar"), d)
                                         for k, x in zip(("skor", "reward", "mati"), hasil)} for d in desa]}))
  for k, v in tetap.items():
    print(f"{k:9s} reward {np.mean([x[0] for x in v]):.3f} ± {np.std([x[0] for x in v], ddof=1):.3f}  mati {np.mean([x[1] for x in v]):.1f}%")
  for i, label in enumerate(("latih", "uji", "luar")):
    m = [d[i][0].mean() for d in desa]
    print(f"desa {label:5s} skor {np.mean(m):.3f} ± {np.std(m, ddof=1):.3f}")
