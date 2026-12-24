"""Cari hyperparameter dengan jatah yang sama persis untuk PPO, DQN, dan A2C.

  python tune.py --jobs 6             # skenario dasar dan lanjutan, sekitar 45 menit di 8 core
  python tune.py --jobs 6 --desa      # skenario desa, mulai dari hasil yang di atas -> hasil/tuning-desa.jsonl

Tiap algoritma dapat 12 setelan: bawaan SB3 + 11 acak dari SPACE (6 hyperparameter, di A2C 5).
Tahap 1 menyaring semuanya dengan run pendek, tahap 2 menguji 3 terbaik dengan seed baru dan run lebih panjang.
Satu setelan terbaik per algoritma dipakai untuk kedua skenario. Kode jam dan learning rate yang turun linear ke 0
dipakai semua setelan. Dengan --desa: 8 setelan (PARAMS dari train.py + 7 acak dari SPACE_DESA), tahap 2 menguji 2 terbaik,
dan semuanya dinilai di desa validasi. Desa uji nggak pernah dibuka di sini.

Skor = (reward - vanilla) / (optimal - vanilla): 0 = setara jadwal vanilla, 1 = optimal. Dihitung dari rata-rata
5 titik terakhir kurva, jadi setelan yang hasilnya naik-turun ikut kena.
Seed tuning 2000+ (desa: 2500+), beda dari seed training (1000-1009) dan evaluasi (0-999).
Kalau berhenti di tengah jalan, jalankan lagi: yang sudah selesai dilewati.
"""
import argparse
import json
import random
from itertools import product
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from desa import VALID, Curve, VillageEnv
from train import PARAMS, fit
from villager import exact, vanilla

# (jumlah setelan per algoritma, seed, step per run)
STAGES = [(12, range(2000, 2002), 300_000), (3, range(2100, 2103), 1_000_000)]
STAGES_DESA = [(8, range(2500, 2502), 1_000_000), (2, range(2600, 2603), 1_000_000)]
# Bawaan SB3 yang disesuaikan untuk 64 env: PPO tetap 2.048 step per rollout, DQN 1 update per 16 step (bawaannya per 4).
SEMUA = {"kode_jam": True, "lr_turun": True}
BASE = {"DQN": {"learning_rate": 1e-4, "train_freq": 1, "gradient_steps": 4}, "PPO": {"learning_rate": 3e-4, "n_steps": 32},
        "A2C": {"learning_rate": 7e-4}}
# Lambda kecil ikut dicoba, karena dengan lambda 0,9 ke atas PPO dan A2C mentok di level rule-based pada skenario lanjutan
# (hasil/putaran-2/tuning.jsonl). Belakangan ketahuan bukan lambda penentunya (hasil/lambda-bawaan), melainkan bonus entropi
# di A2C (hasil/entropi-bawaan) dan rollout panjang di PPO (hasil/rollout-bawaan).
# Learning rate di atas 0,004 bikin A2C jatuh (dicek dengan seed 2300-2301).
LAMBDA = [0.0, 0.5, 0.8, 0.95]
SPACE = {
  "DQN": {
    "learning_rate": [1e-4, 3e-4, 1e-3, 3e-3], "batch_size": [32, 64, 128, 256], "gradient_steps": [4, 8, 16],
    "target_update_interval": [5_000, 10_000, 20_000, 80_000], "exploration_fraction": [0.1, 0.3, 0.5],
    "exploration_final_eps": [0.05, 0.1, 0.2],
  },
  "PPO": {
    "learning_rate": [1e-4, 3e-4, 1e-3, 3e-3], "n_steps": [16, 32, 64, 128], "batch_size": [256, 512, 1024],
    "n_epochs": [5, 10, 20], "ent_coef": [0.0, 0.001, 0.003, 0.01, 0.03], "gae_lambda": LAMBDA,
  },
  "A2C": {
    "learning_rate": [7e-4, 1e-3, 2e-3, 4e-3], "n_steps": [5, 8, 16, 32], "ent_coef": [0.003, 0.01, 0.03, 0.1],
    "gae_lambda": LAMBDA, "use_rms_prop": [True, False], "normalize_advantage": [True],   # seperti PPO
  },
}
LEBAR = [64, 128, 256]
SPACE_DESA = {
  "DQN": {
    "lebar": LEBAR, "learning_rate": [3e-4, 1e-3], "batch_size": [256, 512], "gradient_steps": [4, 8, 16],
    "target_update_interval": [5_000, 10_000, 20_000], "exploration_final_eps": [0.1, 0.2, 0.4],
  },
  "PPO": {
    "lebar": LEBAR, "learning_rate": [3e-4, 1e-3, 2e-3], "n_steps": [128, 256, 512], "batch_size": [1024, 2048, 4096],
    "ent_coef": [0.0, 0.003, 0.01, 0.03], "gae_lambda": [0.5, 0.8, 0.95],
  },
  "A2C": {
    "lebar": LEBAR, "learning_rate": [5e-4, 1e-3, 2e-3], "n_steps": [5, 8, 16, 32], "ent_coef": [0.03, 0.1, 0.2],
    "gae_lambda": [0.5, 0.8, 0.95],
  },
}


def configs(algo, desa=False):
  space, awal, n = (SPACE_DESA[algo], PARAMS[algo], STAGES_DESA[0][0]) if desa else (SPACE[algo], BASE[algo], STAGES[0][0])
  # Diambil tanpa pengulangan, jadi nggak ada setelan yang kembar.
  acak = random.Random(f"{algo}-0").sample(list(product(*space.values())), n - 1)
  return [{**SEMUA, **awal, **dict(zip(space, c))} for c in ((), *acak)]


def score(algo, no, params, advanced, seed, steps):
  if advanced == "desa":   # 200 desa validasi, kurvanya sudah berupa skor
    _, rows = fit(algo, True, seed, steps, params, VillageEnv, Curve(steps // 30, VALID[:2], VALID[:200], False))
    return {"algo": algo, "setelan": no, "advanced": advanced, "seed": seed, "steps": steps, "params": params,
            "skor_akhir": rows[-1][2], "skor": sum(r[2] for r in rows[-5:]) / 5}
  _, rows = fit(algo, advanced, seed, steps, params)
  reward = sum(r[1] for r in rows[-5:]) / len(rows[-5:])
  best, base = exact(advanced=advanced)[0], exact(vanilla, advanced)[0]
  return {"algo": algo, "setelan": no, "advanced": advanced, "seed": seed, "steps": steps, "params": params,
          "reward": reward, "reward_akhir": rows[-1][1], "skor": (reward - base) / (best - base)}


def run_jobs(jobs, out, n_jobs):
  """Jalankan yang belum ada di `out`, lalu balikin hasil untuk persis daftar jobs ini."""
  key = lambda *k: json.dumps(k, sort_keys=True)
  load = lambda: {key(*(r[k] for k in ("algo", "setelan", "params", "advanced", "seed", "steps"))): r
                  for r in map(json.loads, out.read_text().splitlines())}
  done = load()
  todo = [j for j in jobs if key(*j) not in done]
  print(f"\n{len(jobs)} run x {jobs[0][-1]} step, {len(jobs) - len(todo)} sudah selesai", flush=True)
  with out.open("a") as f:
    for r in Parallel(n_jobs, return_as="generator_unordered")(delayed(score)(*j) for j in todo):
      f.write(json.dumps(r) + "\n")
      f.flush()
  done = load()
  return pd.DataFrame([done[key(*j)] for j in jobs])


def main(out, n_jobs, desa=False):
  stages, skenario = (STAGES_DESA, ("desa",)) if desa else (STAGES, (False, True))
  out.parent.mkdir(parents=True, exist_ok=True)
  out.touch()
  left = {algo: list(range(stages[0][0])) for algo in SPACE}
  for n, seeds, steps in stages:
    df = run_jobs([(algo, no, configs(algo, desa)[no], adv, seed, steps)
                   for algo in SPACE for no in left[algo][:n] for adv in skenario for seed in seeds], out, n_jobs)
    for algo, g in df.groupby("algo", sort=False):
      t = g.pivot_table(index="setelan", columns="advanced", values="skor").rename(columns={False: "dasar", True: "lanjutan"})
      t["rata"] = t.mean(axis=1)
      left[algo] = t.rata.sort_values(ascending=False).index.tolist()
      print(f"\n{algo} (0 = vanilla, 1 = optimal)\n{t.loc[left[algo]].round(3).to_string()}", flush=True)

  print("\nTerpilih:")
  for algo in SPACE:
    print(f"  {algo}: {configs(algo, desa)[left[algo][0]]}")


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--jobs", type=int, default=-1, help="proses paralel, tiap proses butuh sekitar 200 MB RAM")
  p.add_argument("--desa", action="store_true", help="skenario desa (desa.py)")
  a = p.parse_args()
  main(Path("hasil/tuning-desa.jsonl" if a.desa else "hasil/tuning.jsonl"), a.jobs, a.desa)
