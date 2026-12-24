"""Hitungan tambahan buat paper IEEE. Dijalankan setelah semua training selesai, gambarnya di gambar.py.

  python paper.py ablasi         # Tabel V: satu bagian cara training diubah, lawan hasil/final
  python paper.py desa tahan     # tabel skenario desa, dan uji ketahanan -> hasil/paper/*.csv
  python paper.py waktu          # waktu hitung tiap policy; jalankan waktu laptopnya lagi nganggur

Semua skor eksak. Desa uji (UJI) dan desa luar (LUAR) nggak pernah dipakai buat memilih apa pun: ambang aturan risiko
dicari di desa latih, hyperparameter dan jumlah kotak Q-table di desa validasi.
"""
import json
import sys
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu

from analisis import compare as banding, holm, load
from desa import BASE, LUAR, UJI, exact_many, model_actions, sample, score, table
from train import ALGOS
from villager import P_LEAVE, P_RAID_END, always_hide, rule_advanced, vanilla

FINAL, DESA, BUTA, OUT = (Path("hasil") / x for x in ("final", "desa", "desa-buta", "paper"))
NAMES, SEEDS = ("DQN", "PPO", "A2C"), range(1000, 1010)
ABLASI = ("jam-skalar", "tanpa-skala", "lr-tetap", "lambda-bawaan", "rollout-bawaan", "entropi-bawaan")
FLIPS, DAYS, PRIOR = (0, 0.05, 0.1, 0.15, 0.2, 0.3), (1, 3, 7, 14, 30, 100), 10


def risk_rule(villages, full, half):
  """Aturan yang juga tahu bahaya desanya: kerja kalau peluang kena serang satu jam ke depan di bawah ambang."""
  spawn, husk, raid, _ = np.asarray(villages).T
  a = np.zeros((len(villages), 24, 2, 2, 2), int)
  for h, e, r in np.ndindex(24, 2, 2):
    p_enemy = 1 - P_LEAVE if e else spawn if 13 <= h <= 22 else husk
    hit = 1 - (1 - p_enemy) * (1 - (1 - P_RAID_END if r else raid))
    a[:, h, e, 0, r], a[:, h, e, 1, r] = hit >= full, hit >= half
  return a


def thresholds():
  """Dua ambang aturan risiko dengan skor tertinggi di 500 desa latih (seed 1)."""
  v = sample(500, 1)
  low, best = exact_many(v, table(vanilla, len(v)))[0], exact_many(v)[0]
  skor = lambda g: ((exact_many(v, risk_rule(v, *g))[0] - low) / (best - low)).mean()
  kasar = max(((f, h) for f in np.arange(0.05, 0.81, 0.05) for h in np.arange(0, 0.41, 0.05)), key=skor)
  return max(((kasar[0] + f, max(0, kasar[1] + h)) for f in np.arange(-0.04, 0.05, 0.01) for h in np.arange(-0.04, 0.05, 0.01)), key=skor)


def models(folder, pattern):
  return {(algo, s): ALGOS[algo].load(folder / pattern.format(algo=algo, seed=s), device="cpu") for algo in NAMES for s in SEEDS}


def specialists():
  """Policy dari hasil/final (skenario lanjutan): cuma pernah berlatih di desa bawaan. Balikin tabel aksinya."""
  out = {}
  for algo in NAMES:
    for s in SEEDS:
      a = np.zeros((24, 2, 2, 2), int)
      for h, e, hp, r, act in json.loads((FINAL / f"{algo}_lanjutan_{s}.json").read_text())["tabel"]:
        a[int(h), int(e), int(hp == 0.5), int(r)] = act
      out[algo, s] = a
  return out


def village_rows():
  """Satu baris per policy per seed. Baris tanpa seed itu aturan buatan tangan."""
  rule = {k: score(v, table(rule_advanced, len(v)))[0] for k, v in (("uji", UJI), ("luar", LUAR))}
  rows, amb = [], thresholds()

  def add(jenis, algo, n, seed, hasil):
    row = {"jenis": jenis, "algo": algo, "desa": n, "seed": seed, "latih": np.mean(hasil["latih"][0]) if "latih" in hasil else np.nan}
    for k in ("uji", "luar"):
      s, reward, dead = map(np.asarray, hasil[k])
      row |= {k: s.mean(), f"{k}_terburuk": np.quantile(s, 0.05), f"{k}_atas_aturan": (s > rule[k] + 1e-9).mean() * 100,
              f"{k}_reward": reward.mean(), f"{k}_mati": dead.mean()}
    rows.append(row)

  sets = {"uji": UJI, "luar": LUAR}
  for name, act in (("Vanilla", lambda v: table(vanilla, len(v))), ("Always hide", lambda v: table(always_hide, len(v))), ("Rule-based", lambda v: table(rule_advanced, len(v))),
                    ("Risk threshold", lambda v: risk_rule(v, *amb)), ("Optimal", lambda v: exact_many(v)[2])):
    add("aturan", name, None, None, {k: score(v, act(v)) for k, v in sets.items()})
  for (algo, s), a in specialists().items():
    add("desa bawaan", algo, None, s, {k: score(v, np.repeat(a[None], len(v), 0)) for k, v in sets.items()})
  for jenis, folder in (("desa", DESA), ("buta", BUTA)):
    for f in sorted(folder.glob("*.json")):
      r = json.loads(f.read_text())
      add(jenis, r["algo"], r["desa"], r["seed"], {k: [r[f"{x}_{k}"] for x in ("skor", "reward", "mati")] for k in ("latih", "uji", "luar")})
  q = json.loads(Path("hasil/qtable-5jt.json").read_text())   # jumlah step-nya sama dengan run desa
  for s, r in zip(SEEDS, q["desa"]):
    add("desa", "Q-table", 0, s, {k: [r[f"{x}_{k}"] for x in ("skor", "reward", "mati")] for k in ("latih", "uji", "luar")})
  return pd.DataFrame(rows), amb


def compare(rows):
  """Tiga kelompok uji, masing-masing dikoreksi Holm, buat policy yang dilatih di desa tak terbatas: antar algoritma
  (Mann-Whitney), lawan dua aturan (uji tanda), dan lawan versi buta serta spesialisnya sendiri (Mann-Whitney)."""
  main = rows[(rows.jenis == "desa") & (rows.desa == 0)]
  fixed = rows[rows.jenis == "aturan"].set_index("algo")
  out = []
  for k in ("uji", "luar"):
    pairs = []
    for x, y in combinations([*NAMES, "Q-table"], 2):
      a, b = (main[main.algo == n][k].round(6) for n in (x, y))
      pairs.append({"desa": k, "x": x, "y": y, "x_rata": a.mean(), "y_rata": b.mean(), "p": mannwhitneyu(a, b).pvalue if len(set(a) | set(b)) > 1 else 1.0})
    out.append(pd.DataFrame(pairs).assign(p_holm=lambda t: holm(t.p)))
    signs = []
    for n in [*NAMES, "Q-table"]:
      for aturan in ("Rule-based", "Risk threshold"):
        d = main[main.algo == n][k] - fixed.loc[aturan, k]
        signs.append({"desa": k, "x": n, "y": aturan, "x_rata": main[main.algo == n][k].mean(), "y_rata": fixed.loc[aturan, k],
                      "di_atas": int((d > 0).sum()), "p": binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue})
    out.append(pd.DataFrame(signs).assign(p_holm=lambda t: holm(t.p)))
    control = []
    for n, jenis in product(NAMES, ("buta", "desa bawaan")):
      a, b = main[main.algo == n][k], rows[(rows.jenis == jenis) & (rows.algo == n)][k]
      control.append({"desa": k, "x": n, "y": f"{n} {jenis}", "x_rata": a.mean(), "y_rata": b.mean(), "p": mannwhitneyu(a, b).pvalue})
    out.append(pd.DataFrame(control).assign(p_holm=lambda t: holm(t.p)))
  return pd.concat(out)


def from_logs(villages, days, rng):
  """Taksir keempat peluang bahaya dari catatan `days` hari. Kejadian yang jarang ditarik ke nilai bawaan (bobot PRIOR jam)."""
  spawn, husk, raid, break_in = np.asarray(villages).T
  n = len(villages)
  hits, hours = np.zeros((4, n)), np.zeros((4, n))
  for _ in range(days):
    enemy, raiding = np.zeros(n, bool), np.zeros(n, bool)
    for h in range(24):
      night = 13 <= h <= 22
      new = rng.random(n) < (spawn if night else husk)
      k = 0 if night else 1
      hours[k] += ~enemy
      hits[k] += ~enemy & new
      enemy = np.where(enemy, rng.random(n) >= P_LEAVE, new)
      start = rng.random(n) < raid
      hours[2] += ~raiding
      hits[2] += ~raiding & start
      raiding = np.where(raiding, rng.random(n) >= P_RAID_END, start)
      hours[3] += raiding
      hits[3] += raiding & (rng.random(n) < break_in)
  return np.clip(((hits + PRIOR * BASE[:, None]) / (hours + PRIOR)).T, 0, 2 * BASE)


def robust_rows(amb):
  """Sensor musuh yang kadang terbalik, dan bahaya yang ditaksir dari catatan, dinilai di desa uji. Plus skor di desa bawaan."""
  net, blind = models(DESA, "{algo}_0_{seed}"), models(BUTA, "{algo}_0_{seed}")
  rows, n = [], len(UJI)
  act = {("Vanilla", 0): table(vanilla, n), ("Rule-based", 0): table(rule_advanced, n), ("Risk threshold", 0): risk_rule(UJI, *amb),
         ("Optimal", 0): exact_many(UJI)[2], **{k: model_actions(m, UJI) for k, m in net.items()}}
  for (name, s), a in act.items():
    for q in FLIPS:
      r, reward, dead = score(UJI, a, q)
      rows.append({"uji": "sensor", "nilai": q, "policy": name, "seed": s, "skor": r.mean(), "mati": dead.mean()})
  for (name, s), m in net.items():   # desa bawaan = skenario lanjutan, yang nggak pernah dilatihkan secara khusus ke policy ini
    r, reward, dead = score(BASE[None], model_actions(m, BASE[None]))
    rows.append({"uji": "desa bawaan", "nilai": 0, "policy": name, "seed": s, "skor": r[0], "mati": dead[0]})
  for d in DAYS:
    guess = from_logs(UJI, d, np.random.default_rng(d))
    act = {("Rule-based", 0): table(rule_advanced, n), ("Risk threshold", 0): risk_rule(guess, *amb), ("Optimal", 0): exact_many(guess)[2],
           **{k: model_actions(m, guess) for k, m in net.items()}}
    act |= {(f"{k[0]} buta", k[1]): model_actions(m, UJI, blind=True) for k, m in blind.items()}
    for (name, s), a in act.items():
      r, reward, dead = score(UJI, a)
      rows.append({"uji": "catatan", "nilai": d, "policy": name, "seed": s, "skor": r.mean(), "mati": dead.mean()})
  return pd.DataFrame(rows)


def cost_rows():
  """Waktu memilih aksi untuk 1, 100, dan 1.000 villager sekaligus, satu thread CPU, median dari 300 panggilan."""
  import torch
  torch.set_num_threads(1)
  rows = []
  for (algo, s), m in models(DESA, "{algo}_0_{seed}").items():
    if s != SEEDS[0]:
      continue
    net = m.q_net if algo == "DQN" else m.policy
    row = {"algo": algo, "parameter_dipakai": sum(p.numel() for n, p in net.named_parameters() if "value" not in n and "vf" not in n)}
    for n in (1, 100, 1000):
      obs = np.random.default_rng(0).random((n, m.observation_space.shape[0]), np.float32)
      t = []
      for _ in range(300):
        start = time.perf_counter()
        m.predict(obs, deterministic=True)
        t.append(time.perf_counter() - start)
      row[f"ms_{n}"] = np.median(t) * 1000
    rows.append(row)
  return pd.DataFrame(rows)


if __name__ == "__main__":
  OUT.mkdir(parents=True, exist_ok=True)
  if "ablasi" in sys.argv:
    t = banding(load(FINAL), {x: load(FINAL.parent / x) for x in ABLASI})
    t.to_csv(OUT / "ablasi.csv", index=False)
    print(t.round(4).to_string(index=False))
  if "desa" in sys.argv:
    rows, amb = village_rows()
    rows.to_csv(OUT / "desa.csv", index=False)
    compare(rows).to_csv(OUT / "desa_uji_statistik.csv", index=False)
    (OUT / "ambang.json").write_text(json.dumps([float(x) for x in amb]))
    t = rows.fillna({"desa": -1}).groupby(["jenis", "algo", "desa"]).agg(
      n=("uji", "size"), latih=("latih", "mean"), uji=("uji", "mean"), sd=("uji", "std"), terburuk=("uji_terburuk", "mean"),
      atas_aturan=("uji_atas_aturan", "mean"), mati=("uji_mati", "mean"), luar=("luar", "mean"), luar_sd=("luar", "std"))
    print("ambang aturan risiko", np.round(amb, 3), "\n" + t.round(3).to_string())
    print(compare(rows).round(4).to_string(index=False))
  if "tahan" in sys.argv:
    t = robust_rows(json.loads((OUT / "ambang.json").read_text()))
    t.to_csv(OUT / "ketahanan.csv", index=False)
    print(t.pivot_table(index=["uji", "nilai"], columns="policy", values="skor").round(3).to_string())
  if "waktu" in sys.argv:
    t = cost_rows()
    t.to_csv(OUT / "waktu.csv", index=False)
    print(t.round(3).to_string(index=False))
