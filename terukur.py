"""Skenario terukur: bahayanya ditaksir dari Minecraft (hasil/ukur-game), bukan diasumsikan.

  python terukur.py                    # peluang hasil ukur, cek model lawan data, dan policy optimalnya
  python terukur.py --latih --jobs 3   # latih PPO, DQN, A2C, 10 seed, setelan sama dengan train.py -> hasil/terukur
                                       # (yang diadu di game dari versi sebelumnya: hasil/terukur-versi-4)

Datanya: aksi diacak tiap jam di desa alami, monster menyala, kesulitan Normal. Beda dari skenario lanjutan:
- sembunyi tetap bisa kena serang, karena di game memang begitu
- health punya 7 tingkat (satu pukulan zombi = 3 dari 20), bukan 2
- ada "rumah": sudah berapa jam berturut-turut sembunyi (0, 1, 2+). Yang bahaya itu jalan pulangnya, bukan di dalam rumah.
  Tanpa ini modelnya meramal vanilla mati 21,5% per hari (hasil/terukur-tanpa-rumah), terlalu tinggi
- raid nggak ada, karena nggak pernah muncul waktu diukur
- hadiah WORK = porsi jam yang benar-benar dipakai bekerja
"""
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from gymnasium.wrappers import TransformReward
from joblib import Parallel, delayed
from stable_baselines3.common.callbacks import BaseCallback

from villager import HIDE, WORK

MALAM = range(14, 24)   # jam-jam yang di data memang berbahaya
# Dipilih Jonathan sebelum training (23 Desember 2026). Dengan -50 policy optimalnya goyah: sembunyi malam cuma terpilih
# di sekitar 70% ulangan bootstrap per desa. Dengan -100 sekitar 98%.
PENALTI = -100
PENUH = 7               # health 20 = 7 tingkat, 0 = mati
SEEDS = range(4000, 4010)   # 1000-1009 sudah pernah dilihat waktu cara training-nya dipilih, dan dipakai di versi 4


def koin(seed, villager, hari, jam):
  """Ulangi lemparan koin Ukur.java (java.util.Random, nextInt(1000) < 500 = WORK)."""
  topeng = (1 << 48) - 1
  s = ((int(seed) * 1_000_003 + int(villager) * 7919 + int(hari) * 24 + int(jam)) ^ 0x5DEECE66D) & topeng
  while True:
    s = (s * 0x5DEECE66D + 0xB) & topeng
    u = s >> 17
    if u - u % 1000 + 999 < 1 << 31:
      return WORK if u % 1000 < 500 else HIDE


def lepas(d):
  """True = villager-nya lagi nggak diatur mod karena kehilangan tempat kerja, jadi kolom aksinya cuma sisa pilihan lama.

  Ketahuan dari aksi yang beda dari koinnya, atau WORK tanpa kerja sama sekali. Koin bisa kebetulan sama, jadi semua jam
  di antara tanda pertama dan terakhir ikut dibuang. Jam 0 nggak dicek, karena labelnya diambil dari koin (label_jam0).
  Yang mati di jam itu nggak dihitung "nggak kerja", karena bisa jadi dia mati sebelum sempat.
  """
  beda = np.array([koin(*x) for x in d[["seed", "villager", "hari", "jam"]].itertuples(index=False)]) != d.aksi
  tanda = (beda & (d.jam > 0)) | ((d.aksi == WORK) & (d.kerja == 0) & (d.panik < 100) & ~d.mati)
  g = tanda.astype(int).groupby([d.seed, d.villager])
  return (g.cumsum() > 0) & (tanda | (g.transform("sum") > g.cumsum()))


def label_jam0(d):
  """Ukur.java menulis baris jam 0 sebelum koin jam itu dilempar, jadi labelnya masih pilihan sebelumnya (WORK di hari pertama).
  47 dari 175 label salah. Yang benar diambil dari koinnya, dan itu cocok dengan kerja yang tercatat di semua barisnya."""
  nol = d.jam == 0
  d.loc[nol, "aksi"] = [koin(*x) for x in d.loc[nol, ["seed", "villager", "hari", "jam"]].itertuples(index=False)]
  return d


def muat(pola="acak_*.csv", folder=Path("hasil/ukur-game")):
  d = pd.concat(map(pd.read_csv, sorted(folder.glob(pola))), ignore_index=True)
  d["kel"] = d.seed.astype(str) + "-" + d.desa.astype(str)
  d["malam"] = d.jam.isin(MALAM).astype(int)
  d["mati"] = d.health_akhir <= 0
  # Pukulan terakhir nggak masuk kolom luka, jadi dihitung dari health. Pemulihan pagi terjadi setelah baris jam 23 ditulis.
  d["turun"] = np.ceil(d.health / 3).astype(int) - np.ceil(d.health_akhir / 3).astype(int)
  d["kena"] = (d.turun > 0) | (d.luka > 0) | d.mati
  d = d.sort_values(["seed", "villager", "hari", "jam"], ignore_index=True)
  acak = (d["mode"] == "acak").all()
  if acak:
    d = label_jam0(d)
  aksi = d.groupby(["seed", "villager", "hari"]).aksi
  a1, a2 = aksi.shift(1).fillna(HIDE), aksi.shift(2).fillna(HIDE)   # sebelum jam 0 semua villager di rumah
  d["rumah"] = np.where(a1 == WORK, 0, np.where(a2 == WORK, 1, 2))
  if acak:   # setelah "rumah" dihitung, karena itu butuh jam yang berurutan
    d = d[~lepas(d)].reset_index(drop=True)
  return d


def taksir(d):
  """Peluang dari data: kena[malam, musuh, aksi, rumah], musuh nanti[malam, musuh, aksi, rumah, kena], turun[1..7], hadiah[malam, musuh]."""
  kena, musuh, hadiah = np.zeros((2, 2, 2, 3)), np.zeros((2, 2, 2, 3, 2)), np.zeros((2, 2))
  for m, e, a, r in np.ndindex(2, 2, 2, 3):
    # siang nyaris nggak pernah ada musuh (6 baris), jadi baris musuh siang memakai angka malam
    x = d[(d.malam == (m or e)) & (d.musuh == e) & (d.aksi == a)]
    # Efek rumah cuma ada di HIDE. Waktu musuh sudah dekat datanya terlalu sedikit (34 jam), jadi digabung.
    y = x[x.rumah == r] if a == HIDE and not e else x
    kena[m, e, a, r] = y.kena.mean()
    aman, luka = y[~y.mati & ~y.kena], x[~x.mati & x.kena]
    musuh[m, e, a, r] = aman.musuh_akhir.mean(), luka.musuh_akhir.mean() if len(luka) else 0
    if a == WORK:
      hadiah[m, e] = (x.kerja / 1000).mean()
  return {"kena": kena, "musuh": musuh, "turun": besar_luka(d[d.kena & (d.malam == 1)]), "hadiah": hadiah}


def besar_luka(x):
  """Sebaran turunnya health per kejadian (tingkat 1-7), Kaplan-Meier.

  Villager yang mati di tingkat L cuma memberi tahu lukanya minimal L, jadi dia dihitung berisiko sampai L-1 saja.
  """
  sisa, turun, tingkat = 1.0, np.zeros(PENUH + 1), np.ceil(x.health / 3)
  for k in range(1, PENUH + 1):
    berisiko = ((x.turun >= k) & ~x.mati) | (x.mati & (tingkat > k))
    tepat = (x.turun == k) & ~x.mati
    h = tepat.sum() / berisiko.sum() if berisiko.sum() else 1.0
    turun[k], sisa = sisa * h, sisa * (1 - h)
  turun[PENUH] += sisa
  return turun


def cek_luka(n=200_000):
  """besar_luka harus menemukan lagi sebaran yang dipakai membuat datanya."""
  rng, asli = np.random.default_rng(0), np.array([0.3, 0.2, 0.15, 0.1, 0.08, 0.05, 0.12])
  luka, awal = rng.choice(np.arange(1, 8), n, p=asli), rng.integers(1, 8, n)
  hasil = besar_luka(pd.DataFrame({"health": awal * 3.0, "turun": np.minimum(luka, awal), "mati": luka >= awal}))[1:]
  print("cek besar luka: asli", asli, "ditaksir", hasil.round(3))
  assert np.abs(hasil - asli).max() < 0.01


def nilai(p, policy=None, death=PENALTI, hari=1):
  """Eksak. policy(jam, rumah, musuh, health 1-7) -> aksi, None = optimal, "acak" = koin.
  Balikin (reward, peluang mati, jam kerja, tabel). hari > 1: sekian hari berturut-turut, dan lukanya ikut terbawa."""
  V = np.zeros((3, 2, PENUH + 1, 3))   # reward, mati, jam kerja
  V[:, :, 0] = death, 1, 0
  tabel = {}
  for jam in [*range(23, -1, -1)] * hari:
    m, baru = int(jam in MALAM), V.copy()
    for r, e in np.ndindex(3, 2):
      q = []
      for a in (WORK, HIDE):
        k, w, r2 = p["kena"][m, e, a, r], p["hadiah"][m, e] if a == WORK else 0, 0 if a == WORK else min(r + 1, 2)
        aman, luka = (n * V[r2, 1] + (1 - n) * V[r2, 0] for n in p["musuh"][m, e, a, r])
        q.append([(1 - k) * aman[h] + k * sum(p["turun"][t] * luka[max(h - t, 0)] for t in range(1, PENUH + 1)) + (w, 0, w)
                  for h in range(1, PENUH + 1)])
      for h in range(1, PENUH + 1):
        x, y = q[WORK][h - 1], q[HIDE][h - 1]
        if policy == "acak":
          baru[r, e, h] = (x + y) / 2
          continue
        a = int(y[0] > x[0]) if policy is None else policy(jam, r, e, h)
        tabel[jam, r, e, h], baru[r, e, h] = a, q[a][h - 1]
    V = baru
    V[:, :, 0] = death, 1, 0
  return (*V[2, 0, PENUH], tabel)


def pulang(mulai):
  """Aturan sederhana: kerja dari pagi, sembunyi mulai jam sekian atau kalau ada musuh."""
  return lambda jam, r, e, h: HIDE if e or jam >= mulai else WORK


def policy_lama(berkas="hasil/final/DQN_lanjutan_1007.json"):
  """Policy yang dilatih dengan bahaya asumsi. Mod membulatkan health ke 0,5 kalau di bawah 15 dari 20."""
  t = {(a, b, c): e for a, b, c, d, e in json.loads(Path(berkas).read_text())["tabel"] if d == 0}
  return lambda jam, r, e, h: t[jam, e, 1.0 if h >= 6 else 0.5]


ATURAN = {"vanilla": lambda jam, r, e, h: WORK if 2 <= jam <= 8 else HIDE, "policy lama": policy_lama(), **{f"pulang jam {j}": pulang(j) for j in (11, 12, 13, 14)},
          "kerja terus": lambda *s: WORK, "sembunyi terus": lambda *s: HIDE}


class TerukurEnv(gym.Env):
  """Satu hari di dunia terukur. Observasi: jam/24, musuh dekat, tingkat health/7, jam di rumah/2."""
  observation_space, action_space = spaces.Box(0, 1, (4,), np.float32), spaces.Discrete(2)

  def __init__(self, p):
    self.p, self.acak = p, np.cumsum(p["turun"][1:])

  def _obs(self):
    return np.array([self.jam / 24, self.musuh, self.health / PENUH, self.rumah / 2], np.float32)

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.jam, self.musuh, self.health, self.rumah = 0, 0, PENUH, 2
    return self._obs(), {}

  def step(self, a):
    m, e, a, r, u = int(self.jam in MALAM), self.musuh, int(a), self.rumah, self.np_random.random(3)
    kena = int(u[0] < self.p["kena"][m, e, a, r])
    if kena:
      self.health = max(0, self.health - 1 - int(np.searchsorted(self.acak, u[1])))
    self.musuh = int(u[2] < self.p["musuh"][m, e, a, r, kena])
    self.rumah = 0 if a == WORK else min(r + 1, 2)
    self.jam += 1
    mati = self.health <= 0
    hadiah = (self.p["hadiah"][m, e] if a == WORK else 0) + (PENALTI if mati else 0)
    return self._obs(), float(hadiah), mati or self.jam == 24, False, {}


def tabel_model(model):
  s = [(j, r, e, h) for j in range(24) for r in range(3) for e in (0, 1) for h in range(1, PENUH + 1)]
  a = model.predict(np.array([[j / 24, e, h / PENUH, r / 2] for j, r, e, h in s], np.float32), deterministic=True)[0]
  return dict(zip(s, map(int, a)))


class Kurva(BaseCallback):
  def __init__(self, p, every):
    super().__init__()
    self.p, self.every, self.rows = p, every, []

  def _on_step(self):
    if self.num_timesteps >= (len(self.rows) + 1) * self.every:
      t = tabel_model(self.model)
      self.rows.append([self.num_timesteps, *map(float, nilai(self.p, lambda *s: t[s])[:2])])
    return True


def latih(algo, seed, p, out, steps=1_000_000):
  from train import PARAMS, fit
  f = out / f"{algo}_{seed}.json"
  if f.exists():
    return json.loads(f.read_text())
  mulai = time.process_time()
  model, kurva = fit(algo, True, seed, steps, {"kode_jam": True, "bagi_reward": False, **PARAMS[algo]},
    lambda: TransformReward(TerukurEnv(p), lambda r: r / abs(PENALTI)), Kurva(p, steps // 30))
  detik = time.process_time() - mulai
  model.save(out / f"{algo}_{seed}")
  t = tabel_model(model)
  r, mati, jam, _ = nilai(p, lambda *s: t[s])
  hasil = {"algo": algo, "seed": seed, "reward": float(r), "mati": float(mati), "jam_kerja": float(jam), "detik_cpu": round(detik, 1), "kurva": kurva, "tabel": [[*s, a] for s, a in t.items()]}
  f.write_text(json.dumps(hasil))   # ditulis paling akhir: ada file ini = run selesai
  return hasil


def cek_env(p, n=4000):
  """Simulasi environment harus cocok dengan hitungan eksak."""
  r, mati, _, t = nilai(p)
  env, total, tewas = TerukurEnv(p), [], 0
  for i in range(n):
    env.reset(seed=i)
    jumlah, selesai = 0, False
    while not selesai:
      _, x, selesai, _, _ = env.step(t[env.jam, env.rumah, env.musuh, env.health])
      jumlah += x
    total.append(jumlah)
    tewas += env.health == 0
  se = np.std(total) / n ** 0.5
  print(f"cek env: eksak {r:.2f} / {mati:.3f}, simulasi {np.mean(total):.2f} ± {se:.2f} / {tewas / n:.3f}")
  assert abs(np.mean(total) - r) < 4 * se


if __name__ == "__main__":
  cek_luka()
  d = muat()
  p = taksir(d)
  if "--latih" in sys.argv:
    cek_env(p)
    out, jobs = Path("hasil/terukur"), int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 6
    out.mkdir(exist_ok=True)
    semua = Parallel(jobs, verbose=5)(delayed(latih)(a, s, p, out) for s in SEEDS for a in ("DQN", "PPO", "A2C"))
    df = pd.DataFrame(semua)[["algo", "seed", "reward", "mati", "jam_kerja"]]
    df.to_csv(out / "semua_run.csv", index=False)
    print("optimal", nilai(p)[:3], "\n", df.groupby("algo")[["reward", "mati", "jam_kerja"]].agg(["mean", "std"]).round(3))
    raise SystemExit
  print(f"{len(d)} jam-villager, {d.groupby(['seed', 'villager']).ngroups} villager, {d.kel.nunique()} desa")
  for m, e, a in np.ndindex(2, 2, 2):
    print(f"  {'malam' if m else 'siang'} musuh {e} {'HIDE' if a else 'WORK'}: kena menurut jam di rumah 0/1/2+ {p['kena'][m, e, a].round(3)}")
  print("  luka per kejadian (tingkat 1-7):", p["turun"][1:].round(2), " hadiah WORK:", p["hadiah"].round(2).tolist())
  hari = d.groupby(["seed", "villager", "hari"]).mati.max()
  print(f"  mati per hari, aksi koin (hari yang jamnya terpotong ikut dihitung): model {nilai(p, 'acak')[1]:.3f}, data {hari.mean():.3f} (n={len(hari)})")
  cek_env(p)
  for nama, f in (("optimal", None), *ATURAN.items()):
    r, mati, jam, t = nilai(p, f)
    print(f"  {nama:14s} reward {r:7.2f}  mati {mati * 100:5.1f}%  kerja {jam:5.2f} jam")
    if f is None:
      print("    WORK (sehat, aman), dari luar:", [j for j in range(24) if t[j, 0, 0, 7] == WORK], "| dari rumah:", [j for j in range(24) if t[j, 2, 0, 7] == WORK])
