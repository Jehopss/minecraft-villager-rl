"""Latih PPO, DQN, dan A2C lalu simpan hasilnya.

  python train.py --steps 100000 --seeds 1                 # coba cepat
  python train.py --out hasil/final                        # hasil utama paper

Pembanding untuk Tabel 4.3: satu bagian dikembalikan ke bentuk awal (nilai kosong = pakai bawaan SB3).

  python train.py --ubah kode_jam=false --out hasil/jam-skalar                  # jam masuk sebagai satu angka
  python train.py --algos PPO --ubah n_steps=32 --out hasil/rollout-bawaan      # 32 x 64 villager = 2.048 step per rollout
  python train.py --algos A2C --ubah ent_coef= --out hasil/entropi-bawaan
  python train.py --algos PPO A2C --ubah gae_lambda= --out hasil/lambda-bawaan
  python train.py --ubah bagi_reward=false --out hasil/tanpa-skala              # reward nggak dibagi |penalti mati|
  python train.py --ubah lr_turun=false --out hasil/lr-tetap

Tiap run disimpan sendiri. Kalau berhenti di tengah jalan, jalankan perintah yang sama:
run yang sudah selesai dilewati.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from gymnasium.wrappers import TransformReward
from joblib import Parallel, delayed
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv

from villager import BASELINES, DEATH, VillagerEnv, evaluation, exact

ALGOS = {"PPO": PPO, "DQN": DQN, "A2C": A2C}
N_ENVS = 64   # villager paralel per run, sama untuk ketiga algoritma
# Pilihan `python tune.py`, dengan jatah pencarian yang sama untuk ketiganya. Kalau diubah, tuning ulang semuanya.
# n_steps dihitung per villager, jadi satu rollout PPO = 128 x 64 step dan A2C = 5 x 64. DQN: 16 update tiap 64 step.
PARAMS = {
  "PPO": {"learning_rate": 1e-3, "lr_turun": True, "n_steps": 128, "batch_size": 1024, "n_epochs": 10, "ent_coef": 0.0,
          "gae_lambda": 0.8},
  "DQN": {"learning_rate": 3e-4, "lr_turun": True, "train_freq": 1, "gradient_steps": 16, "batch_size": 256,
          "target_update_interval": 10_000, "exploration_fraction": 0.1, "exploration_final_eps": 0.2},
  "A2C": {"learning_rate": 1e-3, "lr_turun": True, "n_steps": 5, "ent_coef": 0.1, "gae_lambda": 0.8,
          "normalize_advantage": True, "use_rms_prop": True},
}


class HourCode(BaseFeaturesExtractor):
  """Jam masuk ke jaringan sebagai 24 angka: angka ke-k bernilai 1 kalau jam >= k. Observasi environment-nya tetap.

  Dengan satu angka (jam/24), jam 12 dan 13 cuma beda 1/24 padahal keputusan terbaiknya berlawanan. PPO dan A2C jadi
  mentok di level rule-based, bahkan kalau gradiennya dihitung persis tanpa noise (gradien.py).
  """

  def __init__(self, space):
    super().__init__(space, 24 + space.shape[0] - 1)
    self.register_buffer("k", torch.arange(1, 25))

  def forward(self, obs):
    return torch.cat([((obs[:, :1] * 24).round() >= self.k).float(), obs[:, 1:]], 1)


def greedy(model):
  return lambda obs: int(model.predict(obs, deterministic=True)[0])


class Curve(BaseCallback):
  """Tiap `every` step, nilai policy sekarang secara eksak (bukan simulasi)."""

  def __init__(self, every, advanced):
    super().__init__()
    self.every, self.advanced, self.rows = every, advanced, []

  def _on_step(self):
    if self.num_timesteps >= (len(self.rows) + 1) * self.every:   # step naik per N_ENVS, bukan per 1
      reward, death, _ = exact(greedy(self.model), self.advanced)
      self.rows.append((self.num_timesteps, reward, death))
    return True


def fit(algo, advanced, seed, steps, params, make_env=None, curve=None):
  """Latih satu model. Balikin model dan kurva belajarnya. make_env dan curve cuma diisi kalau dunianya lain (desa.py).

  Reward dibagi |penalti mati| selama training saja, jadi semuanya di rentang [-1, 1]. Perlu karena loss DQN di
  SB3 itu Huber: error di atas 1 dihitung linear, jadi kematian yang jarang tapi mahal nyaris nggak kehitung dan
  DQN belajar "kerja terus". Policy optimalnya nggak berubah, dan evaluasi tetap pakai skala asli.
  """
  torch.set_num_threads(1)
  params = dict(params)
  jaringan = {"net_arch": [params.pop("lebar")] * 2} if "lebar" in params else {}   # bawaan SB3: dua lapis isi 64
  if params.pop("kode_jam", False):
    jaringan["features_extractor_class"] = HourCode
  params["policy_kwargs"] = jaringan
  if params.pop("lr_turun", False):   # learning rate turun linear sampai 0 di akhir training
    awal = params["learning_rate"]
    params["learning_rate"] = lambda sisa: awal * max(sisa, 0)   # rollout terakhir bisa lewat sedikit dari `steps`
  scale = 1 / abs(DEATH[advanced]) if params.pop("bagi_reward", True) else 1
  make_env = make_env or (lambda: VillagerEnv(advanced))
  env = DummyVecEnv([lambda: TransformReward(make_env(), lambda r: r * scale)] * N_ENVS)
  model = ALGOS[algo]("MlpPolicy", env, seed=seed, device="cpu", **params)
  # SB3 ngasih env ke-i seed+i, jadi run 1000 dan 1001 bakal ketemu rangkaian musuh yang sama. Dijarangkan.
  env.seed(seed * 100)
  curve = curve or Curve(max(1, steps // 30), advanced)
  model.learn(steps, callback=curve)
  return model, curve.rows


def run(algo, advanced, seed, steps, out, ubah={}):
  name = f"{algo}_{'lanjutan' if advanced else 'dasar'}_{seed}"
  done = out / f"{name}.json"
  params = {"kode_jam": True, **PARAMS[algo], **ubah}
  settings = {"steps": steps, "n_envs": N_ENVS, "params": {k: v for k, v in params.items() if v is not None}}
  if done.exists():
    old = json.loads(done.read_text())
    if {k: old.get(k) for k in settings} != settings:
      raise SystemExit(f"{done} dibuat dengan setting lain. Pakai folder --out baru.")
    return old
  start = time.process_time()
  model, rows = fit(algo, advanced, seed, steps, settings["params"])
  minutes = (time.process_time() - start) / 60
  model.save(out / name)
  pd.DataFrame(rows, columns=["step", "reward", "mati_persen"]).to_csv(out / f"{name}_kurva.csv", index=False)
  reward, death, table = exact(greedy(model), advanced)
  sim_reward, sim_death, work = evaluation(greedy(model), 1000, advanced=advanced)
  result = {
    "algo": algo, "skenario": "lanjutan" if advanced else "dasar", "seed": seed, **settings,
    "reward_eksak": reward, "mati_eksak": death, "reward_simulasi": sim_reward, "mati_simulasi": sim_death,
    "jam_kerja": float(work.sum()), "menit_training": minutes, "kerja_per_jam": work.tolist(),
    "tabel": [[*s, a] for s, a in table.items()],   # jam, musuh, health, raid, aksi; dipakai analisis.py
  }
  done.write_text(json.dumps(result))   # ditulis paling akhir: ada file ini = run selesai
  return result


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--steps", type=int, default=1_000_000)
  p.add_argument("--seeds", type=int, default=10, help="jumlah seed training, mulai dari 1000")
  p.add_argument("--algos", nargs="+", default=list(ALGOS), choices=ALGOS)
  p.add_argument("--jobs", type=int, default=-1, help="proses paralel, -1 = semua core")
  p.add_argument("--ubah", nargs="+", default=[], metavar="NAMA=NILAI", help="uji pembanding: ganti isi PARAMS, nilai kosong = bawaan SB3")
  p.add_argument("--out", type=Path, default=Path("hasil/coba"))
  a = p.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  ubah = {k: json.loads(v) if v else None for k, v in (x.split("=") for x in a.ubah)}

  # Seed training 1000+ sengaja beda dari seed evaluasi 0-999.
  jobs = [(algo, adv, 1000 + s) for adv in (False, True) for s in range(a.seeds) for algo in a.algos]
  results = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run)(*j, a.steps, a.out, ubah) for j in jobs)
  df = pd.DataFrame(results).drop(columns=["kerja_per_jam", "params", "tabel"])
  df.to_csv(a.out / "semua_run.csv", index=False)

  for adv, label in ((False, "dasar"), (True, "lanjutan")):
    reward, death, _ = exact(advanced=adv)
    print(f"\nSkenario {label}\n  {'optimal':12s} {reward:7.2f}           mati {death:5.1f}%")
    for name, policy in BASELINES[adv].items():
      reward, death, _ = exact(policy, adv)
      print(f"  {name:12s} {reward:7.2f}           mati {death:5.1f}%")
    for algo, g in df[df.skenario == label].groupby("algo"):
      print(f"  {algo:12s} {g.reward_eksak.mean():7.2f} ± {g.reward_eksak.std():5.2f}   mati {g.mati_eksak.mean():5.1f}%   ({len(g)} seed)")
