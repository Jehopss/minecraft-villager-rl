"""Tes overfitting: policy dilatih di sejumlah desa, lalu dites di desa yang belum pernah dilihat.

  python desa.py --cek                 # cek hitungannya benar, sekitar 10 detik
  python desa.py --jobs 6              # hasil utama: 1, 4, 16, 64 desa latih, dan tak terbatas (0)
  python desa.py --jobs 6 --desa 0 --buta --out hasil/desa-buta      # pembanding: policy nggak dikasih tahu bahaya desanya
  python desa.py --desa 0 --seeds 2 --mulai 2400 --valid --out hasil/desa-coba   # coba-coba: seed dan desa lain

Dasarnya skenario lanjutan, tapi tiap desa punya empat peluang bahaya sendiri: musuh malam, husk siang, raid mulai,
dan kena serang walau sembunyi. Desa latih dan desa uji diacak dari 0-2x nilai bawaan, jadi desa bawaan ada di tengah.
Desa luar (2-3x) lebih berbahaya dari semua desa latih. Policy menerima keempat peluang itu sebagai observasi.

Skor satu desa = (reward - vanilla) / (optimal desa itu - vanilla), dihitung eksak. Setelannya hasil tune.py --desa.
Kalau berhenti di tengah jalan, jalankan perintah yang sama: run yang sudah selesai dilewati.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from gymnasium import spaces
from joblib import Parallel, delayed
from stable_baselines3.common.callbacks import BaseCallback

from train import ALGOS, fit
from villager import (DEATH, HIDE, P_BREAK_IN, P_HUSK_DAY, P_LEAVE, P_RAID, P_RAID_END, P_SPAWN, VillagerEnv, exact,
                      rule_advanced, vanilla)

BASE = np.array([P_SPAWN, P_HUSK_DAY, P_RAID, P_BREAK_IN])
# Setelan terpilih dari tune.py --desa. Sisanya bawaan SB3.
PARAMS = {
  "DQN": {"learning_rate": 1e-3, "train_freq": 1, "gradient_steps": 4, "batch_size": 512, "target_update_interval": 5_000,
          "exploration_fraction": 0.1, "exploration_final_eps": 0.1},
  "PPO": {"learning_rate": 2e-3, "n_steps": 512, "batch_size": 2048, "n_epochs": 10, "ent_coef": 0.03, "gae_lambda": 0.8},
  "A2C": {"learning_rate": 2e-3, "n_steps": 8, "ent_coef": 0.1, "gae_lambda": 0.8, "normalize_advantage": True, "use_rms_prop": True},
}
STATES = np.array([[h / 24, e, hp, r] for h in range(24) for e in (0, 1) for hp in (1.0, 0.5) for r in (0, 1)], np.float32)


def sample(n, seed, low=0, high=2):
  """n desa acak. Dengan seed yang sama, 4 desa pertama dari 16 sama dengan 4 desa dari 4."""
  return BASE * np.random.default_rng(seed).uniform(low, high, (n, 4))


# Desa uji dan desa luar cuma dibuka di akhir. Coba-coba dan tuning pakai desa validasi (--valid).
UJI, LUAR, VALID = sample(500, 90_000), sample(500, 90_001, 2, 3), sample(500, 90_002)


class VillageEnv(VillagerEnv):
  """Tiap episode (satu hari) terjadi di desa acak dari `villages`. None = desa baru terus."""

  def __init__(self, villages=None, blind=False):
    super().__init__(advanced=True)
    self.villages, self.blind, self.village = villages, blind, BASE
    self.observation_space = spaces.Box(0, np.inf, (4 if blind else 8,), np.float32)

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    v = self.villages
    self.village = BASE * self.np_random.uniform(0, 2, 4) if v is None else v[self.np_random.integers(len(v))]
    self.p_spawn, self.p_husk, self.p_raid, self.p_break_in = self.village
    return self._obs(), {}

  def _obs(self):
    obs = super()._obs()
    return obs if self.blind else np.concatenate([obs, self.village / (2 * BASE)]).astype(np.float32)


def exact_many(villages, actions=None, flip=0):
  """Sama dengan exact() di villager.py, tapi untuk banyak desa sekaligus.

  actions: (desa, jam, musuh, health, raid) dengan health 0 = penuh dan 1 = setengah. None = policy optimal tiap desa.
  flip: peluang sensor musuh terbalik tiap jam, jadi policy memilih aksi buat kondisi musuh yang salah.
  Balikin (reward, % mati, actions).
  """
  n, (spawn, husk, raid, break_in) = len(villages), np.asarray(villages).T
  death, chosen = float(DEATH[True]), np.zeros((n, 24, 2, 2, 2), int)
  value, dead = np.zeros((n, 2, 3, 2)), np.zeros((n, 2, 3, 2))   # health 2 = mati
  value[:, :, 2], dead[:, :, 2] = death, 1
  p_raid = np.stack([np.stack([1 - raid, raid], 1), np.tile([P_RAID_END, 1 - P_RAID_END], (n, 1))], 1)
  b = break_in[:, None, None]
  for hour in range(23, -1, -1):
    p = spawn if 13 <= hour <= 22 else husk
    p_enemy = np.stack([np.stack([1 - p, p], 1), np.tile([P_LEAVE, 1 - P_LEAVE], (n, 1))], 1)
    options = []
    for future, reward in ((value, 1), (dead, 0)):
      work = future[:, :, 1:].copy()   # kerja: kena kalau ada musuh atau raid
      work[:, 0, :, 0] = future[:, 0, :2, 0]
      hide = future[:, :, :2].copy()   # sembunyi: kena cuma kalau raid menjebol rumah
      hide[..., 1] = (1 - b) * future[:, :, :2, 1] + b * future[:, :, 1:, 1]
      options.append([extra + np.einsum("nea,nrb,nahb->nehr", p_enemy, p_raid, x) for x, extra in ((work, reward), (hide, 0))])
    (q_work, q_hide), (d_work, d_hide) = options
    a = (q_hide > q_work).astype(int) if actions is None else actions[:, hour]
    chosen[:, hour] = a
    p_hide = (1 - flip) * (a == HIDE) + flip * (a[:, ::-1] == HIDE)
    value[:, :, :2], dead[:, :, :2] = p_hide * q_hide + (1 - p_hide) * q_work, p_hide * d_hide + (1 - p_hide) * d_work
  return value[:, 0, 0, 0], dead[:, 0, 0, 0] * 100, chosen


def table(policy, n):
  """Tabel aksi satu fungsi policy (yang nggak melihat bahaya desanya), diulang untuk n desa."""
  return np.tile(np.array([policy(s) for s in STATES]).reshape(1, 24, 2, 2, 2), (n, 1, 1, 1, 1))


def model_actions(model, villages, blind=False):
  if blind:
    return np.repeat(model.predict(STATES, deterministic=True)[0].reshape(1, 24, 2, 2, 2), len(villages), 0)
  danger = np.repeat(villages / (2 * BASE), len(STATES), 0)
  obs = np.hstack([np.tile(STATES, (len(villages), 1)), danger]).astype(np.float32)
  return model.predict(obs, deterministic=True)[0].reshape(-1, 24, 2, 2, 2)


def score(villages, actions, flip=0):
  """Skor, reward, dan % mati tiap desa. Acuannya (vanilla dan optimal) selalu tanpa salah sensor."""
  reward, dead, _ = exact_many(villages, actions, flip)
  low, best = exact_many(villages, table(vanilla, len(villages)))[0], exact_many(villages)[0]
  return (reward - low) / (best - low), reward, dead


class Curve(BaseCallback):
  """Skor rata-rata di desa latih dan desa uji, 30 kali selama training."""

  def __init__(self, every, train, test, blind):
    super().__init__()
    self.every, self.sets, self.blind, self.rows = every, (train, test), blind, []

  def _on_step(self):
    if self.num_timesteps >= (len(self.rows) + 1) * self.every:
      self.rows.append([self.num_timesteps] + [float(score(v, model_actions(self.model, v, self.blind))[0].mean()) for v in self.sets])
    return True


def run(algo, n, blind, seed, steps, out, test, outside):
  name = f"{algo}_{n}_{seed}"
  done, params = out / f"{name}.json", {"kode_jam": True, "lr_turun": True, **PARAMS[algo]}
  settings = {"steps": steps, "buta": blind, "params": params}
  if done.exists():
    old = json.loads(done.read_text())
    if {k: old.get(k) for k in settings} != settings:
      raise SystemExit(f"{done} dibuat dengan setting lain. Pakai folder --out baru.")
    return old
  villages = sample(n, seed) if n else None
  train = sample(200, seed) if villages is None else villages   # desa tak terbatas: contoh dari rentang yang sama
  curve = Curve(max(1, steps // 30), train, test, blind)
  model, rows = fit(algo, True, seed, steps, params, lambda: VillageEnv(villages, blind), curve)
  model.save(out / name)
  result = {"algo": algo, "desa": n, "seed": seed, **settings, "kurva": rows}
  for label, v in (("latih", train), ("uji", test), ("luar", outside)):
    s, reward, dead = score(v, model_actions(model, v, blind))
    result |= {f"skor_{label}": s.round(5).tolist(), f"reward_{label}": reward.round(4).tolist(), f"mati_{label}": dead.round(3).tolist()}
  done.write_text(json.dumps(result))   # ditulis paling akhir: ada file ini = run selesai
  return result


def check():
  for p in (0.05, P_SPAWN, 0.9):   # sama persis dengan exact()
    v = np.array([[p, *BASE[1:]]])
    for policy in (None, vanilla, rule_advanced):
      a, b = exact_many(v, None if policy is None else table(policy, 1)), exact(policy, True, p_spawn=p)
      assert abs(a[0][0] - b[0]) < 1e-9 and abs(a[1][0] - b[1]) < 1e-9
  for v in sample(3, 7):   # cocok dengan simulasi environment-nya sendiri di desa acak
    env, best, days = VillageEnv(v[None]), exact_many(v[None])[2][0], []
    for i in range(3000):
      env.reset(seed=i)
      total, over = 0, False
      while not over:
        _, r, over, _, _ = env.step(best[env.hour, env.enemy_near, int(env.health == 0.5), env.raid_active])
        total += r
      days.append(total)
    value = exact_many(v[None])[0][0]
    print(f"  desa {v.round(3)}: eksak {value:6.2f}, simulasi {np.mean(days):6.2f} ± {np.std(days) / len(days) ** 0.5:.2f}")
    assert abs(np.mean(days) - value) < 4 * np.std(days) / len(days) ** 0.5
  print("Semua cek lolos.")


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--cek", action="store_true")
  p.add_argument("--steps", type=int, default=1_000_000)
  p.add_argument("--desa", type=int, nargs="+", default=[0, 64, 16, 4, 1], help="jumlah desa latih, 0 = tak terbatas")
  p.add_argument("--buta", action="store_true", help="policy nggak menerima tingkat bahaya desa")
  p.add_argument("--valid", action="store_true", help="nilai di desa validasi, bukan desa uji")
  p.add_argument("--algos", nargs="+", default=["A2C", "PPO", "DQN"], choices=ALGOS)
  p.add_argument("--seeds", type=int, default=10)
  p.add_argument("--mulai", type=int, default=1000, help="seed pertama")
  p.add_argument("--jobs", type=int, default=6)
  p.add_argument("--out", type=Path, default=Path("hasil/desa"))
  a = p.parse_args()
  if a.cek:
    raise SystemExit(check())
  a.out.mkdir(parents=True, exist_ok=True)
  test, outside = (VALID, sample(500, 90_003, 2, 3)) if a.valid else (UJI, LUAR)
  jobs = [(algo, n, a.buta, a.mulai + s, a.steps, a.out, test, outside) for n in a.desa for algo in a.algos for s in range(a.seeds)]
  results = Parallel(a.jobs, verbose=5)(delayed(run)(*j) for j in jobs)
  for n in a.desa:
    for algo in a.algos:
      r = [x for x in results if x["algo"] == algo and x["desa"] == n]
      m = {k: np.array([np.mean(x[f"skor_{k}"]) for x in r]) for k in ("latih", "uji", "luar")}
      print(f"{n or 'tak terbatas':>12} desa  {algo}  " + "  ".join(f"{k} {v.mean():.3f} ± {v.std(ddof=min(1, len(v) - 1)):.3f}" for k, v in m.items()), flush=True)
