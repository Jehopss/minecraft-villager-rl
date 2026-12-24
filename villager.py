"""Environment villager, policy pembanding, evaluasi, dan hitungan optimal eksak.

Jalankan `python villager.py` buat ngecek semuanya benar.
"""
from itertools import product

import gymnasium as gym
import numpy as np
from gymnasium import spaces

WORK, HIDE = 0, 1
P_SPAWN, P_LEAVE, DAMAGE = 0.3, 0.5, 0.5
# Cuma dipakai di skenario lanjutan: husk siang, raid mulai/selesai, kena serang walau sembunyi.
P_HUSK_DAY, P_RAID, P_RAID_END, P_BREAK_IN = 0.05, 0.02, 0.2, 0.1
DEATH = {False: -10, True: -50}   # penalti mati: dasar, lanjutan


class VillagerEnv(gym.Env):
  """Satu episode = satu hari (24 step, 1 step = 1.000 tick). Malam = jam 13-22."""

  def __init__(self, advanced=False, p_spawn=P_SPAWN, death=None):
    self.advanced, self.p_spawn = advanced, p_spawn
    self.p_husk, self.p_raid, self.p_break_in = P_HUSK_DAY, P_RAID, P_BREAK_IN   # diganti per desa di desa.py
    self.death = DEATH[advanced] if death is None else death
    self.action_space = spaces.Discrete(2)
    self.observation_space = spaces.Box(0.0, 1.0, shape=(4 if advanced else 3,), dtype=np.float32)

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.hour, self.health, self.enemy_near, self.raid_active = 0, 1.0, 0, 0
    return self._obs(), {}

  def _obs(self):
    obs = [self.hour / 24, self.enemy_near, self.health]
    if self.advanced:
      obs.append(self.raid_active)
    return np.array(obs, dtype=np.float32)

  def step(self, action):
    night = 13 <= self.hour <= 22
    # Jumlah angka acak per step nggak bergantung pada aksi, jadi di seed yang sama
    # semua policy ketemu musuh dan raid yang sama persis.
    if not night and not self.advanced:
      self.enemy_near = 0
    elif self.enemy_near == 0:
      if self.np_random.random() < (self.p_spawn if night else self.p_husk):
        self.enemy_near = 1
    elif self.np_random.random() < P_LEAVE:
      self.enemy_near = 0
    break_in = False
    if self.advanced:
      if self.np_random.random() < (P_RAID_END if self.raid_active else self.p_raid):
        self.raid_active = 1 - self.raid_active
      break_in = self.np_random.random() < self.p_break_in

    if action == WORK:
      reward, hit = 1, self.enemy_near or self.raid_active
    else:
      reward, hit = 0, self.raid_active and break_in
    if hit:
      self.health = max(0.0, self.health - DAMAGE)
    self.hour += 1
    if self.health == 0:
      reward += self.death
    # Akhir hari itu bagian dari tugasnya (jam ada di observasi), jadi terminated, bukan truncated.
    # Kalau truncated, SB3 nambahin perkiraan reward "setelah jam 24" yang sebenarnya nggak ada.
    terminated = self.health == 0 or self.hour == 24
    return self._obs(), reward, terminated, False, {}


def read(obs):
  hour, enemy, health, raid = [*obs, 0][:4]
  return round(hour * 24), int(enemy), float(health), int(raid)


def always_hide(obs):
  return HIDE


def always_work(obs):
  return WORK


def vanilla(obs):
  """Jadwal kerja jam 2-8, sembunyi kalau ada bahaya."""
  hour, enemy, health, raid = read(obs)
  return WORK if 2 <= hour <= 8 and not enemy and not raid else HIDE


def rule_basic(obs):
  """Siang kerja; malam kerja cuma kalau nggak ada musuh dan health penuh."""
  hour, enemy, health, raid = read(obs)
  if not 13 <= hour <= 22:
    return WORK
  return WORK if not enemy and health == 1.0 else HIDE


def rule_advanced(obs):
  """Aturan buat skenario lanjutan: kerja cuma kalau aman dan health penuh."""
  hour, enemy, health, raid = read(obs)
  return WORK if not enemy and not raid and health == 1.0 else HIDE


def evaluation(policy, n=1000, **scenario):
  """Simulasi n hari (seed 0..n-1). Balikin rata-rata reward, % mati, porsi kerja per jam."""
  env = VillagerEnv(**scenario)
  total_reward, death_count, work = 0, 0, np.zeros(24)
  for i in range(n):
    obs, _ = env.reset(seed=i)
    terminated = False
    while not terminated:
      action = policy(obs)
      work[env.hour] += action == WORK
      obs, reward, terminated, _, _ = env.step(action)
      total_reward += reward
    death_count += env.health == 0
  return total_reward / n, death_count / n * 100, work / n


def transitions(hour, enemy, health, raid, action, advanced=False, p_spawn=P_SPAWN):
  """Semua kemungkinan satu jam ke depan: (peluang, musuh, health, raid). health <= 0 berarti mati."""
  night = 13 <= hour <= 22
  if enemy:
    p_enemy = 1 - P_LEAVE if night or advanced else 0
  else:
    p_enemy = p_spawn if night else P_HUSK_DAY * advanced
  p_raid = (1 - P_RAID_END if raid else P_RAID) * advanced
  for e, r in product((0, 1), (0, 1) if advanced else (0,)):
    p = (p_enemy if e else 1 - p_enemy) * (p_raid if r else 1 - p_raid)
    p_hit = float(e or r) if action == WORK else P_BREAK_IN * r
    yield p * p_hit, e, health - DAMAGE, r
    yield p * (1 - p_hit), e, health, r


def exact(policy=None, advanced=False, p_spawn=P_SPAWN, death=None):
  """Hitung persis (backward induction), tanpa simulasi. policy=None -> policy optimal.

  Balikin (rata-rata reward, % mati, tabel aksi per (jam, musuh, health, raid)).
  """
  death = DEATH[advanced] if death is None else death
  raids = (0, 1) if advanced else (0,)
  future, table = {}, {}
  for hour in range(23, -1, -1):
    now = {}
    for enemy, health, raid in product((0, 1), (1.0, 0.5), raids):
      options = []
      for action in (WORK, HIDE):
        v, d = float(action == WORK), 0.0
        for p, e, h, r in transitions(hour, enemy, health, raid, action, advanced, p_spawn):
          nv, nd = (death, 1.0) if h <= 0 else future.get((e, h, r), (0.0, 0.0))
          v += p * nv
          d += p * nd
        options.append((v, d))
      obs = np.array([hour / 24, enemy, health] + [raid] * advanced, dtype=np.float32)
      a = int(options[HIDE][0] > options[WORK][0]) if policy is None else policy(obs)
      now[(enemy, health, raid)] = options[a]
      table[(hour, enemy, health, raid)] = a
    future = now
  v, d = future[(0, 1.0, 0)]
  return v, d * 100, table


BASELINES = {
  False: {"always_hide": always_hide, "always_work": always_work, "vanilla": vanilla, "rule_based": rule_basic},
  True: {"always_hide": always_hide, "always_work": always_work, "vanilla": vanilla, "rule_based": rule_advanced},
}

if __name__ == "__main__":
  from stable_baselines3.common.env_checker import check_env

  for advanced in (False, True):
    check_env(VillagerEnv(advanced))
    print("\nSkenario", "lanjutan" if advanced else "dasar")
    best, dead, table = exact(advanced=advanced)
    print(f"  {'optimal':12s} eksak {best:7.2f} (mati {dead:4.1f}%)")
    for name, policy in BASELINES[advanced].items():
      v, d, _ = exact(policy, advanced)
      sim, sim_d, _ = evaluation(policy, 5000, advanced=advanced)
      print(f"  {name:12s} eksak {v:7.2f} (mati {d:4.1f}%)   simulasi {sim:7.2f} (mati {sim_d:4.1f}%)")
      assert v <= best + 1e-9, "nggak boleh ada policy yang lebih bagus dari optimal"
      assert abs(d - sim_d) < 3 and abs(v - sim) < 1.8, "simulasi dan hitungan eksak nggak cocok"
  assert round(exact()[0], 2) == round(exact(rule_basic)[0], 2) == 17.24
  print("\nSemua cek lolos.")
