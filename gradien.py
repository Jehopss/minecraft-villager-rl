"""Hitungan eksak kenapa PPO dan A2C mentok di level rule-based.

  python gradien.py      # sekitar 1 menit

1. Untung sembunyi di awal malam kecil dibanding noise perkiraan advantage-nya, jadi tiap aksi harus dicoba ratusan sampai
   ribuan kali. `noise` menghitungnya persis. Lambda kecil mengurangi noise itu, tapi pengaruhnya ke hasil akhir nggak
   terbukti (hasil/lambda-bawaan). Yang terbukti: bonus entropi di A2C dan rollout panjang di PPO.
2. Jam sebagai satu angka (jam/24): mentok bahkan tanpa noise sama sekali. `train_exact` membuktikannya.

Di bagian 2, jaringan policy PPO dilatih tanpa sampling sama sekali: peluang tiap kondisi dan advantage-nya dihitung persis dari
peluang transisi. Jadi noise, kurang data, dan critic yang meleset sudah pasti bukan penyebabnya. Setelan, learning
rate yang turun, dan jumlah update-nya sama dengan satu run train.py. Yang dibandingkan cuma cara jam masuk ke jaringan.
"""
import numpy as np
import torch
from joblib import Parallel, delayed

from train import N_ENVS, PARAMS, HourCode
from villager import DEATH, HIDE, WORK, VillagerEnv, exact, read, rule_advanced, transitions

STEPS = 1_000_000   # sama dengan --steps di train.py


def noise(hour, lam, gamma=0.99):
  """Untung sembunyi dibanding kerja saat sehat dan aman di jam `hour`, simpangan baku perkiraan GAE-nya, dan jumlah
  sampel per aksi sampai galat baku selisihnya sebesar selisih itu sendiri. Skenario lanjutan, skala reward asli.

  Policy-nya rule-based (tempat PPO dan A2C mentok) dan critic-nya persis. TD error antar step nggak berkorelasi, jadi
  ragamnya tinggal dijumlah dengan bobot (gamma x lambda)^2 per step.
  """
  table = exact(rule_advanced, True)[2]
  value, spread = {None: 0.0}, {None: 0.0}

  def outcomes(s, a):
    return [(p, (a == WORK) + (DEATH[True] if hp <= 0 else 0), None if hp <= 0 or s[0] == 23 else (s[0] + 1, e, hp, r))
            for p, e, hp, r in transitions(*s, a, True)]

  def gae(s, a):
    td = [(p, r + gamma * value[t] - value[s], t) for p, r, t in outcomes(s, a)]
    mean = sum(p * x for p, x, _ in td)
    return mean, sum(p * ((x - mean) ** 2 + (gamma * lam) ** 2 * spread[t]) for p, x, t in td)

  for s in sorted(table, reverse=True):   # mundur dari jam 23
    value[s] = sum(p * (r + gamma * value[t]) for p, r, t in outcomes(s, table[s]))
    spread[s] = gae(s, table[s])[1]
  (work, var_work), (hide, var_hide) = (gae((hour, 0, 1.0, 0), a) for a in (WORK, HIDE))
  return hide - work, ((var_work + var_hide) / 2) ** 0.5, (var_work + var_hide) / (hide - work) ** 2


def world(advanced):
  """Peluang pindah kondisi P[s, aksi, s'] dan reward R[s, aksi], dengan reward dibagi |penalti mati| seperti di train.py."""
  states = sorted(exact(None, advanced)[2])
  index = {s: i for i, s in enumerate(states)}
  P, R = np.zeros((len(states), 2, len(states))), np.zeros((len(states), 2))
  for s, i in index.items():
    for a in (WORK, HIDE):
      R[i, a] = a == WORK
      for p, e, hp, r in transitions(*s, a, advanced):
        if hp <= 0:
          R[i, a] += p * DEATH[advanced]
        elif s[0] < 23:
          P[i, a, index[s[0] + 1, e, hp, r]] += p
  return states, index, P, R / abs(DEATH[advanced])


def value(pi, P, R):
  v = np.zeros(len(pi))
  for _ in range(24):   # satu hari = 24 step, jadi 24 putaran sudah pasti persis
    q = R + P @ v
    v = (pi * q).sum(1)
  return q, v


def visits(pi, P, start):
  now = np.zeros(len(pi))
  now[start] = 1
  total = now.copy()
  for _ in range(23):
    now = np.einsum("i,ia,iaj->j", now, pi, P)
    total += now
  return total / total.sum()


def train_exact(advanced, code, seed):
  """PPO (clip, entropi, setelan dari train.py) dengan gradien eksak. Balikin reward dan persen mati policy akhirnya."""
  torch.set_num_threads(1)
  torch.manual_seed(seed)
  c = PARAMS["PPO"]
  states, index, P, R = world(advanced)
  obs = torch.tensor([[s[0] / 24, *s[1:]] for s in states], dtype=torch.float32)[:, :4 if advanced else 3]
  x = HourCode(VillagerEnv(advanced).observation_space)(obs) if code else obs
  net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 2))
  for layer, gain in ((net[0], 2 ** 0.5), (net[2], 2 ** 0.5), (net[4], 0.01)):   # sama dengan SB3
    torch.nn.init.orthogonal_(layer.weight, gain)
    torch.nn.init.zeros_(layer.bias)
  opt = torch.optim.Adam(net.parameters(), c["learning_rate"], eps=1e-5)
  rollouts = STEPS // (c["n_steps"] * N_ENVS)
  for i in range(rollouts):
    opt.param_groups[0]["lr"] = c["learning_rate"] * (1 - i / rollouts)
    with torch.no_grad():
      old = torch.log_softmax(net(x), 1)
    pi = old.exp().numpy().astype(float)
    q, v = value(pi, P, R)
    d = visits(pi, P, index[0, 0, 1.0, 0])
    w = d[:, None] * pi
    adv = q - v[:, None]
    adv /= np.sqrt((w * adv ** 2).sum()) + 1e-8
    adv, w, d = (torch.tensor(z, dtype=torch.float32) for z in (adv, w, d))
    for _ in range(c["n_epochs"] * c["n_steps"] * N_ENVS // c["batch_size"]):
      logp = torch.log_softmax(net(x), 1)
      ratio = (logp - old).exp()
      gain = (w * torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)).sum()
      entropy = -(d * (logp.exp() * logp).sum(1)).sum()
      opt.zero_grad()
      (-gain - c["ent_coef"] * entropy).backward()
      torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
      opt.step()
  with torch.no_grad():
    action = net(x).argmax(1).tolist()
  return exact(lambda o: action[index[read(o)]], advanced)[:2]


if __name__ == "__main__":
  for adv in (False, True):   # cek: nilai policy optimal di sini harus sama dengan hitungan villager.py
    states, index, P, R = world(adv)
    best = exact(None, adv)
    v = value(np.eye(2)[[best[2][s] for s in states]], P, R)[1]
    assert abs(v[index[0, 0, 1.0, 0]] * abs(DEATH[adv]) - best[0]) < 1e-9
  print("Jam 13, sehat dan aman (skenario lanjutan, policy rule-based)")
  for lam in (0, 0.5, 0.8, 0.9, 0.95, 1):
    gain, sd, n = noise(13, lam)
    print(f"  lambda {lam:<4}: untung sembunyi {gain:.3f}, simpangan baku {sd:5.2f}, butuh {n:5.0f} sampel per aksi")
  print()
  jobs = [(adv, code, seed) for adv in (False, True) for code in (False, True) for seed in range(3)]
  hasil = dict(zip(jobs, Parallel(n_jobs=6)(delayed(train_exact)(*j) for j in jobs)))
  for adv in (False, True):
    print("lanjutan" if adv else "dasar", f"(optimal {exact(None, adv)[0]:.2f})")
    for code in (False, True):
      r = [hasil[adv, code, s] for s in range(3)]
      print(f"  {'kode jam' if code else 'jam/24  '}: reward " + ", ".join(f"{x[0]:.3f}" for x in r) + " | mati " + ", ".join(f"{x[1]:.1f}%" for x in r))
