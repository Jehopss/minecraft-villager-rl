"""Kenapa DQN bawaan SB3 mentok di "kerja terus": titik akhirnya dihitung persis, tanpa training.

  python huber.py

DQN mencari Q yang meminimalkan rata-rata loss(Q - target). Kalau loss-nya kuadrat, Q = rata-rata target. Tapi loss
di SB3 itu Huber: error di atas 1 dihitung linear, jadi Q bergeser ke median dan kejadian jarang yang mahal (mati)
nyaris nggak kehitung. Di sini dihitung ke mana DQN menuju kalau datanya tak terbatas dan jaringannya sempurna.
Reward yang dibagi |penalti mati| bikin error-nya di bawah 1, jadi Huber = kuadrat lagi.
"""
from itertools import product

from villager import BASELINES, DEATH, HIDE, WORK, exact, read, transitions


def minimize(targets, huber):
  """Q yang bikin turunan rata-rata loss = 0. targets: list (peluang, target)."""
  if not huber:
    return sum(p * t for p, t in targets)
  low, high = min(t for _, t in targets), max(t for _, t in targets)
  for _ in range(60):
    q = (low + high) / 2
    if sum(p * max(-1, min(1, q - t)) for p, t in targets) >= -1e-12:
      high = q
    else:
      low = q
  return high


def dqn_limit(advanced, scale=1.0, huber=True, gamma=0.99):
  """Policy yang dituju DQN. gamma 0,99 = bawaan SB3."""
  future, table = {}, {}
  for hour in range(23, -1, -1):
    now = {}
    for state in product((0, 1), (1.0, 0.5), (0, 1) if advanced else (0,)):
      q = []
      for action in (WORK, HIDE):
        targets = [(p, scale * ((action == WORK) + DEATH[advanced] * (h <= 0)) + gamma * (0 if h <= 0 else future.get((e, h, r), 0)))
                   for p, e, h, r in transitions(hour, *state, action, advanced) if p > 0]
        q.append(minimize(targets, huber))
      table[(hour, *state)] = HIDE if q[HIDE] > q[WORK] else WORK
      now[state] = max(q)
    future = now
  return lambda obs: table[read(obs)]


if __name__ == "__main__":
  for advanced in (False, True):
    # Cek: dengan loss kuadrat tanpa diskon, hasilnya harus sama dengan policy optimal.
    best = exact(None, advanced)[0]
    assert abs(exact(dqn_limit(advanced, huber=False, gamma=1), advanced)[0] - best) < 1e-9
    print(f"\nSkenario {'lanjutan' if advanced else 'dasar'}: optimal {best:.2f}, always_work {exact(BASELINES[advanced]['always_work'], advanced)[0]:.2f}")
    for scale in (1, 0.5, 0.2, 0.1, 0.05, 0.02):
      v, d, _ = exact(dqn_limit(advanced, scale), advanced)
      print(f"  reward x {scale:<4}  DQN menuju {v:7.2f} (mati {d:4.1f}%){'   <- dipakai di train.py' if scale == 1 / abs(DEATH[advanced]) else ''}")
