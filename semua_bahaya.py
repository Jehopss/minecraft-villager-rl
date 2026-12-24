"""Skenario semua bahaya: malam biasa dari terukur.py, ditambah kejadian bahaya yang bisa datang kapan saja.

  python semua_bahaya.py                    # peluang tiap bahaya, cek model lawan data, dan nilai tiap aturan
  python semua_bahaya.py --latih --jobs 3   # latih PPO, DQN, A2C, 10 seed, setelan sama dengan train.py -> hasil/semua-bahaya
  python semua_bahaya.py --uji --jobs 3     # setelah --latih: sapuan frekuensi kejadian, model di desa yang nggak dipakai menaksir, dan husk siang

Semua peluangnya diukur di game (hasil/ukur-game dan hasil/bahaya). Observasinya sama dengan terukur.py (jam, musuh dekat,
health, jam di rumah), ditambah jenis bahaya yang sedang ada di desa. Yang dipilih sendiri cuma seberapa sering tiap bahaya
datang waktu training: rata-rata satu kejadian per hari, semua jenis sama sering, supaya semuanya sempat dipelajari.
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

import bahaya
import terukur
from terukur import MALAM, PENALTI, PENUH, SEEDS, besar_luka
from villager import HIDE, WORK

# Jam bahaya itu bisa datang di game. husk dan patroli dibatasi siang, karena malamnya sudah dihitung di malam biasa.
JAM = {"patroli": range(12), "raid": range(24), "husk": range(12), "kepung": [18], "zoglin": range(24), "warden": range(24),
       "wither": range(24), "badai": range(24)}
JENIS = list(JAM)
# Kejadian per hari dengan frekuensi bawaan game: pengepungan 1 dari 10 malam, badai 1,4% waktu (rata-rata 9,6 jam).
# Pengepungan cuma dimulai kalau ada pemain di dalam desa waktu tengah malam (VillageSiege.tryToSetupSiege), jadi ALAMI mengandaikan
# pemainnya ada di desa itu tiap malam. Tanpa pemain, yang tersisa cuma badai: TANPA_PEMAIN.
# Husk siang nggak dimasukkan karena nggak pernah kelihatan di desa gurun yang ikut diukur. Kalau ditambahkan setinggi batas atasnya: uji_husk().
ALAMI = {"kepung": 0.1, "badai": 0.0144 * 24 / 9.6}
TANPA_PEMAIN = {"badai": ALAMI["badai"]}
KALI = (0, 0.1, 0.25, 0.5, 1, 2)   # sapuan: kejadian per hari di dunia latih, dan kelipatan dunia alami
OUT = Path("hasil/semua-bahaya")


def muat():
  """Kejadian bahaya dan badai, satu baris per villager per jam, dengan kolom ke (jam ke berapa), rumah (0, 1, 2+), dan aktif."""
  d = bahaya.muat("kejadian_*.csv").sort_values(["seed", "villager", "hari", "jam"], ignore_index=True)
  g = d.groupby(["seed", "villager", "hari"])
  d["ke"] = g.cumcount()   # 0 = masih aman, 1 = bahayanya datang di tengah jam ini
  a1, a2 = g.aksi.shift(1), g.aksi.shift(2)
  d["rumah"] = np.where(d["mode"] == "rumah", 2, np.where(a1.fillna(WORK) == WORK, 0, np.where(a2.fillna(WORK) == WORK, 1, 2)))
  d["aktif"] = (d.jml > 0) | (d.raid == 1)
  b = bahaya.muat("badai_*.csv")   # badainya sudah ada sejak jam 0. Tiap desa sehari kerja terus dan sehari di rumah terus
  b = b[b.jam < 9].reset_index(drop=True)   # baris jam 23 cuma sisa 1 tick waktu malamnya dilewati, bukan jam yang aman
  b["mode"] = np.where(b.groupby(["desa", "hari"]).aksi.transform("mean") < 0.5, "kerja", "rumah")
  d = pd.concat([d, b.assign(desa="alami " + b.desa, ke=b.jam + 1, rumah=2, aktif=True)], ignore_index=True)
  d["turun"] = np.ceil(d.health / 3) - np.ceil(d.health_akhir / 3)   # dibaca besar_luka
  return d


def ukur(x):
  """kena[aksi, rumah], musuh nanti[aksi, rumah], dari sekumpulan baris. WORK nggak dipengaruhi jam di rumah."""
  kena, musuh = np.zeros((2, 3)), np.zeros((2, 3))
  for a, r in np.ndindex(2, 3):
    y = x[(x.aksi == a) & ((a == WORK) | (x.rumah == r))]
    if not len(y):
      y = x[x.aksi == a]
    kena[a, r], musuh[a, r] = y.kena.mean(), y[~y.mati].musuh_akhir.mean()
  return kena, np.nan_to_num(musuh)


def taksir(d, dasar=None):
  dasar, p = dasar or terukur.taksir(terukur.muat()), {}
  for b in JENIS:
    if b == "badai":
      x = d[(d.bahaya == b) & (d.jam > 0)]   # jam 0 masih jalan ke tempat masing-masing
      kena, musuh = ukur(x)
      kena[HIDE, :2], musuh[HIDE, :2] = dasar["kena"][1, 0, HIDE, :2], dasar["musuh"][1, 0, HIDE, :2, 0]   # jalan pulang di badai = jalan pulang malam
      # monster badai muncul pelan-pelan, jadi jam pertamanya dihitung setengah
      p[b] = {"kena": kena, "musuh": musuh, "awal": kena / 2, "musuh_awal": musuh / 2, "turun": dasar["turun"], "hadiah": x[x.aksi == WORK].kerja.mean() / 1000, "tahan": 1 - 1 / 9.6}
      continue
    x = d[d.bahaya == b]
    aktif, awal = x[(x.ke >= 2) & x.aktif], x[x.ke == 1]
    desa = x.groupby(["desa", "hari", "ke"]).aktif.first().reset_index()
    desa["nanti"] = desa.groupby(["desa", "hari"]).aktif.shift(-1)
    y = desa[(desa.ke >= 2) & desa.aktif & desa.nanti.notna()]
    kena, musuh = ukur(aktif)
    kena0, musuh0 = ukur(awal)
    kerja = aktif[(aktif.aksi == WORK) & ~aktif.mati].kerja
    p[b] = {"kena": kena, "musuh": musuh, "awal": kena0, "musuh_awal": musuh0, "turun": besar_luka(x[x.kena]), "hadiah": kerja.mean() / 1000 if len(kerja) else 0,
            "tahan": float(y.nanti.mean()) if len(y) else 1.0}
  return dasar, p


def langkah(P, jam, r, e, b, a, datang):
  """Semua yang bisa terjadi dalam satu jam: daftar (peluang, peluang kena, sebaran luka, musuh nanti kalau aman/luka, bahaya nanti), dan hadiahnya."""
  dasar, p = P
  m = int(jam in MALAM)
  k0, n0, h0 = dasar["kena"][m, e, a, r], dasar["musuh"][m, e, a, r], dasar["hadiah"][m, e]
  if b:   # bahaya sedang ada
    q = p[JENIS[b - 1]]
    k = 1 - (1 - q["kena"][a, r]) * (1 - k0) if m else q["kena"][a, r]
    n = q["musuh"][a, r]
    return [(q["tahan"], k, q["turun"], (n, n), b), (1 - q["tahan"], k, q["turun"], (n, n), 0)], q["hadiah"] if a == WORK else 0
  hasil, sisa = [], 1.0
  for i, j in enumerate(JENIS):
    l = datang.get(j, 0) / len(JAM[j]) if jam in JAM[j] else 0
    if l:
      q = p[j]
      k = 1 - (1 - q["awal"][a, r]) * (1 - k0) if m else q["awal"][a, r]
      hasil.append((l, k, q["turun"], (q["musuh_awal"][a, r],) * 2, i + 1))
      sisa -= l
  return hasil + [(sisa, k0, dasar["turun"], tuple(n0), 0)], h0 if a == WORK else 0


def nilai(P, policy=None, datang=None, death=PENALTI):
  """Eksak. policy(jam, rumah, musuh, health, bahaya) -> aksi, None = optimal. Balikin (reward, peluang mati, jam kerja, tabel)."""
  datang = LATIH if datang is None else datang
  nb = len(JENIS) + 1
  V = np.zeros((3, 2, nb, PENUH + 1, 3))   # reward, mati, jam kerja
  V[..., 0, :] = death, 1, 0
  tabel = {}
  for jam in range(23, -1, -1):
    baru = V.copy()
    for r, e, b in np.ndindex(3, 2, nb):
      q = np.zeros((2, PENUH + 1, 3))
      for a in (WORK, HIDE):
        cabang, w = langkah(P, jam, r, e, b, a, datang)
        r2 = 0 if a == WORK else min(r + 1, 2)
        for pr, k, turun, (n0, n1), b2 in cabang:
          aman, luka = (n * V[r2, 1, b2] + (1 - n) * V[r2, 0, b2] for n in (n0, n1))
          for h in range(1, PENUH + 1):
            q[a, h] += pr * ((1 - k) * aman[h] + k * sum(turun[t] * luka[max(h - t, 0)] for t in range(1, PENUH + 1)))
        q[a] += (w, 0, w)
      for h in range(1, PENUH + 1):
        a = int(q[HIDE, h, 0] > q[WORK, h, 0] + 1e-9) if policy is None else policy(jam, r, e, h, b)
        tabel[jam, r, e, h, b], baru[r, e, b, h] = a, q[a, h]
    V = baru
    V[..., 0, :] = death, 1, 0
  return (*V[2, 0, 0, PENUH], tabel)


LATIH = {j: 1 / len(JENIS) for j in JENIS}
BESAR = [JENIS.index(j) + 1 for j in ("raid", "kepung", "warden", "wither", "badai")]
ATURAN = {
  "vanilla": lambda jam, r, e, h, b: WORK if 2 <= jam <= 8 else HIDE,
  "kerja terus": lambda *s: WORK,
  "pulang jam 12": lambda jam, r, e, h, b: HIDE if e or jam >= 12 else WORK,
  "pulang jam 12 + alarm": lambda jam, r, e, h, b: HIDE if e or b or jam >= 12 else WORK,
  # disusun setelah melihat datanya: patroli, husk, dan zoglin nggak sepadan sama jam kerja yang hilang
  "pulang jam 12 + bahaya besar": lambda jam, r, e, h, b: HIDE if e or b in BESAR or jam >= 12 else WORK,
}


class SemuaBahayaEnv(gym.Env):
  """Satu hari. Observasi: jam/24, musuh dekat, tingkat health/7, jam di rumah/2, lalu satu angka 0/1 per jenis bahaya."""
  observation_space, action_space = spaces.Box(0, 1, (4 + len(JENIS),), np.float32), spaces.Discrete(2)

  def __init__(self, P, datang=None):
    self.P, self.datang, self.simpan = P, LATIH if datang is None else datang, {}

  def _obs(self):
    return obs(self.jam, self.rumah, self.musuh, self.health, self.b)

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.jam, self.rumah, self.musuh, self.health, self.b = 0, 2, 0, PENUH, 0
    return self._obs(), {}

  def step(self, a):
    s = (self.jam, self.rumah, self.musuh, self.b, int(a))
    if s not in self.simpan:   # dihitung sekali per keadaan, biar cepat
      cabang, w = langkah(self.P, *s, self.datang)
      self.simpan[s] = np.cumsum([c[0] for c in cabang]), cabang, w
    kum, cabang, w = self.simpan[s]
    u = self.np_random.random(4)
    _, k, turun, n, self.b = cabang[min(int(np.searchsorted(kum, u[0], side="right")), len(cabang) - 1)]
    kena = int(u[1] < k)
    if kena:
      self.health = max(0, self.health - 1 - int(np.searchsorted(np.cumsum(turun[1:]), u[2], side="right")))
    self.musuh = int(u[3] < n[kena])
    self.rumah = 0 if a == WORK else min(self.rumah + 1, 2)
    self.jam += 1
    mati = self.health <= 0
    return self._obs(), float(w + (PENALTI if mati else 0)), mati or self.jam == 24, False, {}


def obs(jam, r, e, h, b):
  x = np.zeros(4 + len(JENIS), np.float32)
  x[:4] = jam / 24, e, h / PENUH, r / 2
  if b:
    x[3 + b] = 1
  return x


def tabel_model(model):
  s = [(j, r, e, h, b) for j in range(24) for r in range(3) for e in (0, 1) for h in range(1, PENUH + 1) for b in range(len(JENIS) + 1)]
  return dict(zip(s, map(int, model.predict(np.array([obs(*x) for x in s]), deterministic=True)[0])))


class Kurva(BaseCallback):
  def __init__(self, P, every):
    super().__init__()
    self.P, self.every, self.rows = P, every, []

  def _on_step(self):
    if self.num_timesteps >= (len(self.rows) + 1) * self.every:
      t = tabel_model(self.model)
      self.rows.append([self.num_timesteps, *map(float, nilai(self.P, lambda *s: t[s])[:2])])
    return True


def dunia():
  """Dunia uji: dunia latih, dunia alami, dan satu dunia per jenis bahaya (rata-rata satu kejadian per hari)."""
  return {"latih": LATIH, "alami": ALAMI, "tanpa kejadian": {}, **{j: {j: 1.0} for j in JENIS}}


def latih(algo, seed, P, out, steps=1_000_000):
  from train import PARAMS, fit
  f = out / f"{algo}_{seed}.json"
  if f.exists():
    return json.loads(f.read_text())
  mulai = time.process_time()
  model, kurva = fit(algo, True, seed, steps, {"kode_jam": True, "bagi_reward": False, **PARAMS[algo]},
    lambda: TransformReward(SemuaBahayaEnv(P), lambda r: r / abs(PENALTI)), Kurva(P, steps // 10))
  detik = time.process_time() - mulai
  model.save(out / f"{algo}_{seed}")
  t = tabel_model(model)
  hasil = {"algo": algo, "seed": seed, "detik_cpu": round(detik, 1), "kurva": kurva, "tabel": [[*s, a] for s, a in t.items()],
           "dunia": {n: [float(v) for v in nilai(P, lambda *s: t[s], w)[:3]] for n, w in dunia().items()}}
  f.write_text(json.dumps(hasil))   # ditulis paling akhir: ada file ini = run selesai
  return hasil


def cek_env(P, n=3000):
  """Simulasi environment harus cocok dengan hitungan eksak."""
  r, mati, _, t = nilai(P)
  env, total, tewas = SemuaBahayaEnv(P), [], 0
  for i in range(n):
    env.reset(seed=i)
    jumlah, selesai = 0, False
    while not selesai:
      _, x, selesai, _, _ = env.step(t[env.jam, env.rumah, env.musuh, env.health, env.b])
      jumlah += x
    total.append(jumlah)
    tewas += env.health == 0
  se = np.std(total) / n ** 0.5
  print(f"cek env: eksak {r:.2f} / {mati:.3f}, simulasi {np.mean(total):.2f} ± {se:.2f} / {tewas / n:.3f}")
  assert abs(np.mean(total) - r) < 4 * se


def cek_model(P, d):
  """Ramalan model lawan kematian yang diukur di game, per jenis bahaya dan kebijakan, dengan jam dan lama kejadian yang sama."""
  dasar, p = P
  siang = {**dasar, "kena": dasar["kena"][[0, 0]], "musuh": dasar["musuh"][[0, 0]]}   # desa ujinya nggak punya monster lain
  baris = []
  for b, x in d.groupby("bahaya", sort=False):
    if b not in p:
      continue
    lama, q = int(x.ke.max()) + 1, p[b]
    if b == "badai":   # waktu diukur, badainya sudah ada sebelum jam 0 dan dijaga nggak berhenti
      q = {**q, "awal": q["kena"], "musuh_awal": q["musuh"], "tahan": 1}
    for kebijakan, y in x.groupby("mode"):
      s = {(2 if kebijakan == "rumah" else 0, 0, PENUH, 0): 1.0}   # (rumah, musuh, health, bahaya) -> peluang
      mati = 0.0
      for ke in range(lama):
        baru = {}
        for (r, e, h, ada), pr in s.items():
          a = {"kerja": WORK, "rumah": HIDE, "alarm": HIDE if ada else WORK, "dekat": HIDE if e or ada and b == "raid" else WORK}[kebijakan]
          if ada:
            cabang = [(q["tahan"], 1), (1 - q["tahan"], 0)]
            k, n = q["kena"][a, r], q["musuh"][a, r]
          elif ke == 1:
            cabang, k, n = [(1.0, 1)], q["awal"][a, r], q["musuh_awal"][a, r]
          else:
            cabang, k, n = [(1.0, 0)], siang["kena"][0, 0, a, r] if ke > 1 else 0, 0
          r2 = 0 if a == WORK else min(r + 1, 2)
          for c, ada2 in cabang:
            for t in range(PENUH + 1):
              w = pr * c * ((1 - k) if t == 0 else k * q["turun"][t])
              if not w:
                continue
              if h - t <= 0:
                mati += w
                continue
              for e2, u in ((1, n), (0, 1 - n)):
                if u:
                  baru[r2, e2, h - t, ada2] = baru.get((r2, e2, h - t, ada2), 0) + w * u
        s = baru
      v = y.groupby(["seed", "villager"]).mati.max()
      baris.append({"bahaya": b, "kebijakan": kebijakan, "model": mati, "data": v.mean(), "n": len(v)})
  return pd.DataFrame(baris)


def uji_frekuensi(P, lari):
  """Policy yang dilatih di satu kejadian per hari, dinilai waktu kejadiannya lebih jarang atau lebih sering."""
  run = {(h["algo"], h["seed"]): {tuple(x[:5]): x[5] for x in h["tabel"]} for h in (json.loads(f.read_text()) for f in sorted(OUT.glob("*_????.json")))}
  kebijakan = {("optimal", ""): None, **{(n, ""): f for n, f in ATURAN.items()}, **{k: lambda *s, t=t: t[s] for k, t in run.items()}}
  kasus = [(n, k, nama, f, {j: k * x for j, x in w.items()}) for n, w, ks in (("latih", LATIH, KALI), ("alami", ALAMI, KALI), ("tanpa pemain", TANPA_PEMAIN, (1,))) for k in ks for nama, f in kebijakan.items()]
  hitung = lari(delayed(lambda f, w: nilai(P, f, w)[:3])(f, w) for *_, f, w in kasus)
  t = pd.DataFrame([{"dunia": n, "kali": k, "kebijakan": nama[0], "seed": nama[1], "reward": r, "mati": m, "jam_kerja": j} for (n, k, nama, *_), (r, m, j) in zip(kasus, hitung)])
  t.to_csv(OUT / "frekuensi.csv", index=False)
  patokan = t[t.seed == ""].set_index(["dunia", "kali", "kebijakan"]).reward
  t["aturan"], t["optimal"] = ([patokan[a, b, n] for a, b in zip(t.dunia, t.kali)] for n in ("pulang jam 12 + bahaya besar", "optimal"))
  t["menang"], t["selisih_aturan"], t["selisih_optimal"] = t.reward > t.aturan + 1e-9, t.reward - t.aturan, t.reward - t.optimal
  t.groupby(["dunia", "kali", "kebijakan"], sort=False).agg(run=("reward", "size"), reward=("reward", "mean"), sd=("reward", "std"), terburuk=("reward", "min"), mati=("mati", "mean"), jam_kerja=("jam_kerja", "mean"),
    selisih_optimal=("selisih_optimal", "mean"), selisih_aturan=("selisih_aturan", "mean"), menang_dari_aturan=("menang", "sum")).reset_index().to_csv(OUT / "frekuensi_ringkas.csv", index=False)


def uji_desa(d, dasar, i):
  """Model ditaksir di separuh desa, lalu meramal kematian di separuh lainnya. Pembandingnya: angka kematian separuh pertama dipakai mentah-mentah."""
  desa, rng = np.sort(d.desa.unique()), np.random.default_rng(i)
  alami = np.array(["alami" in x for x in desa])
  a = d.desa.isin(np.concatenate([rng.permutation(desa[alami])[::2], rng.permutation(desa[~alami])[::2]]))
  A, B = d[a], d[~a]
  P = taksir(A, dasar)
  h = cek_model(P, A).merge(cek_model(P, B), on=["bahaya", "kebijakan"], suffixes=(" A", " B"))
  return h.assign(belahan=i)[["belahan", "bahaya", "kebijakan", "model A", "data A", "data B", "n A", "n B"]]


def uji_husk(P):
  """Dunia alami ditambah husk siang sesering batas atasnya: sekian pagi di desa gurun, nggak sekali pun ada husk yang kelihatan.

  Husk cuma muncul malam dan nggak terbakar matahari, jadi yang siang itu sisa semalam. Hari pertama nggak dihitung, karena monsternya dibuang dulu."""
  s, t = pd.read_csv("hasil/bahaya/skor_desa.csv"), terukur.muat()
  s = s[(s.seed <= t.seed.max()) & (s.biome == "desert")]
  t = t[t.kel.isin(s.seed.astype(str) + "-" + s.desa.astype(str)) & (t.jam < 12) & (t.hari > 0)]
  assert not (t.musuh.any() or t.musuh_akhir.any() or t.kena.any())
  hari = t.groupby(["kel", "hari"]).ngroups
  # batas atas 95% peluang husk datang per jam siang, dijadikan kunjungan per hari (satuan yang dipakai langkah())
  atas = len(JAM["husk"]) * (1 - 0.05 ** (1 / (len(JAM["husk"]) * hari)))
  pd.DataFrame([{"husk_per_hari": h, "hari_desa_gurun": hari, "kebijakan": n, **dict(zip(("reward", "mati", "jam_kerja"), nilai(P, f, {**ALAMI, "husk": h})[:3]))}
                for h in (0, atas) for n, f in {"optimal": None, **ATURAN}.items()]).to_csv(OUT / "husk_siang.csv", index=False)


if __name__ == "__main__":
  d = muat()
  P = taksir(d)
  jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 3
  OUT.mkdir(exist_ok=True)
  if "--uji" in sys.argv:
    uji_husk(P)
    pd.concat(uji_desa(d, P[0], i) for i in range(20)).to_csv(OUT / "model_desa_lain.csv", index=False)
    uji_frekuensi(P, Parallel(jobs, verbose=5))
    raise SystemExit
  if "--latih" in sys.argv:
    cek_env(P)
    semua = Parallel(jobs, verbose=5)(delayed(latih)(a, s, P, OUT) for s in SEEDS for a in ("DQN", "PPO", "A2C"))
    pd.DataFrame([{"algo": h["algo"], "seed": h["seed"], "dunia": n, "reward": v[0], "mati": v[1], "jam_kerja": v[2]} for h in semua for n, v in h["dunia"].items()]).to_csv(OUT / "semua_run.csv", index=False)
    raise SystemExit
  print("Peluang kena per jam selama bahayanya ada (kerja / baru pulang / jam ke-2 di rumah / sudah lama di rumah), dan peluang bahayanya bertahan sejam lagi:")
  for j, q in P[1].items():
    print(f"  {j:8s} {q['kena'][WORK, 0]:.3f} / {q['kena'][HIDE, 0]:.3f} / {q['kena'][HIDE, 1]:.3f} / {q['kena'][HIDE, 2]:.3f}  bertahan {q['tahan']:.2f}  porsi kerja {q['hadiah']:.2f}  luka 1-7 {q['turun'][1:].round(2)}")
  c = cek_model(P, d)
  print("\nPeluang mati per kejadian, model lawan data:\n", c.round(3).to_string(index=False), f"\nselisih rata-rata {abs(c.model - c.data).mean():.3f}")
  t = nilai(P)[3]
  print("\nPilihan terbaik begitu bahayanya ada (belum luka, nggak ada musuh yang kelihatan), kalau lagi di luar / sudah di rumah:")
  for i, (j, jam) in enumerate(JAM.items()):
    print(f"  {j:8s} " + ", ".join(f"jam {x}: {'sembunyi' if t[x, 0, 0, PENUH, i + 1] else 'kerja'} / {'sembunyi' if t[x, 2, 0, PENUH, i + 1] else 'kerja'}" for x in jam if x in (4, 8, 18)))
  run = pd.read_csv(OUT / "semua_run.csv") if (OUT / "semua_run.csv").exists() else None
  kebijakan = {"optimal": None, **ATURAN}
  hitung = iter(Parallel(4)(delayed(lambda f, w: nilai(P, f, w)[:3])(f, w) for w in dunia().values() for f in kebijakan.values()))
  for n in dunia():
    print(f"\ndunia {n}")
    for nama, (r, mati, jam) in zip(kebijakan, hitung):
      print(f"  {nama:36s} reward {r:7.2f}  mati {mati * 100:5.1f}%  kerja {jam:5.2f} jam")
    if run is not None:
      for a, y in run[run.dunia == n].groupby("algo"):
        print(f"  {a:36s} reward {y.reward.mean():7.2f}  mati {y.mati.mean() * 100:5.1f}%  kerja {y.jam_kerja.mean():5.2f} jam  (SD {y.reward.std():.2f}, terburuk {y.reward.min():.2f})")
