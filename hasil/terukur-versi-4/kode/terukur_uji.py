"""Uji tambahan skenario terukur (terukur.py): seberapa pasti angkanya, dan apakah policy-nya tetap bagus di desa lain.

  python terukur_uji.py cek                        # beberapa detik
  python terukur_uji.py data                       # isi tabel cara ukur, riwayat model, nilai tiap aturan (ikut jalan di "pasti")
  python terukur_uji.py pasti --jobs 2             # tanpa training: rentang tiap angka, sapuan penalti, 200 belahan desa
  python terukur_uji.py belah --jobs 2             # latih PPO, DQN, A2C di separuh desa, nilai di separuh lainnya (30 run)
  python terukur_uji.py qtable --jobs 2            # Q-learning tabel, 10 seed
  python terukur_uji.py ablasi --jobs 2            # satu bagian cara training diubah (40 run), pembandingnya hasil/terukur
  python terukur_uji.py tabel                      # ringkas run yang sudah selesai jadi CSV
  python terukur_uji.py game                       # adu di game dengan bobot sama per desa, dan dampak salah label di jam pertama rekaman

Hasilnya di hasil/terukur-uji. Run yang sudah selesai dilewati, jadi perintah yang sama bisa diulang kalau terputus.

Ditetapkan 24 Desember 2026, sebelum ada run yang selesai:
- Setara = rentang 95% selisih reward seluruhnya di dalam ±0,1 per hari. Lebih bagus atau lebih buruk = rentangnya nggak
  memuat 0. Selain itu: belum pasti.
- Kesepuluh belahan memakai 30 desa yang sama, jadi nggak saling bebas. Rentang yang dipakai memutuskan memakai koreksi
  Nadeau-Bengio (ragam x (1/10 + 15/15), bukan 1/10). Rentang t biasa ikut dicatat.
- Pembanding utama RL di belahan: jam pulang terbaik dari separuh A. "Pulang jam 12" dipilih dari semua desa, jadi dia
  sudah melihat separuh B.
- Korelasi antar malam: porsi jam-villager yang kena waktu malam per desa, malam pertama lawan kedua, Spearman, bootstrap per desa.
"""
import json
import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from gymnasium.wrappers import TransformReward
from joblib import Parallel, delayed
from scipy import stats

import duel
import qtable
import terukur
import villager
from analisis import holm
from bahaya import banding_desa, rentang
from terukur import ATURAN, PENALTI, PENUH, TerukurEnv, muat, nilai, pulang, taksir
from villager import HIDE, WORK

OUT = Path("hasil/terukur-uji")
ALGO, SETARA, BELAHAN = ("DQN", "PPO", "A2C"), 0.1, 10
JAM, PENALTIS = range(10, 17), (-25, -50, -100, -200)
VANILLA = ATURAN["vanilla"]
# nama: (algoritma, isi PARAMS yang diganti, pembagi reward waktu training)
ABLASI = {"jam-satu-angka": (("PPO", "A2C"), {"kode_jam": False}, 100), "tanpa-skala": (("DQN",), {}, 1), "tanpa-entropi": (("A2C",), {"ent_coef": 0.0}, 100)}


def ambil(d, desa):
  """Data dari daftar desa. Desa yang muncul dua kali di daftar ikut dihitung dua kali."""
  g = d.groupby("kel").indices
  return d.iloc[np.concatenate([g[k] for k in desa])]


def belah(d, i):
  """Belahan ke-i: desa A buat menaksir dan melatih, desa B buat menilai."""
  x = np.random.default_rng(3000 + i).permutation(np.sort(d.kel.unique()))
  return x[:len(x) // 2], x[len(x) // 2:]


def utuh(p):
  return all(np.isfinite(x).all() for x in p.values())


def tabel(t):
  return lambda *s: t[s]


def jam_terbaik(p):
  return max(JAM, key=lambda j: nilai(p, pulang(j))[0])


def hari_biasa(t):
  """Aksi per jam di hari tanpa gangguan (sehat, nggak ada musuh). W = WORK, H = HIDE."""
  r, s = 2, ""
  for j in range(24):
    a = t[j, r, 0, PENUH]
    r, s = 0 if a == WORK else min(r + 1, 2), s + ("W" if a == WORK else "H")
  return s


# --- tanpa training ---

def sel(d):
  """Tiap peluang yang ditaksir terukur.taksir: (keterangan, letaknya di p, baris datanya)."""
  for e, m, a in ((0, 0, WORK), (0, 0, HIDE), (0, 1, WORK), (0, 1, HIDE), (1, 1, WORK), (1, 1, HIDE)):
    x = d[(d.malam == m) & (d.musuh == e) & (d.aksi == a)]
    ket = {"waktu": "malam, dipakai juga buat siang" if e else "malam" if m else "siang", "musuh": e, "aksi": "HIDE" if a else "WORK"}
    for r in range(3) if a == HIDE and not e else (0,):
      y, k = x[x.rumah == r] if a == HIDE and not e else x, {**ket, "jam_di_rumah": r if a == HIDE and not e else "semua"}
      yield {"apa": "kena", **k}, ("kena", (m, e, a, r)), y.kena
      yield {"apa": "musuh nanti, tidak kena", **k}, ("musuh", (m, e, a, r, 0)), y[~y.mati & ~y.kena].musuh_akhir
    yield {"apa": "musuh nanti, kena", **ket, "jam_di_rumah": "semua"}, ("musuh", (m, e, a, 0, 1)), x[~x.mati & x.kena].musuh_akhir
    if a == WORK:
      yield {"apa": "porsi jam kerja", **ket, "jam_di_rumah": "semua"}, ("hadiah", (m, e)), x.kerja / 1000


def ulangan(d, nomor, penuh):
  """Bootstrap per desa. Tiap ulangan: peluangnya, dan nilai tiap kebijakan menurut peluang itu."""
  desa, hasil = np.sort(d.kel.unique()), []
  for i in nomor:
    p = taksir(ambil(d, np.random.default_rng(i).choice(desa, len(desa))))
    if not utuh(p):
      hasil.append(({"ulangan": i, "utuh": False}, p))
      continue
    h = {"ulangan": i, "utuh": True}
    for nama, f in {**{f"pulang {j}": pulang(j) for j in JAM}, "vanilla": VANILLA, "optimal data asli": tabel(penuh)}.items():
      h[nama], h[f"mati {nama}"] = nilai(p, f)[:2]
    for c in PENALTIS:
      r, mati, _, t = nilai(p, None, c)
      h |= {f"optimal {c}": r, f"mati optimal {c}": mati, **{f"sembunyi dari {n} {c}": np.mean([t[j, x, 0, PENUH] == HIDE for j in range(14, 23)]) for n, x in (("luar", 0), ("rumah", 2))}}
    hasil.append((h, p))
  return hasil


def pasti(d, jobs):
  p = taksir(d)
  penuh = nilai(p)[3]
  semua = sum(Parallel(jobs)(delayed(ulangan)(d, range(a, a + 25), penuh) for a in range(0, 1000, 25)), [])
  b = pd.DataFrame([h for h, _ in semua])
  P = [q for h, q in semua if h["utuh"]]
  b.to_csv(OUT / "bootstrap.csv", index=False)
  b = b[b.utuh].drop(columns="utuh")
  q = lambda x: dict(zip(("bawah", "atas"), np.percentile(np.asarray(x, float), [2.5, 97.5])))

  baris = []
  for ket, (nama, i), y in sel(d):
    assert not len(y) or np.isclose(p[nama][i], y.mean()), ket   # penyaringannya harus sama dengan taksir()
    hitung = nama != "hadiah"
    cp = stats.binomtest(int(y.sum()), len(y)).proportion_ci() if hitung and len(y) else (np.nan, np.nan)
    baris.append({**ket, "n": len(y), "kejadian": int(y.sum()) if hitung else np.nan, "nilai": p[nama][i], **q([x[nama][i] for x in P]), "bawah_binomial": cp[0], "atas_binomial": cp[1]})
  kena = d[d.kena & (d.malam == 1)]
  baris += [{"apa": f"luka {k} tingkat", "waktu": "malam", "n": len(kena), "nilai": p["turun"][k], **q([x["turun"][k] for x in P])} for k in range(1, PENUH + 1)]
  pd.DataFrame(baris).to_csv(OUT / "peluang.csv", index=False)

  kolom = [f"pulang {j}" for j in JAM]
  terbaik, titik = b[kolom].to_numpy().argmax(1) + JAM[0], {n: nilai(p, f)[:2] for n, f in {**{f"pulang {j}": pulang(j) for j in JAM}, "vanilla": VANILLA, "optimal data asli": None}.items()}
  baris = [{"apa": f"jam pulang terbaik = {j}", "nilai": (terbaik == j).mean()} for j in JAM]
  for x in ("pulang 12", "pulang 13", "vanilla", "optimal data asli"):
    baris.append({"apa": f"reward {x}", "nilai": titik[x][0], **q(b[x])})
    baris.append({"apa": f"peluang mati {x}", "nilai": titik[x][1], **q(b[f"mati {x}"])})
  for x, y in (("pulang 12", "vanilla"), ("pulang 12", "pulang 13"), ("pulang 12", "pulang 11"), ("optimal data asli", "pulang 12")):
    baris.append({"apa": f"reward {x} - {y}", "nilai": titik[x][0] - titik[y][0], **q(b[x] - b[y]), "porsi_di_atas_0": (b[x] > b[y] + 1e-9).mean()})
    baris.append({"apa": f"peluang mati {x} - {y}", "nilai": titik[x][1] - titik[y][1], **q(b[f"mati {x}"] - b[f"mati {y}"]), "porsi_di_atas_0": (b[f"mati {x}"] > b[f"mati {y}"] + 1e-9).mean()})
  # optimal yang disusun ulang di tiap ulangan pasti minimal menyamai aturan mana pun, jadi rentang ini nggak bisa negatif
  baris.append({"apa": "reward optimal disusun ulang - pulang 12", "nilai": titik["optimal data asli"][0] - titik["pulang 12"][0], **q(b[f"optimal {PENALTI}"] - b["pulang 12"])})
  baris.append({"apa": "ulangan yang dipakai", "nilai": len(b)})
  pd.DataFrame(baris).to_csv(OUT / "bootstrap_ringkas.csv", index=False)

  baris = []
  for c in PENALTIS:
    n = {j: nilai(p, pulang(j), c)[0] for j in range(8, 25)}
    j = max(n, key=n.get)
    for nama, f in {"optimal": None, **{f"pulang {i}": pulang(i) for i in (11, 12, 13, 14)}, f"jam pulang terbaik ({j})": pulang(j), "vanilla": VANILLA}.items():
      r, mati, jam, t = nilai(p, f, c)
      baris.append({"penalti": c, "kebijakan": nama, "reward": r, "mati": mati, "jam_kerja": jam})
      if f is None:   # goyah atau nggak: porsi jam 14-22 yang sembunyi (sehat, nggak ada musuh), rata-rata semua ulangan. Yang di luar rumah itu alasan -100 dulu dipilih
        baris[-1] |= {f"sembunyi_malam_dari_{n}": b[f"sembunyi dari {n} {c}"].mean() for n in ("luar", "rumah")}
      if nama.startswith("jam pulang"):   # reward aturan linear terhadap penalti, jadi nggak perlu dihitung ulang
        baris[-1] |= {"jam_terbaik_bootstrap": json.dumps({int(k): round(v, 3) for k, v in pd.Series((b[kolom].to_numpy() + (c - PENALTI) * b[[f"mati {k}" for k in kolom]].to_numpy()).argmax(1) + JAM[0]).value_counts(normalize=True).sort_index().items()})}
  pd.DataFrame(baris).to_csv(OUT / "penalti.csv", index=False)


def tentang_data(d):
  """Isi tabel cara ukur, pola koin, bahaya per jam dan antar malam, sembunyi lama, dan nilai tiap aturan."""
  mentah = pd.concat(map(pd.read_csv, Path("hasil/ukur-game").glob("acak_*.csv"))).groupby(["seed", "villager"]).size()
  x = d.assign(t=d.hari * 24 + d.jam)[["seed", "villager", "t", "aksi"]]
  empat = x.merge(x.assign(t=x.t + 4), on=["seed", "villager", "t"])
  empat = empat[empat.t % 24 >= 5]   # di jam 0 koinnya masih memakai nomor hari kemarin, jadi dibandingkan di dalam satu hari saja
  s = x.groupby(["seed", "villager"])
  runtun = x.groupby(((x.aksi != s.aksi.shift(1)) | (x.t != s.t.shift(1) + 1)).cumsum()).aksi.agg(["first", "size"])
  malam = d[d.malam == 1]
  isi = {"jam-villager sebelum dibersihkan": mentah.sum(), "villager yang sebagian jamnya dibuang": (s.size().reindex(mentah.index, fill_value=0) < mentah).sum(), "jam-villager": len(d), "jam-villager malam": len(malam), "villager": d.groupby(["seed", "villager"]).ngroups, "desa": d.kel.nunique(),
         "dunia": d.seed.nunique(), "villager-hari": d.groupby(["seed", "villager", "hari"]).ngroups, "kena malam": int(malam.kena.sum()), "mati": int(d.mati.sum()), "mati dalam satu jam dari health penuh": int((d.mati & (d.health > 18)).sum()), "jam siang dengan musuh di awal jam": int(((d.jam < 14) & (d.musuh == 1)).sum()),
         "porsi WORK": (d.aksi == WORK).mean(), "porsi aksi yang berlawanan dengan 4 jam sebelumnya di hari yang sama": (empat.aksi_x != empat.aksi_y).mean(),
         "sembunyi beruntun terlama (jam)": runtun[runtun["first"] == HIDE]["size"].max(), "porsi sembunyi beruntun lebih dari 4 jam": (runtun[runtun["first"] == HIDE]["size"] > 4).mean()}
  isi |= {f"kena malam oleh {k}": n for k, n in malam[malam.kena].oleh.value_counts().items()}
  bioma = pd.read_csv("hasil/bahaya/skor_desa.csv")
  isi |= {f"desa di {k}": n for k, n in bioma[(bioma.seed.astype(str) + "-" + bioma.desa.astype(str)).isin(d.kel)].biome.value_counts().items()}
  lain = muat("vanilla_101.csv").groupby(["villager", "hari"]).mati.max()   # dunia yang membantah model pertama
  isi |= {"dunia 101, jadwal bawaan: villager-hari": len(lain), "dunia 101, jadwal bawaan: mati": int(lain.sum())}
  pd.Series(isi, name="nilai").rename_axis("apa").to_csv(OUT / "data.csv")

  rng, baris = np.random.default_rng(0), []
  for nama, y in (("semua", d), ("WORK", d[d.aksi == WORK]), ("HIDE, jam pertama", d[(d.aksi == HIDE) & (d.rumah == 0)]), ("HIDE, jam kedua dan seterusnya", d[(d.aksi == HIDE) & (d.rumah > 0)])):
    for jam, z in y.groupby("jam"):
      g = z.groupby("kel").kena.agg(["sum", "size"])
      baris.append({"aksi": nama, "jam": jam, "n": len(z), "kejadian": int(z.kena.sum()), **dict(zip(("kena", "bawah", "atas"), rentang(g["sum"], g["size"], rng)))})
  pd.DataFrame(baris).to_csv(OUT / "kena_per_jam.csv", index=False)

  t = malam.pivot_table(index="kel", columns="hari", values="kena", aggfunc="mean").dropna().to_numpy()
  rho = lambda x: stats.spearmanr(x[:, 0], x[:, 1]).statistic
  acak = np.array([rho(t[rng.integers(0, len(t), len(t))]) for _ in range(5000)])
  pd.DataFrame([{"desa": len(t), "spearman": rho(t), **dict(zip(("bawah", "atas"), np.nanpercentile(acak, [2.5, 97.5]))), "p": stats.spearmanr(t[:, 0], t[:, 1]).pvalue}]).to_csv(OUT / "antar_malam.csv", index=False)

  p, v = taksir(d), muat("vanilla_10[2-7].csv")
  pd.DataFrame([{"kebijakan": n, **dict(zip(("reward", "mati", "jam_kerja"), nilai(p, f)[:3]))} for n, f in {"optimal": None, **ATURAN}.items()]).to_csv(OUT / "aturan.csv", index=False)
  lama, baru = (x[(x.malam == 1) & (x.musuh == 0) & (x.aksi == HIDE) & (x.rumah == 2)].assign(desa=x.kel) for x in (v, d))
  baris = []
  for nama, x in (("jadwal bawaan, dunia 102-107", lama), ("aksi acak, 2 jam atau lebih di rumah", baru)):
    g = x.groupby("desa").kena.agg(["sum", "size"])
    k, bawah, atas = rentang(g["sum"], g["size"], rng)
    q = {**p, "kena": p["kena"].copy()}
    q["kena"][1, 0, HIDE, 2] = k   # seberapa besar pengaruhnya ke nilai tiap kebijakan
    baris.append({"data": nama, "n": len(x), "desa": len(g), "kejadian": int(x.kena.sum()), "kena_per_jam": k, "bawah": bawah, "atas": atas,
                  **{f"{w} {n}": nilai(q, f)[i] for n, f in (("optimal", None), ("pulang 12", pulang(12)), ("vanilla", VANILLA)) for i, w in enumerate(("reward", "mati"))}})
  _, _, beda, bawah, atas, u = banding_desa(lama, baru, "kena", rng)
  baris.append({"data": "selisih", "kena_per_jam": beda, "bawah": bawah, "atas": atas, "p": u})
  pd.DataFrame(baris).to_csv(OUT / "sembunyi_lama.csv", index=False)


def riwayat():
  """Model yang pernah dipakai, dari yang paling awal. Penaksir luka lama dan data mentahnya dibuat ulang di sini."""
  luka_baru, lepas = terukur.besar_luka, terukur.lepas
  luka_lama = lambda x: luka_baru(x.assign(health=x.health + 3))   # rumus sebelum 24 Desember 2026: korban di tingkat L dihitung berisiko sampai L, bukan L-1
  baris = []
  try:
    for nama, bersih, rumah, luka in (("tanpa jam di rumah", False, False, luka_lama), ("+ jam di rumah", False, True, luka_lama), ("+ data dibersihkan", True, True, luka_lama), ("+ penaksir luka dibetulkan", True, True, luka_baru)):
      terukur.lepas = lepas if bersih else lambda x: np.zeros(len(x), bool)
      terukur.besar_luka = luka
      x = muat()
      p = taksir(x if rumah else x.assign(rumah=0))
      if not rumah:   # semua jam sembunyi dianggap sama
        p["kena"][..., 1:], p["musuh"][..., 1:, :] = p["kena"][..., :1], p["musuh"][..., :1, :]
      baris.append({"model": nama, "baris": len(x), **{f"{w} {n}": nilai(p, f)[i] for n, f in (("optimal", None), ("pulang 12", pulang(12)), ("vanilla", VANILLA)) for i, w in enumerate(("reward", "mati"))}})
  finally:
    terukur.besar_luka, terukur.lepas = luka_baru, lepas
  pd.DataFrame(baris).to_csv(OUT / "riwayat.csv", index=False)


def aturan_lama():
  """Skenario lanjutan yang lama (bahaya asumsi): aturan di naskah lama, ditambah sembunyi dari jam 13 sampai jam sekian."""
  tambah = {f"aturan lama + sembunyi jam 13-{j}": lambda o, j=j: HIDE if 13 <= villager.read(o)[0] <= j else villager.rule_advanced(o) for j in range(13, 23)}
  pd.DataFrame([{"kebijakan": n, **dict(zip(("reward", "persen_mati"), villager.exact(f, True)[:2]))} for n, f in {"optimal": None, "vanilla": villager.vanilla, "aturan lama": villager.rule_advanced, **tambah}.items()]).to_csv(OUT / "aturan_lama.csv", index=False)


def asumsi_penalti(d):
  """Policy yang optimal untuk bahaya asumsi, dinilai di dunia terukur. Penalti waktu disusun dan waktu dinilai dipisah."""
  p, baris = taksir(d), []
  for susun in (-50, -100):
    t = villager.exact(None, True, death=susun)[2]
    f = lambda jam, r, e, h: t[jam, e, 1.0 if h >= 6 else 0.5, 0]   # pembulatan health sama dengan terukur.policy_lama
    baris += [(susun, x, *nilai(p, f, x)[:3]) for x in (-50, -100)]
  assert np.isclose(baris[1][2], nilai(p, ATURAN["policy lama"])[0])   # policy lama = optimal eksak skenario lama
  pd.DataFrame(baris, columns=["penalti waktu disusun", "penalti waktu dinilai", "reward", "mati", "jam_kerja"]).to_csv(OUT / "asumsi_penalti.csv", index=False)


def satu_belahan(d, i):
  """Aturan dan policy optimal yang disusun di desa A, dinilai di desa B."""
  a, b = (taksir(ambil(d, x)) for x in belah(d, i))
  if not (utuh(a) and utuh(b)):
    return {"belahan": i, "utuh": False}
  t, j = nilai(a)[3], jam_terbaik(a)
  h = {"belahan": i, "utuh": True, "jam dari A": j}
  for nama, f in (("optimal dari A", tabel(t)), ("jam terbaik dari A", pulang(j)), ("pulang 12", pulang(12)), ("pulang 13", pulang(13)), ("vanilla", VANILLA), ("optimal dari B", None)):
    h[nama], h[f"mati {nama}"] = nilai(b, f)[:2]
  h["optimal - aturan di A"] = nilai(a)[0] - nilai(a, pulang(j))[0]
  return h


# --- training ---

class EnvTabel(TerukurEnv):
  """TerukurEnv yang keadaannya dipadatkan jadi nomor baris, supaya qtable.fit bisa dipakai apa adanya. Baris 0 = awal hari."""
  village, enemy_near = np.zeros(4), 0   # qtable.fit selalu memakai kotak desa pertama
  hour, raid_active = property(lambda s: nomor(s.jam, s.rumah, s.musuh, s.health) // 8), property(lambda s: nomor(s.jam, s.rumah, s.musuh, s.health) % 8)


def nomor(jam, r, e, h):
  return ((jam * 3 + 2 - r) * 2 + e) * PENUH + PENUH - h


KEADAAN = [(j, r, e, h) for j in range(24) for r in range(3) for e in (0, 1) for h in range(1, PENUH + 1)]


def simpan(f, p, t, **isi):
  r, mati, jam, _ = nilai(p, tabel(t))
  hasil = {**isi, "reward": float(r), "mati": float(mati), "jam_kerja": float(jam), "tabel": [[*s, a] for s, a in t.items()]}
  f.write_text(json.dumps(hasil))   # ditulis paling akhir: ada file ini = run selesai
  return hasil


def latih_qtable(seed, p, steps=1_000_000):
  f = OUT / "qtable" / f"{seed}.json"
  if f.exists():
    return json.loads(f.read_text())
  Q = qtable.fit(EnvTabel(p), seed, steps, 2, 1 / abs(PENALTI), **json.loads(Path("hasil/qtable.json").read_text())["params"]).reshape(-1, 2)
  return simpan(f, p, {s: int(Q[nomor(*s), HIDE] > Q[nomor(*s), WORK]) for s in KEADAAN}, algo="Q-table", seed=seed)


def latih_ablasi(nama, algo, seed, p, steps=1_000_000):
  """Sama dengan terukur.latih, tapi satu bagian cara training-nya diganti."""
  from train import PARAMS, fit
  f, (_, ubah, bagi) = OUT / "ablasi" / f"{nama}_{algo}_{seed}.json", ABLASI[nama]
  if f.exists():
    return json.loads(f.read_text())
  model, kurva = fit(algo, True, seed, steps, {"kode_jam": True, "bagi_reward": False, **PARAMS[algo], **ubah},
                     lambda: TransformReward(TerukurEnv(p), lambda r: r / bagi), terukur.Kurva(p, steps // 30))
  return simpan(f, p, terukur.tabel_model(model), ubah=nama, algo=algo, seed=seed, kurva=kurva)


# --- ringkasan ---

def baca(folder):
  return [{**(h := json.loads(f.read_text())), "tabel": {tuple(x[:4]): x[4] for x in h["tabel"]}} for f in sorted(folder.glob("*.json"))]


def selisih(x, y, n_b=1.0):
  """Rata-rata selisih, rentang 95%-nya, dan putusannya. n_b = koreksi Nadeau-Bengio buat belahan yang saling tumpang tindih (15/15), 0 buat seed yang saling bebas."""
  s = np.asarray(x, float) - np.asarray(y, float)
  n, t = len(s), stats.t.ppf(0.975, len(s) - 1)
  biasa, koreksi = t * s.std(ddof=1) * (1 / n) ** 0.5, t * s.std(ddof=1) * (1 / n + n_b) ** 0.5
  bawah, atas = s.mean() - koreksi, s.mean() + koreksi
  putusan = "setara" if -SETARA < bawah and atas < SETARA else "lebih bagus" if bawah > 0 else "lebih buruk" if atas < 0 else "belum pasti"
  return {"n": n, "selisih": s.mean(), "sd": s.std(ddof=1), "bawah": bawah, "atas": atas, "bawah_t_biasa": s.mean() - biasa, "atas_t_biasa": s.mean() + biasa,
          "menang_atau_seri": (s >= -1e-9).mean(), "putusan": putusan}


def tabel_belah(d):
  t = pd.read_csv(OUT / "belah_aturan.csv").set_index("belahan")
  t = t[t.utuh]
  t.drop(columns="utuh").agg(["mean", "std", "count"]).T.rename_axis("apa").to_csv(OUT / "belah_aturan_ringkas.csv")
  pd.DataFrame([{"x": x, "y": y, **selisih(t[x], t[y])} for x, y in (("optimal dari A", "jam terbaik dari A"), ("optimal dari A", "pulang 12"), ("jam terbaik dari A", "vanilla"), ("jam terbaik dari A", "pulang 12"))]).to_csv(OUT / "belah_aturan_selisih.csv", index=False)
  h = baca(OUT / "belah")
  for x in h:
    x["belahan"], x["hari_biasa"] = x["seed"] - 3000, hari_biasa(x["tabel"])
    x["di A"], x["mati di A"], x["jam kerja di A"] = x["reward"], x["mati"], x["jam_kerja"]
    x["di B"], x["mati di B"], x["jam kerja di B"], _ = nilai(taksir(ambil(d, belah(d, x["belahan"])[1])), tabel(x["tabel"]))
  if not h:
    return
  h = pd.DataFrame(h)[["algo", "belahan", "di A", "mati di A", "jam kerja di A", "di B", "mati di B", "jam kerja di B", "hari_biasa"]].sort_values(["algo", "belahan"])
  h.to_csv(OUT / "belah.csv", index=False)
  baris = []
  for a, x in h.groupby("algo"):
    y = t.loc[x.belahan]
    for lawan in ("jam terbaik dari A", "optimal dari A", "pulang 12", "pulang 13", "vanilla", "optimal dari B"):
      baris.append({"algo": a, "lawan": lawan, "ukuran": "reward", **selisih(x["di B"], y[lawan])})
      baris.append({"algo": a, "lawan": lawan, "ukuran": "peluang mati", **{k: v for k, v in selisih(x["mati di B"], y[f"mati {lawan}"]).items() if k not in ("putusan", "menang_atau_seri")}})
  pd.DataFrame(baris).to_csv(OUT / "belah_selisih.csv", index=False)


def tabel_run(d):
  """Semua run yang dilatih di dunia terukur: hasil/terukur (punya sesi lain, cuma dibaca), Q-table, dan ablasi. Lawan aturan, dan antar run."""
  p, h = taksir(d), sum((baca(x) for x in (Path("hasil/terukur"), OUT / "qtable", OUT / "ablasi")), [])
  for x in h:
    assert np.isclose(nilai(p, tabel(x["tabel"]))[0], x["reward"]), ("dilatih dengan versi model yang lain", x["algo"], x["seed"])
  h = pd.DataFrame([{"ubah": x.get("ubah", "-"), **{k: x[k] for k in ("algo", "seed", "reward", "mati", "jam_kerja")}, "hari_biasa": hari_biasa(x["tabel"])} for x in h])
  h.to_csv(OUT / "run.csv", index=False)
  patokan, grup = {"aturan": nilai(p, pulang(12))[0], "optimal": nilai(p)[0]}, {k: x for k, x in h.groupby(["ubah", "algo"])}
  pd.DataFrame([{"ubah": u, "algo": a, "seed": len(x), "reward": x.reward.mean(), "sd": x.reward.std(), "terburuk": x.reward.min(), "terbaik": x.reward.max(), "mati": x.mati.mean(), "jam_kerja": x.jam_kerja.mean(),
                 **{f"{k} lawan {n}": v for n, y in patokan.items() for k, v in selisih(x.reward, y, 0).items() if k in ("selisih", "bawah", "atas", "menang_atau_seri", "putusan")}}
                for (u, a), x in grup.items() if len(x) > 1]).to_csv(OUT / "run_ringkas.csv", index=False)
  penuh, uji = {k: x.reward.round(6) for k, x in grup.items() if len(x) == 10}, []
  for kelompok, pasangan in (("antar algoritma", combinations([k for k in penuh if k[0] == "-"], 2)), ("ablasi", [(k, ("-", k[1])) for k in penuh if k[0] != "-" and ("-", k[1]) in penuh])):
    t = pd.DataFrame([{"kelompok": kelompok, "x": " ".join(x), "y": " ".join(y), "rata_x": penuh[x].mean(), "rata_y": penuh[y].mean(),
                       "p": stats.mannwhitneyu(penuh[x], penuh[y]).pvalue if len({*penuh[x], *penuh[y]}) > 1 else 1.0} for x, y in pasangan])
    if len(t):
      uji.append(t.assign(p_holm=holm(t.p)))
  if uji:
    pd.concat(uji).to_csv(OUT / "run_uji.csv", index=False)


def adu():
  """Dua hal soal adu di game yang nggak ada di duel.py: bobot sama per desa, dan seberapa sering RL-nya memilih beda dari aturan."""
  hari, rng, baris = {k: duel.siapkan(k)[0] for k in duel.KEBIJAKAN}, np.random.default_rng(0), []
  for a, b in duel.UTAMA + duel.TAMBAHAN:
    n = pd.concat([hari[k].groupby("kel").size() for k in (a, b)], axis=1).min(axis=1, skipna=False)
    for minimal in (1, 2, 3):   # desa yang villager-harinya cuma segelintir dibuang bertahap, karena di situ satu kematian langsung 50-100%
      x, y = (hari[k][hari[k].kel.isin(n[n >= minimal].index)].groupby("kel")[list(duel.UKURAN)].mean().reset_index() for k in (a, b))
      baris += [{"a": a, "b": b, "ukuran": u, "villager_hari_minimal": minimal} | duel.selisih(x, y, u, rng) for u in duel.UKURAN]
  pd.DataFrame(baris).to_csv(OUT / "duel_bobot.csv", index=False)

  rl, baris = sorted((x for x in baca(Path("hasil/terukur")) if x["algo"] == "PPO"), key=lambda x: x["reward"])[4], []   # seed median, sesuai PROTOKOL.md
  for k in ("baru", "pulang12"):
    x = muat(f"{k}_*.csv")
    s = [*x[x.seed.isin(duel.DUNIA)].assign(tingkat=lambda y: np.ceil(y.health / 3).astype(int))[["jam", "rumah", "musuh", "tingkat"]].itertuples(index=False, name=None)]
    baris.append({"dijalankan": k, "seed RL": rl["seed"], "jam-villager": len(s), "jam yang pilihan RL dan aturannya beda": sum(rl["tabel"][i] != pulang(12)(*i) for i in s)})
  pd.DataFrame(baris).to_csv(OUT / "duel_pilihan.csv", index=False)


def salah_label():
  """Di jam pertama rekaman, Ukur.java menulis WORK buat semua villager karena pilihannya belum ada waktu barisnya dibuka.
  Di sini labelnya dibetulkan dari koinnya, lalu semua kebijakan dan run dinilai ulang. Tanpa training ulang."""
  with TemporaryDirectory() as folder:
    n = 0
    for f in Path("hasil/ukur-game").glob("acak_*.csv"):
      x = pd.read_csv(f)
      awal = (x.hari == 0) & (x.jam == 0)
      benar = np.array([terukur.koin(*k) for k in x.loc[awal, ["seed", "villager", "hari", "jam"]].itertuples(index=False)])
      assert ((x.kerja[awal] > 500) == (benar == WORK)).all(), "koinnya nggak cocok dengan kerja yang tercatat"
      n += (x.aksi[awal] != benar).sum()
      x.loc[awal, "aksi"] = benar
      x.to_csv(Path(folder) / f.name, index=False)
    p = taksir(muat(folder=Path(folder)))
  h = {(k, "-"): f for k, f in {"optimal": None, **ATURAN}.items()} | {(x["algo"], x["seed"]): tabel(x["tabel"]) for y in (Path("hasil/terukur"), OUT / "qtable") for x in baca(y)}
  h = pd.DataFrame([{"kebijakan": k, "seed": s, **dict(zip(("reward", "mati", "jam_kerja"), nilai(p, f)[:3]))} for (k, s), f in h.items()])
  h.to_csv(OUT / "salah_label.csv", index=False)
  patokan = h.set_index("kebijakan").reward["pulang jam 12"]
  pd.DataFrame([{"algo": a, "label_salah": n, "porsi_kerja_siang": p["hadiah"][0, 0], "reward": x.mean(), **selisih(x, patokan, 0)} for a, x in h[h.seed != "-"].groupby("kebijakan").reward]).to_csv(OUT / "salah_label_ringkas.csv", index=False)


def cek():
  d = muat()
  p = taksir(d)
  # patokan dari terukur.py, 24 Desember 2026. Kalau gagal, datanya atau penaksirnya berubah dan semua run di sini harus diulang
  for f, harus in ((None, 6.53), (pulang(12), 6.50), (pulang(13), 6.28), (VANILLA, 2.36)):
    assert round(nilai(p, f)[0], 2) == harus
  semua = set(d.kel)
  for i in range(200):
    a, b = map(set, belah(d, i))
    assert not a & b and a | b == semua and len(a) == len(b) == 15
  assert len({tuple(sorted(belah(d, i)[0])) for i in range(BELAHAN)}) == BELAHAN, "ada belahan yang kembar"
  q = taksir(ambil(d, np.random.default_rng(0).permutation(sorted(semua))))
  assert all(np.allclose(p[k], q[k]) for k in p), "semua desa diambil sekali harus sama dengan data aslinya"
  a = taksir(ambil(d, belah(d, 0)[0]))
  terukur.cek_env(a)   # simulasi harus cocok dengan hitungan eksak, di desa yang dipakai melatih
  r, mati = nilai(p, pulang(12))[:2]
  assert np.isclose(nilai(p, pulang(12), -25)[0], r + 75 * mati), "reward aturan harus linear terhadap penalti"
  assert len({nomor(*s) for s in KEADAAN}) == len(KEADAAN) == 1008 and nomor(0, 2, 0, PENUH) == 0
  env = EnvTabel(p)
  env.reset(seed=0)
  for _ in range(20):
    assert env.hour * 8 + env.enemy_near * 4 + (env.health == 0.5) * 2 + env.raid_active == nomor(env.jam, env.rumah, env.musuh, env.health)   # rumus baris di qtable.fit
    if env.step(HIDE)[2]:
      break
  assert hari_biasa({k: pulang(12)(*k) for k in KEADAAN}) == "W" * 12 + "H" * 12
  assert selisih([1, 1.01, 0.99] * 3, [1] * 9)["putusan"] == "setara" and selisih([3, 3.1, 2.9] * 3, [1] * 9)["putusan"] == "lebih bagus" and selisih([1, 3, 0] * 3, [1] * 9)["putusan"] == "belum pasti"
  print("Semua cek lolos.")


if __name__ == "__main__":
  jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 2
  steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 1_000_000   # dikecilkan cuma buat coba-coba
  if "--out" in sys.argv:
    OUT = Path(sys.argv[sys.argv.index("--out") + 1])
  for x in (OUT, OUT / "belah", OUT / "qtable", OUT / "ablasi"):
    x.mkdir(parents=True, exist_ok=True)
  if "cek" in sys.argv:
    cek()
  d = muat()
  lari = Parallel(jobs, verbose=5)
  if {"data", "pasti"} & set(sys.argv):
    tentang_data(d)
    riwayat()
    aturan_lama()
  if "pasti" in sys.argv:
    pd.DataFrame(lari(delayed(satu_belahan)(d, i) for i in range(200))).to_csv(OUT / "belah_aturan.csv", index=False)
    pasti(d, jobs)
  if "belah" in sys.argv:
    lari(delayed(terukur.latih)(a, 3000 + i, taksir(ambil(d, belah(d, i)[0])), OUT / "belah", steps) for i in range(BELAHAN) for a in ALGO)
  if "qtable" in sys.argv:
    lari(delayed(latih_qtable)(s, taksir(d), steps) for s in range(1000, 1010))
  if "ablasi" in sys.argv:
    lari(delayed(latih_ablasi)(n, a, s, taksir(d), steps) for n, (algo, _, _) in ABLASI.items() for s in range(1000, 1010) for a in algo)
  if "tabel" in sys.argv:
    tabel_belah(d)
    tabel_run(d)
    asumsi_penalti(d)
  if "game" in sys.argv:
    adu()
    salah_label()
