"""Semua bahaya buat villager di Minecraft: mana yang bisa melukai, dan kebijakan apa yang paling aman buat masing-masing.

  python bahaya.py            # semua tabel, sekalian disimpan ke hasil/bahaya

Datanya diukur di dalam game (hasil/bahaya, alat ukurnya di hasil/bahaya/alat):
- saring.csv     : semua jenis mob, semua blok, dan sumber luka lain, satu per satu di kandang kecil
- kejadian_*.csv : satu desa, satu kebijakan, satu kejadian bahaya. Tiap desa mengalami bahaya yang sama dengan keempat kebijakan
- badai_*.csv    : badai petir siang-siang di desa alami. Tiap desa sehari kerja terus dan sehari sembunyi terus
- ekstrem_*.csv  : desa alami yang mulut gua atau jurangnya paling parah dari 120 desa (skor_desa.csv), caranya sama dengan hasil/ukur-game
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analisis import holm

DATA = Path("hasil/bahaya")
KEBIJAKAN = ["kerja", "dekat", "alarm", "rumah"]   # penjelasannya di alat/kejadian
PENALTI = 100   # sama dengan terukur.py
ULANG = 5000


def muat(pola, folder=DATA):
  d = pd.concat([pd.read_csv(f) for f in sorted(folder.glob(pola)) if f.stat().st_size], ignore_index=True)
  d["mati"] = (d.health_akhir <= 0) | d.mati.notna()
  d["kena"] = (d.luka > 0) | d.mati
  d["ancam"] = d.terancam > 0
  d["desa"] = d.seed.astype(str) + "-" + d.desa.astype(str)
  # Mod-nya cuma mengatur villager yang punya tempat kerja. Yang tempat kerjanya hancur balik ke jadwal bawaan, jadi dibuang.
  # Yang mati di jam itu nggak ikut dibuang, karena bisa jadi dia mati sebelum sempat kerja.
  lepas = (d.aksi == 0) & (d.kerja == 0) & (d.panik < 100) & (d.raid == 0) & ~d.mati
  if pola.startswith("kejadian"):   # dinilai di jam pertama, sebelum bahayanya datang, lalu berlaku buat satu kejadian penuh
    lepas = lepas.groupby([d.seed, d.villager, d.hari]).transform("first")
  return d[~lepas].reset_index(drop=True)


def saring():
  """Yang pernah melukai villager di kandang, dan luka per pukulannya."""
  d = pd.read_csv(DATA / "saring.csv")
  x = d[(d.luka > 0) | (d.mati > 0) | (d.akhir != "ada")]   # yang disambar petir nggak luka, tapi berubah jadi penyihir
  t = x.groupby(["jenis", "apa"]).agg(kali=("kali", "sum"), luka=("luka", "sum"), mati=("mati", "sum"), sumber=("sumber", lambda s: ", ".join(s.dropna().value_counts().index[:2]))).reset_index()
  t["per_pukulan"] = (t.luka / t.kali.clip(lower=1)).round(1)
  diuji = d.groupby("jenis").apa.nunique()
  return t.drop(columns="luka"), diuji


def rentang(jumlah, n, rng):
  """Proporsi dan rentang 95%-nya, bootstrap per desa."""
  jumlah, n = np.asarray(jumlah, float), np.asarray(n, float)
  i = rng.integers(0, len(n), (ULANG, len(n)))
  return jumlah.sum() / n.sum(), *np.percentile(jumlah[i].sum(1) / n[i].sum(1), [2.5, 97.5])


def uji_pasangan(selisih, rng):
  """Uji acak berpasangan: tanda selisih tiap desa dibolak-balik."""
  s = np.asarray(selisih, float)
  acak = np.abs((rng.choice([-1, 1], (ULANG * 4, len(s))) * s).sum(1))
  return (1 + (acak >= abs(s.sum()) - 1e-9).sum()) / (1 + len(acak))


def per_desa(d):
  """Satu baris per desa per kebijakan: villager yang mati dan kena, dan jam kerjanya, dijumlah."""
  v = d.groupby(["bahaya", "desa", "mode", "villager"], sort=False).agg(mati=("mati", "max"), kena=("kena", "max"), kerja=("kerja", "sum"))
  v = v[v.groupby(["bahaya", "desa", "villager"]).mati.transform("size") == d["mode"].nunique()]   # villager yang sama di semua kebijakan
  t = v.groupby(["bahaya", "desa", "mode"], sort=False).agg(mati=("mati", "sum"), kena=("kena", "sum"), kerja=("kerja", "sum"), n=("mati", "size"))
  t["kerja"] /= 1000
  return t


def kejadian(d, patokan="kerja"):
  rng, t, baris = np.random.default_rng(0), per_desa(d), []
  for b in d.bahaya.unique():
    x = t.loc[b]
    lengkap = x.mati.unstack().dropna()   # cuma desa yang sudah menjalani semua kebijakannya
    x = x[x.index.get_level_values(0).isin(lengkap.index)]
    for m in lengkap.columns:
      y = x.xs(m, level="mode")
      mati, bawah, atas = rentang(y.mati, y.n, rng)
      baris.append({"bahaya": b, "kebijakan": m, "desa": len(y), "villager": int(y.n.sum()), "mati": mati, "mati_bawah": bawah, "mati_atas": atas,
                    "kena": y.kena.sum() / y.n.sum(), "jam_kerja": y.kerja.sum() / y.n.sum(),
                    "p": np.nan if m == patokan else uji_pasangan(lengkap[m] - lengkap[patokan], rng)})
  h = pd.DataFrame(baris)
  ada = h.p.notna()
  h.loc[ada, "p"] = holm(h.p[ada].to_numpy())
  h["nilai"] = h.jam_kerja - PENALTI * h.mati   # reward satu kejadian, penalti sama dengan skenario terukur
  return h


def banding_desa(a, b, kolom, rng):
  """Selisih proporsi antara dua kelompok desa: rentang 95% (bootstrap per desa) dan uji acak (label desa dikocok)."""
  g = lambda d: d.groupby("desa")[kolom].agg(["sum", "count"]).to_numpy(float)
  a, b = g(a), g(b)
  f = lambda z: z[..., 0].sum(-1) / z[..., 1].sum(-1)
  semua, beda = np.vstack([a, b]), f(a) - f(b)
  kocok = np.array([rng.permutation(len(semua)) for _ in range(ULANG)])
  acak = f(semua[kocok[:, :len(a)]]) - f(semua[kocok[:, len(a):]])
  bs = f(a[rng.integers(0, len(a), (ULANG, len(a)))]) - f(b[rng.integers(0, len(b), (ULANG, len(b)))])
  return f(a), f(b), beda, *np.percentile(bs, [2.5, 97.5]), (1 + (np.abs(acak) >= abs(beda) - 1e-12).sum()) / (1 + ULANG)


def ekstrem():
  """Desa di mulut gua atau tepi jurang, lawan 30 desa alami biasa. Keduanya dengan aksi yang dilempar koin tiap jam."""
  rng = np.random.default_rng(0)
  x, biasa = muat("ekstrem_*.csv"), muat("acak_*.csv", Path("hasil/ukur-game"))
  biasa = biasa[biasa.hari == 0]
  baris = []
  for waktu, jam in (("siang", range(1, 13)), ("malam", range(14, 24))):
    for k in ("ancam", "kena", "mati"):
      a, b, beda, bawah, atas, p = banding_desa(x[x.jam.isin(jam)], biasa[biasa.jam.isin(jam)], k, rng)
      baris.append({"waktu": waktu, "apa": k, "ekstrem": a, "biasa": b, "selisih": beda, "bawah": bawah, "atas": atas, "p": p})
  t = pd.DataFrame(baris)
  t["p"] = holm(t.p.to_numpy())
  skor = pd.read_csv(DATA / "skor_desa.csv")
  g = x[x.jam >= 14].groupby("desa").agg(kena=("kena", "mean"), mulut=("mulut", "first"), tebing=("tebing", "first"))
  h = biasa[biasa.jam >= 14].groupby("desa").kena.mean().to_frame().join(skor[skor.seed < 100].assign(desa=lambda s: s.seed.astype(str) + "-" + s.desa.astype(str)).set_index("desa")[["mulut", "tebing"]])
  g = pd.concat([g, h])
  return t, x, g, {k: spearmanr(g[k], g.kena) for k in ("mulut", "tebing")}


if __name__ == "__main__":
  pd.options.display.width = 200
  s, diuji = saring()
  print("Diuji:", diuji.to_dict(), "\nYang bisa melukai villager:\n", s.to_string(index=False))
  s.to_csv(DATA / "yang_melukai.csv", index=False)

  k = kejadian(muat("kejadian_*.csv"))
  print("\nSatu kejadian bahaya, per kebijakan (p dibanding 'kerja', Holm):\n", k.round(3).to_string(index=False))
  k.to_csv(DATA / "kejadian.csv", index=False)

  b = kejadian(muat("badai_*.csv").assign(mode=lambda d: np.where(d.groupby(["desa", "hari"]).aksi.transform("mean") < 0.5, "kerja", "rumah")))
  print("\nBadai petir siang-siang, jam 0-8:\n", b.round(3).to_string(index=False))
  b.to_csv(DATA / "badai.csv", index=False)

  t, x, g, r = ekstrem()
  print(f"\nDesa di gua atau jurang ({x.desa.nunique()} desa) lawan desa biasa, peluang per jam:\n", t.round(3).to_string(index=False))
  print("Hubungan skor dengan peluang luka malam, semua desa:", {a: f"rho {v[0]:+.2f}, p {v[1]:.2f}" for a, v in r.items()}, "n =", len(g))
  t.to_csv(DATA / "ekstrem.csv", index=False)
