"""Adu kebijakan di Minecraft, sesuai hasil/ukur-game/PROTOKOL.md.

  python duel.py     # tabel dan uji -> hasil/paper/duel.csv dan duel_uji.csv

Tiap desa dijalankan dengan keempat kebijakan, jadi selisihnya berpasangan per desa.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analisis import holm
from terukur import muat

KEBIJAKAN, DUNIA = ("vanilla", "lama", "pulang12", "baru"), range(102, 112)
UTAMA, TAMBAHAN = [("baru", "vanilla"), ("pulang12", "vanilla")], [("baru", "pulang12"), ("baru", "lama")]
UKURAN = ("kerja", "mati")


def siapkan(nama):
  """Satu baris per villager-hari. Balikin juga jumlah baris macet yang dibuang."""
  d = muat(f"{nama}_*.csv")
  d = d[d.seed.isin(DUNIA)]
  assert set(d.seed) == set(DUNIA), f"{nama}: dunia belum lengkap"
  macet = (d.panik >= 990) & (d.terancam >= 990) & (d.luka == 0) & ~d.mati
  g = [d.seed, d.villager]
  macet &= macet.groupby(g).shift(1, fill_value=False) | macet.groupby(g).shift(-1, fill_value=False)
  # Kehilangan kerja: di jam kerja siang yang dipilih WORK, nggak kerja sama sekali tanpa panik.
  d["nganggur"] = (d.aksi == 0) & (d.kerja == 0) & (d.panik < 100)
  hari = d[~macet].groupby(["seed", "kel", "villager", "hari"]).agg(kerja=("kerja", "sum"), mati=("mati", "max"), nganggur=("nganggur", "sum")).reset_index()
  hari["kerja"] /= 1000
  hari["mati"] = hari.mati.astype(float)
  return hari, int(macet.sum())


def selisih(a, b, ukuran, rng, n=20_000):
  """Selisih a - b per villager-hari: rentang 95% bootstrap per desa, dan p dari uji acak tanda (tukar label per desa)."""
  x, y = (h.groupby("kel")[ukuran].agg(["sum", "size"]) for h in (a, b))
  kel = x.index.intersection(y.index)   # desa yang punya villager bekerja di kedua kebijakan
  x, y = x.loc[kel].to_numpy(float), y.loc[kel].to_numpy(float)
  beda = lambda u, v: u[..., 0].sum(-1) / u[..., 1].sum(-1) - v[..., 0].sum(-1) / v[..., 1].sum(-1)
  asli = beda(x, y)
  i = rng.integers(len(kel), size=(n, len(kel)))
  tukar = rng.random((n, len(kel), 1)) < 0.5
  acak = beda(np.where(tukar, y, x), np.where(tukar, x, y))
  p = (1 + (np.abs(acak) >= abs(asli) - 1e-12).sum()) / (n + 1)
  return {"selisih": asli, "bawah": np.percentile(beda(x[i], y[i]), 2.5), "atas": np.percentile(beda(x[i], y[i]), 97.5), "p": p, "desa": len(kel)}


def cek():
  """Dua kelompok dari sebaran yang sama harus jarang dibilang beda; selisih yang jelas harus ketemu."""
  rng = np.random.default_rng(0)
  buat = lambda m: pd.DataFrame({"kel": np.repeat(np.arange(35), 8), "mati": (rng.random(280) < m).astype(float)})
  p = [selisih(buat(0.06), buat(0.06), "mati", rng, 400)["p"] for _ in range(200)]
  kuat = selisih(buat(0.25), buat(0.05), "mati", rng, 2000)["p"]
  print(f"cek uji: salah tuduh {np.mean(np.array(p) < 0.05):.3f} (harus sekitar 0,05), beda jelas p = {kuat:.4f}")
  assert np.mean(np.array(p) < 0.05) < 0.1 and kuat < 0.01


if __name__ == "__main__":
  cek()
  data = {k: siapkan(k) for k in KEBIJAKAN}
  rng, baris, uji = np.random.default_rng(0), [], []
  for k, (h, macet) in data.items():
    g = h.groupby("kel")[["kerja", "mati"]].agg(["sum", "size"])
    i = rng.integers(len(g), size=(20_000, len(g)))
    r = {"kebijakan": k, "desa": len(g), "villager": h.groupby(["seed", "villager"]).ngroups, "villager_hari": len(h), "jumlah_mati": int(h.mati.sum())}
    for u in UKURAN:
      s, n = g[u]["sum"].to_numpy(float), g[u]["size"].to_numpy(float)
      r |= {u: h[u].mean(), f"{u}_bawah": np.percentile(s[i].sum(1) / n[i].sum(1), 2.5), f"{u}_atas": np.percentile(s[i].sum(1) / n[i].sum(1), 97.5)}
    baris.append(r | {"villager_nganggur": h[h.nganggur >= 3].groupby(["seed", "villager"]).ngroups, "baris_macet": macet})
  for jenis, pasangan in (("utama", UTAMA), ("tambahan", TAMBAHAN)):
    for a, b in pasangan:
      for u in UKURAN:
        uji.append({"jenis": jenis, "a": a, "b": b, "ukuran": u} | selisih(data[a][0], data[b][0], u, rng))
  # Uji tambahan: tanpa villager yang kehilangan kerja
  for a, b in UTAMA:
    for u in UKURAN:
      x, y = (data[k][0][data[k][0].groupby(["seed", "villager"]).nganggur.transform("max") < 3] for k in (a, b))
      uji.append({"jenis": "tanpa nganggur", "a": a, "b": b, "ukuran": u} | selisih(x, y, u, rng))
  uji = pd.DataFrame(uji)
  utama = uji.jenis == "utama"
  uji.loc[utama, "p_holm"] = holm(uji[utama].p.to_numpy())
  out = Path("hasil/paper")
  pd.DataFrame(baris).to_csv(out / "duel.csv", index=False)
  uji.to_csv(out / "duel_uji.csv", index=False)
  print(pd.DataFrame(baris).round(3).T.to_string(), "\n\n", uji.round(4).to_string())
