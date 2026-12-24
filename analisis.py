"""Olah hasil training jadi tabel, uji statistik, dan gambar buat paper.

  python analisis.py hasil/final                                           # hasilnya di hasil/final/analisis
  python analisis.py hasil/final hasil/jam-skalar hasil/lambda-bawaan hasil/rollout-bawaan hasil/entropi-bawaan   # plus pembanding
"""
import json
import sys
from itertools import combinations, product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu

from villager import BASELINES, DEATH, HIDE, P_SPAWN, WORK, evaluation, exact, read, transitions, vanilla

ALGOS = {"PPO": ("#257de0", "o"), "DQN": ("#f47230", "s"), "A2C": ("#00b894", "^")}
SCENARIOS = {"dasar": False, "lanjutan": True}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SPAWNS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEATHS = [-1, -2, -5, -10, -20, -50, -100, -200]
plt.rcParams.update({
  "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
  "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.spines.top": False,
  "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
  "axes.titlesize": 10, "axes.titlelocation": "left", "legend.frameon": False, "lines.solid_capstyle": "round",
  "savefig.dpi": 200, "figure.constrained_layout.use": True,
})


def optimal(advanced, **dunia):
  """Policy optimal untuk satu dunia, dalam bentuk fungsi biar bisa dites di dunia lain."""
  table = exact(None, advanced, **dunia)[2]
  return lambda obs: table[read(obs)]


def load(src):
  df = pd.DataFrame(json.loads(f.read_text()) for f in sorted(src.glob("*_*_*.json")))
  for name, adv in SCENARIOS.items():
    best, base = exact(None, adv)[0], exact(vanilla, adv)[0]
    m = df.skenario == name
    df.loc[m, "skor"] = (df[m].reward_eksak - base) / (best - base)
    df.loc[m, "optimal"] = df[m].reward_eksak > best - 0.005
    df.loc[m, "jam_kerja"] = df[m].reward_eksak - DEATH[adv] * df[m].mati_eksak / 100   # eksak, bukan dari simulasi
  df["policy"] = [(lambda t: lambda obs: t[read(obs)])({(int(h), int(e), float(hp), int(r)): a for h, e, hp, r, a in tab}) for tab in df.tabel]
  return df


def summary(df):
  return df.groupby(["skenario", "algo"]).agg(
    seed=("seed", "size"), reward=("reward_eksak", "mean"), sd=("reward_eksak", "std"), terburuk=("reward_eksak", "min"),
    terbaik=("reward_eksak", "max"), mati_persen=("mati_eksak", "mean"), mati_sd=("mati_eksak", "std"), jam_kerja=("jam_kerja", "mean"),
    reward_simulasi=("reward_simulasi", "mean"), mati_simulasi=("mati_simulasi", "mean"), skor=("skor", "mean"),
    seed_optimal=("optimal", "sum"), menit_cpu=("menit_training", "mean"))


def wobble(src):
  """Goyangan kurva belajar: rata-rata perubahan mutlak reward dari satu titik evaluasi ke berikutnya, tiap sepertiga training."""
  rows = []
  for f in sorted(src.glob("*_kurva.csv")):
    algo, name, seed, _ = f.stem.split("_")
    c = pd.read_csv(f)
    rows.append(pd.DataFrame({"skenario": name, "algo": algo, "ubah": c.reward.diff().abs(), "bagian": np.arange(len(c)) * 3 // len(c) + 1}))
  return pd.concat(rows).groupby(["skenario", "algo", "bagian"]).ubah.mean().unstack().rename(columns="sepertiga {}".format).reset_index()


def holm(p):
  """Koreksi Holm: p terkecil dikali n, berikutnya n-1, dan seterusnya, tanpa pernah turun."""
  p, order = np.asarray(p, float), np.argsort(p)
  return np.maximum.accumulate(np.minimum(1, p[order] * np.arange(len(p), 0, -1)))[np.argsort(order)]


def tests(df):
  """Mann-Whitney dua sisi tiap pasang algoritma, p dikoreksi Holm per skenario. A = peluang x > y (0,5 = setara)."""
  rows = []
  for name in SCENARIOS:
    group = []
    for x, y in combinations(ALGOS, 2):
      a, b = (df[(df.skenario == name) & (df.algo == k)].reward_eksak.round(6) for k in (x, y))
      u, p = mannwhitneyu(a, b) if len(set(a) | set(b)) > 1 else (len(a) * len(b) / 2, 1.0)
      group.append({"skenario": name, "x": x, "y": y, "U": u, "A": u / (len(a) * len(b)), "p": p})
    rows.append(pd.DataFrame(group).assign(p_holm=lambda t: holm(t.p)))
  return pd.concat(rows)


def versus_rule(df):
  """Tiap algoritma lawan rule-based, yang nilainya pasti: jumlah seed di atas, sama, dan di bawah, plus uji tanda dua sisi."""
  rows = []
  for name, adv in SCENARIOS.items():
    group = []
    for algo in ALGOS:
      d = (df[(df.skenario == name) & (df.algo == algo)].reward_eksak - exact(BASELINES[adv]["rule_based"], adv)[0]).round(6)
      up, down = int((d > 0).sum()), int((d < 0).sum())
      group.append({"skenario": name, "algo": algo, "di_atas": up, "sama": len(d) - up - down, "di_bawah": down,
                    "selisih": d.mean(), "p": binomtest(up, up + down).pvalue if up + down else 1.0})
    rows.append(pd.DataFrame(group).assign(p_holm=lambda t: holm(t.p)))
  return pd.concat(rows)


def compare(df, others):
  """Hasil utama lawan percobaan lain, per algoritma: rata-rata, SD, dan Mann-Whitney (Holm per skenario)."""
  rows = []
  for name in SCENARIOS:
    group = []
    for (label, other), algo in product(others.items(), ALGOS):
      a, b = (d[(d.skenario == name) & (d.algo == algo)].reward_eksak.round(6) for d in (df, other))
      if len(b):   # nggak semua percobaan memuat ketiga algoritma
        p = mannwhitneyu(a, b).pvalue if len(set(a) | set(b)) > 1 else 1.0
        group.append({"skenario": name, "percobaan": label, "algo": algo, "utama": a.mean(), "utama_sd": a.std(),
                      "lain": b.mean(), "lain_sd": b.std(), "p": p})
    rows.append(pd.DataFrame(group).assign(p_holm=lambda t: holm(t.p)))
  return pd.concat(rows)


def action_values(advanced):
  """Nilai (kerja, sembunyi) di tiap kondisi kalau setelahnya selalu ikut policy optimal, dihitung mundur dari jam 23."""
  value = {}
  for s in sorted(exact(None, advanced)[2], reverse=True):
    value[s] = [(a == WORK) + sum(p * (DEATH[advanced] if hp <= 0 else max(value.get((s[0] + 1, e, hp, r), [0])))
                                  for p, e, hp, r in transitions(*s, a, advanced)) for a in (WORK, HIDE)]
  return value


def mistakes(df):
  """Selisih tiap run ke optimal, diurai per kondisi: peluang kondisi itu terjadi x kerugian aksi yang dipilih di situ."""
  rows = []
  for name, adv in SCENARIOS.items():
    value = action_values(adv)
    for run in df[df.skenario == name].itertuples():
      chance = {(0, 0, 1.0, 0): 1.0}
      action = {(int(h), int(e), float(hp), int(r)): a for h, e, hp, r, a in run.tabel}
      for s in sorted(value):
        p, a = chance.get(s, 0), action[s]
        rows.append((name, run.algo, run.seed, *s, ("kerja", "sembunyi")[a], p, p * (max(value[s]) - value[s][a])))
        for q, e, hp, r in transitions(*s, a, adv):
          if hp > 0:
            chance[(s[0] + 1, e, hp, r)] = chance.get((s[0] + 1, e, hp, r), 0) + p * q
  t = pd.DataFrame(rows, columns=["skenario", "algo", "seed", "jam", "musuh", "health", "raid", "aksi", "peluang", "rugi"])
  total = t.groupby(["skenario", "algo", "seed"]).rugi.sum()
  for run in df.itertuples():   # harus pas dengan selisih yang dihitung exact()
    gap = exact(None, SCENARIOS[run.skenario])[0] - run.reward_eksak
    assert abs(total[run.skenario, run.algo, run.seed] - gap) < 1e-6, (run.skenario, run.algo, run.seed)
  return t


def causes(wrong):
  """Selisih ke optimal per jenis kesalahan, dalam reward per hari, rata-rata antar seed."""
  work, fit = wrong.aksi == "kerja", wrong.health == 1
  safe = (wrong.musuh == 0) & (wrong.raid == 0)
  kind = np.select([fit & safe & work, fit & safe, ~fit & work, ~fit],
                   ["sehat & aman, malah kerja", "sehat & aman, malah sembunyi", "health 0,5, malah kerja",
                    "health 0,5, malah sembunyi"], "ada bahaya, health penuh")
  t = wrong.assign(kesalahan=kind).groupby(["skenario", "kesalahan", "algo"]).rugi.sum().unstack()
  t /= wrong.groupby(["skenario", "algo"]).seed.nunique().unstack()
  return t[list(ALGOS)].fillna(0).reset_index()


def references(ax, advanced, *lewati):
  """Garis optimal, heuristik (rule-based), dan vanilla. Yang nilainya berimpit digabung jadi satu label."""
  vals = {"Optimal": exact(None, advanced)[0], "Heuristik": exact(BASELINES[advanced]["rule_based"], advanced)[0],
          "Vanilla": exact(vanilla, advanced)[0]}
  vals = {k: v for k, v in vals.items() if k not in lewati}
  for r in sorted(set(round(x, 2) for x in vals.values())):
    name = " = ".join(k for k, x in vals.items() if round(x, 2) == r)
    v = next(x for x in vals.values() if round(x, 2) == r)   # garisnya di nilai persis, cuma labelnya yang dibulatkan
    ax.axhline(v, color=MUTED, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.annotate(f"{name} {v:.2f}".replace(".", ","), (1.01, v), xycoords=("axes fraction", "data"), color=MUTED, fontsize=8,
                va={"Optimal": "bottom", "Heuristik": "top"}.get(name, "center"))   # dua ini berdekatan di lanjutan
  ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def fig_curves(df, src, out):
  fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
  for ax, (name, adv) in zip(axes, SCENARIOS.items()):
    low = exact(vanilla, adv)[0]
    for algo, (color, marker) in ALGOS.items():
      c = pd.concat(pd.read_csv(f).assign(i=lambda d: range(len(d))) for f in src.glob(f"{algo}_{name}_*_kurva.csv"))
      g = c.groupby("i")
      x, mean = g.step.mean() / 1000, g.reward.mean()
      low = min(low, c.reward.min())
      ax.fill_between(x, g.reward.min(), g.reward.max(), color=color, alpha=0.12, lw=0)
      ax.plot(x, mean, color=color, lw=2, marker=marker, markevery=5, ms=6, mec="white", mew=1, label=algo)
    references(ax, adv)
    ax.set(title=f"Skenario {name}", xlabel="Timestep pelatihan (ribu)", ylim=(low - 0.5, exact(None, adv)[0] + 0.8))
  axes[0].set_ylabel("Reward per hari (eksak)")
  fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
  fig.savefig(out / "kurva_belajar.png")


def fig_final(df, out):
  """Cuma skenario lanjutan, karena di skenario dasar semua run sama persis. Vanilla jauh di bawah, jadi nggak ikut digambar."""
  fig, ax = plt.subplots(figsize=(6.2, 3.4))
  df = df[df.skenario == "lanjutan"]
  for i, (algo, (color, marker)) in enumerate(ALGOS.items()):
    y = np.sort(df[df.algo == algo].reward_eksak)
    ax.plot([i - 0.34, i + 0.34], [y.mean()] * 2, color=INK, lw=2, zorder=2)
    ax.plot(i + np.linspace(-0.28, 0.28, len(y)), y, marker, color=color, ms=7, mec="white", mew=1, zorder=3)
  references(ax, True, "Vanilla")
  ax.set(xticks=range(len(ALGOS)), xticklabels=list(ALGOS), xlim=(-0.5, 2.5), ylabel="Reward per hari (eksak)")
  ax.yaxis.set_major_locator(MaxNLocator(5))
  ax.yaxis.set_major_formatter(lambda y, _: f"{y:.1f}".replace(".", ","))
  ax.margins(y=0.12)
  ax.grid(axis="x", visible=False)
  fig.savefig(out / "hasil_per_seed.png")


def fig_hours(df, out):
  fig, axes = plt.subplots(2, 4, figsize=(9, 4), sharex=True, sharey=True)
  for row, (name, adv) in zip(axes, SCENARIOS.items()):
    best = evaluation(optimal(adv), advanced=adv)[2]
    for ax, algo in zip(row, ["Vanilla", *ALGOS]):
      ax.axvspan(12.5, 22.5, color="#f3f3f3", lw=0, zorder=0)
      if algo == "Vanilla":
        ax.step(range(24), evaluation(vanilla, advanced=adv)[2], where="mid", color=INK, lw=2)
      else:
        w = np.array(df[(df.skenario == name) & (df.algo == algo)].kerja_per_jam.tolist())
        ax.fill_between(range(24), w.min(0), w.max(0), step="mid", color=ALGOS[algo][0], alpha=0.15, lw=0)
        ax.step(range(24), w.mean(0), where="mid", color=ALGOS[algo][0], lw=2)
      ax.step(range(24), best, where="mid", color=MUTED, lw=1.2, ls=(0, (6, 4)))
      ax.set(xticks=(0, 6, 12, 18, 23), ylim=(0, 1.05))
      if adv is False:
        ax.set_title(algo)
    row[0].set(ylabel=f"Skenario {name}\nhari bekerja (%)", yticks=(0, 0.5, 1), yticklabels=("0", "50", "100"))
  axes[0, 0].text(17.5, 0.97, "malam", ha="center", va="top", color=MUTED, fontsize=8)
  axes[0, 0].plot([], [], color=MUTED, lw=1.2, ls=(0, (6, 4)), label="Policy optimal")
  fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", fontsize=8)
  fig.supxlabel("Jam", fontsize=9, color=MUTED)
  fig.savefig(out / "kerja_per_jam.png")


def robustness(df):
  rows = []
  for name, adv in SCENARIOS.items():
    fixed = {"Optimal lama": optimal(adv), "Heuristik": BASELINES[adv]["rule_based"], "Vanilla": vanilla}
    for p in SPAWNS:
      new = {"skenario": name, "p_spawn": p, "seed": -1}
      rows.append({**new, "policy": "Optimal baru", "reward": exact(None, adv, p_spawn=p)[0]})
      rows += [{**new, "policy": k, "reward": exact(f, adv, p_spawn=p)[0]} for k, f in fixed.items()]
      rows += [{**new, "policy": r.algo, "seed": r.seed, "reward": exact(r.policy, adv, p_spawn=p)[0]}
               for r in df[df.skenario == name].itertuples()]
  return pd.DataFrame(rows)


def fig_robust(rob, out):
  fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
  for ax, name in zip(axes, SCENARIOS):
    t = rob[rob.skenario == name].groupby(["p_spawn", "policy"]).reward.mean().unstack()
    for k, ls in (("Optimal baru", (0, (6, 4))), ("Heuristik", (0, (1, 1.5))), ("Vanilla", "-")):
      ax.plot(t.index, t[k], color=MUTED, lw=1.4, ls=ls, label={"Optimal baru": "Optimal (dihitung ulang)"}.get(k, k))
    for algo, (color, marker) in ALGOS.items():
      ax.plot(t.index, t[algo], color=color, lw=2, marker=marker, ms=6, mec="white", mew=1, label=algo)
    ax.axvline(P_SPAWN, color=AXIS, lw=1)
    ax.annotate("saat pelatihan", (P_SPAWN, 1), xycoords=("data", "axes fraction"), xytext=(4, -2),
                textcoords="offset points", va="top", color=MUTED, fontsize=8)
    ax.set(title=f"Skenario {name}", xlabel="Peluang musuh muncul per jam malam (%)",
           xticks=(0.1, 0.3, 0.5, 0.7, 0.9), xticklabels=("10", "30", "50", "70", "90"))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if name == "lanjutan":   # vanilla jauh di bawah, jadi dikeluarkan dari sumbu biar garis lainnya bisa dibedakan
      ax.set_ylim(bottom=t.drop(columns="Vanilla").min().min() - 0.35)
      ax.annotate(f"Vanilla {t.Vanilla.iloc[0]:.2f}, di luar sumbu".replace(".", ","), (1, 0), xycoords="axes fraction", xytext=(-4, 4),
                  textcoords="offset points", ha="right", color=MUTED, fontsize=8)
  axes[0].set_ylabel("Reward per hari (eksak)")
  fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=6, fontsize=8)
  fig.savefig(out / "ketahanan_p_spawn.png")


def penalties():
  rows = []
  for name, adv in SCENARIOS.items():
    for d in DEATHS:
      v, m, _ = exact(None, adv, death=d)
      rows.append({"skenario": name, "penalti": d, "mati_persen": m, "jam_kerja": v - d * m / 100})
  return pd.DataFrame(rows)


def fig_penalty(pen, out):
  fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
  for ax, col, label in zip(axes, ("mati_persen", "jam_kerja"), ("Hari yang berakhir dengan kematian (%)", "Jam kerja per hari")):
    for name, color, marker in (("dasar", MUTED, "o"), ("lanjutan", "#6a4ce2", "D")):
      t = pen[pen.skenario == name]
      ax.plot(-t.penalti, t[col], color=color, lw=2, marker=marker, ms=6, mec="white", mew=1, label=f"Skenario {name}")
    ax.set(xscale="log", title=label, xlabel="Penalti kematian", xticks=[-d for d in DEATHS])
    ax.set_xticklabels([f"\N{MINUS SIGN}{-d}" for d in DEATHS])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
  axes[0].legend(loc="upper right")
  fig.savefig(out / "sapuan_penalti.png")


def main(src, *others):
  out = src / "analisis"
  out.mkdir(exist_ok=True)
  df = load(src)
  rob, pen, wrong = robustness(df), penalties(), mistakes(df)
  tables = {"ringkasan": summary(df).reset_index(), "goyangan": wobble(src), "uji_mann_whitney": tests(df), "lawan_rule_based": versus_rule(df),
            "sumber_selisih": causes(wrong), "ketahanan": rob, "penalti": pen, "kesalahan": wrong,
            "nilai_aksi": pd.DataFrame([(n, *s, *v) for n, adv in SCENARIOS.items() for s, v in action_values(adv).items()],
                                       columns=["skenario", "jam", "musuh", "health", "raid", "kerja", "sembunyi"])}
  if others:
    tables["banding"] = compare(df, {o.name: load(o) for o in others})
    print(f"{src} lawan percobaan lain\n" + tables["banding"].round(4).to_string(index=False) + "\n")
  for k, t in tables.items():
    t.to_csv(out / f"{k}.csv", index=False)
  fig_curves(df, src, out); fig_final(df, out); fig_hours(df, out); fig_robust(rob, out); fig_penalty(pen, out)
  print(tables["ringkasan"].round(3).to_string(index=False))
  print("\nGoyangan kurva belajar\n" + tables["goyangan"].round(3).to_string(index=False))
  print("\n" + tables["uji_mann_whitney"].round(4).to_string(index=False))
  print("\nLawan rule-based\n" + tables["lawan_rule_based"].round(4).to_string(index=False))
  print("\nSumber selisih ke optimal (reward per hari)\n" + tables["sumber_selisih"].round(3).to_string(index=False))
  print("\nKetahanan (rata-rata antar seed)")
  print(rob.pivot_table(index=["skenario", "p_spawn"], columns="policy", values="reward").round(2).to_string())
  print("\n" + pen.round(2).to_string(index=False))
  print("\nKesalahan termahal (rugi reward per hari, rata-rata antar seed)")
  n = df.groupby(["skenario", "algo"]).size()
  t = wrong[wrong.rugi > 1e-9].groupby(["skenario", "algo", "jam", "musuh", "health", "raid", "aksi"]).agg(
    seed=("seed", "size"), rugi=("rugi", "sum")).reset_index()
  t["rugi"] /= [n[k] for k in zip(t.skenario, t.algo)]
  print(t.sort_values("rugi", ascending=False).groupby(["skenario", "algo"]).head(5).sort_values(["skenario", "algo", "rugi"], ascending=[True, True, False]).round(3).to_string(index=False))


if __name__ == "__main__":
  main(*map(Path, sys.argv[1:]))
