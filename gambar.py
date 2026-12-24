"""Gambar buat paper IEEE (bahasa Inggris), lebar satu kolom (3,5 inci). Hasilnya di hasil/paper, PNG dan PDF.

  python gambar.py                  # semua gambar, dari hasil/final dan hasil/paper/*.csv (jalankan paper.py dulu)
  python gambar.py umum tahan       # sebagian saja

Tiap metode dibedakan pakai warna, bentuk titik, dan jenis garis, jadi tetap kebaca kalau dicetak hitam putih.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from paper import FINAL, NAMES, OUT, SEEDS
from villager import exact, vanilla

STYLE = {"DQN": ("#d9541e", "s", "-"), "PPO": ("#1f5fbf", "o", (0, (5, 1.5))), "A2C": ("#0b8f6f", "^", (0, (4, 1.5, 1, 1.5)))}
INK, MUTED, GRID = "#1a1a1a", "#5c5c5c", "#e4e4e4"
RULE, RISK, BEST = (0, (1, 1.2)), (0, (3, 1.2)), "-"   # jenis garis pembanding buatan tangan dan optimal
plt.rcParams.update({
  "font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5,
  "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
  "axes.edgecolor": MUTED, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3,
  "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
  "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlelocation": "left", "legend.frameon": False, "legend.handlelength": 2.6,
  "lines.linewidth": 1.5, "lines.markersize": 4.2, "savefig.dpi": 600, "pdf.fonttype": 42, "figure.constrained_layout.use": True,
})


def simpan(fig, nama):
  for jenis in ("png", "pdf"):
    fig.savefig(OUT / f"{nama}.{jenis}")
  plt.close(fig)


def garis(ax, x, runs, algo, **kw):
  """Rata-rata antar seed, dengan pita dari seed terburuk sampai terbaik. runs: (titik, seed)."""
  warna, titik, ls = STYLE[algo]
  ax.fill_between(x, runs.min(1), runs.max(1), color=warna, alpha=0.13, lw=0)
  ax.plot(x, runs.mean(1), color=warna, ls=ls, marker=titik, mec="white", mew=0.5, label=algo, **kw)


def kurva():
  """Kurva belajar dua skenario tetap."""
  fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.15))
  for ax, (skenario, adv, judul) in zip(axes, (("dasar", False, "(a) Base"), ("lanjutan", True, "(b) Extended"))):
    best, low = exact(None, adv)[0], exact(vanilla, adv)[0]
    for algo in NAMES:
      c = [pd.read_csv(FINAL / f"{algo}_{skenario}_{s}_kurva.csv") for s in SEEDS]
      garis(ax, c[0].step / 1e6, pd.concat([x.reward for x in c], axis=1).to_numpy(), algo, markevery=(4, 5))
    for v, ls, nama in ((best, BEST, "Optimal"), (low, RULE, "Vanilla")):
      ax.axhline(v, color=INK, lw=0.9, ls=ls, label=nama, zorder=1)
    ax.set(title=judul, xlabel="Training steps (millions)", xlim=(0, 1.02), xticks=(0, 0.5, 1), xticklabels=("0", "0.5", "1"))
  axes[0].set(ylabel="Expected reward per day", ylim=(6, 18))
  axes[1].set(ylim=(-2.2, 5))
  fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5, columnspacing=1, handletextpad=0.4, handlelength=2)
  simpan(fig, "fig_curves")


def perilaku():
  """Seberapa sering villager bekerja tiap jam di skenario lanjutan. Garis hitam = optimal."""
  from analisis import optimal
  from villager import evaluation
  fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.7), sharex=True, sharey=True)
  best = evaluation(optimal(True), advanced=True)[2] * 100
  for ax, nama, huruf in zip(axes.flat, ("Vanilla", *NAMES), "abcd"):
    ax.axvspan(12.5, 22.5, color="#f0f0f0", lw=0, zorder=0)
    if nama == "Vanilla":
      ax.step(range(24), evaluation(vanilla, advanced=True)[2] * 100, where="mid", color=MUTED, lw=1.6)
    else:
      w = np.array([json.loads((FINAL / f"{nama}_lanjutan_{s}.json").read_text())["kerja_per_jam"] for s in SEEDS]) * 100
      ax.fill_between(range(24), w.min(0), w.max(0), step="mid", color=STYLE[nama][0], alpha=0.18, lw=0)
      ax.step(range(24), w.mean(0), where="mid", color=STYLE[nama][0], lw=1.6)
    ax.step(range(24), best, where="mid", color=INK, lw=0.9, ls=RISK, label="Optimal")
    ax.set(title=f"({huruf}) {nama}", xticks=(0, 6, 12, 18, 23), yticks=(0, 50, 100), ylim=(0, 104), xlim=(-0.5, 23.5))
  axes[0, 0].text(17.5, 98, "night", ha="center", va="top", color=MUTED, fontsize=7.5)
  fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", borderpad=0)
  fig.supxlabel("Hour of the day", fontsize=8)
  fig.supylabel("Days on which the villager works (%)", fontsize=8)
  simpan(fig, "fig_behavior")


def umum():
  """Skor di desa latih dan di desa yang belum pernah dilihat, menurut jumlah desa latih.

  Pakai median dan titik per seed: di satu desa latih ada seed yang jatuh sampai sekitar -6, jadi rata-ratanya nggak
  mewakili seed lain. Seed yang keluar dari sumbu dihitung dan ditulis di gambar.
  """
  t = pd.read_csv(OUT / "desa.csv")
  desa, x, bawah = (1, 4, 16, 64, 0), np.arange(5), 0.5
  risiko = t[(t.jenis == "aturan") & (t.algo == "Risk threshold")].uji.iloc[0]
  fig, axes = plt.subplots(1, 3, figsize=(3.5, 2.3), sharey=True)
  for ax, algo, huruf in zip(axes, NAMES, "abc"):
    g = t[(t.jenis == "desa") & (t.algo == algo)]
    uji, latih = (np.array([g[g.desa == n].sort_values("seed")[k] for n in desa]) for k in ("uji", "latih"))
    warna, titik, _ = STYLE[algo]
    ax.axhline(risiko, color=INK, lw=0.9, ls=RISK, zorder=1)
    ax.plot(x, np.median(latih, 1), color=MUTED, lw=0.9, marker=titik, mfc="white", mec=MUTED, mew=0.9)
    ax.scatter(np.repeat(x, uji.shape[1]), uji.ravel(), s=7, color=warna, alpha=0.35, lw=0)
    ax.plot(x, np.median(uji, 1), color=warna, marker=titik, mec="white", mew=0.5)
    for i, n in enumerate((uji < bawah).sum(1)):
      if n:
        ax.text(i, bawah + 0.012, f"\N{DOWNWARDS ARROW}{n}", ha="center", fontsize=7.5)
    ax.set(title=f"({huruf}) {algo}", xticks=x, xticklabels=("1", "4", "16", "64", "\N{INFINITY}"), xlim=(-0.45, 4.35), ylim=(bawah, 1.01))
  axes[0].set(ylabel="Score")
  axes[1].set(xlabel="Number of training villages")
  fig.legend([plt.Line2D([], [], color=MUTED, lw=0.9, marker="o", mfc="white", mec=MUTED, mew=0.9),
              plt.Line2D([], [], color=INK, marker="o", mec="white", mew=0.5), plt.Line2D([], [], color=INK, lw=0.9, ls=RISK)],
             ["Training villages", "Unseen villages", "Risk threshold"], loc="outside lower center", ncols=3, columnspacing=1.1, handletextpad=0.5)
  simpan(fig, "fig_generalization")


def tahan():
  """Ketahanan: sensor musuh yang kadang salah, dan bahaya desa yang ditaksir dari catatan beberapa hari."""
  t = pd.read_csv(OUT / "ketahanan.csv")
  fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.5), sharey=True)
  for ax, jenis, judul in zip(axes, ("sensor", "catatan"), ("(a) Sensor error", "(b) Estimated danger")):
    g = t[t.uji == jenis]
    nilai = sorted(g.nilai.unique())
    x = np.array(nilai) * 100 if jenis == "sensor" else np.arange(len(nilai))
    for algo in NAMES:
      garis(ax, x, g[g.policy == algo].pivot(index="nilai", columns="seed", values="skor").to_numpy(), algo)
    for nama, ls in (("Optimal", BEST), ("Risk threshold", RISK), ("Rule-based", RULE)):
      ax.plot(x, g[g.policy == nama].sort_values("nilai").skor, color=INK, lw=0.9, ls=ls, label=nama, zorder=1)
    ax.set(title=judul, xticks=x, xticklabels=[f"{v:g}" for v in (x if jenis == "sensor" else nilai)])
  axes[0].set(ylabel="Score in unseen villages", xlabel="Wrong readings (%)")
  axes[1].set(xlabel="Days of observation")
  fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, columnspacing=1.4)
  simpan(fig, "fig_robustness")


def alur():
  """Alur percobaan, dari simulator sampai penilaian."""
  fig, ax = plt.subplots(figsize=(3.5, 3.35), layout="none")
  fig.subplots_adjust(0, 0, 1, 1)
  ax.set(xlim=(0, 100), ylim=(0, 96))
  ax.axis("off")

  def kotak(x, y, w, h, judul, isi, warna="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=warna, ec=MUTED, lw=0.8))
    ax.text(x + w / 2, y + h - 3, judul, ha="center", va="top", fontsize=8, fontweight="bold")
    ax.text(x + w / 2, y + h - 8.6, isi, ha="center", va="top", fontsize=7.5, linespacing=1.25)

  def panah(a, b):
    ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 0.9, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 8})

  kotak(2, 72, 96, 22, "Villager simulator (primary data)", "one episode = one day of 24 hourly decisions\nstate: hour, enemy nearby, health, raid (and local danger rates)\naction: WORK or HIDE", "#eef3fb")
  kotak(2, 39, 45, 26, "Learning", "PPO, DQN, A2C, Q-table\n(10 training seeds)\nsettings chosen on separate\nseeds and villages", "#fdf1eb")
  kotak(53, 39, 45, 26, "References", "vanilla schedule\nrule-based, risk threshold\nexact optimal policy\n(backward induction)", "#eaf6f2")
  kotak(2, 2, 96, 30, "Exact evaluation of every policy", "reward and death rate from the transition probabilities\nfixed scenarios: base and extended\n500 unseen villages with danger inside the training range\n500 villages with danger above the training range\nsensor errors and danger estimated from observation", "#f5f5f5")
  for a, b in (((24.5, 72), (24.5, 65)), ((75.5, 72), (75.5, 65)), ((24.5, 39), (24.5, 32)), ((75.5, 39), (75.5, 32))):
    panah(a, b)
  simpan(fig, "fig_workflow")


SEMUA = {f.__name__: f for f in (alur, kurva, perilaku, umum, tahan)}
if __name__ == "__main__":
  OUT.mkdir(parents=True, exist_ok=True)
  for nama in sys.argv[1:] or SEMUA:
    SEMUA[nama]()
