"""Gambar buat naskah_revisi.md, lebar satu kolom IEEE (3,38 inci). Gayanya dari gambar.py, angkanya dari hasil/terukur-uji, hasil/terukur, dan hasil/paper/duel.csv.

  python -m hasil.revisi.gambar_revisi      # dari folder proyek
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from gambar import BEST, INK, MUTED, RISK, RULE, STYLE, plt
from terukur import SEEDS

UJI, OUT, LEBAR, MALAM = Path("hasil/terukur-uji"), Path("hasil/revisi"), 3.38, "#f0f0f0"
aturan = pd.read_csv(UJI / "aturan.csv").set_index("kebijakan").reward


def simpan(fig, nama):
  for jenis in ("png", "pdf"):
    fig.savefig(OUT / f"{nama}.{jenis}")
  plt.close(fig)


def bahaya():
  """Atas: jadwal bawaan dan aturan pulang jam 12. Bawah: peluang kena serang per jam menurut aksi dan lama di rumah."""
  fig, (a, b) = plt.subplots(2, 1, figsize=(LEBAR, 2.3), sharex=True, height_ratios=(1, 3.4))
  for ax in (a, b):
    ax.axvspan(13.5, 23.5, color=MALAM, lw=0, zorder=0)
  for y, (nama, blok) in enumerate((("Home at 12", ((0, 12, "WORK"), (12, 12, "HIDE"))), ("Built-in", ((0, 2, "free"), (2, 7, "work"), (9, 3, "gather"), (12, 12, "home"))))):
    for mulai, lama, isi in blok:
      kerja = isi.upper() == "WORK"
      a.barh(y, lama, left=mulai - 0.5, height=0.62, color=MUTED if kerja else "white", ec=MUTED, lw=0.7)
      a.text(mulai - 0.5 + lama / 2, y - 0.02, isi, ha="center", va="center", fontsize=7, color="white" if kerja else INK)
  a.set(yticks=(0, 1), yticklabels=("Home at 12", "Built-in"), ylim=(-0.5, 1.5))
  a.grid(False)
  a.tick_params(length=0)
  a.spines[["left", "bottom"]].set_visible(False)
  t = pd.read_csv(UJI / "kena_per_jam.csv")
  for aksi, nama, gaya in (("WORK", "WORK", dict(color=INK, ls=BEST, marker="o")),
                           ("HIDE, jam pertama", "HIDE, first hour", dict(color=MUTED, ls=RISK, marker="s", mfc="white", mec=MUTED, mew=0.9)),
                           ("HIDE, jam kedua dan seterusnya", "HIDE, later hours", dict(color=MUTED, ls=RULE, marker="^"))):
    x = t[t.aksi == aksi]
    b.plot(x.jam, x.kena * 100, label=nama, lw=1.2, **gaya)
  b.text(22, 22.5, "night", ha="center", va="center", color=MUTED, fontsize=7.5)
  b.set(xlim=(-0.5, 23.5), ylim=(-0.8, 26.5), xticks=(0, 3, 6, 9, 12, 15, 18, 21, 23), xlabel="Hour of the day (0 = sunrise)", ylabel="Hit within the hour (%)")
  b.legend(loc="upper left", borderpad=0.2, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
  simpan(fig, "fig_danger")


def kurva():
  """Kurva belajar sebagai jarak ke optimal, skala log, karena aturan dan optimal cuma beda 0,02. Garis tipis = satu seed."""
  fig, axes = plt.subplots(1, 3, figsize=(LEBAR, 2.0), sharey=True)
  for ax, algo, huruf in zip(axes, ("PPO", "DQN", "A2C"), "abc"):
    k = np.array([json.loads(Path(f"hasil/terukur/{algo}_{s}.json").read_text())["kurva"] for s in SEEDS])
    x, jarak = k[0, :, 0] / 1e6, aturan["optimal"] - k[:, :, 1]
    ax.plot(x, np.maximum(jarak, 0.01).T, color=STYLE[algo][0], lw=0.5, alpha=0.45)
    ax.plot(x, np.maximum(jarak.mean(0), 0.01), color=STYLE[algo][0], lw=1.8)
    for kunci, ls in (("vanilla", BEST), ("pulang jam 13", RISK), ("pulang jam 12", RULE)):
      ax.axhline(aturan["optimal"] - aturan[kunci], color=INK, lw=0.9, ls=ls)
    ax.set(title=f"({huruf}) {algo}", yscale="log", ylim=(0.0085, 15), xlim=(0, 1.02), xticks=(0, 0.5, 1), xticklabels=("0", "0.5", "1"), yticks=(0.01, 0.1, 1, 10), yticklabels=("0.01", "0.1", "1", "10"))
    ax.minorticks_off()
  axes[0].set(ylabel="Reward below the optimum")
  axes[1].set(xlabel="Training steps (millions)")
  fig.legend([plt.Line2D([], [], color=INK, lw=0.9, ls=x) for x in (BEST, RISK, RULE)], ["Built-in", "Home at 13", "Home at 12"], loc="outside lower center", ncols=3, columnspacing=1.4)
  simpan(fig, "fig_learning")


def penalti():
  """Sapuan penalti mati: reward dan kematian. Angka di titik = jam pulang yang terbaik."""
  t = pd.read_csv(UJI / "penalti.csv")
  fig, axes = plt.subplots(1, 2, figsize=(LEBAR, 1.85))
  x = np.arange(4)
  terbaik = t[t.kebijakan.str.startswith("jam pulang")]
  for ax, kolom, kali in zip(axes, ("reward", "mati"), (1, 100)):
    for nama, g, gaya in (("Optimum", t[t.kebijakan == "optimal"], dict(color=INK, ls=BEST, marker="o")),
                          ("Best home hour", terbaik, dict(color=MUTED, ls=RISK, marker="s", mfc="white", mec=MUTED, mew=0.9)),
                          ("Built-in", t[t.kebijakan == "vanilla"], dict(color=MUTED, ls=RULE, marker="^"))):
      ax.plot(x, g[kolom] * kali, label=nama, lw=1.2, **gaya)
    ax.set(xticks=x, xticklabels=("25", "50", "100", "200"), xlabel="Death penalty", xlim=(-0.3, 3.6))
  for i, (r, n) in enumerate(zip(terbaik.reward, terbaik.kebijakan.str.extract(r"\((\d+)\)")[0])):
    axes[0].annotate(n, (i, r), (4, 2), textcoords="offset points", fontsize=7.5)
  axes[0].set(title="(a) Reward per day", ylim=(-3, 13))
  axes[1].set(title="(b) Deaths per day (%)", yscale="log", ylim=(3.6, 36), yticks=(4, 8, 16, 32), yticklabels=("4", "8", "16", "32"))
  axes[1].minorticks_off()
  fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, columnspacing=1.2, handletextpad=0.5)
  simpan(fig, "fig_penalty")


def adu():
  """Ramalan model (tabel di PROTOKOL.md) lawan hasil di game, rentang 95%."""
  pola = r"^\| ([^|]+?) \| ([\d,]+)% \(([\d,]+)-([\d,]+)\) \| ([\d,]+) \(([\d,]+)-([\d,]+)\) \|$"
  ramalan = {n: [float(x.replace(",", ".")) for x in isi] for n, *isi in re.findall(pola, Path("hasil/ukur-game/PROTOKOL.md").read_text(encoding="utf-8"), re.M)}
  hasil = pd.read_csv("hasil/paper/duel.csv").set_index("kebijakan")
  fig, axes = plt.subplots(1, 2, figsize=(LEBAR, 1.8), sharey=True)
  baris = (("Built-in", "Jadwal bawaan", "vanilla"), ("Home at 12", "Pulang jam 12", "pulang12"), ("RL (PPO)", "RL baru (diwakili policy optimal)", "baru"), ("Assumed\ndanger", "Policy lama", "lama"))
  for ax, kolom, kali, j in zip(axes, ("mati", "kerja"), (100, 1), (0, 3)):
    for y, (_, r, h) in enumerate(baris):
      for dy, (x, bawah, atas), nama, gaya in ((-0.2, ramalan[r][j:j + 3], "Predicted", dict(color=MUTED, marker="s", mfc="white")), (0.2, hasil.loc[h, [kolom, f"{kolom}_bawah", f"{kolom}_atas"]] * kali, "Observed", dict(color=INK, marker="o"))):
        ax.errorbar(x, y + dy, xerr=[[x - bawah], [atas - x]], lw=1.1, ms=3.6, mew=0.9, label=nama if y == 0 else None, **gaya)
        ax.annotate(f"{x:.1f}", (max(atas, x), y + dy), (5, 0), textcoords="offset points", va="center", fontsize=7)
  axes[0].set(title="(a) Deaths (%)", xlim=(0, 31), xticks=(0, 10, 20, 30), yticks=range(4), yticklabels=[n for n, *_ in baris], ylim=(3.55, -0.55))
  axes[1].set(title="(b) Hours of work", xlim=(5, 19), xticks=(6, 9, 12, 15, 18))
  for ax in axes:
    ax.grid(False)   # angkanya sudah ditulis di sebelah titik
    ax.tick_params(axis="y", length=0)
  fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, columnspacing=1.6)
  simpan(fig, "fig_test")


if __name__ == "__main__":
  bahaya()
  kurva()
  penalti()
  adu()
