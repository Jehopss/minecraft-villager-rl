"""Ekspor satu policy dari hasil/final ke ONNX buat mod Minecraft di folder mod/.

  python ekspor.py                       # DQN_lanjutan_1007
  python ekspor.py PPO_lanjutan_1008     # policy lain, habis itu mod-nya di-build ulang

Bawaannya DQN seed 1007: reward-nya paling tinggi, dan satu-satunya run yang sama dengan policy optimal di semua kondisi.

Input `obs` persis observasi skenario lanjutan: [jam/24, musuh, health, raid]. Output `aksi`: 0 = WORK, 1 = HIDE.
Tabel keputusannya ikut disimpan, dan tes di mod/ ngecek ONNX di dalam game milih aksi yang sama persis.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from onnx.reference import ReferenceEvaluator

from train import ALGOS


class Aksi(torch.nn.Module):
  def __init__(self, policy):
    super().__init__()
    self.policy = policy

  def forward(self, obs):
    return self.policy._predict(obs, deterministic=True)


name = sys.argv[1] if len(sys.argv) > 1 else "DQN_lanjutan_1007"
assert "_lanjutan_" in name, "mod-nya butuh policy skenario lanjutan (ada raid di observasinya)"
run, out = Path("hasil/final") / name, Path("mod/src/main/resources/villagerrl/policy.onnx")
model = ALGOS[name.split("_")[0]].load(run, device="cpu")
torch.onnx.export(Aksi(model.policy).eval(), (torch.zeros(1, 4),), out, input_names=["obs"], output_names=["aksi"],
                  dynamo=True, external_data=False, verbose=False)

# Acuannya tabel yang dicatat waktu training, jadi yang masuk mod pasti policy yang angkanya ada di paper.
table = json.loads(run.with_suffix(".json").read_text())["tabel"]
onnx = ReferenceEvaluator(str(out))
for hour, enemy, health, raid, action in table:
  obs = np.array([[hour / 24, enemy, health, raid]], np.float32)
  assert onnx.run(None, {"obs": obs})[0].item() == action, (hour, enemy, health, raid)
csv = Path("mod/src/gametest/resources/keputusan.csv")
csv.write_text("".join(",".join(map(str, row)) + "\n" for row in table), newline="\n")
print(f"{name}: {out.stat().st_size / 1024:.0f} KB, {len(table)} keputusan cocok dengan hasil training")
