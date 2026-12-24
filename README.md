# Evaluating Reinforcement Learning for Villager NPC Behavior in Minecraft Under Measured Danger

Code, recordings, and trained policies for the paper of the same name.

Every in-game hour, a policy picks one of two activities for a Minecraft villager: WORK at its job site or HIDE at home. We measured how dangerous both are inside the game (Java Edition 1.21.11), estimated a Markov decision process from the recordings, and solved it exactly. PPO, DQN, A2C, and tabular Q-learning were trained in this model and compared with simple rules. One PPO agent and the best rule were then tested in ten new game worlds.

Going home 12 hours after sunrise earns 6.86 of the 6.88 reward per day that are possible in the model. For single days in this model, PPO (6.85) and DQN (6.81) match this rule but do not beat it.

File names, column names, and comments are in Indonesian. The tables below translate what you need.

## Quick start

Tested with Python 3.13 and 3.14. You do not need Minecraft, because the recordings are included.

```
python -m venv .venv
.venv\Scripts\activate             # Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt    # the tested versions are listed in the file
python terukur.py
```

| Command | Result |
|---|---|
| `python terukur.py` | Danger estimated from the recordings, the optimal policy, and the rules |
| `python terukur_uji.py cek` | Checks the data, the exact solver, and the simulator against each other |
| `python terukur_uji.py data tabel game` | Rebuilds most tables of the measured world from the recordings and the stored runs |
| `python duel.py` | Tables and tests for the ten new worlds |
| `python bahaya.py` | What can hurt a villager, and which policy helps against each event |
| `python semua_bahaya.py` | The combined model with rare events |
| `python -m hasil.revisi.gambar_revisi` | The four figures |
| `python terukur.py --latih --jobs 3` | Trains PPO, DQN, and A2C with ten seeds each |

The commands write to the files that are stored here, so `git diff` shows whether your results differ (PDF files always do, because they contain a date). Training skips runs that already exist. To train from scratch, move `hasil/terukur` away first.

## Where the numbers come from

Files without a folder are in `hasil/terukur-uji`. Every CSV file there is made by `terukur_uji.py`. The file `ringkasan.md` lists each number with its source (in Indonesian).

| Paper | Files |
|---|---|
| Table II, Fig. 1 | `peluang.csv`, `kena_per_jam.csv` |
| Table III | `riwayat.csv`; runs of version 1 in `hasil/terukur-tanpa-rumah`, version 2 in `hasil/terukur-belum-bersih`, version 4 in `hasil/terukur-versi-4`, version 5 in `hasil/terukur` |
| Table IV | `PARAMS` in `train.py`; tuning logs in `hasil/tuning.jsonl`, `hasil/putaran-1`, and `hasil/putaran-2` |
| Table V | `aturan.csv`, `run_ringkas.csv`, `putaran2.csv` |
| Fig. 2 | Learning curves in `hasil/terukur/*.json` |
| Section IV-B, Table VI | `bootstrap_ringkas.csv`, `ketidakpastian_rl.csv`, `bentuk_malam.csv`, `belah*.csv` |
| Section IV-C, Fig. 3 | `penalti.csv`, `seminggu.csv` |
| Sections III-D and IV-D, Table VII | `hasil/bahaya`; `frekuensi_ringkas.csv`, `model_desa_lain.csv`, and `husk_siang.csv` in `hasil/semua-bahaya` |
| Section IV-E | `run_uji.csv`, `putaran2_run.csv`, `huber.csv` |
| Section IV-F, Fig. 4 | `hasil/paper/duel.csv`, `hasil/paper/duel_uji.csv`, `duel_*.csv`; protocol and predictions in `hasil/ukur-game/PROTOKOL.md` |
| Section IV-G | Scenarios in `villager.py`, runs in `hasil/final` (made by `train.py`), `aturan_lama.csv` |

## Recordings

`hasil/ukur-game/*.csv` has one row per villager and game hour (50 seconds). Worlds 1 to 8 were used to estimate the danger and worlds 102 to 111 for the test; world 101 is not counted, because we saw it while correcting the model. Load the files with `terukur.muat()`. In the random-activity files, it corrects the activity of hour 0, which was logged before it was drawn, and removes villagers that lost their job site, because the log kept their last activity.

| Column | Meaning |
|---|---|
| `mode` | Policy: `acak` random activities (used to estimate the danger), `vanilla` built-in schedule, `pulang12` home at 12, `baru` PPO, `lama` optimal policy for assumed dangers |
| `seed`, `desa`, `villager`, `hari`, `jam` | World seed, village, villager, day, hour (0 = sunrise) |
| `musuh`, `health`, `raid` | At the start of the hour: enemy detected, health (at most 20), raid |
| `aksi` | Assigned activity: 0 = WORK, 1 = HIDE |
| `tick` | Game ticks recorded (at most 1,000) |
| `kerja`, `dekat` | Ticks with the work activity running, and those of them within 5 blocks of the job site |
| `panik`, `terancam` | Ticks in panic, and ticks with a hostile creature detected |
| `luka`, `oleh` | Damage taken (without the fatal blow) and its last source |
| `health_akhir`, `musuh_akhir` | Health and enemy flag at the end of the hour |
| `mati` | Cause of death, empty if alive |

`hasil/bahaya` holds the tests of other dangers. Load `kejadian_*.csv` (events in 20 villages), `badai_*.csv` (thunderstorms), and `ekstrem_*.csv` (villages next to caves and ravines) with `bahaya.muat()`. They have the columns above and `bahaya`, the event: `patroli` patrol, `raid`, `husk`, `zombi` zombies at dusk, `kepung` siege, `zoglin`, `warden`, `wither`, `badai` storm. In `kejadian_*.csv`, `mode` is `kerja` (always work), `dekat` (hide when an enemy is near), `alarm` (hide while the event lasts), or `rumah` (at home from the start), and `hari` is the number of the event. `saring.csv` lists every mob and block that we placed next to a villager.

## Trained policies

Each run in `hasil/terukur` has a Stable-Baselines3 model (`.zip`) and a `.json` file with its exact `reward` per day, probability of dying (`mati`), hours of work (`jam_kerja`), learning curve (`kurva`), and chosen activity in every state (`tabel`: hour, hours at home, enemy near, health level from 1 to 7, activity). The other folders are similar. `hasil/terukur-versi-4/PPO_1005` is the policy that was tested in the game.

## Recording again

This needs Windows, Git Bash, and Java 21. The scripts look for Java in `~/.gradle/jdks`, so change that path if yours is elsewhere. Gradle downloads Minecraft and Fabric; this repository contains no game files.

- `mod/` runs a trained policy in the game, as a demo. `gradlew runClient` starts it and `gradlew build` tests it.
- `hasil/ukur-game/alat` made the recordings: `bash antre.sh kalibrasi.txt`.
- `hasil/bahaya/alat` made the tests of other dangers. Run `gradlew build` in `mod/` once, then `bangun.sh` and `jalan.sh`.

The first lines of each script explain its options.

## License

The code, the recordings, and the trained policies are under the [MIT License](LICENSE). The Gradle wrapper in `mod/` has its own license (Apache 2.0).

This is not an official Minecraft product and has no connection to Mojang or Microsoft.
