# Aturan main adu di game

Ditulis 24 Desember 2026 sekitar jam 02.20, sebelum policy baru dan aturan "pulang jam 12" pernah dijalankan di game.
Yang sudah terlihat waktu ini ditulis: hasil sementara jadwal bawaan dan policy lama di dunia 101-107.

- **Kebijakan:** jadwal bawaan (`vanilla`), policy lama yang dilatih dengan bahaya asumsi (`lama`, DQN lanjutan seed 1007), aturan pulang jam 12 (`pulang12`), dan RL yang dilatih ulang dengan bahaya terukur (`baru`).
- **RL yang diadu:** algoritma dengan rata-rata reward eksak tertinggi di `hasil/terukur`, lalu seed **median**-nya (urutan ke-5 dari 10, dari reward terendah). Bukan seed terbaik.
- **Dunia:** 102-111, 10 dunia yang sama untuk semua kebijakan, 4 desa per dunia, 2 hari. Dunia 101 nggak dihitung karena ikut dipakai waktu membetulkan model. Dunia 1-8 dipakai buat mengukur bahaya, jadi juga nggak dihitung. Jumlah dunia nggak ditambah setelah hasilnya dilihat.
- **Ukuran utama:** (1) jam kerja per villager-hari, dari tick activity WORK, dan (2) kematian per villager-hari. Villager-hari dihitung kalau villager-nya masih hidup di jam 0.
- **Perbandingan utama:** RL lawan jadwal bawaan, dan pulang jam 12 lawan jadwal bawaan, untuk kedua ukuran. Koreksi Holm atas 4 uji.
- **Perbandingan tambahan:** RL lawan pulang jam 12 (dengan rentang 95%), dan RL lawan policy lama. Selisih yang nggak nyata ditulis "nggak terbukti beda", bukan "sama".
- **Uji:** selisih dihitung per desa, berpasangan di desa yang sama, lalu uji acak tanda dua arah. Rentang 95% dari bootstrap per desa.
- **Villager yang kehilangan kerja:** tetap dihitung di semua kebijakan. Jumlahnya dilaporkan, dan versi tanpa mereka jadi uji tambahan.
- **Dibuang:** cuma baris villager yang berhenti di-tick (panik >= 990, terancam >= 990, luka 0, dua jam berturut-turut atau lebih). Jumlahnya dilaporkan.

## Ramalan model

Dihitung 24 Desember 2026 jam 02.17 dengan `terukur.nilai`, cuma dari dunia 1-8, sebelum pulang12 dan RL dijalankan di game.
Rentang 95% dari 150 ulangan bootstrap per desa. Rentangnya cuma ketidakpastian taksiran model, belum termasuk kebetulan di dunia uji.

| Kebijakan | Mati per villager-hari | Jam kerja per villager-hari |
|---|---|---|
| Jadwal bawaan | 4,3% (0,5-11,1) | 6,7 (6,6-6,7) |
| Policy lama | 19,5% (14,0-25,6) | 15,5 (15,0-15,9) |
| Pulang jam 12 | 4,8% (0,9-11,9) | 11,3 (11,2-11,5) |
| RL baru (diwakili policy optimal) | 4,8% (0,8-11,9) | 11,4 (11,2-11,5) |

Ramalan RL diganti dengan tabel run yang terpilih begitu training selesai, sebelum run itu dijalankan di game.
Untuk jadwal bawaan dan policy lama ini bukan ramalan murni, karena hasil sementaranya sudah terlihat.

## Policy RL yang terpilih

Dicatat 24 Desember 2026 jam 06.53, sebelum dijalankan di game. Rata-rata reward: PPO 6,49, DQN 6,39, A2C 5,27 (optimal 6,53), jadi PPO.
Seed median (urutan ke-5 dari 10): **PPO seed 1005**. Ramalan modelnya: mati 4,8%, kerja 11,4 jam per villager-hari.
Waktu ini ditulis, data `pulang12` sudah lengkap, tapi yang dibuka cuma kolom aksinya, buat mengecek mod-nya patuh pada tabel (99,4%).

## Hasil

Ditambahkan 24 Desember 2026 setelah semua run selesai. Aturan dan ramalan di atas nggak diubah. Angkanya dari `duel.py`, lengkapnya di `hasil/paper/duel.csv` dan `duel_uji.csv`.

| Kebijakan | Jam kerja per villager-hari | Mati per villager-hari (95%) | Jumlah mati |
|---|---|---|---|
| Jadwal bawaan | 6,8 | 6,1% (3,0-9,8) | 20 dari 328 |
| Policy lama | 16,2 | 16,0% (11,8-20,9) | 50 dari 312 |
| Pulang jam 12 | 11,9 | 5,2% (2,8-8,1) | 17 dari 326 |
| RL (PPO seed 1005) | 11,8 | 7,6% (4,7-11,2) | 25 dari 327 |

- RL lawan bawaan: kerja +5,0 jam (p Holm 0,0002), mati +1,6 poin (-2,4 sampai +5,6), p Holm 0,93.
- Pulang jam 12 lawan bawaan: kerja +5,0 jam (p Holm 0,0002), mati -1,2 poin (-5,2 sampai +2,8), p Holm 0,93.
- RL lawan pulang jam 12 (tambahan): mati +2,7 poin (0,2 sampai 5,5), p = 0,061. Tabel keduanya memilih sama di semua jam-villager yang dijalani, jadi ini bukan bukti RL lebih buruk.
- RL lawan policy lama (tambahan, tanpa koreksi): mati -8,5 poin (p = 0,0014), kerja -4,4 jam.
- Mod patuh pada tabel: pulang jam 12 99,4%, RL 99,1%. Nggak ada baris yang dibuang. Villager yang kehilangan kerja: 5 (bawaan), 7 (lama), 4 (pulang jam 12), 6 (RL).
- Angka mati keempatnya masuk rentang ramalan. Jam kerjanya 0,2-0,7 jam di atas ramalan, di luar rentangnya.
- Setelah adu selesai, ketahuan dua kesalahan pembacaan data kalibrasi (label aksi jam 0, dan satu kematian yang ikut terbuang). Ramalan di atas dan RL yang diadu berasal dari versi sebelum koreksi (`hasil/terukur-versi-4`). Data adunya sendiri nggak kena.
