# Ringkasan angka skenario terukur dan skenario gabungan

Disusun 24 Desember 2026 dari CSV yang sudah final.
Semua reward dan peluang mati di sini dihitung eksak dari model taksiran. Yang hasil langsung dari game cuma bagian 8. Penalti mati -100. "Optimal" selalu berarti optimal menurut model itu.
CSV tanpa nama folder ada di `hasil/terukur-uji`. Yang diawali `semua-bahaya/` ada di `hasil/semua-bahaya`.

**Isinya dalam lima kalimat:**

1. Pulang jam 12 (satu angka saja) sudah mencapai 6,50 dari 6,53 yang mungkin, jadi hampir nggak ada sisa buat RL.
2. Cuma PPO yang memenuhi batas "setara" dengan aturan itu, dan cuma di dunia terukur. DQN, Q-table, dan A2C lebih buruk.
3. Di desa yang nggak dipakai buat latihan, RL lawan aturan masih "belum pasti".
4. Yang naik dibanding jadwal bawaan itu jam kerja, bukan keselamatan: peluang mati aturan dan semua RL lebih tinggi dari jadwal bawaan.
5. Di game, RL dan aturan nggak pernah beda pilihan. Dua-duanya menambah sekitar 5 jam kerja, sedangkan beda kematiannya belum terbukti ke arah mana pun.

## 1. Data dan bahaya yang diukur

| Angka | Artinya | Sumber |
|---|---|---|
| 3.809 jam-villager, 172 villager-hari, 105 villager, 30 desa | Jumlah data buat menaksir bahaya, setelah 145 dari 3.954 jam (8 villager) dibuang karena villager-nya kehilangan tempat kerja. | `data.csv` |
| 97,6% | Aksi acaknya berpola, hampir selalu berlawanan dengan aksi 4 jam sebelumnya, jadi sembunyi lebih dari 4 jam nyaris nggak ada di data (0,1%). | `data.csv` |
| 0,2% dan 0% per jam | Siang (jam 0-13) nyaris aman, baik kerja maupun sembunyi. | `peluang.csv` |
| 11,0% lawan 9,9% per jam | Waktu malam, villager yang baru sejam pulang kena serang hampir sesering yang tetap kerja. | `peluang.csv` |
| 4,2%, lalu 1,2% per jam | Risikonya baru turun di jam kedua di rumah dan turun jauh mulai jam ketiga, jadi yang penting itu pulang **sebelum** gelap. | `peluang.csv` |
| 46% lawan 43% per jam | Kalau musuh sudah dekat, datanya nggak bisa membedakan kerja dan sembunyi (cuma 35 dan 37 jam). | `peluang.csv` |
| 2 dari 164 jam | Dasar angka 1,2% buat sembunyi lama itu tipis sekali. | `peluang.csv` |
| 1,6% dari 1.843 jam, p = 0,69 | Rekaman jadwal bawaan di dunia 102-107 nggak bertentangan dengan 1,2% tadi. Kalau 1,6% yang dipakai, semua reward turun sekitar 1 dan urutannya tetap. | `sembunyi_lama.csv` |
| -0,29 [-0,63; 0,13] | Belum ada bukti bahwa desa yang berbahaya di malam pertama juga berbahaya di malam kedua (26 desa; 4 desa yang villager-nya habis di malam pertama nggak ikut). | `antar_malam.csv` |

## 2. Kebijakan tanpa training

| Angka | Artinya | Sumber |
|---|---|---|
| Optimal 6,53, mati 4,8%, kerja 11,4 jam | Batas atas menurut model taksiran. | `aturan.csv` |
| Pulang jam 12: 6,50, mati 4,8%, kerja 11,3 jam | Satu angka sudah cukup buat hampir menyamai optimal. | `aturan.csv` |
| Pulang jam 11 / 13 / 14: 5,67 / 6,28 / 4,44 | Salah satu jam rugi 0,2 sampai 0,8, dan jam 14 sudah rugi 2,1. | `aturan.csv` |
| Jadwal bawaan: 2,36, mati 4,3%, kerja 6,7 jam | Jadwal bawaan paling rendah peluang matinya di antara kebijakan yang bekerja, tapi jam kerjanya jauh lebih pendek. | `aturan.csv` |
| +4,13 [3,61; 4,56] | Reward pulang jam 12 pasti lebih tinggi dari jadwal bawaan. | `bootstrap_ringkas.csv` |
| +0,56 poin persen [0,19; 1,03] | Peluang mati pulang jam 12 juga lebih tinggi dari jadwal bawaan, jadi jangan ditulis lebih aman. | `bootstrap_ringkas.csv` |
| 68% jam 12, 32% jam 13 | Jam pulang terbaiknya sendiri belum pasti, bisa geser satu jam. | `bootstrap_ringkas.csv` |
| 6,50 [-0,53; 10,43] | Nilai reward-nya sangat nggak pasti karena bergantung pada peluang mati yang kecil. Yang pasti itu selisihnya. | `bootstrap_ringkas.csv` |
| Policy asumsi lama: -4,08, mati 19,5% | Policy yang optimal untuk bahaya tebakan jatuh di bawah jadwal bawaan begitu bahayanya diukur. | `aturan.csv` |
| Disusun ulang dengan penalti -100: -4,56, mati 16,7% | Penyebab jatuhnya itu bahaya tebakannya. Policy lama memang disusun dengan penalti -50, tapi disamakan ke -100 pun hasilnya tetap jatuh. | `asumsi_penalti.csv` |
| Dinilai dengan penalti -50: 5,69 (jadwal bawaan 4,51, optimal 9,31) | Policy asumsi lama kalah dari jadwal bawaan cuma kalau penaltinya -100. Di -50 dia menang dari jadwal bawaan, tapi tetap 3,6 di bawah optimal. | `asumsi_penalti.csv`, `penalti.csv` |

## 3. RL di dunia terukur (10 seed per baris)

| Reward ± SD | Mati | Jam kerja | Lawan pulang jam 12 [95%] | Artinya |
|---|---|---|---|---|
| PPO 6,49 ± 0,08 | 5,1% | 11,6 | -0,01 [-0,07; 0,05] | **Setara** dengan aturan. |
| DQN 6,39 ± 0,10 | 5,3% | 11,7 | -0,11 [-0,18; -0,04] | **Lebih buruk** dari aturan di 10 dari 10 seed. |
| Q-table 6,24 ± 0,11 | 5,8% | 12,0 | -0,26 [-0,34; -0,18] | **Lebih buruk** dari aturan di 10 dari 10 seed. |
| A2C 5,28 ± 0,73 | 7,6% | 12,9 | -1,22 [-1,75; -0,70] | **Lebih buruk** dari aturan di 10 dari 10 seed, dan paling nggak stabil (4,68 sampai 6,34). |

Sumber: `run_ringkas.csv`.

| Angka | Artinya | Sumber |
|---|---|---|
| Semua p Holm 0,003 sampai 0,031 | Urutan PPO > DQN > Q-table > A2C nyata antar seed, walaupun selisih tiga yang pertama kecil. | `run_uji.csv` |
| 8 dan 2 dari 10 | Di hari tanpa gangguan, 8 run PPO pulang jam 12 dan 2 run pulang jam 13, jadi yang dipelajari RL itu aturan satu angka tadi. | `run.csv`, kolom `hari_biasa` |
| 6/4 dan 3/7 | Pembagian yang sama buat DQN dan Q-table. | `run.csv` |
| 7 dari 10 | Tujuh run A2C kerja lagi di jam 23 waktu masih gelap. Rewardnya 4,68 sampai 5,00, sedangkan tiga run lainnya sekitar 6,3. | `run.csv` |
| 0,8 sampai 3,3 poin persen | Semua RL lebih sering mati dari jadwal bawaan (PPO paling sedikit, A2C paling banyak). | `run_ringkas.csv`, `aturan.csv` |

## 4. Latih di 15 desa, nilai di 15 desa lain

| Angka | Artinya | Sumber |
|---|---|---|
| PPO -0,04 [-0,62; 0,55] | Lawan jam pulang terbaik dari separuh desa yang sama: **belum pasti**, menang atau seri di 8 dari 10 belahan. | `belah_selisih.csv` |
| DQN -0,04 [-0,34; 0,25] | **Belum pasti**, 6 dari 10. | `belah_selisih.csv` |
| A2C -0,48 [-2,24; 1,29] | **Belum pasti**, 4 dari 10. | `belah_selisih.csv` |
| +4,02 / +4,02 / +3,59 | PPO, DQN, dan A2C tetap lebih bagus dari jadwal bawaan di desa lain, di 10 dari 10 belahan. | `belah_selisih.csv` |
| +1,0 / +0,9 / +2,0 poin persen | Peluang mati ketiganya di desa lain juga lebih tinggi dari jadwal bawaan, tapi rentangnya masih memuat nol. | `belah_selisih.csv` |
| -0,12 [-0,63; 0,39] | Policy optimal dari 15 desa nggak lebih bagus dari satu angka terbaiknya di 15 desa lain (200 belahan). Aturannya menang atau seri di 78%. | `belah_aturan_selisih.csv`, `belah_aturan.csv` |

Rentangnya lebar karena kesepuluh belahan memakai 30 desa yang sama, jadi ragamnya dikoreksi. Tanpa koreksi pun nggak ada yang masuk batas ±0,1.

## 5. Penalti mati

| Penalti | Jam pulang terbaik | Reward aturan itu / optimal | Mati aturan itu / optimal | Artinya |
|---|---|---|---|---|
| -25 | 14 | 11,02 / 11,55 | 8,8% / 29,2% | Kalau mati dianggap murah, policy optimalnya membiarkan hampir sepertiga villager mati tiap hari. |
| -50 | 13 | 9,28 / 9,31 | 6,0% / 6,0% | Jam 13 yang terbaik, bukan jam 12. |
| -100 | 12 | 6,50 / 6,53 | 4,8% / 4,8% | Yang dipakai di naskah. |
| -200 | 12 | 1,65 / 1,69 | 4,8% / 4,8% | Penalti yang lebih besar nggak mengubah jamnya lagi. |

Sumber: `penalti.csv`. Jadi jam pulang itu akibat dari pilihan penalti, bukan sifat Minecraft.

## 6. Syarat training (ablasi, 10 seed)

| Yang diubah | Reward | p Holm | Artinya |
|---|---|---|---|
| PPO, jam sebagai satu angka | 6,31 (dari 6,49) | 0,002 | Kode jam terbukti menolong PPO. |
| DQN, reward nggak diskalakan | -18,66 (dari 6,39) | 0,001 | Tanpa skala, kesepuluh run DQN kerja terus. |
| A2C, tanpa bonus entropi | 6,33 (dari 5,28) | 0,13 | Bonus entropi yang dipilih di skenario lama **nggak terbukti menolong** di sini, malah rata-ratanya lebih rendah. |
| A2C, jam sebagai satu angka | 6,11 (dari 5,28) | 0,34 | Kode jam **nggak terbukti menolong** A2C di sini. |

Sumber: `run_ringkas.csv`, `run_uji.csv`. Tiap versi nggak dituning ulang.

## 7. Semua bahaya digabung

| Angka | Artinya | Sumber |
|---|---|---|
| Dunia alami: optimal 4,39, aturan + kejadian besar 4,36, PPO 4,37 ± 0,01 | PPO unggul 0,012 dari aturan di 10 dari 10 seed, tapi sekecil itu nggak ada artinya secara praktis. | `semua-bahaya/frekuensi_ringkas.csv` |
| Dunia alami: A2C 4,26 ± 0,26 dan DQN 4,26 ± 0,08 | Dua-duanya rata-rata 0,1 di bawah aturan. DQN kalah di 10 dari 10 seed, A2C di 3 dari 10. | sama |
| Dunia alami: mati 6,9% (aturan dan PPO) lawan 6,5% (jadwal bawaan) | Di sini juga reward yang naik, bukan keselamatan. | sama |
| Dunia latih: aturan -12,86, PPO -12,87, A2C -12,95, DQN -13,10 | Kalau kejadiannya sering, nggak ada RL yang rata-ratanya di atas aturan. | sama |
| +0,020 sampai -0,013 | Keunggulan PPO menyusut dan berbalik begitu kejadiannya makin sering, jadi hasilnya bergantung pada frekuensi yang dipilih penulis. | sama |
| 6,6 poin persen lawan 7,4 | Meramal kematian di separuh desa yang lain, model meleset 6,6, sedangkan angka mentah dari separuh desa pertama meleset 7,4. Modelnya cuma sedikit lebih baik. | `semua-bahaya/model_desa_lain.csv` (rata-rata selisih mutlak, 600 baris) |
| 4,39 turun ke 1,20 | Nilai optimal kalau husk siang datang sesering batas atasnya (0,78 per hari). Batas itu cuma dari 2 hari-desa gurun, jadi ini analisis kepekaan saja. | `semua-bahaya/husk_siang.csv` |

## 8. Adu di dalam game (10 dunia baru, 38-39 desa, 2 hari)

| Kebijakan | Jam kerja [95%] | Mati per villager-hari [95%] | Ramalan model: jam kerja, mati |
|---|---|---|---|
| Jadwal bawaan | 6,8 [6,7; 7,0] | 6,1% [3,0; 9,8] (20 dari 328) | 6,7 dan 4,3% |
| Pulang jam 12 | 11,9 [11,8; 12,0] | 5,2% [2,8; 8,1] (17 dari 326) | 11,3 dan 4,8% |
| RL (PPO seed 1005, seed median) | 11,8 [11,6; 12,0] | 7,6% [4,7; 11,2] (25 dari 327) | 11,4 dan 4,8% |
| Policy asumsi lama | 16,2 [15,8; 16,5] | 16,0% [11,8; 20,9] (50 dari 312) | 15,5 dan 19,5% |

Sumber: `hasil/paper/duel.csv`, ramalannya dari `hasil/ukur-game/PROTOKOL.md`.

| Angka | Artinya | Sumber |
|---|---|---|
| +5,04 [4,89; 5,19] dan +4,97 [4,81; 5,10] jam, p Holm 0,0002 | Aturan dan RL sama-sama terbukti menambah jam kerja dibanding jadwal bawaan. | `hasil/paper/duel_uji.csv` |
| -1,2 [-5,2; 2,8] dan +1,5 [-2,4; 5,6] poin persen, p Holm 0,93 | Beda kematian aturan dan RL dari jadwal bawaan **belum terbukti**. Rentangnya terlalu lebar buat bilang sama amannya. | sama |
| +2,0 dan +2,6 poin persen kalau tiap desa bobotnya sama | Tanda selisih aturan berbalik karena desa yang cuma punya 1-2 villager-hari. Tetap nggak nyata (p 0,64 dan 0,30). | `duel_bobot.csv` |
| RL lawan aturan: +2,7 poin persen [0,2; 5,5], p = 0,061; jam kerja p = 0,53 | Rentang dan p-nya nggak sejalan, jadi dua-duanya ditulis. Dengan bobot sama per desa selisihnya +0,7 (p = 0,85). | `hasil/paper/duel_uji.csv`, `duel_bobot.csv` |
| 0 dari 15.474 jam-villager | Di semua keadaan yang ditemui, RL dan aturan memilih aktivitas yang sama. Jadi selisih 2,7 poin tadi pasti kebetulan, bukan karena policy-nya. | `duel_pilihan.csv` |
| RL lawan policy asumsi lama: -8,5 poin persen [-13,6; -3,9], p = 0,001, kerja 4,4 jam lebih pendek | Policy dari bahaya tebakan memang lebih mematikan di game. Ini uji tambahan, tanpa koreksi Holm. | `hasil/paper/duel_uji.csv` |
| Jam kerja 0,2 sampai 0,7 di atas ramalan | Keempatnya di luar rentang ramalan, sedangkan angka matinya masuk semua. Ramalan buat jadwal bawaan dan policy lama bukan ramalan murni. | `hasil/paper/duel.csv`, `PROTOKOL.md` |

**Salah label di jam pertama rekaman.** Alat ukurnya menulis WORK buat ke-105 villager di jam pertama, karena pilihannya belum ada waktu barisnya dibuka. Padahal 45 di antaranya dapat HIDE dan cuma kerja paling lama 21 dari 1.000 tick.

| Angka | Artinya | Sumber |
|---|---|---|
| Porsi kerja siang 0,95, harusnya 0,99 | Ini penyebab utama jam kerja di game ada di atas ramalan. Setelah dibetulkan, selisihnya paling besar 0,3 jam. | `salah_label_ringkas.csv`, `salah_label.csv` |
| Optimal 6,91, pulang jam 12 6,87, jam 13 6,68, jadwal bawaan 2,58 | Semua reward naik 0,2 sampai 0,4, dan jam 12 tetap yang terbaik. | `salah_label.csv` |
| PPO -0,00 [-0,05; 0,05], DQN -0,10, Q-table -0,24, A2C -1,19 | Putusan lawan aturan nggak ada yang berubah: cuma PPO yang setara. RL-nya dinilai ulang saja, **nggak dilatih ulang**. | `salah_label_ringkas.csv` |

## 9. Riwayat model dan skenario lama

| Angka | Artinya | Sumber |
|---|---|---|
| Optimal -9,71, lalu 5,47, 6,00, dan 6,53 | Model dibetulkan tiga kali setelah datanya dilihat: jam di rumah ikut dihitung, data dibersihkan, dan penaksir luka dibetulkan. | `riwayat.csv` |
| 4,12 lawan 3,82 | Di skenario lanjutan yang lama, aturan yang juga sembunyi jam 13-17 hampir menyamai RL (4,06 sampai 4,13) dan optimal (4,14), jadi kemenangan RL yang dulu datang dari aturan pembanding yang nggak melihat jam. | `aturan_lama.csv` |
| 3,63 | Kalau aturan itu sembunyi sepanjang malam (jam 13-22), hasilnya malah turun. Jam 13-17 baru ketahuan setelah melihat policy optimal. | `aturan_lama.csv` |

## 10. Yang gampang salah dibaca

- Bootstrap dan belah desa cuma menghitung ketidakpastian taksiran, bukan kesalahan bentuk modelnya.
- "Pulang jam 12" dipilih dari data yang sama dengan modelnya. Aturan kejadian besar disusun setelah melihat data kejadiannya.
- Seed 1000-1009 di dunia terukur sama dengan seed run akhir putaran tuning pertama di skenario lama. Seed belah desa (3000-3009) baru.
- Kepungan mungkin terhitung dua kali sebagian, karena bisa juga muncul di rekaman malam biasa.
- Health villager dianggap pulih tiap pagi, jadi biaya luka yang terbawa ke hari berikutnya nggak dihitung.
