# Ringkasan angka skenario terukur dan skenario gabungan

Disusun 24 Desember 2026 dari CSV yang sudah final. Semuanya memakai **model versi 5**: dua kesalahan data di bagian 2 sudah dibetulkan, lalu semua RL dilatih ulang dari nol. Versi 4, lengkap dengan kode, naskah, dan RL yang diadu di game, disimpan di `hasil/terukur-versi-4`.
Semua reward dan peluang mati di sini dihitung eksak dari model taksiran. Yang hasil langsung dari game cuma bagian 10. Penalti mati -100. "Optimal" selalu berarti optimal menurut model itu.
CSV tanpa nama folder ada di `hasil/terukur-uji`. Yang diawali `semua-bahaya/` ada di `hasil/semua-bahaya`.

**Isinya dalam lima kalimat:**

1. Pulang jam 12 (satu angka saja) sudah mencapai 6,86 dari 6,88 yang mungkin, jadi hampir nggak ada sisa buat RL.
2. PPO dan DQN memenuhi batas "setara" dengan aturan itu di dua set seed, tapi cuma buat satu hari dan di satu model taksiran. Nggak ada yang melewatinya. A2C lebih buruk, dan Q-table baru sampai ke level DQN dengan 10 juta step.
3. Di desa yang nggak dipakai buat latihan, RL lawan aturan masih "belum pasti". Begitu juga kalau bahayanya ikut ditaksir ulang.
4. Yang naik dibanding jadwal bawaan itu jam kerja, bukan keselamatan: peluang mati aturan dan semua RL lebih tinggi dari jadwal bawaan.
5. Di game, RL dan aturan nggak pernah beda pilihan. Dua-duanya menambah sekitar 5 jam kerja, sedangkan beda kematiannya belum terbukti ke arah mana pun.

## 1. Data dan bahaya yang diukur

| Angka | Artinya | Sumber |
|---|---|---|
| 3.810 jam-villager, 172 villager-hari, 105 villager, 30 desa | Jumlah data buat menaksir bahaya, setelah 144 dari 3.954 jam (3,6%, 7 villager) dibuang karena villager-nya kehilangan tempat kerja. | `data.csv` |
| 54 kematian, 152 kali kena serang malam | Taksiran bahayanya bergantung pada kejadian yang sedikit. Zombie penyebab 124 dari 152 serangan itu. | `data.csv` |
| 97,5% | Aksi acaknya berpola, hampir selalu berlawanan dengan aksi 4 jam sebelumnya, jadi sembunyi lebih dari 4 jam nyaris nggak ada di data (0,1%). | `data.csv` |
| 0,3% dan 0% per jam | Siang (jam 0-13) nyaris aman, baik kerja (3 dari 1.178 jam) maupun sembunyi (0 dari 1.196 jam). | `peluang.csv` |
| 3 dari 1.062 jam (0,3%) | Jam 9-11 di jadwal bawaan, waktu villager berkumpul di luar, nggak bebas serangan: satu kena zombie dan dua jatuh. Model memperlakukannya sebagai sembunyi, jadi sedikit menguntungkan jadwal bawaan. | rekaman `hasil/ukur-game/vanilla_*.csv` |
| 0,79 dari tiap jam kerja siang | Waktu villager di dalam 5 blok dari tempat kerjanya. Porsi 0,99 yang dipakai model itu lama aktivitas kerjanya aktif, termasuk jalan ke sana. | rekaman `hasil/ukur-game`, kolom `dekat` |
| 11,0% lawan 9,9% per jam | Waktu malam, villager yang baru sejam pulang kena serang hampir sesering yang tetap kerja. | `peluang.csv` |
| 4,2%, lalu 1,2% per jam | Risikonya baru turun di jam kedua di rumah dan turun jauh mulai jam ketiga, jadi yang penting itu pulang **sebelum** gelap. | `peluang.csv` |
| 47% lawan 43% per jam | Kalau musuh sudah dekat, datanya nggak bisa membedakan kerja dan sembunyi (cuma 36 dan 37 jam). | `peluang.csv` |
| 2 dari 164 jam | Dasar angka 1,2% buat sembunyi lama itu tipis sekali. | `peluang.csv` |
| 1,9% [1,4; 2,5], 119 dari 6.192 jam | Di adu, villager yang sudah dua jam atau lebih di rumah waktu malam kena lebih sering dari 1,2% tadi. Kalau 1,9% yang dipakai: optimal 4,84, jam 12 4,80, jam 13 4,81, jadwal bawaan 0,51. Jadi tingkat reward-nya mungkin ketinggian dan jam 12 seri dengan jam 13, tapi selisih aturan dari jadwal bawaan tetap 4,29. Modelnya nggak ditaksir ulang, karena ini data uji. | `sembunyi_lama_adu.csv` |
| 1,6% [0,8; 2,5] dari 1.843 jam, p = 0,68 | Pemeriksaan sebelumnya, dari rekaman jadwal bawaan di dunia 102-107. Nggak dipakai lagi di naskah. | `sembunyi_lama.csv` |
| -0,30 [-0,64; 0,10], p = 0,13 | Belum ada bukti bahwa desa yang berbahaya di malam pertama juga berbahaya di malam kedua (26 desa; 4 desa yang villager-nya habis di malam pertama nggak ikut). | `antar_malam.csv` |

## 2. Dua kesalahan data yang sudah dibetulkan

Dua-duanya ketahuan **setelah** hasil adu di game keluar.

| Kesalahan | Isinya | Cara membetulkannya |
|---|---|---|
| Label jam 0 | Alat ukurnya menulis baris jam 0 sebelum aksi jam itu diundi, jadi yang tercatat aksi sebelumnya. 47 dari 175 label salah: 45 dari 105 di hari pertama dan 2 dari 70 di hari kedua. | Labelnya dihitung ulang dari seed undiannya (`label_jam0()` di `terukur.py`). Hasilnya cocok dengan kerja yang tercatat di 175 dari 175 baris. |
| Satu kematian ikut terbuang | Villager yang mati di awal jam kerja, sebelum sempat kerja, dikira kehilangan tempat kerja. | Kematiannya dimasukkan lagi. Kasus yang sama juga ada satu di data badai dan satu di data desa ekstrem. |

| Akibatnya | Versi 4 | Versi 5 | Sumber |
|---|---|---|---|
| Porsi kerja di jam siang | 0,95 | 0,99 | `riwayat.csv` |
| Reward optimal / pulang jam 12 / jadwal bawaan | 6,53 / 6,50 / 2,36 | 6,88 / 6,86 / 2,56 | `riwayat.csv` |
| DQN lawan aturan, seed 1000-1009 | -0,11 [-0,18; -0,04], lebih buruk | -0,04 [-0,05; -0,03], setara | `run_ringkas.csv`, `hasil/terukur-versi-4/uji/run_ringkas.csv` |

Putusan utama yang berubah cuma DQN itu, dan jam pulang terbaiknya tetap 12. Satu perubahan lain: di dunia dengan pemain, PPO nggak lagi sedikit di atas aturan di semua run (bagian 9). A2C tanpa bonus entropi bisa ambruk di dua versi itu (bagian 7).

## 3. Kebijakan tanpa training

| Angka | Artinya | Sumber |
|---|---|---|
| Optimal 6,88, mati 4,9%, kerja 11,8 jam | Batas atas menurut model taksiran. | `aturan.csv` |
| Pulang jam 12: 6,86, mati 4,9%, kerja 11,8 jam | Satu angka sudah cukup buat hampir menyamai optimal. | `aturan.csv` |
| Pulang jam 11 / 13 / 14: 6,00 / 6,67 / 4,86 | Salah satu jam rugi 0,2 sampai 0,9, dan jam 14 sudah rugi 2,0. | `aturan.csv` |
| Jam 13 dibanding jam 12: +0,97 jam kerja, +1,16 poin persen mati | Jam 12 cuma menang kalau satu kematian lebih mahal dari sekitar 84 jam kerja. Penalti 100 dekat ke batas itu. Risiko di rumah baru turun mulai jam ketiga, dan malam mulai jam 14, jadi pulangnya harus dua jam sebelumnya. | `aturan.csv`, `peluang.csv` |
| Jam terbaik 12, 13, 13, atau 14 | Kalau bahaya malam boleh beda antar jam (dua paruh, tiga blok, jendela 5 jam, jendela 3 jam), jam pulang terbaiknya bergeser, dan jam 12 rugi 0,02 sampai 1,07 dari optimal. Aturan satu angka terbaiknya tetap cuma 0,02 di bawah optimal di keempatnya. Jadi "satu angka cukup" kuat, "jam 12" nggak. Dihitung setelah hasil lain dilihat. | `bentuk_malam.csv` |
| Jadwal bawaan: 2,56, mati 4,3%, kerja 6,9 jam | Jadwal bawaan paling rendah peluang matinya di antara kebijakan yang bekerja, tapi jam kerjanya jauh lebih pendek. | `aturan.csv` |
| +4,29 [3,74; 4,73] | Reward pulang jam 12 jelas lebih tinggi dari jadwal bawaan. | `bootstrap_ringkas.csv` |
| +0,57 poin persen [0,19; 1,07] | Peluang mati pulang jam 12 juga lebih tinggi dari jadwal bawaan, jadi jangan ditulis lebih aman. | `bootstrap_ringkas.csv` |
| 66% jam 12, 34% jam 13 | Jam pulang terbaiknya sendiri belum pasti, bisa geser satu jam. | `bootstrap_ringkas.csv` |
| 6,86 [-0,19; 10,83] | Nilai reward-nya sangat nggak pasti karena bergantung pada peluang mati yang kecil. Selisihnya jauh lebih pasti. | `bootstrap_ringkas.csv` |
| Policy asumsi lama: -3,76, mati 19,7% | Policy yang optimal untuk bahaya tebakan jatuh di bawah jadwal bawaan begitu bahayanya diukur. | `aturan.csv` |
| Disusun ulang dengan penalti -100: -4,32, mati 16,8% | Penyebab jatuhnya itu bahaya tebakannya. Policy lama memang disusun dengan penalti -50, tapi disamakan ke -100 pun hasilnya tetap jatuh. | `asumsi_penalti.csv` |
| Dinilai dengan penalti -50: 6,07 (jadwal bawaan 4,73, optimal 9,73) | Policy asumsi lama kalah dari jadwal bawaan cuma kalau penaltinya -100. Di -50 dia menang dari jadwal bawaan, tapi tetap 3,7 di bawah optimal. | `asumsi_penalti.csv`, `penalti.csv` |
| 10,6 lawan 1,3 | Salah menebak bahaya jauh lebih mahal daripada salah memilih algoritma (selisih algoritma terbaik dan terburuk). | `aturan.csv`, `run_ringkas.csv` |

## 4. RL di dunia terukur (dua set seed, 10 run per baris)

Hasil utamanya seed 4000-4009, yang belum pernah dipakai. Seed 1000-1009 itu ulangannya. Seed ini pernah dipakai putaran tuning pertama di skenario lama, dan setelan training diubah setelah hasilnya dilihat.
Ulangan 30 run utama (PPO, DQN, A2C) diputuskan sebelum hasil training versi 5 dilihat. Ulangan Q-table dan keempat ablasi baru ditambahkan **setelah** A2C tanpa bonus entropi ketahuan ambruk di seed utama.

| Algoritma, seed | Reward ± SD | Mati | Jam kerja | Lawan pulang jam 12 [95%] | Menang atau seri | Detik CPU per run | Putusan |
|---|---|---|---|---|---|---|---|
| PPO, 4000-4009 | 6,85 ± 0,05 | 5,0% | 11,9 | -0,01 [-0,04; 0,03] | 9 dari 10 | 79 | **Setara** |
| DQN, 4000-4009 | 6,81 ± 0,06 | 5,1% | 11,9 | -0,05 [-0,09; -0,01] | 0 dari 10 | 481 | **Setara** |
| Q-table, 4000-4009 | 6,57 ± 0,09 | 6,1% | 12,7 | -0,29 [-0,35; -0,22] | 0 dari 10 | 6 | **Lebih buruk** |
| A2C, 4000-4009 | 5,55 ± 0,61 | 7,8% | 13,4 | -1,31 [-1,74; -0,87] | 0 dari 10 | 34 | **Lebih buruk** |
| PPO, 1000-1009 | 6,84 ± 0,07 | 5,1% | 12,0 | -0,02 [-0,07; 0,03] | 8 dari 10 | 79 | **Setara** |
| DQN, 1000-1009 | 6,82 ± 0,01 | 4,9% | 11,8 | -0,04 [-0,05; -0,03] | 0 dari 10 | 507 | **Setara** |
| Q-table, 1000-1009 | 6,64 ± 0,09 | 5,7% | 12,4 | -0,22 [-0,29; -0,16] | 0 dari 10 | 6 | **Lebih buruk** |
| A2C, 1000-1009 | 5,68 ± 0,71 | 7,6% | 13,3 | -1,18 [-1,68; -0,67] | 0 dari 10 | 36 | **Lebih buruk** |
| Q-table 10 juta step, 4000-4009 | 6,81 ± 0,05 | 5,1% | 11,9 | -0,05 [-0,09; -0,01] | 0 dari 10 | 65 | **Setara** |
| Q-table 10 juta step, 1000-1009 | 6,80 ± 0,07 | 5,2% | 12,0 | -0,05 [-0,11; -0,00] | 0 dari 10 | 63 | **Lebih buruk** |

Sumber: `run_ringkas.csv`, dan `putaran2.csv` buat Q-table 10 juta step (uji susulan, di luar koreksi Holm).
Batas "setara" itu seluruh rentangnya ada di dalam ±0,1 per hari, sama dengan 0,1 jam kerja atau 0,1 poin persen kematian, sekitar separuh beda jam 12 dan 13. Batas ini ditetapkan sebelum ada run versi 4 dan 5 yang selesai, tapi setelah 48 run di versi 1 dan 2 selesai.

| Angka | Artinya | Sumber |
|---|---|---|
| p Holm paling besar 0,017 (seed utama) | Urutan PPO > DQN > Q-table > A2C nyata di keenam pasangan. PPO lawan DQN p = 0,004, tapi selisihnya cuma 0,05 [-0,01; 0,10], jadi masih di dalam batas setara. | `run_uji.csv` |
| p Holm 0,051 dan 0,051 (seed ulangan) | Urutannya sama, tapi PPO lawan DQN dan Q-table lawan A2C nggak lagi nyata. Empat pasangan lainnya tetap nyata. | `run_uji.csv` |
| Pulang jam 12: PPO 9 dan 8, DQN 9 dan 10, Q-table 1 dan 4 dari 10 | Di hari tanpa gangguan, sisanya pulang jam 13. Jadi yang dipelajari RL itu aturan satu angka tadi. | `run.csv`, kolom `hari_biasa` |
| PPO [-0,50; 0,36], DQN [-0,47; 0,26] | Selisih dari pulang jam 12 kalau bahayanya ikut ditaksir ulang (1.000 bootstrap desa dan seed). Dua-duanya jadi **belum pasti**. | `ketidakpastian_rl.csv` |
| Lawan pulang jam 13: PPO +0,19 [0,15; 0,22] dan +0,17 [0,12; 0,22], DQN +0,14 [0,10; 0,18] dan +0,16 [0,15; 0,16] | Di model ini dua-duanya lebih bagus dari pulang jam 13. Yang nggak dikalahkan itu aturan satu angka **terbaik**, yang jamnya dipilih di model yang sama. Di desa lain selisihnya belum pasti (bagian 5). | `run.csv`, `aturan.csv` |
| 6,81 di 0,17 juta step, lalu 5,55 di akhir | A2C memburuk selama training. Di seed ulangan 6,71 di 0,40 juta step, lalu 5,68. | `kurva` di JSON tiap run |
| 15 dari 20 | Semua run A2C pulang jam 13, dan 15 di antaranya kerja lagi di jam 23 waktu masih gelap. Reward-nya 5,13 sampai 5,37, sedangkan 5 run lainnya 6,69 sampai 6,70. | `run.csv` |
| 0,6 sampai 3,5 poin persen | Semua RL lebih sering mati dari jadwal bawaan. | `run_ringkas.csv`, `aturan.csv` |

## 5. Latih di 15 desa, nilai di 15 desa lain

| Angka | Artinya | Sumber |
|---|---|---|
| PPO -0,03 [-0,67; 0,62] | Lawan jam pulang terbaik dari separuh desa yang sama: **belum pasti**, menang atau seri di 8 dari 10 belahan. | `belah_selisih.csv` |
| DQN -0,08 [-0,42; 0,26] | **Belum pasti**, menang atau seri di 4 dari 10 belahan. | `belah_selisih.csv` |
| A2C -0,56 [-2,24; 1,11] | **Belum pasti**, menang atau seri di 2 dari 10 belahan. | `belah_selisih.csv` |
| PPO -0,00 [-0,76; 0,75], DQN -0,05 [-0,69; 0,59] | Lawan pulang jam 13 juga **belum pasti**. | `belah_selisih.csv` |
| +4,21 / +4,15 / +3,67 | PPO, DQN, dan A2C tetap lebih bagus dari jadwal bawaan di desa lain, di 10 dari 10 belahan. | `belah_selisih.csv` |
| +0,9 / +1,0 / +2,4 poin persen | Peluang mati ketiganya di desa lain juga lebih tinggi dari jadwal bawaan. Cuma rentang A2C yang nggak memuat nol ([0,2; 4,6]). | `belah_selisih.csv` |
| -0,14 [-0,70; 0,41] | Policy optimal dari 15 desa nggak terbukti lebih bagus dari satu angka terbaiknya di 15 desa lain (6,47 lawan 6,61, 200 belahan). Aturannya menang atau seri di 84%. | `belah_aturan_selisih.csv`, `belah_aturan.csv` |

Rentangnya lebar karena kesepuluh belahan memakai 30 desa yang sama, jadi ragamnya dikoreksi. Tanpa koreksi pun nggak ada yang masuk batas ±0,1. Menambah belahan nggak menolong, karena yang kurang itu desanya.

## 6. Penalti mati

| Penalti | Jam pulang terbaik | Reward aturan itu / optimal | Mati aturan itu / optimal | Artinya |
|---|---|---|---|---|
| -25 | 14 | 11,50 / 11,96 | 8,9% / 29,2% | Kalau mati dianggap murah, policy optimalnya membiarkan hampir sepertiga villager mati tiap hari. |
| -50 | 13 | 9,70 / 9,73 | 6,1% / 6,1% | Jam 13 yang terbaik, bukan jam 12. |
| -100 | 12 | 6,86 / 6,88 | 4,9% / 4,9% | Yang dipakai di naskah. |
| -200 | 12 | 1,95 / 1,96 | 4,9% / 4,9% | Penalti yang lebih besar nggak mengubah jamnya lagi. |

Sumber: `penalti.csv`. Jadi jam pulang itu akibat dari pilihan penalti, bukan sifat Minecraft.

## 7. Syarat training (ablasi, 10 run per set seed)

| Yang diubah | Reward, seed 4000-4009 | p Holm | Reward, seed 1000-1009 | p Holm | Artinya |
|---|---|---|---|---|---|
| PPO, jam sebagai satu angka | 6,73 ± 0,08 (dari 6,85) | 0,002 | 6,73 ± 0,08 (dari 6,84) | 0,005 | Kode jam terbukti menolong PPO. Tanpa kode itu, 12 dari 20 run pulang jam 13. |
| DQN, reward nggak diskalakan | -18,65 ± 0,02 (dari 6,81) | < 0,001 | -18,64 ± 0,02 (dari 6,82) | < 0,001 | Skala reward terbukti menolong DQN. Tanpa itu, ke-20 run kerja terus. |
| A2C, tanpa bonus entropi | -7,01 ± 12,65 (dari 5,55) | 0,365 | 3,62 ± 7,87 (dari 5,68) | 1,000 | Ambruk di 6 dari 10 dan 1 dari 10 run. Uji peringkatnya nggak nyata. |
| A2C, jam sebagai satu angka | 6,15 ± 0,81 (dari 5,55) | 0,678 | 5,98 ± 0,87 (dari 5,68) | 1,000 | Kode jam **nggak terbukti menolong** A2C di sini. |

Sumber: `run_ringkas.csv`, `run_uji.csv`, `run.csv`. Tiap versi nggak dituning ulang.

**A2C tanpa bonus entropi.** Di seed utama 5 run kerja terus dan 1 sembunyi terus. Kedua set itu nggak berbeda nyata (Fisher p = 0,057). Kalau digabung, 7 dari 20 run ambruk (35%, rentang eksak 95% 15 sampai 59), jadi sepuluh seed terlalu sedikit buat tahu seberapa sering ini terjadi. Dengan bonus, nggak ada yang ambruk dari 20 run. Gabungannya memuat set yang bikin ulangan ini ditambahkan, jadi 35% itu bisa ketinggian. Di versi 4, yang ambruk 4 dari 10 dengan seed 4000-4009 dan 0 dari 10 dengan seed 1000-1009, jadi beda antar set seed itu bukan karena koreksi data.

**Bonus entropi lain (uji susulan, di luar koreksi Holm).** Dicoba setelah A2C ketahuan memburuk selama training. Nilainya ditetapkan sebelum dijalankan, supaya perbandingan bonus dan hadiah sejam kerja sama dengan di dua skenario lama.

| Bonus | Reward, seed 4000-4009 | Ambruk | Reward, seed 1000-1009 | Ambruk |
|---|---|---|---|---|
| 0 | -7,01 ± 12,65 | 6 dari 10 | 3,62 ± 7,87 | 1 dari 10 |
| 0,01 | -5,43 ± 12,01 | 6 dari 10 | 6,35 ± 0,72 | 0 dari 10 |
| 0,05 | 6,29 ± 0,65 | 0 dari 10 | 6,42 ± 0,56 | 0 dari 10 |
| 0,1 (yang dipakai) | 5,55 ± 0,61 | 0 dari 10 | 5,68 ± 0,71 | 0 dari 10 |

Ke-80 run ini semuanya di bawah pulang jam 12. Sumber: `putaran2_run.csv`, `run.csv`.

**Kenapa DQN butuh skala.** Dihitung eksak, seolah datanya tak terbatas dan jaringannya sempurna: loss Huber tanpa skala berujung di kerja terus (-18,66), sedangkan dengan reward dibagi 100 sampai ke optimal (6,88). Loss kuadrat tanpa skala juga sampai (6,88). Sumber: `huber.csv`.

## 8. Tujuh hari berturut-turut

Reward total dan peluang mati dalam tujuh hari. "Sembuh" berarti health pulih tiap pagi, seperti di model harian. "Terbawa" berarti lukanya ikut ke hari berikutnya.

| Kebijakan | Sembuh: reward / mati | Terbawa: reward / mati | Artinya |
|---|---|---|---|
| Optimal | 41,58 / 29,7% | 35,15 / 34,8% | Batas atasnya, disusun khusus buat tujuh hari. |
| Pulang jam 12 | 41,49 / 29,7% | 35,12 / 34,8% | Tetap jam pulang terbaik, dan nyaris optimal. |
| PPO | 41,31 / 30,3% | 34,64 / 35,4% | Di bawah aturan, tapi belum pasti kalau luka terbawa. |
| DQN | 41,00 / 30,5% | 32,39 / 35,3% | Kalau luka terbawa, jatuh 2,7 di bawah aturan. |
| DQN, aturan jam 12 kalau luka | 41,30 / 30,3% | 34,86 / 35,2% | Keputusan buat villager yang luka diganti aturan. Turunnya hampir hilang, jadi sebabnya memang keputusan DQN di keadaan luka. |
| A2C | 30,93 / 43,4% | 19,64 / 49,4% | RL yang paling jauh di bawah aturan. |
| Jadwal bawaan | 15,77 / 26,7% | 10,86 / 31,0% | Kematiannya paling rendah di tabel ini, tapi reward-nya juga paling rendah. |

Lawan pulang jam 12, luka terbawa [95%]: PPO -0,48 [-1,11; 0,14] **belum pasti**, DQN -2,73 [-3,72; -1,73] **lebih buruk**, A2C -15,48 [-20,48; -10,49] **lebih buruk**. Di game villager nggak pulih sendiri, jadi "terbawa" lebih dekat ke game.

Sumber: `seminggu.csv` (rata-rata 10 run seed 4000-4009 buat RL). RL-nya dilatih buat satu hari. Jadi "setara" cuma berlaku buat satu hari.

## 9. Semua bahaya digabung

Kepungan cuma mulai kalau ada pemain di dalam desa waktu tengah malam, jadi dunia yang dulu disebut "alami" sekarang dibagi dua. "Tanpa pemain" isinya badai saja. "Ada pemain" (di CSV masih bernama `alami`) isinya badai dan kepungan, dan mengandaikan pemainnya ada di desa tiap tengah malam. Frekuensi di dunia latih itu pilihan sendiri.

| Dunia | Reward: optimal / aturan / bawaan | PPO: reward, lalu selisih dari aturan [95%] | DQN | A2C | Mati: aturan / PPO / bawaan |
|---|---|---|---|---|---|
| Tanpa pemain | 6,59 / 6,57 / 2,23 | 6,57 ± 0,01: -0,002 [-0,009; 0,005], setara | 6,51 ± 0,06: -0,06 [-0,10; -0,02], lebih buruk | 6,45 ± 0,27: -0,13 [-0,32; 0,07], belum pasti | 5,1% / 5,1% / 4,7% |
| Ada pemain | 4,73 / 4,72 / 0,37 | 4,71 ± 0,01: -0,005 [-0,012; 0,002], setara | 4,64 ± 0,06: -0,08 [-0,12; -0,03], lebih buruk | 4,59 ± 0,27: -0,13 [-0,32; 0,07], belum pasti | 7,0% / 7,0% / 6,5% |
| Dunia latih | -12,46 / -12,56 / -16,56 | -12,63 ± 0,06: -0,07 [-0,11; -0,02], lebih buruk | -12,83 ± 0,15: -0,28 [-0,38; -0,17], lebih buruk | -12,71 ± 0,17: -0,15 [-0,28; -0,03], lebih buruk | 23,1% / 23,4% / 23,2% |

"Aturan" di sini pulang jam 12 yang juga sembunyi waktu kejadian besar. Pulang jam 12 biasa dapat 6,40, 4,54, dan -13,93. Di dunia tanpa pemain dan dengan pemain, yang naik dibanding jadwal bawaan itu reward, bukan keselamatan. Sumber: `semua-bahaya/frekuensi.csv`, `frekuensi_ringkas.csv`.

| Angka | Artinya | Sumber |
|---|---|---|
| +0,006 sampai -0,10 | Selisih PPO dari aturan, dari dunia tanpa kejadian sampai dua kali frekuensi latihnya. Jadi hasilnya bergantung pada frekuensi yang dipilih penulis. | `semua-bahaya/frekuensi_ringkas.csv` |
| 6,7 poin persen lawan 7,4 | Meramal kematian di separuh desa yang lain, model meleset 6,7, sedangkan angka mentah dari separuh desa pertama meleset 7,4. Modelnya cuma sedikit lebih baik. | `semua-bahaya/model_desa_lain.csv` (rata-rata selisih mutlak, 600 baris) |
| 4,73 turun ke -0,47 | Nilai optimal di dunia dengan pemain kalau husk siang datang sesering batas atasnya, 1,4 kunjungan per hari. Angka lama (1,48 dengan 0,78 per hari) salah, karena peluang ada husk dalam sehari dipakai sebagai jumlah kunjungan. Batas itu cuma dari 2 hari-desa gurun, tanpa hari pertama yang monsternya dihapus dulu, jadi ini analisis kepekaan saja. | `semua-bahaya/husk_siang.csv` |

## 10. Adu di dalam game (10 dunia baru, 2 hari)

Dari 40 desa, satu nggak punya villager yang bekerja dan satu lagi cuma punya di dua kebijakan. Jadi selisih di bawah memakai 38 desa, dan sedikit beda dari porsi di tabel pertama.

RL yang diadu dan ramalan resminya dari **model versi 4**, karena protokolnya ditulis sebelum dua kesalahan data tadi ketahuan.

| Kebijakan | Jam kerja [95%] | Mati per villager-hari [95%] | Ramalan versi 4: jam kerja, mati |
|---|---|---|---|
| Jadwal bawaan | 6,8 [6,7; 7,0] | 6,1% [3,0; 9,8] (20 dari 328) | 6,7 dan 4,3% |
| Pulang jam 12 | 11,9 [11,8; 12,0] | 5,2% [2,8; 8,1] (17 dari 326) | 11,3 dan 4,8% |
| RL (PPO versi 4 seed 1005, seed median) | 11,8 [11,6; 12,0] | 7,6% [4,7; 11,2] (25 dari 327) | 11,4 dan 4,8% |
| Policy asumsi lama | 16,2 [15,8; 16,5] | 16,0% [11,8; 20,9] (50 dari 312) | 15,5 dan 19,5% |

Sumber: `hasil/paper/duel.csv`, ramalannya dari `hasil/ukur-game/PROTOKOL.md`.

| Angka | Artinya | Sumber |
|---|---|---|
| +5,04 [4,89; 5,19] dan +4,97 [4,81; 5,10] jam, p Holm 0,0002 | Aturan dan RL sama-sama terbukti menambah jam kerja dibanding jadwal bawaan. | `hasil/paper/duel_uji.csv` |
| +4,89 [4,71; 5,07] dan +4,80 [4,62; 4,96] jam | Tambahan aturan dan RL dengan ukuran yang lebih ketat: cuma waktu di dalam 5 blok dari tempat kerja. | `duel_tambahan.csv` |
| -1,2 [-5,2; 2,8] dan +1,5 [-2,4; 5,6] poin persen, p Holm 0,93 | Beda kematian aturan dan RL dari jadwal bawaan **belum terbukti**. Rentangnya terlalu lebar buat bilang sama amannya. | sama |
| +2,0 dan +2,6 poin persen kalau tiap desa bobotnya sama | Tanda selisih aturan berbalik karena desa yang cuma punya 1-2 villager-hari. Tetap nggak nyata (p 0,64 dan 0,30). | `duel_bobot.csv` |
| RL lawan aturan: +2,7 poin persen [0,2; 5,5], p = 0,061; jam kerja p = 0,53 | Rentang dan p-nya nggak sejalan, jadi dua-duanya ditulis. Dengan bobot sama per desa selisihnya +0,7 (p = 0,85). | `hasil/paper/duel_uji.csv`, `duel_bobot.csv` |
| 0 dari 15.474 jam-villager | Di semua keadaan yang ditemui, RL yang diadu dan aturan memilih aktivitas yang sama. Jadi selisih 2,7 poin tadi pasti kebetulan, bukan karena policy-nya. RL median versi 5 (seed 4009) akan beda di 5 jam. | `duel_pilihan.csv` |
| +0,2 poin persen [-3,5; 4,1], p = 0,92 | Karena pilihannya selalu sama, data RL dan aturan boleh digabung. Beda kematiannya dari jadwal bawaan tetap belum terbukti. Bukan uji utama. | `duel_tambahan.csv` |
| Sekitar 6 poin persen | Beda kematian terkecil yang bisa dideteksi uji ini dengan daya 80%, dihitung dari lebar rentangnya. Ramalan modelnya cuma 0,6 poin, jadi "nggak nyata" di sini belum berarti sama. | rentang di tabel atas |
| RL lawan policy asumsi lama: -8,5 poin persen [-13,6; -3,9], p = 0,001, kerja 4,4 jam lebih pendek | Policy dari bahaya tebakan memang lebih mematikan di game. Ini uji tambahan, tanpa koreksi Holm. | `hasil/paper/duel_uji.csv` |
| Jam kerja 0,2 sampai 0,7 di atas ramalan versi 4 | Keempatnya di luar rentang ramalan, sedangkan angka matinya masuk semua. Selisih inilah yang membawa ke label jam 0 yang salah. Ramalan buat jadwal bawaan dan policy lama bukan ramalan murni, karena hasil sementaranya sudah dilihat. | `hasil/paper/duel.csv`, `PROTOKOL.md` |
| Ramalan versi 5, urutannya seperti tabel di atas: 6,9 / 11,8 / 11,8 / 15,9 jam | Selisihnya dari hasil game paling besar 0,3 jam, tapi dihitung **setelah** hasilnya keluar. | `aturan.csv`, `run.csv` |

## 11. Riwayat model dan skenario lama

Model dibetulkan empat kali setelah datanya dilihat. Putusan RL-nya ikut berubah, jadi ditulis per versi, lawan jam pulang terbaik di versi itu [95%]:

| Versi | Optimal | Jam pulang terbaik | Jadwal bawaan | PPO | DQN |
|---|---|---|---|---|---|
| 1. Jam di rumah belum dihitung | -9,71 | -9,71 (jam 14) | -15,17 | -0,05 [-0,09; -0,02], setara | -0,08 [-0,12; -0,04], lebih buruk |
| 2. Jam di rumah ikut dihitung | 5,47 | 5,47 (jam 12) | 1,60 | -0,05 [-0,13; 0,02], belum pasti | -0,05 [-0,06; -0,04], setara |
| 3. Data dibersihkan | 6,00 | 5,97 (jam 12) | 1,89 | nggak dilatih | nggak dilatih |
| 4. Penaksir luka dibetulkan | 6,53 | 6,50 (jam 12) | 2,36 | -0,01 [-0,07; 0,05], setara | -0,11 [-0,18; -0,04], lebih buruk |
| 5. Label jam 0 dan satu kematian (bagian 2) | 6,88 | 6,86 (jam 12) | 2,56 | -0,01 [-0,04; 0,03], setara | -0,05 [-0,09; -0,01], setara |

Versi 1 memakai 6 seed, lainnya 10. Seed-nya mulai dari 1000, kecuali versi 5 (4000-4009). Di versi 1, PPO, DQN, dan A2C dapat sekitar 1,5 lebih banyak dari pulang jam 12, karena jam terbaiknya di situ 14. Sumber: `riwayat.csv` dan JSON di folder tiap versi.

| Angka | Artinya | Sumber |
|---|---|---|
| 4,12 lawan 3,82 | Di skenario lanjutan yang lama, aturan yang juga sembunyi jam 13-17 hampir menyamai RL (4,06 sampai 4,13) dan optimal (4,14), jadi kemenangan RL yang dulu datang dari aturan pembanding yang nggak melihat jam. | `aturan_lama.csv` |
| 3,63 | Kalau aturan itu sembunyi sepanjang malam (jam 13-22), hasilnya malah turun. Jam 13-17 baru ketahuan setelah melihat policy optimal. | `aturan_lama.csv` |

## 12. Pencarian pustaka di OpenAlex

Dicari 24 Desember 2026, 02.35 WIB, dengan kata kunci di judul, abstrak, dan kata kunci karya.

| No | Kueri | Tahun | Hasil |
|---|---|---|---|
| 1 | `Minecraft AND (villager OR villagers)` | semua | 9 |
| 2 | `Minecraft AND ("non-player character" OR "non-player characters" OR NPC OR NPCs) AND ("reinforcement learning" OR "Q-learning" OR "policy gradient")` | semua | 2 |
| 3 | `("non-player character" OR "non-player characters" OR NPC OR NPCs) AND "reinforcement learning" AND ("daily activities" OR "daily activity" OR "daily routine" OR "daily schedule" OR routine OR schedule)` | semua | 13 |
| 4 | `("non-player character" OR "non-player characters" OR NPC OR NPCs) AND "reinforcement learning" AND (survival OR survive OR danger OR risk OR death)` | 2020 ke atas | 20 |

Jumlahnya 44 hasil, tapi cuma **43 karya**: "ARC-RL: A Reinforcement Learning Playground Inspired by ARC Raiders" (2026) muncul di kueri 3 dan 4. Naskah menulis "works found", jadi yang benar 43. Nggak ada yang melaporkan RL buat aktivitas villager. Ini cuma satu indeks, jadi jangan ditulis "yang pertama".

## 13. Yang gampang salah dibaca

- Bootstrap dan belah desa cuma menghitung ketidakpastian taksiran, bukan kesalahan bentuk modelnya.
- "Pulang jam 12" dipilih dari data yang sama dengan modelnya. Aturan kejadian besar disusun setelah melihat data kejadiannya.
- Setelan training dipilih di skenario lama dan nggak dituning ulang di dunia terukur. Seed belah desa 3000-3009.
- Rentang di tabel bagian 4 cuma menghitung beda antar seed, bukan ketidakpastian modelnya. Jadi "setara" artinya setara buat satu hari di model taksiran ini.
- Q-table nggak ikut diuji di belahan desa, dunia gabungan, dan hitungan tujuh hari.
- "Jam kerja" itu lama aktivitas kerjanya aktif, termasuk jalan ke tempat kerja.
- Kepungan mungkin terhitung dua kali sebagian, karena bisa juga muncul di rekaman malam biasa.
- Model harian menganggap health pulih tiap pagi. Kalau luka terbawa, lihat bagian 8.
