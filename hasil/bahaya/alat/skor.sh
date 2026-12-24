#!/bin/bash
# skor.sh DESA_PER_DUNIA SEED... : hitung skor gua dan tebing desa alami, satu dunia demi satu dunia, kalau RAM-nya cukup
B=$(cd "$(dirname "$0")"; pwd -W); cd $B; D=$1; shift
kosong() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r'; }
for s in "$@"; do
  [ -f data/skor_$s.txt ] && continue
  while [ "$(kosong)" -lt 1700 ]; do sleep 10; done
  timeout 900 bash jalan.sh alam skor_$s 1000M -Dukur.seed=$s -Dukur.desa=4 -Dukur.pilih=acak:$D -Dukur.hari=0 -Dukur.out=$B/data/skor_$s.csv
  tr -d '\000' < run/skor_$s.log | grep -a "\[skor\]" | sed 's/.*\[skor\] //' > data/skor_$s.tmp
  grep -qa "SELESAI" run/skor_$s.log && mv data/skor_$s.tmp data/skor_$s.txt; rm -rf run/skor_$s data/skor_$s.csv; echo "seed $s: $(wc -l < data/skor_$s.txt) desa, $(tr -d '\000' < run/skor_$s.log | grep -a SELESAI | grep -oE '[0-9]+ detik')"
done
