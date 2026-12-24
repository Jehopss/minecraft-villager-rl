#!/bin/bash
# antre4.sh : rekaman desa ekstrem dan badai (api boleh menyebar). Butuh bangun.sh alam dan skor.sh 10 201 202 203 204 dulu
B=$(cd "$(dirname "$0")"; pwd -W); cd $B; PY=$(cd ../../..; pwd -W)/.venv/Scripts/python.exe
kosong() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r'; }
tunggu() { while [ "$(kosong)" -lt $1 ]; do sleep 10; done; }
lari() { N=$1; shift; [ -f data/$N.csv ] && return; tunggu 1900; timeout 2400 bash jalan.sh alam $N 1300M "$@" -Dukur.out=$B/data/$N.tmp; echo "keluar $?" >> run/$N.log; grep -qa "SELESAI" run/$N.log && mv data/$N.tmp data/$N.csv; rm -rf run/$N; }
for i in 1 2 3 4; do
  lari ekstrem_20$i -Dukur.seed=20$i -Dukur.desa=4 -Dukur.hari=1 "-Dukur.titik=$($PY pilih.py 20$i | tr -d '\r')" -Dukur.bahaya=ekstrem
  lari badai_$i -Dukur.seed=$i -Dukur.desa=4 -Dukur.hari=2 -Dukur.jam=9 -Dukur.mode=blok -Dukur.cuaca=thunder
done
lari jumlah_201 -Dukur.seed=201 -Dukur.desa=4 -Dukur.hari=1 -Dukur.jam=1 "-Dukur.titik=$($PY pilih.py 201 | tr -d '\r')" -Dukur.bahaya=ekstrem
echo ANTRE4 SELESAI
