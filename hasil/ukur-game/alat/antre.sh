#!/bin/bash
# antre.sh DAFTAR : tiap baris "SEED MODE DESA HARI NAMA". Yang sudah punya data/NAMA.csv dilewati.
cd "$(dirname "$0")"
kosong() { powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r'; }
while read -r seed mode desa hari nama; do
  [ -z "$seed" ] || [ -f data/$nama.csv ] && continue
  while :; do
    n=$(jobs -rp | wc -l); m=$(kosong)
    { [ $n -eq 0 ] && [ $m -gt 1700 ]; } || { [ $n -lt ${MAKS:-3} ] && [ $m -gt 2900 ]; } && break
    sleep 10
  done
  rm -rf run/$nama; (./jalan.sh $seed $mode $desa $hari $nama; rm -rf run/$nama/world run/$nama/gametest*) &
  sleep 75   # tunggu RAM-nya benar-benar kepakai sebelum menilai muat satu lagi atau nggak
done < $1
wait
