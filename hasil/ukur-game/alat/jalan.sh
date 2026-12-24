#!/bin/bash
# jalan.sh SEED MODE DESA HARI NAMA : MODE = acak, vanilla, atau path lengkap tabel keputusan (lama.csv, pulang12.csv, baru.csv)
# Isi folder jar/ dulu: villagerrl-1.0.0.jar dan villagerrl-1.0.0-ukur.jar (tugas Gradle remapJar dan ukurJar di folder ini),
# fabric-api 0.141.7+1.21.11 dan fabric-gametest-api-v1, launcher.jar (server launcher Fabric 1.0.3), dan props.jar
# (zip berisi install.properties: fabric-loader-version=0.20.1 dan game-version=1.21.11)
S=$(cd "$(dirname "$0")"; pwd); W=$(cygpath -m $S)
R=$S/run/$5; mkdir -p $R/mods $S/data; cp $S/jar/villagerrl*.jar $S/jar/fabric-*.jar $R/mods/; cd $R
"$HOME/.gradle/jdks/eclipse_adoptium-21-amd64-windows.2/bin/java.exe" -Xmx1300M -XX:+UseParallelGC -XX:ParallelGCThreads=2 -Dfabric-api.gametest -Dfabric.installer.server.gameJar=$(cygpath -m "$HOME")/.gradle/caches/fabric-loom/1.21.11/minecraft-server.jar \
  -Dukur.seed=$1 -Dukur.mode=$2 -Dukur.desa=$3 -Dukur.hari=$4 -Dukur.out=$W/data/$5.csv.tmp -cp "$W/jar/launcher.jar;$W/jar/props.jar" net.fabricmc.installer.ServerLauncher nogui > $S/run/$5.log 2>&1
grep -q "SELESAI" $S/run/$5.log && mv $S/data/$5.csv.tmp $S/data/$5.csv
grep "SELESAI" $S/run/$5.log || echo "GAGAL $5"
