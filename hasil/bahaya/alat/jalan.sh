#!/bin/bash
# jalan.sh ALAT NAMA HEAP [opsi -D...] : server tes tanpa Gradle. ALAT = saring, kejadian, atau alam (alam memakai medan alami)
# Yang dipakai (D = path lengkap folder data): desa ekstrem dan badai lewat antre4.sh, dan
#   jalan.sh saring saring 700M -Dsaring.out=$D/saring.csv     lalu sekali lagi dengan -Dsaring.tick=0 (tanpa mob). ../saring.csv = mob dan
#   sumber lain dari yang pertama, ditambah semua isi yang kedua
#   jalan.sh kejadian kejadian_1 1100M -Dbahaya.seed=1 "-Dbahaya.fase=$(cat fase.txt)" -Dbahaya.out=$D/kejadian_1.csv     seed 1 dan 2
B=$(cd "$(dirname "$0")"; pwd -W); P=$(cd "$B/../../.."; pwd -W); A=$1; N=$2; H=$3; shift 3
R=$B/run/$N; rm -rf "$R"; mkdir -p "$R" "$B/data"; cd "$R"; echo 'level-type=minecraft\:flat' > server.properties
X=""; [ ${A:0:4} = alam ] && X="$B/alami;"
exec "$HOME/.gradle/jdks/eclipse_adoptium-21-amd64-windows.2/bin/java.exe" -Xmx$H -XX:+UseParallelGC -XX:ParallelGCThreads=2 -Dfabric-api.gametest \
  -Dfabric.dli.config=$P/mod/.gradle/loom-cache/launch.cfg -Dfabric.dli.env=server -Dfabric.dli.main=net.fabricmc.loader.impl.launch.knot.KnotServer "$@" \
  -cp "$B/$A/out;$X$B/mod-out;$(cat $B/jar.txt)" net.fabricmc.devlaunchinjector.Main nogui > "$B/run/$N.log" 2>&1
