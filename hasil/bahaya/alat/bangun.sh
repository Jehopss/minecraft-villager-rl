#!/bin/bash
# bangun.sh NAMA : kompilasi NAMA/src tanpa Gradle -> NAMA/out, plus mod-nya dengan kait keputusan (salinan alat ukur) -> mod-out
B=$(cd "$(dirname "$0")"; pwd -W); P=$(cd "$B/../../.."; pwd -W); J="$HOME/.gradle/jdks/eclipse_adoptium-21-amd64-windows.2/bin"
cd $B; tail -n 1 $P/mod/build/loom-cache/argFiles/runGameTest | tr -d '"\r' | tr ';' '\n' | grep -v '[\\/]mod[\\/]build[\\/]' | tr '\\' '/' | paste -sd';' > jar.txt
if [ ! -f mod-out/fabric.mod.json ]; then
  mkdir -p mod-out; cp -r $P/hasil/ukur-game/alat/src/main/resources/* mod-out/
  "$J/javac.exe" -J-Xmx400m -proc:none -nowarn -encoding UTF-8 --release 21 -cp "$(cat jar.txt)" -d mod-out $(find $P/hasil/ukur-game/alat/src/main/java -name '*.java') 2>&1 | grep -vE '^(Note|warning)' | head -20
fi
rm -rf $1/out; mkdir -p $1/out; cp -r $1/res/* $1/out/
"$J/javac.exe" -J-Xmx500m -proc:none -nowarn -encoding UTF-8 --release 21 -cp "$(cat jar.txt);mod-out" -d $1/out $1/src/villagerrl/*.java 2>&1 | grep -vE '^(Note|warning)' | head -60
ls $1/out/villagerrl | wc -l
