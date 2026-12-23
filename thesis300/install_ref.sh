#!/usr/bin/env bash
# Fetch and build the two reference solvers of phase K at fixed commits, in thesis300/ref/ (ignored by git):
#   FlowCutter, B. Strasser, 2nd in the heuristic track of PACE 2017   github.com/kit-algo/flow-cutter-pace17
#   the solver of H. Tamaki, H. Ohtsuka, T. Sato and K. Makii, 1st     github.com/TCS-Meiji/PACE2017-TrackA
# Needs git and g++; Java 8 or later for the second. If no JDK is installed, a portable one is unpacked in ref/jdk.
#     thesis300/install_ref.sh
set -eu
DIR="$(cd "$(dirname "$0")" && pwd)"
R="$DIR/ref"; mkdir -p "$R/src"; cd "$R/src"
fetch() { [ -d "$2" ] || git clone -q "$1" "$2"; git -C "$2" checkout -q "$3"; }
fetch https://github.com/kit-algo/flow-cutter-pace17.git fc 7f94541b0119284ea9322d528cef420e041539b6
fetch https://github.com/TCS-Meiji/PACE2017-TrackA.git tamaki ae259fcda253e43851c39ceef7e1e0e895ed0058
g++ -w -std=c++11 -O3 -DNDEBUG fc/src/*.cpp -o "$R/flow_cutter_pace17"
JAVAC=javac
if ! command -v javac >/dev/null; then
  if [ ! -x "$R/jdk/bin/javac" ]; then
    echo "no JDK found: fetching a portable one (Eclipse Temurin 17)"
    mkdir -p "$R/jdk"
    curl -fsSL "https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jdk/hotspot/normal/eclipse" | tar xz -C "$R/jdk" --strip-components=1
  fi
  JAVAC="$R/jdk/bin/javac"
fi
mkdir -p "$R/tamaki"
(cd tamaki && "$JAVAC" -nowarn -d "$R/tamaki" $(find tw -name '*.java') 2>/dev/null)
cat > "$R/triangle.gr" <<'GR'
p tw 4 4
1 2
2 3
1 3
3 4
GR
timeout -s TERM 3 "$R/flow_cutter_pace17" -s 1 < "$R/triangle.gr" | grep -q "^s td .* 3 4" && echo "  [ok]   FlowCutter: treewidth 2 on the test graph"
JAVA=java; [ -x "$R/jdk/bin/java" ] && JAVA="$R/jdk/bin/java"
timeout -s TERM 5 "$JAVA" -cp "$R/tamaki" tw.heuristic.MainDecomposer -s 1 < "$R/triangle.gr" | grep -q "^s td .* 3 4" && echo "  [ok]   Tamaki et al.: treewidth 2 on the test graph"
