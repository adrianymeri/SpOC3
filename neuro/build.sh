#!/usr/bin/env bash
# Build the four shared libraries the addendum needs, on Linux or macOS:
#   campaign/engine/libtorso.so, campaign/engine/libgbs.so   the campaign's engines, sources unchanged
#   neuro/libpar.so                                            executions of known orderings, windowed local competition
#   neuro/libthr.so                                            the network with one adaptive threshold
# The campaign's own Makefile is for the Linux server (it passes -Wl,-Bsymbolic, which the macOS linker
# does not know). This script compiles the same sources with flags each system accepts. Run it once before
# anything else; it is safe to run again.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENG="$HERE/../campaign/engine"
CC="${CC:-cc}"
OS="$(uname -s)"
ARCH="$(uname -m)"
BASE="-O3 -fPIC -Wall -Wextra -Wno-unused-parameter -Wno-unused-function"
if [ "$OS" = "Darwin" ]; then
    SYM=""                                   # two-level namespaces: a library's own calls stay inside it
    if [ "$ARCH" = "arm64" ]; then NATIVE="-mcpu=native"; else NATIVE="-march=native"; fi
else
    SYM="-Wl,-Bsymbolic"
    NATIVE="-march=native"
fi
try() {   # try with the native flag, then without it (some compilers do not know it). The library is written
          # under another name and moved into place, so a run that has the old one open is not disturbed
    local out="$1"; shift
    local tmp="$out.tmp.$$"
    if ! $CC $BASE $NATIVE "$@" -o "$tmp" -lm 2>/dev/null; then
        echo "  (building $(basename "$out") without $NATIVE)"
        $CC $BASE "$@" -o "$tmp" -lm
    fi
    mv -f "$tmp" "$out"
}
echo "building for $OS $ARCH with $($CC --version | head -1)"
try "$ENG/libtorso.so" -shared "$ENG/torso_engine.c"
try "$ENG/libgbs.so" -ffp-contract=off -shared $SYM "$ENG/gbs_engine.c"
try "$HERE/libpar.so" -ffp-contract=off -shared $SYM "$HERE/par_engine.c"
try "$HERE/libthr.so" -ffp-contract=off -shared $SYM "$HERE/thr_engine.c"
# the Python bindings rebuild a library that is older than its source: make ours newer
touch "$ENG/libtorso.so" "$ENG/libgbs.so" "$HERE/libpar.so" "$HERE/libthr.so"
echo "built: $ENG/libtorso.so $ENG/libgbs.so $HERE/libpar.so $HERE/libthr.so"
