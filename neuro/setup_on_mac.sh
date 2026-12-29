#!/usr/bin/env bash
# setup_on_mac.sh -- put the addendum on a machine and check that everything works there.
#
#   bash setup_on_mac.sh [path/to/SpOC3-neuro-addendum-v2.zip] [target folder]
#
# Defaults: the zip next to this script or in ~/Downloads; target ~/spoc3-addendum (must not exist yet).
# It makes a NEW clone of the repository on the campaign's frozen commit, unpacks the addendum into it, checks every
# file against the manifest, builds the libraries, runs the quick tests, builds the test graphs and checks them against the
# campaign's manifests, and makes a two-minute trial on development instances. It does not commit, register or start the
# experiment: it prints those commands at the end.
# Nothing here touches the campaign's clone on the server, and no method runs on a test instance.
#
#   REPO_URL=/path/to/an/existing/clone bash setup_on_mac.sh ...     clone from a local copy (no network needed)
set -euo pipefail

COMMIT=eb03188
REPO_URL="${REPO_URL:-https://github.com/adrianymeri/SpOC3.git}"
SELF="$(cd "$(dirname "$0")" && pwd)"
ZIP="${1:-}"
TARGET="${2:-$HOME/spoc3-addendum}"
PY="${PYTHON:-}"

die() { echo; echo "STOPPED: $*" >&2; exit 1; }
step() { echo; echo "== $*"; }

if [ -z "$ZIP" ]; then
    for c in "$SELF/SpOC3-neuro-addendum-v2.zip" "$PWD/SpOC3-neuro-addendum-v2.zip" "$HOME/Downloads/SpOC3-neuro-addendum-v2.zip"; do
        if [ -f "$c" ]; then ZIP="$c"; break; fi
    done
fi
[ -n "$ZIP" ] && [ -f "$ZIP" ] || die "the zip was not found. Give its path: bash setup_on_mac.sh /path/to/SpOC3-neuro-addendum-v2.zip"
ZIP="$(cd "$(dirname "$ZIP")" && pwd)/$(basename "$ZIP")"
[ ! -e "$TARGET" ] || die "$TARGET exists already. Give another target folder as the second argument (a new clone is made there; an existing clone is never changed)."

step "what this machine has"
command -v git >/dev/null || die "git is missing (macOS: xcode-select --install)"
command -v cc >/dev/null || die "a C compiler is missing (macOS: xcode-select --install)"
command -v unzip >/dev/null || die "unzip is missing"
# Python 3.10 or newer: the repository's port of ESA's evaluator (esa_eval.py) needs it. The python3 that comes with
# the macOS command line tools is 3.9, so look for a newer one as well.
ok_version() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }
if [ -n "$PY" ]; then
    command -v "$PY" >/dev/null || die "PYTHON=$PY was not found"
    ok_version "$PY" || die "PYTHON=$PY is $("$PY" -V 2>&1); Python 3.10 or newer is needed"
else
    for c in python3 python3.14 python3.13 python3.12 python3.11 python3.10 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
        if command -v "$c" >/dev/null && ok_version "$c"; then
            if [ -z "$PY" ]; then PY="$c"; fi
            if "$c" -c 'import numpy, scipy' 2>/dev/null; then PY="$c"; break; fi
        fi
    done
    [ -n "$PY" ] || die "no Python 3.10 or newer was found (python3 here is $(python3 -V 2>&1 || echo missing)). Install one (python.org, or: brew install python) and run again, or set PYTHON=/path/to/python3."
fi
if ! "$PY" -c 'import numpy, scipy' 2>/dev/null; then
    VENV="$TARGET-venv"                      # a private environment: a system or Homebrew Python may refuse pip
    echo "numpy and scipy are missing for $PY ($("$PY" -V 2>&1)); installing them in a private environment, $VENV"
    { "$PY" -m venv "$VENV" && "$VENV/bin/python" -m pip install -q numpy scipy; } \
        || die "could not install numpy and scipy in $VENV. Is the network up? If it is, choose another Python: PYTHON=/path/to/python3.12 bash $0"
    PY="$VENV/bin/python"
fi
export PYTHON="$PY"
echo "$(uname -s) $(uname -m); $("$PY" -V 2>&1); $("$PY" -c 'import numpy, scipy; print("numpy", numpy.__version__, "scipy", scipy.__version__)'); $(cc --version | head -1)"

step "a new clone on the campaign's frozen commit $COMMIT, in $TARGET"
git clone -q "$REPO_URL" "$TARGET" || die "could not clone $REPO_URL"
cd "$TARGET"
git cat-file -e "$COMMIT^{commit}" 2>/dev/null || git fetch -q origin thesis/gbs-spiking || true
git cat-file -e "$COMMIT^{commit}" 2>/dev/null || die "commit $COMMIT is not in this clone (branch thesis/gbs-spiking of $REPO_URL)"
git checkout -q -b addendum-n "$COMMIT"
[ ! -e neuro ] || die "this commit already has a folder neuro/: it is not the frozen commit"

step "unpacking the addendum and checking every file"
unzip -q "$ZIP"
[ -f neuro/MANIFEST.sha256 ] || die "the zip has no neuro/MANIFEST.sha256: it is not the complete addendum"
if command -v shasum >/dev/null; then SUM="shasum -a 256"; else SUM="sha256sum"; fi
if ! $SUM -c neuro/MANIFEST.sha256 > /tmp/addendum_manifest_check.txt 2>&1; then
    grep -v ': OK$' /tmp/addendum_manifest_check.txt | head -20
    die "some files differ from the manifest: the zip was damaged on the way. Download it again."
fi
echo "$(grep -c ': OK$' /tmp/addendum_manifest_check.txt) files, all as in the manifest"

step "building the libraries"
bash neuro/build.sh

step "quick tests (about a minute)"
PYTHON="$PY" bash neuro/tests/run_all.sh --quick || die "a test failed on this machine. Do not register or run anything; send the output above."

step "building the 391 test graphs and checking them against the campaign's manifests (a few minutes; nothing runs on them)"
if ! "$PY" thesis300/generate300.py --jobs 4 > /tmp/addendum_generate.txt 2>&1; then
    TAR=""
    for c in "$SELF/data300.tar.xz" "$SELF/../data300.tar.xz" "$(dirname "$ZIP")/data300.tar.xz" "$(dirname "$ZIP")/../data300.tar.xz"; do
        if [ -f "$c" ]; then TAR="$c"; break; fi
    done
    [ -n "$TAR" ] || die "the graphs built here differ from the manifest (/tmp/addendum_generate.txt). Put data300.tar.xz next to the zip and start again."
    echo "the graphs built here differ from the manifest; using $TAR"
    rm -rf data300 && tar xJf "$TAR"
    "$PY" thesis300/generate300.py --check > /tmp/addendum_generate.txt 2>&1 || die "data300.tar.xz does not match the manifest either (/tmp/addendum_generate.txt)"
fi
tail -1 /tmp/addendum_generate.txt
"$PY" thesis300/pace300.py > /tmp/addendum_pace.txt 2>&1 || die "the PACE graphs do not match their manifests (/tmp/addendum_pace.txt)"
tail -1 /tmp/addendum_pace.txt

step "a two-minute trial of the whole machinery on two development instances"
"$PY" neuro/run_addendum.py --trial --only synth-1 small-graph || die "the trial failed (see neuro/state/driver.log)"
rm -rf neuro/trial_runs

cat <<MSG

== everything works on this machine. Next, in $TARGET:

   cd "$TARGET"
   git add neuro
   git commit -m "Addendum N: a spiking elimination network with one adaptive threshold, and its time"
   PYTHON=$PY bash neuro/register.sh
   git push -u origin addendum-n addendum-n-registered
   caffeinate -i $PY neuro/run_addendum.py

   register.sh asks whether you have seen a test-set score of the campaign; answer truthfully.
   The last command makes 1,756 runs, about 293 CPU-hours. Ctrl-C stops it cleanly, the same command continues.
   Keep the Mac plugged in with the lid open. When it is done:

   $PY neuro/analyze_n.py --esa
   $PY neuro/resources.py
MSG
