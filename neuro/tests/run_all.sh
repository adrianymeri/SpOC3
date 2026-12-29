#!/usr/bin/env bash
# Every test of the addendum, on development instances only. About ten minutes; --quick: about one.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || {
    echo "Python 3.10 or newer is needed (the repository's esa_eval.py uses it); $PY is $("$PY" -V 2>&1)."
    echo "Use a newer one:  PYTHON=/path/to/python3 bash $0"; exit 1; }
bash "$HERE/../build.sh" || exit 1
rc=0
for t in test_theory test_threshold test_par_decoder test_chip; do
    echo "== $t"
    "$PY" "$HERE/$t.py" "$@" | tail -${TAIL:-40} || rc=1
done
if "$PY" -c 'import brian2' 2>/dev/null; then
    echo "== the network with one adaptive threshold in Brian 2"
    "$PY" "$HERE/../brian_thr.py" --random 30 || rc=1
fi
echo "== the campaign's own tests still pass (its decoder, readout and stars are untouched)"
for t in test_gbs_decoder test_gbs_extract test_gbs_star; do
    "$PY" "$HERE/../../campaign/tests/$t.py" > /tmp/$t.log 2>&1 && echo "  [ok]   $t" || { echo "  [FAIL] $t (/tmp/$t.log)"; rc=1; }
done
exit $rc
