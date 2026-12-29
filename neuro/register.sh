#!/usr/bin/env bash
# Register the addendum: record the commit of the code before any of its variants runs on a test instance.
# Run it once, after committing neuro/ and before the campaign's first test table is looked at:
#     git add neuro && git commit -m "Addendum N: a spiking elimination network with one adaptive threshold, and its time"
#     bash neuro/register.sh
#     git push -u origin addendum-n addendum-n-registered
# It builds the libraries, runs the tests, writes neuro/state/ADDENDUM_REGISTERED (commit, date, hashes, and whether a test-set
# score of the campaign had been seen) and puts the same text into the annotated tag addendum-n-registered. Pushing branch and
# tag makes the date public.
# neuro/run_addendum.py starts runs on test instances only while the working tree is exactly this commit.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || {
    echo "Python 3.10 or newer is needed (the repository's esa_eval.py uses it); $PY is $("$PY" -V 2>&1)."
    echo "Use a newer one:  PYTHON=/path/to/python3 bash $0"; exit 1; }
cd "$REPO"
mkdir -p "$HERE/state"
# the code and the protocol must be a commit; the texts and tables of thesis/ and paper/ and the results may change
CODE=(. ':(exclude)thesis' ':(exclude)paper' ':(exclude)neuro/results' ':(exclude)neuro/dev')
if [ -n "$(git status --porcelain --untracked-files=no -- "${CODE[@]}")" ]; then
    echo "tracked files differ from the last commit (git status). Commit first; nothing was registered."; exit 1
fi
for f in ADDENDUM-N.md analyze_n.py resources.py run_addendum.py run_n.py methods_nm.py par_engine.c par_engine.py \
         thr_engine.c thr_engine.py thr_spikes.py brian_thr.py chip.py energy.py depth.py ref_par.py build.sh ensure_built.py \
         tests/test_theory.py tests/test_threshold.py tests/test_par_decoder.py tests/test_chip.py; do
    git ls-files --error-unmatch "neuro/$f" >/dev/null 2>&1 || { echo "neuro/$f is not committed; nothing was registered."; exit 1; }
done
if [ -f "$HERE/state/ADDENDUM_REGISTERED" ]; then
    echo "already registered:"; cat "$HERE/state/ADDENDUM_REGISTERED"; echo
    echo "A second registration would mean the code changed after the first. Record why in thesis300/DEVIATIONS.md,"
    echo "remove neuro/state/ADDENDUM_REGISTERED by hand, and run again; every run on a test instance made with the"
    echo "old code has to be repeated (remove its folder in neuro/runs/)."
    exit 1
fi
# the record states whether any test-set score of the campaign had been seen; it must be true, so it is asked
if [ -z "${SEEN_TEST_SCORES:-}" ]; then
    read -r -p "Have you looked at any test-set score of the campaign (tables of S, M, L or PACE instances)? [y/N] " SEEN_TEST_SCORES
fi
case "${SEEN_TEST_SCORES:-n}" in
    y|Y|yes|YES) SEEN="yes: registered after test-set scores of the campaign had been looked at (say so in the thesis)" ;;
    *)           SEEN="none: registered before any test-set score of the campaign was looked at" ;;
esac
export SEEN
bash "$HERE/build.sh"
echo "== tests (a few minutes)"
"$PY" "$HERE/tests/test_theory.py" --quick | tail -1
"$PY" "$HERE/tests/test_threshold.py" --quick | tail -1
"$PY" "$HERE/tests/test_par_decoder.py" | tail -1
"$PY" "$HERE/tests/test_chip.py" --quick | tail -1
"$PY" - "$HERE" <<'PYEOF'
import hashlib, json, os, platform, subprocess, sys, time
here = sys.argv[1]
repo = os.path.dirname(here)
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
import numpy
doc = {
    "commit": subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"]).decode().strip(),
    "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    "machine": f"{platform.system()} {platform.machine()} {platform.processor()}",
    "python": platform.python_version(), "numpy": numpy.__version__,
    "sha256": {f: sha(os.path.join(here, f)) for f in
               ["ADDENDUM-N.md", "analyze_n.py", "run_addendum.py", "run_n.py", "methods_nm.py", "par_engine.c",
                "par_engine.py", "thr_engine.c", "thr_engine.py", "thr_spikes.py", "brian_thr.py", "chip.py", "energy.py", "resources.py",
                "depth.py", "ref_par.py", "build.sh", "ensure_built.py"]
               if os.path.exists(os.path.join(here, f))},
    "campaign_test_scores_seen": os.environ.get("SEEN", "not stated"),
}
with open(os.path.join(here, "state", "ADDENDUM_REGISTERED"), "w") as f:
    json.dump(doc, f, indent=1)
print("registered commit", doc["commit"][:12], "on", doc["date"])
PYEOF
git tag -d addendum-n-registered >/dev/null 2>&1 || true
git -c user.name="$(git log -1 --format=%an)" -c user.email="$(git log -1 --format=%ae)" \
    tag -a addendum-n-registered -F "$HERE/state/ADDENDUM_REGISTERED"
echo "Next, in this order:"
echo "  git push -u origin addendum-n addendum-n-registered"
echo "  caffeinate -i $PY neuro/run_addendum.py"
