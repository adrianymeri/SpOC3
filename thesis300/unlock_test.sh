#!/usr/bin/env bash
# Open the test set. The supervisor runs this once, when phase A is complete and
# select300.py has picked the configuration (with state/HOLD in place nothing
# happens by itself; then run select300.py, this, and restart300.sh).
#     thesis300/unlock_test.sh
# It checks the 391 test instances against their manifests and the working tree
# against its commit, and records the commit and the selection that are frozen
# from then on in thesis300/state/TEST_UNLOCKED. After that the supervisor starts
# test-set runs only while the code is exactly that commit (it pauses and says so
# in STATUS.txt otherwise). Do not pull or edit code in this clone after this point.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$DIR")"
cd "$REPO" || exit 1
[ -f "$REPO/campaign/state/env.sh" ] && . "$REPO/campaign/state/env.sh"
[ -f "$DIR/state/env.sh" ] && . "$DIR/state/env.sh"
PY="${CAMPAIGN_PYTHON:-python3}"
STATE="$DIR/state"
[ -n "${THESIS300_TEST:-}" ] && STATE="$THESIS300_TEST/state"      # the miniature campaign of the tests
mkdir -p "$STATE"
if [ -f "$STATE/TEST_UNLOCKED" ]; then
  echo "the test set is already unlocked:"; cat "$STATE/TEST_UNLOCKED"; echo; exit 0
fi
[ -f "$STATE/selection.json" ] || { echo "no configuration has been selected (python3 thesis300/select300.py): not unlocking"; exit 1; }
"$PY" "$DIR/generate300.py" --check || { echo "the test instances do not match the manifest: not unlocking"; exit 1; }
"$PY" "$DIR/pace300.py" || { echo "the PACE instances do not match their manifests: not unlocking"; exit 1; }
if ! git rev-parse HEAD >/dev/null 2>&1; then
  echo "this is not a git clone: the frozen commit cannot be recorded. Not unlocking."; exit 1
fi
DIRTY=$(git status --porcelain --untracked-files=no | head -20)
if [ -n "$DIRTY" ] && [ "${1:-}" != "--allow-dirty" ] && [ -z "${THESIS300_TEST:-}" ]; then
  echo "tracked files differ from the commit:"; echo "$DIRTY"
  echo "commit them (or discard them) first, so that the frozen state is a commit."; exit 1
fi
"$PY" - "$DIR" "$([ -n "$DIRTY" ] && echo 1 || echo 0)" "$STATE" <<'PYEOF'
import hashlib, json, os, subprocess, sys, time
d, dirty, state = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
sel = open(os.path.join(state, "selection.json"), "rb").read()
def git(*a):
    return subprocess.run(["git"] + list(a), capture_output=True, text=True).stdout.strip()
def ver(m):
    try:
        return __import__(m).__version__
    except Exception:
        return None
doc = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": git("rev-parse", "HEAD"),
       "branch": git("rev-parse", "--abbrev-ref", "HEAD"), "dirty": dirty,
       "selection": json.loads(sel)["decision"], "selection_sha256": hashlib.sha256(sel).hexdigest(),
       "manifest_sha256": hashlib.sha256(open(os.path.join(d, "instances300.json"), "rb").read()).hexdigest(),
       "pace_manifest_sha256": hashlib.sha256(open(os.path.join(d, "instances_pace.json"), "rb").read()).hexdigest(),
       "pace_h_manifest_sha256": hashlib.sha256(open(os.path.join(d, "instances_pace_h.json"), "rb").read()).hexdigest(),
       "frozen_networks_sha256": open(os.path.join(d, "frozen", "SHA256SUMS")).read().split()[::2],
       "python": sys.version.split()[0], "numpy": ver("numpy"), "scipy": ver("scipy"),
       "lightgbm": ver("lightgbm"), "xgboost": ver("xgboost")}
tmp = os.path.join(state, "TEST_UNLOCKED.tmp")
with open(tmp, "w") as f:
    json.dump(doc, f, indent=1)
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp, os.path.join(state, "TEST_UNLOCKED"))
print("test set unlocked; frozen commit", doc["commit"], "--", doc["selection"])
PYEOF
