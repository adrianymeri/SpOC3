#!/usr/bin/env bash
# Every CPU variant of config300.py for a few seconds on one development
# instance, then a resume: each must start, bank a valid submission, stop at
# its level and continue from its checkpoint. (install300.sh runs this.)
set -u
DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(dirname "$DIR")"
cd "$REPO" || exit 1
[ -f "$REPO/campaign/state/env.sh" ] && . "$REPO/campaign/state/env.sh"
PY="${CAMPAIGN_PYTHON:-python3}"
INST="${1:-synth-4}"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
"$PY" - "$T" "$INST" "$PY" <<'PYEOF'
import json, os, subprocess, sys
t, inst, py = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, "thesis300")
import config300 as C
fail = 0
for name, v in C.VARIANT.items():
    if v.get("gpu"):
        continue
    rd = os.path.join(t, name)
    base = [py, "campaign/run_method.py", "--method", v["method"], "--instance", C.instance_path(inst),
            "--run-dir", rd, "--seed", str(v["seed"]), "--quiet"]
    for k, val in sorted(v["params"].items()):
        base += ["--param", f"{k}={json.dumps(val)}"]
    ok = True
    for until in (6, 10):
        r = subprocess.run(base + ["--until-budget", str(until)], capture_output=True, text=True)
        if r.returncode != 0:
            ok = False
            print(r.stdout[-2000:], r.stderr[-2000:])
            break
    st = json.load(open(os.path.join(rd, "status.json"))) if os.path.exists(os.path.join(rd, "status.json")) else {}
    log = open(os.path.join(rd, "log.txt")).read() if os.path.exists(os.path.join(rd, "log.txt")) else ""
    ok = ok and st.get("state") == "slice-done" and (st.get("score") or 0) < 0 and "resumed from" in log
    print(f"{name:<16} {'ok  ' if ok else 'FAIL'} score {st.get('score')} budget {st.get('budget_s')} sessions {st.get('sessions')}")
    fail += 0 if ok else 1
sys.exit(1 if fail else 0)
PYEOF
RC=$?
[ $RC -eq 0 ] && echo "smoke test passed" || echo "smoke test FAILED"
exit $RC
