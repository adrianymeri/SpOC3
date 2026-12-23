#!/usr/bin/env bash
# One-time setup of the thesis campaign on the server, from the repository root:
#     thesis300/install300.sh            check, build, test, build the 300 test instances, GPU, cron
#     thesis300/install300.sh --no-gpu   CPU methods only (campaign/gpu/setup.sh adds cuda-torso later)
# Safe to run again; it does not touch existing runs. It does not start anything.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$DIR")"
CAMP="$REPO/campaign"
PY="$(command -v "${CAMPAIGN_PYTHON:-python3}")" || { echo "python3 not found"; exit 1; }
cd "$REPO" || exit 1
mkdir -p "$DIR/state" "$DIR/runs" "$DIR/results" "$CAMP/state"
ok()   { echo "  [ok]   $*"; }
warn() { echo "  [warn] $*"; }
die()  { echo "  [FAIL] $*"; exit 1; }

echo "== 1. machine"
nproc_all=$(nproc --all 2>/dev/null || echo "?")
cores=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)
free_gb=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc '0-9')
echo "  logical CPUs $nproc_all, physical cores $cores, RAM $(free -g | awk '/Mem:/{print $2}') GB, free disk ${free_gb} GB"
[ "$cores" -ge 16 ] || warn "fewer than 16 physical cores: the plan of thesis300/README.md assumes 32"
[ "${free_gb:-0}" -ge 75 ] || warn "less than 75 GB free: the campaign writes about 55 GB (checkpoints and stored submissions of 5,800 runs)"
if pgrep -f "campaign/supervisor.py" >/dev/null 2>&1; then
  die "an OLA 2027 supervisor (campaign/supervisor.py) is still running on this machine: this campaign needs the same cores"
fi

echo "== 2. toolchain"
command -v make >/dev/null || die "make missing (sudo apt install build-essential)"
command -v cc >/dev/null || die "a C compiler is missing (sudo apt install build-essential)"
$PY -c 'import sys; assert sys.version_info >= (3, 9)' 2>/dev/null || die "python3 >= 3.9 needed"
$PY -c 'import numpy' 2>/dev/null || die "numpy missing for $PY (pip install --user numpy)"
$PY -c 'import scipy' 2>/dev/null || die "scipy missing for $PY (pip install --user scipy)"
$PY -c 'import lightgbm' 2>/dev/null || die "lightgbm missing for $PY (the gbs-trees ablation):  $PY -m pip install --user lightgbm"
command -v flock >/dev/null || die "flock missing (util-linux)"
ok "python $($PY -c 'import sys; print(sys.version.split()[0])'), numpy $($PY -c 'import numpy; print(numpy.__version__)'), lightgbm $($PY -c 'import lightgbm; print(lightgbm.__version__)')"

echo "== 3. engines"
make -s -C "$CAMP/engine" clean >/dev/null; make -s -C "$CAMP/engine" libtorso.so libgbs.so || die "engine build failed"
ok "libtorso.so and libgbs.so built (-march=native)"
$PY "$CAMP/tests/test_engine.py" > "$DIR/state/test_engine.log" 2>&1 && ok "engine matches esa_eval (thesis300/state/test_engine.log)" \
  || die "engine test failed: see thesis300/state/test_engine.log"
$PY "$CAMP/tests/test_gbs_decoder.py" > "$DIR/state/test_gbs_decoder.log" 2>&1 && ok "spiking decoder: exact degrees, caches, reference decoder (thesis300/state/test_gbs_decoder.log)" \
  || die "decoder test failed: see thesis300/state/test_gbs_decoder.log"
$PY "$CAMP/tests/test_gbs_extract.py" > "$DIR/state/test_gbs_extract.log" 2>&1 && ok "torso extraction: tree, heads, extracted orderings, esa_eval; same seed, same run (thesis300/state/test_gbs_extract.log)" \
  || die "extraction test failed: see thesis300/state/test_gbs_extract.log"

echo "== 4. the 300 test instances and the PACE 2017 family"
JOBS=$(( cores > 8 ? 8 : (cores > 1 ? cores - 1 : 1) ))
if $PY "$DIR/generate300.py" --check > "$DIR/state/generate300.log" 2>&1; then
  ok "data300/ is already there and matches the manifest"
else
  echo "  building data300/ (about 250 MB, a few minutes)..."
  $PY "$DIR/generate300.py" --jobs "$JOBS" >> "$DIR/state/generate300.log" 2>&1 \
    && ok "300 test instances built; every file matches thesis300/instances300.json byte for byte" \
    || die "the test instances do not match the manifest: see thesis300/state/generate300.log and thesis300/README.md (copy the archive instead)"
fi

if $PY "$DIR/pace300.py" > "$DIR/state/pace300.log" 2>&1; then
  ok "$(grep -c match "$DIR/state/pace300.log") PACE families built in data_pace/ (33 exact-track, 58 heuristic-track instances); every file matches its manifest"
else
  die "the PACE instances do not match the manifest: see thesis300/state/pace300.log"
fi

echo "== 5. instance structure caches (spectral coordinates, twins, cliques)"
$PY - <<'PYEOF' || die "structure precomputation failed"
import sys
sys.path.insert(0, "thesis300"); sys.path.insert(0, "campaign")
import config300 as C, torso_engine as te, structure
for k, inst in enumerate(C.INSTANCES, 1):
    structure.load(te.Engine(C.instance_path(inst)))
    if k % 50 == 0:
        print(f"  ... {k}/{len(C.INSTANCES)}", flush=True)
print("  [ok]   structure cached for", len(C.INSTANCES), "instances")
PYEOF

echo "== 6. smoke test: every variant for a few seconds on one development instance"
bash "$DIR/tests/smoke300.sh" > "$DIR/state/smoke300.log" 2>&1 && ok "every variant starts, checkpoints and resumes (thesis300/state/smoke300.log)" \
  || die "smoke test failed: see thesis300/state/smoke300.log"

echo "== 7. GPU (cuda-torso)"
{ grep -v '^export CAMPAIGN_PYTHON=' "$CAMP/state/env.sh" 2>/dev/null; echo "export CAMPAIGN_PYTHON=$PY"; } > "$CAMP/state/env.sh.tmp"
mv "$CAMP/state/env.sh.tmp" "$CAMP/state/env.sh"
if [ "${1:-}" = "--no-gpu" ]; then
  rm -f "$CAMP/state/cuda_backend"
  echo "skipped by --no-gpu" > "$CAMP/state/NO_GPU"
  warn "GPU skipped: cuda-torso will not run (campaign/gpu/setup.sh adds it later)"
else
  # the OLA campaign's own supervisor must never start from this clone
  echo "this clone runs the thesis campaign (thesis300/); the OLA 2027 campaign is not run here" > "$CAMP/state/STOP"
  bash "$CAMP/gpu/setup.sh" || warn "campaign/gpu/setup.sh can be run again later"
fi
echo "this clone runs the thesis campaign (thesis300/); the OLA 2027 campaign is not run here" > "$CAMP/state/STOP"

echo "== 8. start at boot + keepalive"
LINE1="@reboot $DIR/start300.sh >> $DIR/state/cron.log 2>&1"
LINE2="*/5 * * * * $DIR/start300.sh >> $DIR/state/cron.log 2>&1"
if command -v crontab >/dev/null && (crontab -l 2>/dev/null; true) >/dev/null; then
  ( crontab -l 2>/dev/null | grep -v "$DIR/start300.sh"; echo "$LINE1"; echo "$LINE2" ) | crontab - \
    && ok "cron: start at boot and check every 5 minutes" || warn "crontab refused the entries"
else
  warn "no crontab: run thesis300/start300.sh after a reboot"
fi
# until start300.sh --resume is run on purpose, the cron entries do nothing
[ -f "$DIR/state/supervisor.log" ] || echo "installed $(date '+%F %T'); thesis300/start300.sh --resume starts the campaign" > "$DIR/state/STOP"

echo
"$PY" "$DIR/supervisor300.py" --plan | sed 's/^/  /'
echo
echo "Ready. Start the campaign with:   thesis300/start300.sh --resume"
echo "Daily:  thesis300/status300.sh   |   copy to the Mac: thesis300/snapshot300.sh   |   stop: thesis300/stop300.sh"
echo "The test set stays locked until thesis300/unlock_test.sh is run (after phase A has been reviewed)."
