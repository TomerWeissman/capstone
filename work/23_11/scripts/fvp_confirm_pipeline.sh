#!/usr/bin/env bash
# Forecast vs prediction confirmation (brief 2, step 3; H99, H100, H101 as pre-registered in commit 8b6cae4).
# One detached, sequential driver; one heavy step at a time. Template: panel60_pipeline.sh.
#
# Stages (each skipped when its marker work/23_11/results/fvp_confirm/stage_<id>.done exists):
#   A1  pooled CNN-LSTM (F4) frames on the 280 new panel60 patients, by inference (fvp_confirm.py pooled-frames)
#   A2  score H99 and H101 once (fvp_confirm.py score --claims H99,H101)
#   A3  verdicts_h99_h101.md (fvp_confirm.py verdicts --claims H99,H101)     <- the first two verdicts land here
#   B   train the 5-member ensemble (F5), 280 patients x 5 members (fvp_confirm_train_ens.py, about 3 to 3.5 h);
#       resumes per member from its checkpoint, so a crash loses at most one member
#   C   ensemble-mean frames (fvp_confirm.py ens-frames)
#   D   score H100 once (fvp_confirm.py score --claims H100)
#   E   verdicts.md with all three claims, plus figures (fvp_confirm.py verdicts --claims H99,H100,H101)
#
# Launch:  cd ~/capstone && nohup nice -n 10 bash work/23_11/scripts/fvp_confirm_pipeline.sh \
#              > work/23_11/results/fvp_confirm/pipeline.nohup 2>&1 &
# Resume after a crash or a stop: run the same command again (done stages are skipped, training resumes).
# STOP_AFTER=<stage id> stops after that stage.
# Log: work/23_11/results/fvp_confirm/pipeline.log (timestamps, stage exit codes, free -m every 2 minutes).
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f pyproject.toml ] && [ "$PWD" != / ]; do cd ..; done; pwd)"
WEEK="$ROOT/work/23_11"
SCRIPTS="$WEEK/scripts"
OUT="$WEEK/results/fvp_confirm"
PY="${PY:-$HOME/capstone_venv/bin/python}"
LOG="$OUT/pipeline.log"
STOP_AFTER="${STOP_AFTER:-}"
MIN_START_MB=1500   # wait before a stage until this much memory is available
mkdir -p "$OUT"
cd "$ROOT" || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG"; }
mem() { free -m | awk 'NR==2{printf "free -m: total %s used %s free %s available %s MB", $2, $3, $4, $7}'; }
avail() { free -m | awk 'NR==2{print $7}'; }

exec 9> "$OUT/pipeline.lock"
if ! flock -n 9; then log "another fvp_confirm_pipeline.sh holds $OUT/pipeline.lock; exiting"; exit 5; fi

sampler() { while sleep 120; do log "  [mem] $(mem)"; done; }
sampler & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

HEAVY='(train_[a-z0-9_]*|build_metabonet_panel|score_2x2x2|panel60_frames|fvp_confirm[a-z_]*|forecast_vs_prediction_explore|benchmark_explore|benchmark_confirm|figures_2x2x2)[.]py'

wait_ready() {  # $1 = stage name. Wait (up to 60 min) for memory and for no other heavy project process.
  local tries=0
  while true; do
    local other
    other=$(ps -eo pid=,args= | awk -v pat="$HEAVY" '$2 ~ /python[0-9.]*$/ && $0 ~ pat' || true)
    if [ "$(avail)" -ge "$MIN_START_MB" ] && [ -z "$other" ]; then return 0; fi
    if [ $tries -ge 60 ]; then log "STOP before stage $1: still waiting after 60 min ($(mem); other: ${other:-none})"; exit 4; fi
    [ $tries -eq 0 ] && log "waiting before stage $1 ($(mem); other: ${other:-none})"
    tries=$((tries + 1)); sleep 60
  done
}

run_stage() {  # $1 = stage id, $2 = description, rest = command. Skips if done; stops the pipeline on failure.
  local id="$1" desc="$2"; shift 2
  if [ -f "$OUT/stage_$id.done" ]; then log "stage $id ($desc): done earlier, skipped"; return 0; fi
  wait_ready "$id"
  log "stage $id ($desc): start; $(mem)"
  log "  cmd: $*"
  local t0=$SECONDS
  "$@"
  local rc=$?
  log "stage $id ($desc): exit $rc after $((SECONDS - t0)) s; $(mem)"
  if [ $rc -ne 0 ]; then
    log "STOP: stage $id failed; pipeline stopped (fix, then rerun the launch command to resume)"
    exit $rc
  fi
  date '+%Y-%m-%d %H:%M:%S' > "$OUT/stage_$id.done"
  if [ "$STOP_AFTER" = "$id" ]; then log "STOP_AFTER=$id: stopping as asked"; exit 0; fi
}

C="$SCRIPTS/fvp_confirm.py"
log "==== pipeline start (pid $$, nice $(nice), python $PY); $(mem)"

run_stage A1 "pooled CNN-LSTM frames (inference)" "$PY" "$C" pooled-frames >> "$OUT/stage_A1.out" 2>&1
run_stage A2 "score H99, H101" "$PY" "$C" score --claims H99,H101 >> "$OUT/stage_A2.out" 2>&1
run_stage A3 "verdicts H99, H101" "$PY" "$C" verdicts --claims H99,H101 >> "$OUT/stage_A3.out" 2>&1
log "  H99 / H101 verdicts written: $OUT/verdicts_h99_h101.md"

run_stage B "train ensemble5, 280 patients x 5 members" \
  "$PY" "$SCRIPTS/fvp_confirm_train_ens.py" >> "$OUT/train_ens.stdout" 2>&1
log "  $(tail -1 "$OUT/train_ens.log")"

run_stage C "ensemble-mean frames" "$PY" "$C" ens-frames >> "$OUT/stage_C.out" 2>&1
run_stage D "score H100" "$PY" "$C" score --claims H100 >> "$OUT/stage_D.out" 2>&1
run_stage E "verdicts.md (H99, H100, H101) and figures" "$PY" "$C" verdicts --claims H99,H100,H101 >> "$OUT/stage_E.out" 2>&1
log "==== pipeline finished: $OUT/verdicts.md; $(mem)"
