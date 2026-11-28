#!/usr/bin/env bash
# Panel60 replication pipeline (H91 to H94): one detached, sequential driver. One heavy step at a time.
#
# Stages (each skipped when its done-marker exists in work/23_11/results/panel60/; training stages also resume
# per patient from their checkpoints, so a crash loses at most one patient):
#   1  build panel60 (build_metabonet_panel.py 60 -> data/processed/metabonet_panel60/), alone; the build's own
#      memory guard stops it (exit 3) if available memory drops under 1000 MB, and then the whole pipeline stops
#   1b reuse check: are the original 20 per study identical in panel60? -> reuse_decision.txt (reuse | retrain)
#   2  temporal MLP for the new patients (all panel60 patients if retrain) -> panel60_<Src>_temporal_mlp_rep
#   3  CNN-LSTM, same patients -> panel60_<Src>_cnn_lstm_rep
#   4  frames, then score_2x2x2.py --panel60 new (tag p60new, primary) and --panel60 all (tag p60all,
#      secondary), each followed by --verdicts, then figures_2x2x2.py for both tags
#
# Launch: nohup nice -n 10 bash work/23_11/scripts/panel60_pipeline.sh > work/23_11/results/panel60/pipeline.nohup 2>&1 &
# Resume after a crash: run the same command again. STOP_AFTER=<stage> (1, 1b, 2, 3) stops after that stage.
# Log: work/23_11/results/panel60/pipeline.log (timestamps, stage exit codes, free -m every 2 minutes).
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && while [ ! -f pyproject.toml ] && [ "$PWD" != / ]; do cd ..; done; pwd)"
WEEK="$ROOT/work/23_11"
SCRIPTS="$WEEK/scripts"
OUT="$WEEK/results/panel60"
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

sampler() { while sleep 120; do log "  [mem] $(mem)"; done; }
sampler & SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

wait_ready() {  # $1 = stage name. Wait (up to 60 min) for memory and for no other training/build process.
  local tries=0
  while true; do
    local other
    other=$(ps -eo pid=,args= | awk '$2 ~ /python[0-9.]*$/ && $0 ~ /(train_temporal_mlp|train_panel60|build_metabonet_panel|score_2x2x2|panel60_frames)\.py/' || true)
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
    [ $rc -eq 3 ] && log "STOP: memory guard tripped in stage $id; pipeline stopped (rerun the launch command to resume)"
    log "STOP: stage $id failed; pipeline stopped"
    exit $rc
  fi
  date '+%Y-%m-%d %H:%M:%S' > "$OUT/stage_$id.done"
  if [ "$STOP_AFTER" = "$id" ]; then log "STOP_AFTER=$id: stopping as asked"; exit 0; fi
}

log "==== pipeline start (pid $$, nice $(nice), python $PY); $(mem)"

run_stage 1 "build panel60" \
  "$PY" "$SCRIPTS/build_metabonet_panel.py" 60 --chunk 20 --min-avail-mb 1000 \
  >> "$OUT/build_panel60.log" 2>&1
grep -E "patients from|STOP|runtime" "$OUT/build_panel60.log" | tail -12 | sed 's/^/  build: /' >> "$LOG"

run_stage 1b "reuse check" "$PY" "$SCRIPTS/panel60_reuse_check.py" >> "$OUT/reuse_check.log" 2>&1
DECISION=$(cat "$OUT/reuse_decision.txt")
tail -1 "$OUT/reuse_check.log" | sed 's/^/  /' >> "$LOG"
if [ "$DECISION" = "reuse" ]; then WHICH=new; REUSE=--reuse-original; else WHICH=all; REUSE=; fi
log "reuse decision: $DECISION -> train --which $WHICH"

run_stage 2 "train temporal MLP ($WHICH)" \
  "$PY" "$SCRIPTS/train_panel60.py" temporal_mlp --which "$WHICH" > "$OUT/train_temporal_mlp.stdout" 2>&1
log "  $(tail -1 "$OUT/train_temporal_mlp.log")"

run_stage 3 "train CNN-LSTM ($WHICH)" \
  "$PY" "$SCRIPTS/train_panel60.py" cnn_lstm --which "$WHICH" > "$OUT/train_cnn_lstm.stdout" 2>&1
log "  $(tail -1 "$OUT/train_cnn_lstm.log")"

run_stage 4a "frames" "$PY" "$SCRIPTS/panel60_frames.py" $REUSE >> "$OUT/frames.log" 2>&1

run_stage 4b "score p60new (primary)" \
  "$PY" "$SCRIPTS/score_2x2x2.py" --panel60 new --tag p60new > "$OUT/score_p60new.nohup" 2>&1
run_stage 4c "score p60all (secondary)" \
  "$PY" "$SCRIPTS/score_2x2x2.py" --panel60 all --tag p60all $REUSE > "$OUT/score_p60all.nohup" 2>&1

run_stage 4d "verdicts" bash -c "'$PY' '$SCRIPTS/score_2x2x2.py' --panel60 new --tag p60new --verdicts && \
  '$PY' '$SCRIPTS/score_2x2x2.py' --panel60 all --tag p60all $REUSE --verdicts" >> "$OUT/verdicts.log" 2>&1
grep -A6 "Summary of draft verdicts" "$OUT/verdict_inputs_p60new.md" | sed 's/^/  p60new: /' >> "$LOG"
grep -A6 "Summary of draft verdicts" "$OUT/verdict_inputs_p60all.md" | sed 's/^/  p60all: /' >> "$LOG"

run_stage 4e "figures" bash -c "for t in p60new p60all; do '$PY' '$SCRIPTS/figures_2x2x2.py' --tag \$t \
  --results '$OUT' --figures '$OUT/figures' || exit 1; done" >> "$OUT/figures.log" 2>&1

log "==== pipeline finished; $(mem)"
