#!/usr/bin/env bash
# Run the six ucgm / turb_ucgm v200 UVB models one after another on GPU 0.
# See inputs/hydro/turb_ucgm/README.md.
#
#   scripts/run_ucgm_queue.sh start    launch the queue detached (survives logout)
#   scripts/run_ucgm_queue.sh status   progress of every run
#   scripts/run_ucgm_queue.sh stop     stop the queue and the current run
#
# "start" again after a stop, crash or reboot: finished runs (DONE file) are skipped and
# an unfinished run continues from its newest restart file. A failed run does not stop
# the queue; the next one starts.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${ROOT}/scripts/$(basename "${BASH_SOURCE[0]}")"
DATA="${DATA:-/data/data_meemik/RunawayBH/sim_data}"
QLOG="${DATA}/ucgm_queue.log"
LOCK="${DATA}/ucgm_queue.lock"
PIDF="${DATA}/ucgm_queue.pid"
NDIAG=100      # cycles between log lines (overrides <time>/ndiag; diagnostics only)

# <pgen>/<input name>, in run order
RUNS=(
  ucgm/ucgm_v200_uvb_T5e5                  # Run1: T = 5e5 K
  turb_ucgm/turb_ucgm_v200_uvb             # Run2: turbulence, T = 1e6 K
  turb_ucgm/turb_ucgm_v200_uvb_T5e5        # Run3: turbulence, T = 5e5 K
  ucgm/ucgm_v200_uvb_T5e5_Md01             # Run4: T = 5e5 K, Mdot = 0.1
  turb_ucgm/turb_ucgm_v200_uvb_T5e5_Md01   # Run5: turbulence, T = 5e5 K, Mdot = 0.1
  ucgm/ucgm_v200_uvb_Md01                  # Run6: T = 1e6 K, Mdot = 0.1
)

outdir() { echo "${DATA}/${1%%/*}/athenak_3d_runs/${1##*/}"; }
say() { echo "$(date '+%F %T')  $*"; }

run_one() {
  local pgen="${1%%/*}" name="${1##*/}" out exe inp rst rc
  out="$(outdir "$1")"
  exe="${ROOT}/build_${pgen}_sp/src/athena"
  inp="${ROOT}/inputs/hydro/${pgen}/${name}.athinput"
  if [ -f "${out}/DONE" ]; then say "SKIP  ${name} (DONE)"; return; fi
  mkdir -p "${out}"
  rst="$(ls -t "${out}"/rst/*.rst 2>/dev/null | head -n 1)"
  local args=(-i "${inp}")
  if [ -n "${rst}" ]; then
    args=(-r "${rst}")
  else
    cp "${inp}" "${out}/"
  fi
  say "START ${name} ${rst:+(restart from ${rst##*/})}"
  echo "##### $(date '+%F %T') ${exe} ${args[*]}" >> "${out}/run.out"
  "${exe}" "${args[@]}" -d "${out}" "time/ndiag=${NDIAG}" \
      >> "${out}/run.out" 2>> "${out}/run.err" < /dev/null 9>&-
  rc=$?
  if [ ${rc} -eq 0 ] && tail -n 20 "${out}/run.out" | grep -q 'Terminating on time limit'
  then
    date '+%F %T' > "${out}/DONE"
    say "DONE  ${name}"
  else
    say "FAIL  ${name} (exit code ${rc}); see ${out}/run.out and run.err"
  fi
}

queue() {
  exec 9> "${LOCK}"
  flock -n 9 || { say "another queue holds ${LOCK}"; exit 1; }
  echo $$ > "${PIDF}"
  export CUDA_VISIBLE_DEVICES=0
  say "QUEUE start, PID $$"
  for r in "${RUNS[@]}"; do run_one "$r"; done
  say "QUEUE end"
  rm -f "${PIDF}"
}

running() {   # true if PIDF names a live queue started from this script
  [ -f "${PIDF}" ] && ps -o args= -p "$(cat "${PIDF}")" 2>/dev/null | grep -q '_queue$'
}

case "${1:-}" in
  start)
    if running; then echo "Queue already running, PID $(cat "${PIDF}")"; exit 1; fi
    if pgrep -x athena; then echo "Error: another athena is using the GPU"; exit 1; fi
    for r in "${RUNS[@]}"; do
      for f in "${ROOT}/build_${r%%/*}_sp/src/athena" "${ROOT}/inputs/hydro/${r}.athinput"
      do [ -f "$f" ] || { echo "Error: missing $f"; exit 1; }; done
    done
    mkdir -p "${DATA}"
    setsid nohup "${SELF}" _queue >> "${QLOG}" 2>&1 < /dev/null &
    sleep 2
    running && echo "Queue started, PID $(cat "${PIDF}"); log: ${QLOG}" ;;
  _queue) queue ;;
  stop)
    # the queue is a session leader, so its process group holds only it and its athena
    if running; then kill -TERM -- "-$(cat "${PIDF}")"; rm -f "${PIDF}"; echo stopped
    else echo "Queue not running"; fi ;;
  status)
    if running; then echo "Queue running, PID $(cat "${PIDF}")"
    else echo "Queue NOT running"; fi
    for r in "${RUNS[@]}"; do
      o="$(outdir "$r")"
      if [ -f "${o}/DONE" ]; then s="done $(cat "${o}/DONE")"
      elif [ -f "${o}/run.out" ]; then s="$(grep 'cycle=' "${o}/run.out" | tail -n 1)"
      else s="pending"; fi
      printf '%-36s %s\n' "${r##*/}" "${s}"
    done ;;
  *) echo "Usage: $0 start|status|stop"; exit 1 ;;
esac
