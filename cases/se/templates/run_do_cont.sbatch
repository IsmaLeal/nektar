#!/bin/bash
#SBATCH -N 1
#SBATCH -n 18
#SBATCH --time 7-00:00:00
#SBATCH --signal=B:TERM@600
#SBATCH --output /scratch/lealaske/nektar/cases/se/runs/logs/do_cont_%A_%a.out
#
# run_do_cont.sbatch -- continues the DO run of row SLURM_ARRAY_TASK_ID+1 of
# do_sweep.tsv (the run run_do.sbatch made) up to the end time given as first
# argument, in the same run directory, as one more segment. Segment 0 is the
# run itself (casefile.xml, run.log, fuentes/do/, series/measures.h5 ...);
# segment k >= 1 writes casefile_ck.xml (made from casefile.xml),
# geometry_ck.xml (a copy of geometry.xml: the session is named after the
# first file, so the final field is geometry_ck.fld), geometry_ck.opt,
# run_ck.log, series/measures_ck.h5, series/axis_v_ck.his,
# series/energy_ck.mdl, fuentes/chks_ck/ and fuentes/do_ck/. Earlier segments
# are left untouched.
#
# The new segment restarts from a DO archive fuentes/do*/casefile.do_<step>.fld
# (mean u,v,p, modes, Y and forcing state) of the last segment: its last one
# if the segment finished ("Total Computation Time" in its log), else (time
# limit, scancel, node failure, crash) the newest one before the last, which
# may be half written. An archive counts only if its Info.xml holds the time;
# a segment with none falls back to the segment before it. The restart time is
# the time in Info.xml (<step> counts from the start of its segment). A last
# segment k >= 1 that failed before its first step (no "Steps:" in its log) is
# deleted and k is reused. A run whose last log changed less than an hour ago
# may still be running: refused.
#
# Launch from the templates dir:
#   sbatch --array=34,35,50-77 run_do_cont.sbatch 6500
set -eu

T_NEW=$1                                       # new end time, an integer
TPL=$HOME/nektar/cases/se/templates
ROOT=/scratch/lealaske/nektar/cases/se/runs
SOLVER=$HOME/nektar/build/solvers/IncNavierStokesSolver/IncNavierStokesSolver

# --- the run of the row -----------------------------------------------------
ROW=$((SLURM_ARRAY_TASK_ID + 1))
read -r RE SIGMA S NP STRIDE SEED T_END EPS FSEED < <(sed -n "${ROW}p" "$TPL/do_sweep.tsv")
[ -n "${EPS:-}" ] || { echo "error: row $ROW of do_sweep.tsv is missing or short" >&2; exit 1; }
FSEED=${FSEED:-$SEED}
RUN=$ROOT/Re${RE}_sig${SIGMA}/do_Re${RE}_sig${SIGMA}_S${S}_Np${NP}_seed${SEED}
[ "$FSEED" = "$SEED" ] || RUN=${RUN}_frc${FSEED}
cd "$RUN"
grep -Eq "DOInvCovRegEps *= *$EPS " casefile.xml || { echo "error: $RUN/casefile.xml is not eps $EPS" >&2; exit 1; }
grep -q "<P> TimeStep *= *0.01 </P>" casefile.xml || { echo "error: $RUN/casefile.xml: TimeStep is not 0.01" >&2; exit 1; }

# --- segments: the last one and the index of the new one -------------------
sfx() { [ "$1" = 0 ] || echo "_c$1"; }         # file suffix of segment k: none for 0, _ck after
LAST=0
while [ -e "casefile_c$((LAST + 1)).xml" ]; do LAST=$((LAST + 1)); done
L=$(sfx "$LAST")
# a running solver writes its log every 100 steps (up to 140 s at S = 20)
AGE=$(( $(date +%s) - $(stat -c %Y "casefile$L.xml" "run$L.log" 2>/dev/null | sort -n | tail -1) ))
[ "$AGE" -ge 3600 ] || { echo "error: $RUN/run$L.log changed $AGE s ago, segment $LAST may still be running: check squeue -u $USER and the end of the log" >&2; exit 1; }
NEW=$((LAST + 1))
if [ "$LAST" -ge 1 ] && ! grep -q "^Steps:" "run$L.log" 2>/dev/null; then
    NEW=$LAST                                  # failed before its first step: deleted below, its index reused
    LAST=$((LAST - 1))
fi
N=_c$NEW

# --- restart archive: the last one of a finished segment, the newest before the last otherwise
ARCH=
K=$LAST
while [ -z "$ARCH" ] && [ "$K" -ge 0 ]; do
    mapfile -t A < <(printf "%s\n" "fuentes/do$(sfx "$K")"/casefile.do_*.fld | sort -V)
    grep -q "Total Computation Time" "run$(sfx "$K").log" 2>/dev/null || unset "A[-1]"
    for ((i = ${#A[@]} - 1; i >= 0; i--)); do
        if T=$(grep -oE "<DOVelocityCorrectionScheme_time>[0-9.e+-]+<" "${A[i]}/Info.xml" 2>/dev/null); then
            ARCH=${A[i]}
            break
        fi
    done
    K=$((K - 1))
done
[ -n "$ARCH" ] || { echo "error: $RUN: no DO archive with the time in its Info.xml in any segment" >&2; exit 1; }
T=${T#*>}
C0=$(awk -v t="${T%<}" 'BEGIN { printf "%.0f", t * 100 }')   # restart time in steps of 0.01
T0=$(awk -v c="$C0" 'BEGIN { printf "%.2f", c / 100 }')
NSTEPS=$((T_NEW * 100 - C0))
[ "$NSTEPS" -gt 0 ] || { echo "error: $RUN is already at t = $T0 >= $T_NEW" >&2; exit 1; }
if [ -e "casefile$N.xml" ]; then
    echo "segment $NEW failed before its first step: its files are deleted"
    rm -rf "casefile$N.xml" "casefile$N.opt" "casefile${N}_xml" "geometry$N.xml" "geometry$N.opt" "geometry${N}_xml" \
           "geometry$N.fld" "run$N.log" "fuentes/chks$N" "fuentes/do$N" \
           "series/measures$N.h5" "series/axis_v$N.his" "series/energy$N.mdl"
fi
echo "task $SLURM_ARRAY_TASK_ID: $RUN segment $NEW from $ARCH (t = $T0) to t = $T_NEW, $NSTEPS steps"

# --- continuation case file -------------------------------------------------
sed -e "s|<P> FinTime *= *[0-9.]* </P>|<P> FinTime       = $T_NEW </P>|" \
    -e "s|<P> NumSteps *= *FinTime / TimeStep </P>|<P> NumSteps      = $NSTEPS </P>|" \
    -e "s|<F VAR=\"u,v,p\" FILE=\"ic.chk\"/>|<F VAR=\"u,v,p\" FILE=\"$ARCH\"/>|" \
    -e "s|</SOLVERINFO>|  <I PROPERTY=\"DORestartFile\" VALUE=\"$ARCH\"/>\n    </SOLVERINFO>|" \
    -e "s|>fuentes/chks/casefile<|>fuentes/chks$N/casefile<|" \
    -e "s|>fuentes/do/casefile<|>fuentes/do$N/casefile<|" \
    -e "s|>series/measures<|>series/measures$N<|" \
    -e "s|>series/axis_v<|>series/axis_v$N<|" \
    -e "s|>series/energy<|>series/energy$N<|" \
    casefile.xml > "casefile$N.xml"
for s in "FinTime       = $T_NEW <" "NumSteps      = $NSTEPS <" "FILE=\"$ARCH\"" "VALUE=\"$ARCH\"" \
         ">fuentes/chks$N/casefile<" ">fuentes/do$N/casefile<" ">series/measures$N<" \
         ">series/axis_v$N<" ">series/energy$N<"; do
    [ "$(grep -cF "$s" "casefile$N.xml")" = 1 ] || { echo "error: casefile$N.xml: '$s' not found once" >&2; exit 1; }
done
mkdir -p "fuentes/chks$N" "fuentes/do$N"
cp geometry.xml "geometry$N.xml"               # first file: names the session (geometry_ck.fld at the end)
cp geometry.opt "geometry$N.opt"               # read as <session>.opt

# --- copy to permanent storage ------------------------------------------------
# /scratch deletes files older than 30 days; /work does not. The run goes to
# $WORK with the same path, except the archives: of fuentes/do and every
# fuentes/do_ck only one every 500 time units (steps 000000, 050000, 100000,
# ...; fuentes/do_ck counts its steps from the restart) is copied. Done every
# 6 hours while the solver runs, when the time limit is 10 minutes away, and
# once more after the solver ends.
WORK=/work/lfmi-fns3dbluffbodies/nektar/cases/se/runs
save() {
    ( cd "$ROOT" && rsync -rlptR --include='*.do_?[05]0000.fld/***' --exclude='fuentes/do*/*' --exclude='fuentes/chks*' \
          "./${RUN#$ROOT/}" "$WORK/" ) || echo "warning: copy to $WORK failed" >&2
}

# --- solve ------------------------------------------------------------------
# the mesh first: every later file replaces the sections of the earlier ones,
# and the EXPANSIONS of casefile_ck.xml (u,v,p) must replace the mesh's (u)
module load gcc openmpi openblas arpack-ng
( while sleep 21600; do save; done ) &
LOOP=$!
trap 'echo "time limit near: last copy to $WORK"' TERM
srun "$SOLVER" --set-start-time "$T0" "geometry$N.xml" "casefile$N.xml" > "run$N.log" 2>&1 &
RC=0
wait $! || RC=$?
kill $LOOP 2>/dev/null || true
save
exit $RC
