#!/bin/bash
#SBATCH -N 1
#SBATCH -n 18
#SBATCH --time 7-00:00:00
#SBATCH --signal=B:TERM@600
#SBATCH --output /scratch/lealaske/nektar/cases/se/runs/logs/do_cont_%A_%a.out
#
# run_do_cont.sbatch -- continues the DO run of row SLURM_ARRAY_TASK_ID+1 of
# do_sweep.tsv (the run run_do.sbatch made) up to the end time given as first
# argument, in the same run directory. The run restarts from its last DO
# archive fuentes/do/casefile.do_<step>.fld (the one before it if the run was
# killed by the time limit): mean u,v,p, modes, Y and forcing state, at
# t = step * 0.01. The first segment is left untouched; the continuation
# writes casefile_c1.xml, geometry_c1.xml (a copy of geometry.xml: the session
# is named after the first file, so the final field is geometry_c1.fld, not
# geometry.fld), geometry_c1.opt, run_c1.log, series/measures_c1.h5,
# series/axis_v_c1.his, series/energy_c1.mdl, fuentes/chks_c1/ and
# fuentes/do_c1/. A continuation that failed before its first step is
# cleaned and started again.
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
if [ -e casefile_c1.xml ]; then
    grep -q "^Steps:" run_c1.log 2>/dev/null && { echo "error: $RUN already continued (run_c1.log has steps)" >&2; exit 1; }
    rm -rf casefile_c1.xml casefile_c1.opt casefile_c1_xml geometry_c1.xml geometry_c1.opt geometry_c1_xml \
           run_c1.log fuentes/chks_c1 fuentes/do_c1 series/measures_c1.h5 series/axis_v_c1.his series/energy_c1.mdl
fi
grep -Eq "DOInvCovRegEps *= *$EPS " casefile.xml || { echo "error: $RUN/casefile.xml is not eps $EPS" >&2; exit 1; }
grep -q "<P> TimeStep *= *0.01 </P>" casefile.xml || { echo "error: $RUN/casefile.xml: TimeStep is not 0.01" >&2; exit 1; }

# --- restart archive: the last one of a finished run, the one before the last of a killed run
ARCHS=(fuentes/do/casefile.do_*.fld)
if grep -q "Total Computation Time" run.log; then
    ARCH=${ARCHS[-1]}
elif grep -q "DUE TO TIME LIMIT" run.log; then
    ARCH=${ARCHS[-2]}
else
    echo "error: $RUN/run.log neither finished nor killed by the time limit (still running?)" >&2; exit 1
fi
[ -f "$ARCH/Info.xml" ] || [ -f "$ARCH" ] || { echo "error: no archive $RUN/$ARCH" >&2; exit 1; }
STEP=${ARCH##*.do_}
STEP=$((10#${STEP%.fld}))
T0=$(awk -v s="$STEP" 'BEGIN { printf "%.2f", s / 100 }')
NSTEPS=$((T_NEW * 100 - STEP))
[ "$NSTEPS" -gt 0 ] || { echo "error: $RUN is already at t = $T0 >= $T_NEW" >&2; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: $RUN from $ARCH (t = $T0) to t = $T_NEW, $NSTEPS steps"

# --- continuation case file -------------------------------------------------
sed -e "s|<P> FinTime *= *[0-9.]* </P>|<P> FinTime       = $T_NEW </P>|" \
    -e "s|<P> NumSteps *= *FinTime / TimeStep </P>|<P> NumSteps      = $NSTEPS </P>|" \
    -e "s|<F VAR=\"u,v,p\" FILE=\"ic.chk\"/>|<F VAR=\"u,v,p\" FILE=\"$ARCH\"/>|" \
    -e "s|</SOLVERINFO>|  <I PROPERTY=\"DORestartFile\" VALUE=\"$ARCH\"/>\n    </SOLVERINFO>|" \
    -e "s|>fuentes/chks/casefile<|>fuentes/chks_c1/casefile<|" \
    -e "s|>fuentes/do/casefile<|>fuentes/do_c1/casefile<|" \
    -e "s|>series/measures<|>series/measures_c1<|" \
    -e "s|>series/axis_v<|>series/axis_v_c1<|" \
    -e "s|>series/energy<|>series/energy_c1<|" \
    casefile.xml > casefile_c1.xml
for s in "FinTime       = $T_NEW <" "NumSteps      = $NSTEPS <" "FILE=\"$ARCH\"" "VALUE=\"$ARCH\"" \
         ">fuentes/chks_c1/casefile<" ">fuentes/do_c1/casefile<" ">series/measures_c1<" \
         ">series/axis_v_c1<" ">series/energy_c1<"; do
    [ "$(grep -cF "$s" casefile_c1.xml)" = 1 ] || { echo "error: casefile_c1.xml: '$s' not found once" >&2; exit 1; }
done
mkdir -p fuentes/chks_c1 fuentes/do_c1
cp geometry.xml geometry_c1.xml                # first file: names the session (geometry_c1.fld at the end)
cp geometry.opt geometry_c1.opt                # read as <session>.opt

# --- copy to permanent storage ------------------------------------------------
# /scratch deletes files older than 30 days; /work does not. The run goes to
# $WORK with the same path, except the archives: of fuentes/do and fuentes/do_c1
# only one every 500 time units (steps 000000, 050000, 100000, ...; fuentes/do_c1
# counts its steps from the restart) is copied. Done every 6 hours while the
# solver runs, when the time limit is 10 minutes away, and once more after the
# solver ends.
WORK=/work/lfmi-fns3dbluffbodies/nektar/cases/se/runs
save() {
    ( cd "$ROOT" && rsync -rlptR --include='*.do_?[05]0000.fld/***' --exclude='fuentes/do*/*' --exclude='fuentes/chks*' \
          "./${RUN#$ROOT/}" "$WORK/" ) || echo "warning: copy to $WORK failed" >&2
}

# --- solve ------------------------------------------------------------------
# the mesh first: every later file replaces the sections of the earlier ones,
# and the EXPANSIONS of casefile_c1.xml (u,v,p) must replace the mesh's (u)
module load gcc openmpi openblas arpack-ng
( while sleep 21600; do save; done ) &
LOOP=$!
trap 'echo "time limit near: last copy to $WORK"' TERM
srun "$SOLVER" --set-start-time "$T0" geometry_c1.xml casefile_c1.xml > run_c1.log 2>&1 &
RC=0
wait $! || RC=$?
kill $LOOP 2>/dev/null || true
save
exit $RC
