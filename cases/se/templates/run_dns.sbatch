#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --time 60:00:00
#SBATCH --signal=B:TERM@600
#SBATCH --output /scratch/lealaske/nektar/cases/se/runs/logs/dns_%A_%a.out
#
# run_dns.sbatch -- one forced DNS per array task. Row SLURM_ARRAY_TASK_ID+1
# of dns_sweep.tsv (Re, sigma, seed, T_END[, NP]) fills casefile_dns.xml; the run lives in
# /scratch/lealaske/nektar/cases/se/runs/Re<Re>_sig<sigma>/dns_Re<Re>_sig<sigma>_seed<seed>/ (one
# directory per (Re, sigma) pair holds its DNS and DO runs; never reused: an
# existing run dir aborts the task). NP = DOParticles (default 1); a row with
# NP != 1 gets the suffix _Np<NP> (its forcing = particle 0 of the DO run with
# that seed and Np). An optional 6th column TAG is appended to the name as is
# (- for none); an optional 7th column IC names the initial condition file in
# the templates dir (default ic.chk), or a DO run of the same (Re, sigma)
# directory (do_...): the DNS then starts from particle 0 of that run's step-0
# archive in /work and has that run's fixed point; with seed = its forcing seed and
# NP = its Np, the DNS is the twin of its particle 0.
#
# Launch from the templates dir, N = number of rows in dns_sweep.tsv:
#   mkdir -p /scratch/lealaske/nektar/cases/se/runs/logs
#   sbatch --array=0-$((N-1)) run_dns.sbatch
set -eu

TPL=$HOME/nektar/cases/se/templates
ROOT=/scratch/lealaske/nektar/cases/se/runs
WORK=/work/lfmi-fns3dbluffbodies/nektar/cases/se/runs
SOLVER=$HOME/nektar/build/solvers/IncNavierStokesSolver/IncNavierStokesSolver

# --- row of the sweep table -------------------------------------------------
ROW=$((SLURM_ARRAY_TASK_ID + 1))
read -r RE SIGMA SEED T_END NP TAG IC < <(sed -n "${ROW}p" "$TPL/dns_sweep.tsv")
NP=${NP:-1}; TAG=${TAG:-}; [ "$TAG" = - ] && TAG=; IC=${IC:-ic.chk}
[ -n "${T_END:-}" ] || { echo "error: row $ROW of dns_sweep.tsv is missing or short" >&2; exit 1; }
PAIR=$ROOT/Re${RE}_sig${SIGMA}                 # the (Re, sigma) directory shared with the DO runs
case "$IC" in
    do_*)
        SRC=$WORK/Re${RE}_sig${SIGMA}/$IC              # the /work copy: scratch may have purged the archive
        ARCH=$SRC/fuentes/do/casefile.do_000000.fld
        [ -e "$ARCH" ] || { echo "error: no step-0 archive $ARCH" >&2; exit 1; }
        grep -Eq "DOForcingSeed *= *$SEED " "$SRC/casefile.xml" && grep -Eq "DOParticles *= *$NP " "$SRC/casefile.xml" \
            || { echo "error: $IC is not forcing seed $SEED with Np $NP" >&2; exit 1; } ;;
    *)  [ -f "$TPL/$IC" ] || { echo "error: no initial condition $TPL/$IC" >&2; exit 1; } ;;
esac

RUN=$PAIR/dns_Re${RE}_sig${SIGMA}_seed${SEED}
if [ "$NP" != 1 ]; then RUN=${RUN}_Np${NP}; fi
RUN=${RUN}${TAG}
[ -e "$RUN" ] && { echo "error: $RUN already exists, not overwriting" >&2; exit 1; }
echo "task $SLURM_ARRAY_TASK_ID: Re=$RE sigma=$SIGMA seed=$SEED T_END=$T_END NP=$NP IC=$IC -> $RUN"

# --- run dir: inputs + output tree ------------------------------------------
mkdir -p "$RUN/fuentes/chks" "$RUN/series"
cp "$TPL/geometry.opt" "$TPL/qdag_channel.fld" "$RUN/"
case "$IC" in
    do_*)
        module load gcc openmpi openblas arpack-ng
        [ -f ~/venvs/postproc/bin/activate ] && source ~/venvs/postproc/bin/activate
        python3 "$TPL/make_particle_ic.py" "$ARCH" "$RUN/ic.chk"
        cp "$SRC/ic.chk" "$RUN/fp.chk" ;;
    *)  cp "$TPL/$IC" "$RUN/ic.chk"
        cp "$TPL/$IC" "$RUN/fp.chk" ;;
esac
cp "$TPL/geometry_m03.xml" "$RUN/geometry.xml"   # quad mesh (meshes/m03); templates/geometry.xml is the tri mesh
sed -e "s/@RE@/$RE/" -e "s/@SIGMA@/$SIGMA/" -e "s/@SEED@/$SEED/" -e "s/@T_END@/$T_END/" -e "s/@NP@/$NP/" \
    "$TPL/casefile_dns.xml" > "$RUN/casefile.xml"
if grep -q '@' "$RUN/casefile.xml"; then
    echo "error: unsubstituted placeholder in $RUN/casefile.xml" >&2; exit 1
fi

# --- copy to permanent storage ------------------------------------------------
# /scratch deletes files older than 30 days; /work does not. The whole run goes
# to $WORK with the same path. Done every 6 hours while the solver runs, when
# the time limit is 10 minutes away, and once more after the solver ends.
save() {
    ( cd "$ROOT" && rsync -rlptR "./${RUN#$ROOT/}" "$WORK/" ) || echo "warning: copy to $WORK failed" >&2
}

# --- solve ------------------------------------------------------------------
module load gcc openmpi openblas arpack-ng
cd "$RUN"
( while sleep 21600; do save; done ) &
LOOP=$!
trap 'echo "time limit near: last copy to $WORK"' TERM
srun "$SOLVER" geometry.xml casefile.xml > run.log 2>&1 &
RC=0
wait $! || RC=$?
kill $LOOP 2>/dev/null || true
save
exit $RC
