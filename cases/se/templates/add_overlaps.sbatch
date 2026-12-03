#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --time 12:00:00
#SBATCH --output /scratch/lealaske/nektar/cases/se/runs/logs/add_overlaps_%j.out
#
# add_overlaps.sbatch -- O (the products of the modes of consecutive outputs) for a DO run made before the
# DOMeasures filter wrote it. For the first segment (fuentes/do, series/measures.h5) and every continuation
# (fuentes/do_c1, series/measures_c1.h5, ...): DOModeOverlaps computes O from the archives, merge_overlaps.py
# writes series/measures_with_O.h5 (a copy with O added, every earlier dataset compared with the original), and
# only then series/measures.h5 is renamed series/measures_without_O.h5 and the copy takes its name. No file is
# opened for writing except the copy; nothing is deleted. A segment that already has O, has no measures file, or
# whose log (run.log, run_c1.log) has not ended, is skipped and said so.
#
# Launch, RUN = the run directory:
#   sbatch add_overlaps.sbatch /scratch/lealaske/nektar/cases/se/runs/Re100_sig0.0144/do_Re100_sig0.0144_S18_Np5000_seed45
set -eu
RUN=$1
TPL=${TPL:-$HOME/nektar/cases/se/templates}
OVL=${OVL:-$HOME/nektar/build/solvers/IncNavierStokesSolver/Utilities/DOModeOverlaps}
LAUNCH1=${LAUNCH1-srun -n 1}

if [ -n "${SLURM_JOB_ID:-}" ]; then
    module load gcc openmpi openblas arpack-ng
    [ -f ~/venvs/postproc/bin/activate ] && source ~/venvs/postproc/bin/activate
fi
cd "$RUN"
[ -f casefile.xml ] || { echo "error: $RUN has no casefile.xml" >&2; exit 1; }
TMP=$(mktemp -d)
for ARCH in fuentes/do fuentes/do_c*; do
    [ -d "$ARCH" ] || continue
    SUF=${ARCH#fuentes/do}                     # "" for the first segment, _c1 for the first continuation
    M=series/measures$SUF.h5
    [ -f "$M" ] || { echo "$RUN: no $M, segment skipped"; continue; }
    grep -q "Total Computation Time\|DUE TO TIME LIMIT" "run$SUF.log" 2>/dev/null ||
        { echo "$RUN: run$SUF.log has not ended, segment skipped"; continue; }
    if python3 -c 'import h5py, sys; sys.exit(0 if "O" in h5py.File(sys.argv[1], "r") else 1)' "$M"; then
        echo "$RUN: $M already has O, segment skipped"; continue
    fi
    [ -e "series/measures${SUF}_without_O.h5" ] && { echo "error: series/measures${SUF}_without_O.h5 exists" >&2; exit 1; }
    ls -d "$ARCH"/*.fld > "$TMP/list$SUF.txt"
    echo "$RUN: $M, $(wc -l < "$TMP/list$SUF.txt") archives in $ARCH"
    $LAUNCH1 "$OVL" geometry.xml casefile.xml "$TMP/list$SUF.txt" "$TMP/overlaps$SUF.txt" | tail -1
    python3 "$TPL/merge_overlaps.py" "$M" "$TMP/overlaps$SUF.txt" "series/measures${SUF}_with_O.h5"
    mv "$M" "series/measures${SUF}_without_O.h5"
    mv "series/measures${SUF}_with_O.h5" "$M"
done
rm -r "$TMP"

# --- copy to permanent storage ------------------------------------------------
# /scratch deletes files older than 30 days; /work does not. RUN/series goes to
# $WORK with the same path, without the originals *_without_O.h5; a file that is
# newer in $WORK is kept. A RUN outside $ROOT is not copied.
ROOT=/scratch/lealaske/nektar/cases/se/runs
WORK=/work/lfmi-fns3dbluffbodies/nektar/cases/se/runs
case "$RUN" in
    "$ROOT"/*) ( cd "$ROOT" && rsync -rlptuR --exclude='*_without_O.h5' "./${RUN#$ROOT/}/series" "$WORK/" ) ||
                   echo "warning: copy to $WORK failed" >&2 ;;
    *)         echo "$RUN is not under $ROOT: no copy to $WORK" ;;
esac
echo "DONE $RUN"
